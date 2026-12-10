"""Test a trained tracking policy in plain CPU MuJoCo (sim-to-sim: trained in MJX, tested in MuJoCo C)
on held-out clips, under perturbations, against a no-learning PD baseline. Renders videos.

  python eval.py runs/first/params_latest.pkl                 # full test suite + 6 videos
  python eval.py runs/first/params_latest.pkl --clips Walk Jump --videos 4
  python eval.py --pd-only                                     # baseline only (no policy)

Conditions: nominal | low friction (x0.5) | high friction (x1.5) | heavier body (+15%) |
            weaker motors (x0.8) | pushes (1 m/s kicks at random times)
Metrics per condition: success (clip finished without any body > 0.5 m off the reference),
MPJPE (mean body-position error, mm, frames before failure), survival (fraction of clip tracked).
"""
import argparse, csv, os, pickle, sys, time
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")      # headless rendering on cluster nodes
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
from tracking_env import compute_obs, FUTURE, N_SUBSTEPS

SIZE = 1.0      # body size relative to the Mixamo humanoid; set in main() from the dataset
CONDITIONS = ["nominal", "friction_x0.5", "friction_x1.5", "mass_x1.15", "motors_x0.8", "pushes"]


def load_policy(path):
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.acme import running_statistics
    blob = pickle.load(open(path, "rb"))
    nets = ppo_networks.make_ppo_networks(blob["obs_size"], blob["act_size"],
                                          preprocess_observations_fn=running_statistics.normalize,
                                          policy_hidden_layer_sizes=blob["hidden"],
                                          value_hidden_layer_sizes=blob["hidden"])
    policy = ppo_networks.make_inference_fn(nets)(blob["params"], deterministic=True)
    act = jax.jit(lambda o: policy(o, jax.random.PRNGKey(0))[0])
    return act, blob


def perturbed_model(xml, cond):
    m = mujoco.MjModel.from_xml_path(xml)
    if cond == "friction_x0.5":
        m.geom_friction[:, 0] *= 0.5
    elif cond == "friction_x1.5":
        m.geom_friction[:, 0] *= 1.5
    elif cond == "mass_x1.15":
        m.body_mass[:] *= 1.15
        m.body_inertia[:] *= 1.15
    elif cond == "motors_x0.8":
        m.actuator_gainprm[:, 0] *= 0.8
        m.actuator_biasprm[:, 1:3] *= 0.8
    return m


def rollout(m, R, ci, act, residual, action_scale, obs_jit, body_ids, rng, cond, render=None):
    s, L = int(R["starts"][ci]), int(R["lengths"][ci])
    qr, vr, pr = R["qpos"][s:s + L], R["qvel"][s:s + L], R["body_pos"][s:s + L]
    d = mujoco.MjData(m)
    d.qpos[:] = qr[0]
    d.qpos[2] += 0.01 * SIZE
    d.qvel[:] = vr[0]
    d.ctrl[:] = qr[0, 7:]
    mujoco.mj_forward(m, d)
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    push_t = set(rng.choice(np.arange(10, max(L - 5, 11)), size=max(1, L // 60), replace=False)) if cond == "pushes" else set()
    errs, frames = [], []
    ok = True
    for t in range(L - 1):
        if act is not None:
            idx = np.minimum(t + np.asarray(FUTURE), L - 1)
            o = obs_jit(d.qpos, d.qvel, d.xpos[body_ids], qr[idx], pr[idx], SIZE)
            a = np.asarray(act(o))
            target = qr[t + 1, 7:] + action_scale * a if residual else (lo + hi) / 2 + (hi - lo) / 2 * a
        else:
            target = qr[t + 1, 7:]
        d.ctrl[:] = np.clip(target, lo, hi)
        if t in push_t:
            ang = rng.uniform(0, 2 * np.pi)
            d.qvel[:2] += 1.0 * SIZE ** 0.5 * np.array([np.cos(ang), np.sin(ang)])
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(m, d)
        e = np.linalg.norm(d.xpos[body_ids] - pr[t + 1], axis=-1)
        if render is not None:
            frames.append(render(d, pr[t + 1]))
        if e.max() > 0.5 * SIZE or not np.isfinite(d.qpos).all():
            ok = False
            break
        errs.append(e.mean())
    return dict(success=ok, mpjpe_mm=1000 * float(np.mean(errs)) if errs else np.nan,
                survival=(len(errs)) / (L - 1)), frames


def make_renderer(m):
    r = mujoco.Renderer(m, 480, 640)
    parent = m.body_parentid

    def render(d, ref_pos):
        r.update_scene(d, camera="track")
        scn = r.scene
        for b in range(2, m.nbody):           # reference skeleton as green bones
            p = parent[b]
            if p < 1 or scn.ngeom >= scn.maxgeom:
                continue
            jb, jp = int(m.body(b).name.split("_")[0]), int(m.body(p).name.split("_")[0])
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.2, 0.9, 0.3, 0.6], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012 * SIZE,
                                 ref_pos[jp].astype(np.float64), ref_pos[jb].astype(np.float64))
            scn.ngeom += 1
        return r.render()
    return render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params", nargs="?")
    ap.add_argument("--pd-only", action="store_true")
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--n", type=int, default=1000, help="number of clips to test")
    ap.add_argument("--clips", nargs="*", help="only clips whose name contains one of these")
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--videos", type=int, default=6, help="nominal-condition videos to render")
    ap.add_argument("--out", default=None)
    ap.add_argument("--refs", default=None,
                    help="test clips from this dataset (default: data/refs_feasible.npz, or the body's refs.npz)")
    ap.add_argument("--body", default=None,
                    help="body folder from build_skeleton.py (default: the one the policy was trained on, else the Mixamo humanoid)")
    args = ap.parse_args()

    global SIZE
    blob0 = pickle.load(open(args.params, "rb")) if args.params and not args.pd_only else {}
    body = args.body or blob0.get("env_kw", {}).get("body")
    if body:
        body = body if os.path.isabs(body) else os.path.join(HERE, body)
        xml = os.path.join(body, "body.xml")
        args.refs = args.refs or os.path.join(body, "refs.npz")
    else:
        xml = os.path.join(HERE, "data", "humanoid.xml")
        args.refs = args.refs or "data/refs_feasible.npz"
    R = dict(np.load(os.path.join(HERE, args.refs), allow_pickle=True))
    SIZE = float(R["size"]) if "size" in R else 1.0
    names = list(R["names"])
    ok = R["plaus"] < 0.1
    sel = ok & (R["test"] if args.split == "test" else ~R["test"] if args.split == "train" else True)
    if not np.any(sel):
        print(f"no '{args.split}' clips in this dataset; testing on all {int(ok.sum())} clips")
        sel = ok
    clips = np.where(sel)[0]
    if args.clips:
        clips = [c for c in clips if any(s.lower() in names[c].lower() for s in args.clips)]
    clips = list(np.random.default_rng(0).permutation(clips)[:args.n])

    act, residual, scale, tag = None, True, 0.5, "pd_only"
    if not args.pd_only:
        act, blob = load_policy(args.params)
        residual, scale = blob["env_kw"].get("residual", True), 0.5
        tag = f"step{blob['step']}"
    tag += "_" + (os.path.basename(body) if body else os.path.basename(args.refs).replace(".npz", ""))
    out = args.out or (os.path.join(os.path.dirname(args.params), "eval_" + tag) if args.params else
                       os.path.join(HERE, "runs", "eval_" + tag))
    os.makedirs(out, exist_ok=True)
    obs_jit = jax.jit(compute_obs)
    m0 = mujoco.MjModel.from_xml_path(xml)
    body_ids = np.zeros(m0.nbody - 1, dtype=int)
    for b in range(1, m0.nbody):
        body_ids[int(m0.body(b).name.split("_")[0])] = b
    if "body_ids" in R:
        body_ids = np.asarray(R["body_ids"])

    print(f"{tag}: {len(clips)} {args.split} clips x {len(args.conditions)} conditions (CPU MuJoCo)")
    rows = []
    for cond in args.conditions:
        m = perturbed_model(xml, cond)
        rng = np.random.default_rng(1)
        t0 = time.time()
        for ci in clips:
            r, _ = rollout(m, R, ci, act, residual, scale, obs_jit, body_ids, rng, cond)
            rows.append(dict(condition=cond, clip=names[ci], **r))
        rs = [r for r in rows if r["condition"] == cond]
        print(f"  {cond:15s} success {np.mean([r['success'] for r in rs]) * 100:5.1f}%  "
              f"MPJPE {np.nanmean([r['mpjpe_mm'] for r in rs]):6.1f} mm  "
              f"survival {np.mean([r['survival'] for r in rs]) * 100:5.1f}%   ({time.time() - t0:.0f}s)", flush=True)
    nom = [r for r in rows if r["condition"] == "nominal"]
    if nom:
        L = {names[c]: int(R["lengths"][c]) / 30.0 for c in clips}
        print("  nominal success by clip length:", "  ".join(
            f"{a:.0f}-{b:.0f}s: {np.mean([r['success'] for r in nom if a <= L[r['clip']] < b]) * 100:.0f}% "
            f"(n={sum(a <= L[r['clip']] < b for r in nom)})"
            for a, b in ((0, 2), (2, 4), (4, 7), (7, 99)) if any(a <= L[r['clip']] < b for r in nom)))
    with open(os.path.join(out, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    if args.videos:
        import mediapy
        m = perturbed_model(xml, "nominal")
        render = make_renderer(m)
        for ci in sorted(clips, key=lambda c: -int(R["lengths"][c]))[:args.videos]:   # longest first
            r, frames = rollout(m, R, ci, act, residual, scale, obs_jit, body_ids, np.random.default_rng(0),
                                "nominal", render=render)
            fn = os.path.join(out, f"{names[ci]}_{'ok' if r['success'] else 'fell'}.mp4")
            mediapy.write_video(fn, frames, fps=30)
        print(f"videos: orange = simulated character, green = reference motion -> {out}")
    print(f"per-clip results -> {os.path.join(out, 'results.csv')}")


if __name__ == "__main__":
    main()
