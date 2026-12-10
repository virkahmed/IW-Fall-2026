"""Test a shared (any-skeleton) policy in plain CPU MuJoCo, body by body.

  python eval_multi.py runs/<run>/params_latest.pkl                      # every body in the manifest
  python eval_multi.py runs/<run>/params_latest.pkl --n 20 --videos 1   # quicker

Three kinds of test, reported separately:
  trained bodies        held-out CLIPS on bodies the policy trained on
  new proportions       bodies of a known skeleton type with proportions it never saw (all clips)
  new skeleton type     the hexapod: a joint structure it never saw (all clips)
Each body is also run with the motors alone following the reference (no policy), as the baseline.
Success = the clip finishes with no joint farther than 0.5 x body size from the reference.
Tight success (also reported) = no joint ever farther than TIGHT x body size (default 0.25). For a Go2
(size ~0.3 m) the 0.5 rule allows ~15 cm, enough to tip over onto a pair of feet and still "succeed".

  python eval_multi.py runs/<run>/params_latest.pkl --bodies data/bodies_test --n 0 --videos 0 --tag a
      # the larger legged test set (make_test_bodies.py): every clip, per-clip CSV with motion kind,
      # 95% Wilson intervals; --tag lets several processes split the bodies (--only) and write side by side
"""
import argparse, csv, json, os, pickle, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MUJOCO_GL", "egl")
import jax
import jax.numpy as jnp
import mujoco
from morph_env import Body, token_obs, tokens_to_ctrl, FUTURE, N_SUBSTEPS, TERM_DIST, ACTION_SCALE, NBUCKET
from morph_policy import MorphNet


def rollout(b, ci, policy, render=None, push=False, rng=None):
    m = b.m
    d = mujoco.MjData(m)
    s0, L = int(b.starts[ci]), int(b.lengths[ci])
    qr, vr, pr = b.qpos[s0:s0 + L], b.qvel[s0:s0 + L], b.body_pos[s0:s0 + L]
    d.qpos[:] = qr[0]; d.qpos[2] += 0.01 * b.size; d.qvel[:] = vr[0]; d.ctrl[:] = qr[0, 7:]
    mujoco.mj_forward(m, d)
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    errs, frames, peak = [], [], 0.0
    pushes = set(rng.choice(np.arange(10, max(L - 5, 11)), size=max(1, L // 60), replace=False)) if push else set()
    for t in range(L - 1):
        if policy is not None:
            idx = np.minimum(t + np.asarray(FUTURE), L - 1)
            a = policy(d.qpos, d.qvel, d.xpos[b.body_ids], d.xmat[b.body_ids].reshape(-1, 3, 3), qr[idx], pr[idx])
            target = qr[t + 1, 7:] + ACTION_SCALE * np.asarray(a)
        else:
            target = qr[t + 1, 7:]
        d.ctrl[:] = np.clip(target, lo, hi)
        if t in pushes:
            ang = rng.uniform(0, 2 * np.pi)
            d.qvel[:2] += np.sqrt(b.size) * np.array([np.cos(ang), np.sin(ang)])
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(m, d)
        e = np.linalg.norm(d.xpos[b.body_ids] - pr[t + 1], axis=-1)
        if render is not None:
            frames.append(render(d, pr[t + 1]))
        peak = max(peak, float(e.max()) / b.size)
        if e.max() > TERM_DIST * b.size or not np.isfinite(d.qpos).all():
            return dict(success=False, survival=len(errs) / (L - 1), err=float(np.mean(errs)) / b.size if errs else np.nan,
                        peak=peak), frames
        errs.append(e.mean())
    return dict(success=True, survival=1.0, err=float(np.mean(errs)) / b.size, peak=peak), frames


def wilson(k, n, z=1.96):
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def make_policy(blob, b):
    cfg = blob["config"]
    net = MorphNet(cfg["d"], cfg["layers"], cfg["heads"], value=False)
    p, nm = blob["params"]["pi"], blob["norm"]
    st = {k: jnp.asarray(v) for k, v in b.static().items()}
    mask = jnp.ones((1, b.J), bool)
    dist = jnp.asarray(b.dist)[None]
    nu = b.m.nu

    @jax.jit
    def act(qpos, qvel, xpos, xmat, rq, rp):
        x = token_obs(qpos, qvel, xpos, xmat, rq, rp, st)
        x = jnp.clip((x - nm["mean"]) / jnp.sqrt(nm["var"] + 1e-6), -10, 10)
        a = net.apply(p, x[None], mask, dist)[0]
        return tokens_to_ctrl(jnp.clip(a, -1, 1), st, nu)
    return act


def make_renderer(b):
    m = b.m
    r = mujoco.Renderer(m, 360, 480)
    par = b.parents

    def render(d, ref):
        r.update_scene(d, camera="track")
        scn = r.scene
        for j, p in enumerate(par):
            if p < 0 or scn.ngeom >= scn.maxgeom:
                continue
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.2, 0.9, 0.3, 0.6], dtype=np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012 * b.size,
                                 ref[p].astype(np.float64), ref[j].astype(np.float64))
            scn.ngeom += 1
        return r.render()
    return render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("params")
    ap.add_argument("--bodies", default=None, help="folder with bodies.json (default: the one trained on)")
    ap.add_argument("--only", nargs="*", help="only these bodies")
    ap.add_argument("--n", type=int, default=40, help="clips per body (0 = all)")
    ap.add_argument("--tight", type=float, default=0.25, help="tight-success threshold, x body size")
    ap.add_argument("--tag", default="", help="suffix for the output files (to run several processes side by side)")
    ap.add_argument("--pushes", action="store_true", help="also test with random 1 m/s-scale pushes")
    ap.add_argument("--videos", type=int, default=1, help="videos per body (longest test clips)")
    ap.add_argument("--no-baseline", action="store_true")
    args = ap.parse_args()
    blob = pickle.load(open(args.params, "rb"))
    bdir = args.bodies or blob["config"]["bodies"]
    man = json.load(open(os.path.join(HERE, bdir, "bodies.json")))
    trained = set(blob["bodies"])
    plan = []
    for kind, lst in (("trained body", man["train"]), ("new proportions", man["heldout_proportions"]),
                      ("new skeleton type", man["heldout_topology"])):
        for nme in lst:
            if args.only and nme not in args.only:
                continue
            k = kind if (kind != "trained body" or nme in trained) else "new proportions"
            plan.append((k, nme))
    sub = f"eval_step{blob['step']}" if not args.bodies else f"eval_{os.path.basename(bdir.rstrip('/'))}_step{blob['step']}"
    out = os.path.join(os.path.dirname(args.params), sub)
    tag = f"_{args.tag}" if args.tag else ""
    clip_rows = []
    os.makedirs(out, exist_ok=True)
    rows = []
    print(f"step {blob['step']:,}: testing {len(plan)} bodies in CPU MuJoCo, {args.n} clips each\n")
    print(f"{'body':28s} {'topology':24s} {'test':18s} {'clips':>5s}  {'policy':>7s} {'surv':>5s} {'err':>5s}   {'motors only':>11s}")
    for kind, nme in plan:
        b = Body(os.path.join(bdir, nme), "test" if kind == "trained body" else "all")
        topo = man["info"].get(nme, {}).get("topology", "?")
        clips = list(np.random.default_rng(0).permutation(b.clips)[:args.n or None])
        mp = os.path.join(b.folder, "meta.json")
        meta = json.load(open(mp)) if os.path.exists(mp) else {}
        pol = make_policy(blob, b)
        t0 = time.time()
        res = [rollout(b, c, pol)[0] for c in clips]
        base = [] if args.no_baseline else [rollout(b, c, None)[0] for c in clips]
        r = dict(body=nme, topology=topo, test=kind, clips=len(clips),
                 success=np.mean([x["success"] for x in res]), survival=np.mean([x["survival"] for x in res]),
                 err=np.nanmean([x["err"] for x in res]),
                 tight=np.mean([x["peak"] < args.tight for x in res]),
                 base_success=np.mean([x["success"] for x in base]) if base else np.nan,
                 base_survival=np.mean([x["survival"] for x in base]) if base else np.nan)
        if args.pushes:
            rng = np.random.default_rng(1)
            r["push_success"] = np.mean([rollout(b, c, pol, push=True, rng=rng)[0]["success"] for c in clips])
        for i, c in enumerate(clips):
            cn = str(b.names[c])
            mm = meta.get(cn, {})
            clip_rows.append(dict(body=nme, topology=topo, family=man["info"].get(nme, {}).get("family", topo), test=kind,
                                  clip=cn, kind=mm.get("kind", re.sub(r"_\d+$", "", cn)), seen=mm.get("seen", ""),
                                  reach=mm.get("reach", ""), success=int(res[i]["success"]), survival=res[i]["survival"],
                                  err=res[i]["err"], peak=res[i]["peak"], tight=int(res[i]["peak"] < args.tight),
                                  base_success=int(base[i]["success"]) if base else ""))
        lo, hi = wilson(sum(x["success"] for x in res), len(res))
        r["ci_lo"], r["ci_hi"] = lo, hi
        rows.append(r)
        print(f"{nme:28s} {topo:24s} {kind:18s} {len(clips):5d}  {r['success'] * 100:6.1f}% [{lo * 100:3.0f}-{hi * 100:3.0f}] {r['survival'] * 100:4.0f}% {r['err']:5.3f}  tight {r['tight'] * 100:5.1f}%"
              f"   {r['base_success'] * 100:10.1f}%" + (f"   pushes {r['push_success'] * 100:.0f}%" if args.pushes else "")
              + f"   ({time.time() - t0:.0f}s)", flush=True)
        if args.videos:
            try:
                import mediapy
                render = make_renderer(b)
                for c in sorted(clips, key=lambda c: -int(b.lengths[c]))[:args.videos]:
                    rr, fr = rollout(b, c, pol, render=render)
                    mediapy.write_video(os.path.join(out, f"{nme}_{b.names[c]}_{'ok' if rr['success'] else 'fell'}.mp4"), fr, fps=30)
            except Exception as e:                         # rendering is optional
                print(f"   (no video: {type(e).__name__}: {e})")
    with open(os.path.join(out, f"results{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(out, f"clips{tag}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clip_rows[0].keys()))
        w.writeheader(); w.writerows(clip_rows)
    print("\nsummary (mean over bodies):")
    for kind in ("trained body", "new proportions", "new skeleton type"):
        rs = [r for r in rows if r["test"] == kind]
        if rs:
            print(f"  {kind:18s} policy {np.mean([r['success'] for r in rs]) * 100:5.1f}%   motors only "
                  f"{np.nanmean([r['base_success'] for r in rs]) * 100:5.1f}%   ({len(rs)} bodies)")
    print(f"\nby motion kind (all bodies pooled; tight = never > {args.tight} x size off):")
    for kd in sorted({r["kind"] for r in clip_rows}):
        rs = [r for r in clip_rows if r["kind"] == kd]
        k, kt = sum(r["success"] for r in rs), sum(r["tight"] for r in rs)
        lo, hi = wilson(k, len(rs))
        print(f"  {kd:14s} {k / len(rs) * 100:5.1f}% [{lo * 100:4.1f}-{hi * 100:4.1f}]   tight {kt / len(rs) * 100:5.1f}%   n={len(rs)}")
    print(f"-> {out}/results{tag}.csv, clips{tag}.csv (err = mean joint error / body size)")


if __name__ == "__main__":
    main()
