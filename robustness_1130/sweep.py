"""Dose-response robustness sweeps: success vs perturbation strength, one axis at a time.

Uses the same rollout as eval.py (CPU MuJoCo, sim-to-sim), on the 144 held-out feasible clips,
each truncated to its first 200 frames (= the original short test clips).

  python sweep.py POLICY_PKL|pd --axis friction --levels 0.3 0.5 1.0 --out results/sweep_x.csv
Axes: friction (x ground friction), push (kick speed m/s), mass (x body mass),
      motors (x PD gains), delay (control latency in 30 Hz steps), obsnoise (std of joint-angle noise, rad)
"""
import argparse, csv, os, sys, time
import numpy as np
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import mujoco
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval as E
from tracking_env import compute_obs, FUTURE, N_SUBSTEPS
import jax

MAXLEN = 200


def model_for(axis, lv):
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "data", "humanoid.xml"))
    if axis == "friction":
        m.geom_friction[:, 0] *= lv
    elif axis == "mass":
        m.body_mass[:] *= lv
        m.body_inertia[:] *= lv
    elif axis == "motors":
        m.actuator_gainprm[:, 0] *= lv
        m.actuator_biasprm[:, 1:3] *= lv
    return m


def rollout(m, R, ci, act, obs_jit, body_ids, rng, axis, lv):
    s, L = int(R["starts"][ci]), min(int(R["lengths"][ci]), MAXLEN)
    qr, vr, pr = R["qpos"][s:s + L], R["qvel"][s:s + L], R["body_pos"][s:s + L]
    d = mujoco.MjData(m)
    d.qpos[:] = qr[0]; d.qpos[2] += 0.01; d.qvel[:] = vr[0]; d.ctrl[:] = qr[0, 7:]
    mujoco.mj_forward(m, d)
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    push_t = set(rng.choice(np.arange(10, max(L - 5, 11)), size=max(1, L // 60), replace=False))
    push_v = lv if axis == "push" else 0.0
    delay = int(lv) if axis in ("delay", "delaycomp") else 0
    shift = delay if axis == "delaycomp" else 0
    noise = lv if axis == "obsnoise" else 0.0
    queue = []
    errs, ok = [], True
    for t in range(L - 1):
        if act is not None:
            idx = np.minimum(t + shift + np.asarray(FUTURE), L - 1)
            qp = d.qpos.copy()
            if noise:
                qp[7:] += rng.normal(0, noise, qp.size - 7)
            o = obs_jit(qp, d.qvel, d.xpos[body_ids], qr[idx], pr[idx], 1.0)
            target = qr[min(t + 1 + shift, L - 1), 7:] + 0.5 * np.asarray(act(o))
        else:
            target = qr[min(t + 1 + shift, L - 1), 7:]
        queue.append(np.clip(target, lo, hi))
        if len(queue) > delay:
            d.ctrl[:] = queue.pop(0)
        if t in push_t and push_v > 0:
            ang = rng.uniform(0, 2 * np.pi)
            d.qvel[:2] += push_v * np.array([np.cos(ang), np.sin(ang)])
        for _ in range(N_SUBSTEPS):
            mujoco.mj_step(m, d)
        e = np.linalg.norm(d.xpos[body_ids] - pr[t + 1], axis=-1)
        if e.max() > 0.5 or not np.isfinite(d.qpos).all():
            ok = False
            break
        errs.append(e.mean())
    return dict(success=ok, mpjpe_mm=1000 * float(np.mean(errs)) if errs else np.nan, survival=len(errs) / (L - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--axis", required=True)
    ap.add_argument("--levels", type=float, nargs="+", required=True)
    ap.add_argument("--n", type=int, default=144)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    R = dict(np.load(os.path.join(HERE, "data", "refs_long_feasible.npz"), allow_pickle=True))
    names = list(R["names"])
    clips = list(np.random.default_rng(0).permutation(np.where(R["test"])[0])[:a.n])
    act = None if a.policy == "pd" else E.load_policy(a.policy)[0]
    obs_jit = jax.jit(compute_obs)
    body_ids = np.asarray(R["body_ids"])
    tag = a.tag or ("pd" if a.policy == "pd" else os.path.basename(os.path.dirname(a.policy)))
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["policy", "axis", "level", "clip", "success", "mpjpe_mm", "survival"])
        if new:
            w.writeheader()
        for lv in a.levels:
            m = model_for(a.axis, lv)
            rng = np.random.default_rng(1)
            t0, rs = time.time(), []
            for ci in clips:
                r = rollout(m, R, ci, act, obs_jit, body_ids, rng, a.axis, lv)
                rs.append(r)
                w.writerow(dict(policy=tag, axis=a.axis, level=lv, clip=names[ci], **r))
            fh.flush()
            print(f"{tag} {a.axis}={lv}: success {np.mean([r['success'] for r in rs])*100:.1f}%  "
                  f"survival {np.mean([r['survival'] for r in rs])*100:.1f}%  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
