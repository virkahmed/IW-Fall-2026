"""Per-frame physical feasibility of every reference clip, and a corrected dataset.

For each frame, inverse dynamics on the simulated body (data/humanoid.xml, 65 kg) gives the
external wrench the motion needs at the hips and the torque every joint needs. Three checks:

  support  The ground must supply that wrench. Airborne: any needed force is fake (flips, dives,
           floating). Grounded: the force must push up, stay inside the friction cone, and act at a
           point under the feet: the zero-moment point (ZMP) must lie inside the feet's footprint.
           A seated pose fails here: its ZMP is under the (missing) chair, behind the feet.
  effort   Joint torque / motor torque limit, split into a static part (holding the pose against
           gravity: unchanged by speed) and a dynamic part (accelerating the limbs: divided by s^2
           when the motion is played s times slower). The slowdown a frame needs is
           s = sqrt(dynamic / (limit - static)); if static alone exceeds the limit, no speed works.
  verdict  Each clip is 'ok' (feasible as is), 'slowed' (feasible after slowing its too-fast
           stretches; airborne stretches are never slowed, since that breaks ballistics), or
           'reject' (impossible stretches: unsupported, off-footprint, gravity overload, or still
           infeasible after slowing). Slowed clips are re-scored after warping to confirm.

Usage:  python feasibility.py            -> data/refs_feasible.npz + data/feasibility_report.csv
        python feasibility.py --clip Sitting_Clap   (print one clip's per-frame scores)
"""
import argparse, csv, os
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FPS = 30.0
MU = 0.8               # friction for the support check
FOOT_MARGIN = 0.06     # m added around foot/toe joint points (feet have width and length)
CONTACT_H = 0.06       # m: a foot/toe joint this low can be touching the ground
MAX_SLOW = 2.5         # never stretch a stretch of motion by more than this
# a frame is impossible when:
UNSUP = 0.25           # unsupported force > 25% of body weight
ZMP_OUT = 0.08         # ZMP > 8 cm outside the footprint
# a clip is rejected when impossible frames make up > 10% of it or run for > 0.3 s
BAD_FRAC, BAD_RUN = 0.10, 9
HUMAN_LIMIT = dict(Spine=200, Neck=30, Head=15, Shoulder=80, Upper_Arm=80, Forearm=60, Hand=15)


def smooth(x, k=5):
    if len(x) < k:
        return x
    kern = np.ones(k) / k
    pad = np.pad(x, [(k // 2, k // 2)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda a: np.convolve(a, kern, mode="valid"), 0, pad)


class Scorer:
    def __init__(self, xml=os.path.join(DATA, "humanoid.xml"), torque_scale=1.0, feet=None, size=1.0):
        """feet=None: the hand-built Mixamo humanoid (Foot/Toe bodies, human torque limits).
        feet=[body names]: a body from build_skeleton.py; limits come from its own motors and
        length thresholds scale with `size`."""
        self.size = size
        m = mujoco.MjModel.from_xml_path(xml)
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.m, self.d = m, mujoco.MjData(m)
        self.W = m.body_mass.sum() * abs(m.opt.gravity[2])
        # torque limit per joint DOF for the effort check: realistic human peaks (N m), scaled by
        # --torque-scale (e.g. ~0.5 for a small humanoid robot). Legs are left to the support check:
        # this inverse dynamics applies the ground force at the hips, not the feet, so it
        # understates leg torques.
        self.limit = np.full(m.nv, np.inf)
        for j in range(1, m.njnt):
            part = m.joint(j).name.split("_", 1)[1].rsplit("_", 1)[0].replace("Left_", "").replace("Right_", "")
            if part in HUMAN_LIMIT:
                self.limit[m.jnt_dofadr[j]] = HUMAN_LIMIT[part] * torque_scale
        self.jdofs = np.arange(6, m.nv)
        names = [m.body(b).name for b in range(m.nbody)]
        self.foot_bodies = [i for i, n in enumerate(names) if n.endswith(("Foot", "Toe"))]
        if feet is not None:
            self.foot_bodies = [names.index(f) for f in feet]
            support = set()                       # bodies between a foot and the root
            for b in self.foot_bodies:
                while b > 1:
                    support.add(b)
                    b = m.body_parentid[b]
            self.limit = np.full(m.nv, np.inf)
            for a in range(m.nu):
                j = m.actuator_trnid[a, 0]
                if m.jnt_bodyid[j] not in support:
                    self.limit[m.jnt_dofadr[j]] = m.actuator_forcerange[a, 1] * torque_scale

    def score(self, qpos, qvel, body_pos):
        """Per-frame arrays: unsupported (x body weight), zmp_out (m), slow (needed slowdown),
        overload (bool), airborne (bool)."""
        m, d = self.m, self.d
        F = len(qpos)
        v = smooth(qvel)
        acc = smooth(np.gradient(v, 1.0 / FPS, axis=0))
        # foot points for the footprint: the joints of Foot/Toe bodies, in skeleton order
        # body_pos is in skeleton-joint order; map via body names
        out = dict(unsup=np.zeros(F), zmp_out=np.zeros(F), slow=np.ones(F),
                   overload=np.zeros(F, bool), airborne=np.zeros(F, bool))
        for t in range(F):
            # static (gravity) part
            d.qpos[:], d.qvel[:], d.qacc[:] = qpos[t], 0, 0
            mujoco.mj_inverse(m, d)
            stat = d.qfrc_inverse.copy()
            feet = d.xpos[self.foot_bodies].copy()
            # full
            d.qvel[:], d.qacc[:] = v[t], acc[t]
            mujoco.mj_inverse(m, d)
            full = d.qfrc_inverse.copy()
            dyn = full - stat

            # ---- effort
            lim = self.limit[self.jdofs]
            s_abs, d_abs = np.abs(stat[self.jdofs]), np.abs(dyn[self.jdofs])
            if np.any(s_abs > 0.95 * lim):
                out["overload"][t] = True
            room = np.maximum(lim - s_abs, 1e-6)
            out["slow"][t] = max(1.0, float(np.sqrt(np.max(d_abs / room))))

            # ---- support
            f = full[:3]                              # world force on the root
            R = d.xmat[1].reshape(3, 3)
            M = R @ full[3:6]                         # world torque about the root origin
            S = self.size
            grounded = feet[:, 2].min() < CONTACT_H * S
            out["airborne"][t] = not grounded
            if not grounded or f[2] <= 0:
                out["unsup"][t] = np.linalg.norm(f) / self.W
                continue
            out["unsup"][t] = max(0.0, np.linalg.norm(f[:2]) - MU * f[2]) / self.W
            r = d.xpos[1]
            dx = (M[1] + r[2] * f[0]) / f[2]
            dy = (-M[0] + r[2] * f[1]) / f[2]
            zmp = r[:2] - np.array([dx, dy])
            low = feet[feet[:, 2] < (CONTACT_H + 0.04) * S, :2]
            lo, hi = low.min(0) - FOOT_MARGIN * S, low.max(0) + FOOT_MARGIN * S
            out["zmp_out"][t] = float(np.linalg.norm(np.maximum(0, np.maximum(lo - zmp, zmp - hi))))
        out["impossible"] = (out["unsup"] > UNSUP) | (out["zmp_out"] > ZMP_OUT * self.size) | out["overload"]
        return out


def longest_run(b):
    best = cur = 0
    for x in b:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def warp(m, qpos, s):
    """Resample a clip so frame t plays s[t] times slower. Returns new qpos (uniform 30 fps)."""
    F = len(qpos)
    tau = np.concatenate([[0.0], np.cumsum(s[:-1])])           # stretched time of each original frame
    n_new = int(np.floor(tau[-1])) + 1
    t_new = np.interp(np.arange(n_new), tau, np.arange(F))     # original (fractional) frame per new frame
    i0 = np.clip(np.floor(t_new).astype(int), 0, F - 1)
    i1 = np.minimum(i0 + 1, F - 1)
    a = (t_new - i0)[:, None]
    q = (1 - a) * qpos[i0] + a * qpos[i1]                      # positions + hinge angles: linear
    q0, q1 = qpos[i0, 3:7], qpos[i1, 3:7].copy()               # root quaternion: nlerp, same hemisphere
    q1 *= np.where(np.sum(q0 * q1, -1, keepdims=True) < 0, -1, 1)
    rq = (1 - a) * q0 + a * q1
    q[:, 3:7] = rq / np.linalg.norm(rq, axis=-1, keepdims=True)
    return q


def kinematics(m, d, q, body_ids):
    v = np.zeros((len(q), m.nv))
    bp = np.zeros((len(q), len(body_ids), 3))
    for t in range(len(q)):
        if t < len(q) - 1:
            mujoco.mj_differentiatePos(m, v[t], 1.0 / FPS, q[t], q[t + 1])
        d.qpos[:] = q[t]
        mujoco.mj_kinematics(m, d)
        bp[t] = d.xpos[body_ids]
    v[-1] = v[-2]
    return v, bp


def verdict(sc):
    imp = sc["impossible"]
    return imp.mean() > BAD_FRAC or longest_run(imp) > BAD_RUN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", help="print per-frame scores for clips containing this text")
    ap.add_argument("--torque-scale", type=float, default=1.0, help="scale the human torque limits (robot: <1)")
    ap.add_argument("--body", default=None, help="body folder from build_skeleton.py: scores <body>/refs.npz -> <body>/refs_feasible.npz")
    ap.add_argument("--refs", default="data/refs.npz", help="dataset to score")
    ap.add_argument("--out", default="data/refs_feasible.npz", help="corrected dataset to write")
    args = ap.parse_args()
    xml = os.path.join(DATA, "humanoid.xml")
    if args.body:
        xml = os.path.join(HERE, args.body, "body.xml")
        args.refs, args.out = os.path.join(args.body, "refs.npz"), os.path.join(args.body, "refs_feasible.npz")
    R = dict(np.load(os.path.join(HERE, args.refs), allow_pickle=True))
    names = list(R["names"])
    S = Scorer(xml, torque_scale=args.torque_scale, feet=[str(f) for f in R["feet"]] if args.body else None,
               size=float(R["size"]) if "size" in R else 1.0)
    m_full = mujoco.MjModel.from_xml_path(xml)
    d_full = mujoco.MjData(m_full)
    body_ids = R["body_ids"]

    if args.clip:
        for i, n in enumerate(names):
            if args.clip.lower() in n.lower():
                s, L = R["starts"][i], R["lengths"][i]
                sc = S.score(R["qpos"][s:s + L], R["qvel"][s:s + L], R["body_pos"][s:s + L])
                print(f"\n{n}: impossible {sc['impossible'].mean() * 100:.0f}% of frames, "
                      f"longest run {longest_run(sc['impossible'])}, max slowdown {sc['slow'].max():.2f}")
                for t in range(0, L, max(1, L // 15)):
                    print(f"  t={t:3d} unsup={sc['unsup'][t]:.2f} zmp_out={sc['zmp_out'][t]:.2f} "
                          f"slow={sc['slow'][t]:.2f} air={int(sc['airborne'][t])} overload={int(sc['overload'][t])}")
        return

    rows, keep = [], []
    for i, n in enumerate(names):
        s, L = R["starts"][i], R["lengths"][i]
        q, v, bp = R["qpos"][s:s + L], R["qvel"][s:s + L], R["body_pos"][s:s + L]
        sc = S.score(q, v, bp)
        row = dict(clip=n, frames=L, test=bool(R["test"][i]),
                   unsup_p95=np.percentile(sc["unsup"], 95), zmp_out_p95=np.percentile(sc["zmp_out"], 95),
                   airborne_frac=sc["airborne"].mean(), overload_frac=sc["overload"].mean(),
                   impossible_frac=sc["impossible"].mean(), max_slow_needed=sc["slow"].max())
        reasons = [k for k, b in (("unsupported", sc["unsup"] > UNSUP), ("off-footprint", sc["zmp_out"] > ZMP_OUT),
                                  ("overload", sc["overload"])) if b.mean() > 0.05]
        if verdict(sc):
            row.update(label="reject", reason="+".join(reasons) or "impossible frames", new_frames=0)
            rows.append(row)
            continue
        need = np.clip(sc["slow"], 1.0, MAX_SLOW)
        need[sc["airborne"]] = 1.0
        if need.max() <= 1.05:
            row.update(label="ok", reason="", new_frames=L)
            keep.append((i, q, v, bp))
            rows.append(row)
            continue
        # slow the too-fast stretches: spread each frame's need over its neighbours, then smooth
        k = 9
        spread = np.array([need[max(0, t - k // 2):t + k // 2 + 1].max() for t in range(L)])
        prof = smooth(spread, k)
        q2 = warp(m_full, q, prof)
        v2, bp2 = kinematics(m_full, d_full, q2, body_ids)
        sc2 = S.score(q2, v2, bp2)
        if verdict(sc2):
            row.update(label="reject", reason="still infeasible after slowing", new_frames=len(q2))
        else:
            row.update(label="slowed", reason="too fast", new_frames=len(q2),
                       slowdown_mean=round(float(prof.mean()), 2), slowdown_max=round(float(prof.max()), 2))
            keep.append((i, q2, v2, bp2))
        rows.append(row)
        if len(rows) % 300 == 0:
            print(f"  {len(rows)}/{len(names)}", flush=True)

    # ---- write the corrected dataset (same format as refs.npz; same train/test assignment by clip)
    qs, vs, ps, starts, lens, nm, test = [], [], [], [], [], [], []
    off = 0
    for i, q, v, bp in keep:
        qs.append(q); vs.append(v); ps.append(bp); starts.append(off); lens.append(len(q))
        nm.append(names[i]); test.append(R["test"][i]); off += len(q)
    np.savez_compressed(os.path.join(HERE, args.out),
                        qpos=np.concatenate(qs).astype(np.float32), qvel=np.concatenate(vs).astype(np.float32),
                        body_pos=np.concatenate(ps).astype(np.float32), body_ids=body_ids,
                        starts=np.array(starts), lengths=np.array(lens), names=np.array(nm),
                        plaus=np.zeros(len(nm)), test=np.array(test), fps=FPS,
                        **{k: R[k] for k in ("size", "mass", "feet") if k in R})
    keys = ["clip", "label", "reason", "frames", "new_frames", "test", "impossible_frac", "unsup_p95",
            "zmp_out_p95", "airborne_frac", "overload_frac", "max_slow_needed", "slowdown_mean", "slowdown_max"]
    report = os.path.join(HERE, args.out.replace(".npz", "_report.csv"))
    with open(report, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})

    lab = np.array([r["label"] for r in rows])
    print(f"\n{len(rows)} clips: {np.sum(lab == 'ok')} feasible as is, {np.sum(lab == 'slowed')} feasible "
          f"after slowing, {np.sum(lab == 'reject')} rejected")
    print(f"keeps {len(keep)} "
          f"(train {len(keep) - int(np.sum(test))}, test {int(np.sum(test))}); {off} frames "
          f"({off / FPS / 60:.0f} min of motion)")
    print(f"-> {args.out}, {os.path.relpath(report, HERE)}")


if __name__ == "__main__":
    main()
