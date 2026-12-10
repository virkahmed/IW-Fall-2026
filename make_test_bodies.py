"""A larger, harder test set for the shared policy's LEGGED bodies (test only, never trained on).

Why: the Nov 18 eval gave 100% on quadrupeds and the hexapod, but on only 8-20 clips per body, all
from the same easy procedural gaits the policy trained on (walk / trot / pace / bound / turn / stand).
This script builds
  * more and more varied bodies: hexapod proportion variants, Go2 variants beyond the held-out range,
    new leg layouts (long/short body, long/short legs, unequal front/back legs, one short leg, wide or
    narrow stance, tails, necks, 8 and 10 legs, tiny and big bodies, heavy and light bodies)
  * harder motions from a footstep planner (feet stay planted in stance whatever the body does, so
    speed changes, turns and gait switches are clean): fast trot, gallop, pronk, start/stop, gait
    switches, zigzag, spin in place, crab walk, backward trot, crouched walk, body roll/pitch waves,
    lifting one leg, a forward jump, random teleop-like commands
  * the SEEN kinds too (same generator as training) as a control, so "new motion" vs "new body" can
    be separated.

Each body gets meta.json: clip -> motion kind, whether the kind was seen in training, and the IK
reach error (how far the reference foot is from where the planner wanted it, / leg length; > 0.05
means the reference itself asks for more than the leg can reach).

  python make_test_bodies.py                         # all bodies, 20 clips per new kind, 8 per seen kind
  python make_test_bodies.py --only hexapod quad --per-kind 4
  # parallel: python make_test_bodies.py --only hexapod --tag a & ... ; then python make_test_bodies.py --merge
Output: data/bodies_test/<name>/{body.xml, refs.npz, meta.json}, data/bodies_test/bodies.json
"""
import argparse, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_skeleton import Skeleton, load_cond, local_rots, choose_order, C
from make_bodies import (rx, ry, rz, legs_of, gait_phase, solve_leg, legged_clip, variant, hexapod_cond,
                         add_chain, subset_cond, write_body, bone_total, level_feet, FPS)

G = 9.81
SEEN = ["walk", "trot", "pace", "turn", "stand", "bound"]
NEW = ["fast_trot", "gallop", "pronk", "start_stop", "gait_switch", "zigzag", "spin", "crab",
       "backward", "crouch_walk", "body_wave", "leg_raise", "jump", "random_cmd"]


# ------------------------------------------------------------------ bodies
def legged_body(rows=2, leg=0.40, spacing=0.30, hip_dx=0.06, thigh_dx=0.09, knee_frac=0.5,
                short=None, tail=0, neck=0):
    """A legged body in UniMate's format (Y-up). leg: one length or one per row (front first).
    short: ((side, row), factor) makes one leg shorter. Every hip sits at its own leg's height, so all
    feet touch the floor in the rest pose (the body is tilted if legs differ)."""
    L = np.broadcast_to(np.asarray(leg, dtype=np.float64), (rows,))
    names, parents, pos = ["Body"], [-1], [np.array([0.0, 0.0, float(L.mean())])]
    ys = (np.arange(rows) - (rows - 1) / 2) * spacing            # forward is -y
    for r, y in enumerate(ys):
        for side, x in (("Left", 1.0), ("Right", -1.0)):
            Lh = L[r] * (short[1] if short and short[0] == (side, r) else 1.0)
            base = len(names)
            names += [f"{side} R{r} Hip", f"{side} R{r} Thigh", f"{side} R{r} Shin", f"{side} R{r} Foot"]
            parents += [0, base, base + 1, base + 2]
            xo = (hip_dx + thigh_dx) * x
            pos += [np.array([hip_dx * x, y, Lh]), np.array([xo, y, Lh]),
                    np.array([xo, y, Lh * (1 - knee_frac)]), np.array([xo, y, 0.0])]
    cond = dict(parents=np.array(parents), joint_names=names, clean_joint_names=names,
                tpos_first_frame=np.array(pos) @ C)
    if tail:
        cond = add_chain(cond, 0, None, tail, "Tail", back=True)
    if neck:
        cond = add_chain(cond, 0, None, neck, "Neck", back=False)
    return cond


def go2_cond(args):
    g = load_cond(os.path.join(HERE, args.go2_cond))
    return dict(parents=g["parents"], joint_names=list(g["joint_names"]),
                clean_joint_names=list(g["clean_joint_names"]), tpos_first_frame=g["tpos_first_frame"])


def scale_leg(cond, side_word, row_word, factor):
    """Shorten one Go2 leg: its joints' heights are compressed towards its foot, so the foot still
    touches the floor and that hip sits lower on the body."""
    names = [str(n) for n in cond["clean_joint_names"]]
    tz = np.asarray(cond["tpos_first_frame"], dtype=np.float64) @ C.T
    leg = [i for i, n in enumerate(names) if side_word in n and row_word in n]
    assert len(leg) == 4, leg
    zfoot = tz[leg, 2].min()
    for i in leg:                                                   # compress heights towards the foot,
        tz[i, 2] = zfoot + (tz[i, 2] - zfoot) * factor              # then the hip drops with it
    out = dict(cond)
    out["tpos_first_frame"] = tz @ C
    return out


# ------------------------------------------------------------------ footstep-planner motion
def smooth(x, sec):
    """Moving-average smoothing (edge padded) with a window of `sec` seconds."""
    k = max(1, int(sec * FPS))
    if k == 1:
        return x
    xp = np.pad(x, (k, k), mode="edge")
    return np.convolve(xp, np.ones(k) / k, mode="same")[k:-k]


def sstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def phase_offset(gait, leg):
    s, r, n = (0 if leg["side"] > 0 else 1), leg["row"], leg["nrows"]
    if gait == "gallop":           # rotary-ish: the two legs of a row 0.1 apart, back rows later
        return (0.1 * s + 0.5 * r / max(n - 1, 1)) % 1.0
    if gait == "pronk":
        return 0.0
    return gait_phase(gait, leg)


def gait_params(gait, nrows):
    duty = dict(walk=0.75 if nrows <= 2 else (0.8 if nrows == 3 else 0.85), trot=0.55, pace=0.55,
                bound=0.45, gallop=0.4, pronk=0.35)[gait]
    freq = dict(walk=1.4, trot=2.2, pace=2.0, bound=2.6, gallop=3.0, pronk=2.4)[gait]
    return duty, freq


def commands(kind, rng, F, L, nrows):
    """Per-frame commands (velocities in m/s, yaw rate in rad/s) for one clip of F frames."""
    t = np.arange(F) / FPS
    T = F / FPS
    z = np.zeros(F)
    c = dict(v=z.copy(), vl=z.copy(), w=z.copy(), hb=np.full(F, rng.uniform(0.72, 0.85)), roll=z.copy(),
             pitch=z.copy(), dz=z.copy(), planted=np.zeros(F, bool), flight=np.zeros(F, bool),
             sched=[(0, "trot")], fmul=np.ones(F), raise_leg=None, jump=None)
    gaits4 = ["walk", "trot", "pace"] + (["bound"] if nrows == 2 else [])
    if kind == "fast_trot":
        c["v"][:] = rng.uniform(1.6, 2.6) * L
        c["fmul"][:] = rng.uniform(1.1, 1.3)
        c["w"][:] = rng.uniform(-0.4, 0.4)
    elif kind == "gallop":
        c["sched"] = [(0, "gallop")]
        c["v"][:] = rng.uniform(2.0, 3.2) * L
        c["pitch"] = 0.08 * np.sin(2 * np.pi * 3.0 * t)
    elif kind == "pronk":
        c["sched"] = [(0, "pronk")]
        c["v"][:] = rng.uniform(0.0, 0.8) * L
    elif kind == "start_stop":
        g = str(rng.choice(["walk", "trot"]))
        c["sched"] = [(0, g)]
        vmax = rng.uniform(0.6, 1.0) * (0.8 if g == "walk" else 1.6) * L
        a, b, e = 0.6, rng.uniform(1.4, 2.0), rng.uniform(2.6, 3.0)
        prof = sstep((t - a) / 0.6) * (1 - sstep((t - e) / 0.5))
        c["v"] = vmax * prof
        c["planted"] = (t < a) | (t > e + 0.5)
    elif kind == "gait_switch":
        seq = list(rng.permutation(gaits4))[:3]
        c["sched"] = [(int(i * F / 3), str(g)) for i, g in enumerate(seq)]
        vtab = dict(walk=0.5, trot=1.1, pace=1.0, bound=1.5)
        v = np.zeros(F)
        for i, (f0, g) in enumerate(c["sched"]):
            v[f0:] = vtab[g] * L * rng.uniform(0.8, 1.2)
        c["v"] = smooth(v, 0.6)
    elif kind == "zigzag":
        c["sched"] = [(0, str(rng.choice(["walk", "trot"])))]
        c["v"][:] = rng.uniform(0.4, 0.9) * L
        A, f = rng.uniform(1.2, 2.0), rng.uniform(0.4, 0.7)
        c["w"] = smooth(A * np.sign(np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))), 0.25)
    elif kind == "spin":
        c["w"][:] = rng.choice([-1, 1]) * rng.uniform(1.8, 3.0)
        c["v"][:] = rng.uniform(-0.1, 0.1) * L
    elif kind == "crab":
        c["sched"] = [(0, str(rng.choice(["walk", "trot"])))]
        c["vl"][:] = rng.choice([-1, 1]) * rng.uniform(0.4, 0.8) * L
        c["v"][:] = rng.uniform(-0.15, 0.15) * L
    elif kind == "backward":
        c["v"][:] = -rng.uniform(0.6, 1.3) * L
        c["w"][:] = rng.uniform(-0.3, 0.3)
    elif kind == "crouch_walk":
        c["sched"] = [(0, str(rng.choice(["walk", "trot"])))]
        c["hb"][:] = rng.uniform(0.5, 0.6)
        c["v"][:] = rng.uniform(0.3, 0.7) * L
    elif kind == "body_wave":
        f = rng.uniform(0.5, 1.0)
        c["v"][:] = rng.uniform(0.2, 0.7) * L
        c["roll"] = rng.uniform(0.15, 0.3) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
        c["pitch"] = rng.uniform(0.15, 0.3) * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.3))
        c["dz"] = 0.1 * L * np.sin(2 * np.pi * 0.5 * f * t)
    elif kind == "leg_raise":
        c["planted"][:] = True
        t1 = rng.uniform(0.6, 1.2)
        c["raise_leg"] = (int(rng.integers(0, 1 << 16)), t1, t1 + rng.uniform(1.2, 2.0))
    elif kind == "jump":
        t_off, Tf = rng.uniform(1.2, 1.6), rng.uniform(0.2, 0.32)
        d = rng.uniform(0.5, 1.0) * L
        fl = (t >= t_off) & (t < t_off + Tf)
        c["planted"] = ~fl
        c["flight"] = fl
        c["v"] = np.where(fl, d / Tf, 0.0)
        c["jump"] = (t_off, Tf)
    elif kind == "random_cmd":
        c["sched"] = [(0, str(rng.choice(["walk", "trot"])))]
        for key, sd in (("v", 0.8 * L), ("vl", 0.3 * L), ("w", 0.9)):
            x = np.zeros(F)
            for i in range(1, F):                                   # Ornstein-Uhlenbeck, tau 0.7 s
                x[i] = x[i - 1] - x[i - 1] / (0.7 * FPS) + sd * np.sqrt(2 / (0.7 * FPS)) * rng.normal()
            c[key] = smooth(x + (0.3 * L if key == "v" else 0.0), 0.2)
    else:
        raise ValueError(kind)
    return c


def planned_clip(sk, legs, rng, kind, T=4.0):
    """One clip from the footstep planner. Returns root positions (F,3), global rotations A (F,J,3,3),
    and the IK reach error (max over frames and legs, / leg length)."""
    F = int(T * FPS)
    P = int(1.5 * FPS)                          # plan 1.5 s beyond each end, so no step starts mid-air
    Fe = F + 2 * P
    nrows = legs[0]["nrows"]
    Lm = float(np.mean([sk.tpos[l["chain"][1], 2] - sk.tpos[l["chain"][3], 2] for l in legs]))
    fs = np.sqrt(0.4 / max(Lm, 0.05))
    c = commands(kind, rng, F, Lm, nrows)
    pad = lambda x: np.pad(np.asarray(x), (P, P), mode="edge")
    v, vl, w, hb = pad(c["v"]), pad(c["vl"]), pad(c["w"]), pad(c["hb"])
    roll, pitch, dz, fmul = pad(c["roll"]), pad(c["pitch"]), pad(c["dz"]), pad(c["fmul"])
    planted, flight = pad(c["planted"]), np.pad(c["flight"], (P, P))
    te = (np.arange(Fe) - P) / FPS
    root_rest = sk.tpos[sk.root]
    nbs = []
    for leg in legs:
        nb = sk.tpos[leg["chain"][3]] - root_rest
        nb[2] = 0.0
        nbs.append(nb)
    # gait schedule -> per-frame duty, frequency, per-leg phase offsets (blended over 0.5 s at a switch)
    sched = [(f0 + P if i else 0, g) for i, (f0, g) in enumerate(c["sched"])]
    duty, freq = np.zeros(Fe), np.zeros(Fe)
    offs = np.zeros((len(legs), Fe))
    for i, (f0, g) in enumerate(sched):
        d0, q0 = gait_params(g, nrows)
        duty[f0:], freq[f0:] = d0, q0
        o = np.array([phase_offset(g, l) for l in legs])
        if i == 0:
            offs[:, :] = o[:, None]
        else:
            prev = offs[:, f0 - 1].copy()
            diff = (o - prev + 0.5) % 1.0 - 0.5                     # shortest way round the cycle
            a = sstep((np.arange(Fe) - f0) / (0.5 * FPS))
            offs = np.where(np.arange(Fe)[None] >= f0, prev[:, None] + diff[:, None] * a[None], offs)
    duty, freq = smooth(duty, 0.5), smooth(freq, 0.5) * fs * fmul * rng.uniform(0.9, 1.1)
    # keep every foot's stance stride within reach: |foot velocity| * duty / freq <= 0.85 leg
    umax = 0.85 * Lm * freq / duty
    us = np.stack([np.linalg.norm(np.stack([vl - w * nb[1], -v + w * nb[0]], -1), axis=-1) for nb in nbs])
    k = np.minimum(1.0, umax / np.maximum(us.max(0), 1e-9))
    k = np.where(flight, 1.0, k)
    v, vl, w = v * k, vl * k, w * k
    # body path (no bob or lean: those move the body, not the footholds)
    yaw = rng.uniform(-np.pi, np.pi) + np.cumsum(w) / FPS
    vel = np.einsum("tab,tb->ta", rz(yaw), np.stack([vl, -v, np.zeros(Fe)], -1))
    pn = np.cumsum(vel, 0) / FPS
    ph = np.cumsum(freq) / FPS + rng.uniform(0, 1)
    step_h = 0.18 * Lm
    Fw = np.zeros((len(legs), Fe, 3))
    stance_all = np.zeros((len(legs), Fe), bool)
    for li, (leg, nb) in enumerate(zip(legs, nbs)):
        frac = (ph + offs[li]) % 1.0
        st = ((frac < duty) | planted) & ~flight
        stance_all[li] = st
        edges = np.flatnonzero(np.diff(np.r_[0, st.astype(int), 0]))
        iv = list(zip(edges[::2], edges[1::2] - 1))                  # stance intervals [a, b]
        if not iv:
            iv = [(0, Fe - 1)]
        hold = []
        for a, b in iv:
            tm = (a + b) // 2
            hold.append(rz(yaw[tm]) @ nb + np.r_[pn[tm, :2], 0.0])
        f = np.zeros((Fe, 3))
        for (a, b), h in zip(iv, hold):
            f[a:b + 1] = h
        f[:iv[0][0]] = hold[0]
        f[iv[-1][1] + 1:] = hold[-1]
        for k2 in range(len(iv) - 1):
            b, a = iv[k2][1], iv[k2 + 1][0]
            if a - b < 2:
                continue
            s = (np.arange(b + 1, a) - b) / (a - b)
            e = 0.5 * (1 - np.cos(np.pi * s))
            f[b + 1:a] = hold[k2][None] * (1 - e[:, None]) + hold[k2 + 1][None] * e[:, None]
            f[b + 1:a, 2] = step_h * min(1.0, (a - b) / FPS / 0.2) * np.sin(np.pi * s)
        Fw[li] = f
    # body height: crouch level, waves, bob, pronk/jump flight
    pz = root_rest[2] - (1 - hb) * Lm + dz
    moving = ~planted
    pz += np.where(moving & (np.abs(v) + np.abs(vl) + np.abs(w) * Lm > 0.05 * Lm), 0.02 * Lm, 0.0) * np.sin(4 * np.pi * ph)
    if kind == "pronk":
        fr = ph % 1.0
        d0 = duty
        rise = np.where(fr >= d0, np.sin(np.pi * (fr - d0) / (1 - d0)), 0.0)
        Tf = (1 - d0) / np.maximum(freq, 1e-6)
        h = np.minimum(G * Tf ** 2 / 8, 0.25 * Lm)
        comp = np.where(fr < d0, np.sin(np.pi * fr / d0), 0.0)
        pz += h * rise - 0.08 * Lm * comp
        Fw[:, :, 2] += 0.9 * (h * rise)[None] * (~stance_all)        # legs stay under the rising body
    if c["jump"] is not None:
        t_off, Tf = c["jump"]
        h = G * Tf ** 2 / 8
        s = (te - t_off) / Tf
        fl = (s >= 0) & (s < 1)
        crouch = -0.25 * Lm * np.exp(-((te - (t_off - 0.25)) / 0.15) ** 2) \
                 - 0.2 * Lm * np.exp(-((te - (t_off + Tf + 0.12)) / 0.12) ** 2)
        lift = np.where(fl, 4 * h * s * (1 - s), 0.0) + 0.05 * Lm * np.exp(-((te - t_off) / 0.06) ** 2)
        pz += crouch + lift
        Fw[:, :, 2] += np.where(fl, 0.8 * 4 * h * s * (1 - s) + 0.1 * Lm * np.sin(np.pi * np.clip(s, 0, 1)), 0.0)[None]
    shift = np.zeros((Fe, 2))
    if c["raise_leg"] is not None:                                  # one leg lifted forward and up
        seed, t1, t2 = c["raise_leg"]
        li = seed % len(legs)
        a = sstep((te - t1) / 0.4) * (1 - sstep((te - t2) / 0.4))
        nbw = np.einsum("tab,b->ta", rz(yaw), nbs[li])[:, :2]
        shift = -0.3 * a[:, None] * nbw                              # weight onto the other legs
        up = np.einsum("tab,b->ta", rz(yaw), nbs[li] + np.array([0.0, -0.15 * Lm, 0.45 * Lm]))
        target = up + np.c_[pn[:, :2] + shift, np.zeros(Fe)]
        Fw[li] = Fw[li] * (1 - a[:, None]) + target * a[:, None]
        roll = roll + 0.12 * a * np.sign(nbs[li][0]) * -1
        pitch = pitch + 0.08 * a * np.sign(nbs[li][1])
    p = np.c_[pn[:, :2] + shift, pz]
    sl = slice(P, P + F)
    p, yaw, roll, pitch, Fw = p[sl], yaw[sl], roll[sl], pitch[sl], Fw[:, sl]
    p[:, :2] -= p[0, :2]
    Fw[:, :, :2] -= (pn[P, :2] + shift[P])[None, None]
    Rb = rz(yaw) @ rx(pitch) @ ry(roll)
    A = np.broadcast_to(Rb[:, None], (F, sk.J, 3, 3)).copy()
    for li, leg in enumerate(legs):
        for j, Aj in solve_leg(sk, leg, Rb, p, Fw[li]).items():
            A[:, j] = Aj
    pos = sk.positions(A, p)
    reach = max(float(np.linalg.norm(pos[:, leg["chain"][3]] - Fw[li], axis=-1).max())
                for li, leg in enumerate(legs)) / Lm
    # non-leg joints (tail, neck, head): sway relative to their parent, as in training
    in_leg = {j for leg in legs for j in leg["chain"]}
    amp_z, amp_x, f2, ph0 = rng.uniform(0, 0.35), rng.uniform(0, 0.2), rng.uniform(0.5, 2.0), rng.uniform(0, 6.3)
    tt = np.arange(F) / FPS
    for k2, j in enumerate(sk.order):
        if j == sk.root or j in in_leg:
            continue
        q = 2 * np.pi * f2 * tt + ph0 - 0.6 * k2
        A[:, j] = A[:, sk.parents[j]] @ rz(amp_z * np.sin(q)) @ rx(amp_x * np.sin(q + 1.0))
    return p, A, reach


def test_clips(sk, rng, per_new, per_seen, kinds=None):
    legs = legs_of(sk)
    seen = [k for k in SEEN if k != "bound" or len(legs) == 4]
    out, meta = [], {}
    i = 0
    for kind in seen:
        if kinds and kind not in kinds:
            continue
        for _ in range(per_seen):
            p, A = legged_clip(sk, legs, rng, kind)
            nm = f"{kind}_{i:03d}"
            out.append((nm, p, A)); meta[nm] = dict(kind=kind, seen=True, reach=0.0); i += 1
    for kind in NEW:
        if kinds and kind not in kinds:
            continue
        for _ in range(per_new):
            p, A, reach = planned_clip(sk, legs, rng, kind)
            nm = f"{kind}_{i:03d}"
            out.append((nm, p, A)); meta[nm] = dict(kind=kind, seen=False, reach=round(reach, 4)); i += 1
    return out, meta


# ------------------------------------------------------------------ the body list
def body_specs(args):
    """(name, family, topology, cond, scale, mass multiplier, proportion-variant draw or None, role)."""
    g2 = go2_cond(args)
    S = []
    # hexapods: the original test hexapod, 6 random proportion variants (wide range), 3 layouts
    S.append(("hexapod_00", "hexapod", "hexapod", hexapod_cond(), 1.0, 1.0, None, "topology"))
    for i in range(1, 7):
        S.append((f"hexapod_{i:02d}", "hexapod", "hexapod", legged_body(rows=3), 1.0, 1.0, "wide", "topology"))
    S.append(("hexapod_long", "hexapod", "hexapod_long", legged_body(rows=3, spacing=0.40, leg=0.30), 1.0, 1.0, None, "topology"))
    S.append(("hexapod_tall", "hexapod", "hexapod_tall", legged_body(rows=3, spacing=0.20, leg=0.60), 1.0, 1.0, None, "topology"))
    S.append(("hexapod_big", "hexapod", "hexapod_big", legged_body(rows=3), 2.0, 1.0, None, "topology"))
    # Go2 (the trained skeleton): itself, 6 variants past the held-out range, mass and one-leg edits
    S.append(("quad_00", "quadruped", "quad", g2, 0.72, 1.0, None, "train"))
    for i in range(1, 7):
        S.append((f"quad_w{i:02d}", "quadruped", "quad", g2, 0.72, 1.0, "wider", "proportions"))
    S.append(("quad_heavy", "quadruped", "quad", g2, 0.72, 2.0, None, "proportions"))
    S.append(("quad_light", "quadruped", "quad", g2, 0.72, 0.5, None, "proportions"))
    S.append(("quad_shortleg", "quadruped", "quad", scale_leg(g2, "Left", "Back", 0.75), 0.72, 1.0, None, "proportions"))
    # new legged layouts
    S.append(("dachshund", "new layout", "quad_longbody", legged_body(rows=2, leg=0.22, spacing=0.55), 1.0, 1.0, None, "topology"))
    S.append(("strider", "new layout", "quad_longlegs", legged_body(rows=2, leg=0.70, spacing=0.30), 1.0, 1.0, None, "topology"))
    S.append(("giraffe", "new layout", "quad_front_long", legged_body(rows=2, leg=[0.50, 0.32]), 1.0, 1.0, None, "topology"))
    S.append(("kangaroo", "new layout", "quad_back_long", legged_body(rows=2, leg=[0.30, 0.50]), 1.0, 1.0, None, "topology"))
    S.append(("sprawl", "new layout", "quad_wide", legged_body(rows=2, leg=0.30, hip_dx=0.15, thigh_dx=0.15), 1.0, 1.0, None, "topology"))
    S.append(("narrow", "new layout", "quad_narrow", legged_body(rows=2, leg=0.40, hip_dx=0.02, thigh_dx=0.03), 1.0, 1.0, None, "topology"))
    S.append(("quad_tail", "new layout", "quad_tail", add_chain(g2, 0, None, 3, "Tail"), 0.72, 1.0, None, "topology"))
    S.append(("quad_longtail", "new layout", "quad_longtail", add_chain(g2, 0, None, 6, "Tail"), 0.72, 1.0, None, "topology"))
    S.append(("quad_neck", "new layout", "quad_neck", legged_body(rows=2, neck=3), 1.0, 1.0, None, "topology"))
    S.append(("tiny_quad", "new layout", "quad_tiny", legged_body(rows=2), 0.4, 1.0, None, "topology"))
    S.append(("octopod", "new layout", "octopod", legged_body(rows=4), 1.0, 1.0, None, "topology"))
    S.append(("decapod", "new layout", "decapod", legged_body(rows=5, spacing=0.22), 1.0, 1.0, None, "topology"))
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/bodies_test")
    ap.add_argument("--go2-cond", default="data/go2_cond.npy")
    ap.add_argument("--per-kind", type=int, default=20, help="clips per NEW motion kind per body")
    ap.add_argument("--per-seen", type=int, default=8, help="clips per SEEN motion kind per body")
    ap.add_argument("--only", nargs="*", help="only bodies whose name starts with one of these")
    ap.add_argument("--kinds", nargs="*", help="only these motion kinds")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--tag", default="", help="write bodies_<tag>.json (parallel runs); merge with --merge")
    ap.add_argument("--merge", action="store_true", help="merge bodies_*.json into bodies.json and stop")
    args = ap.parse_args()
    out = os.path.join(HERE, args.out)
    os.makedirs(out, exist_ok=True)
    if args.merge:
        import glob
        order = [s[0] for s in body_specs(args)]
        man = dict(train=[], heldout_proportions=[], heldout_topology=[], info={})
        for f in sorted(glob.glob(os.path.join(out, "bodies_*.json"))):
            part = json.load(open(f))
            for k in ("train", "heldout_proportions", "heldout_topology"):
                man[k] += [n for n in part[k] if n not in man[k]]
            man["info"].update(part["info"])
        for k in ("train", "heldout_proportions", "heldout_topology"):
            man[k].sort(key=order.index)
        json.dump(man, open(os.path.join(out, "bodies.json"), "w"), indent=1)
        print(f"merged {len(man['info'])} bodies -> {out}/bodies.json")
        return
    mpath = os.path.join(out, f"bodies_{args.tag}.json" if args.tag else "bodies.json")
    manifest = json.load(open(mpath)) if os.path.exists(mpath) else dict(train=[], heldout_proportions=[], heldout_topology=[], info={})
    ref = Skeleton(go2_cond(args), 0.72)
    for k, (name, fam, topo, cond, scale, mmul, var, role) in enumerate(body_specs(args)):
        if args.only and not any(name.startswith(o) for o in args.only):
            continue
        rng = np.random.default_rng(args.seed * 1000 + k)
        sk = Skeleton(cond, scale)
        info = dict(size=1.0)
        if var == "wide":
            sk, info = variant(sk, rng, wide=True)
        elif var == "wider":                       # past the 0.7-1.4 held-out range on purpose
            sk, info = variant(sk, rng, wide=True)
            sk, info2 = variant(sk, rng, wide=False)
            info = {kk: round(info.get(kk, 1.0) * info2.get(kk, 1.0), 3) for kk in set(info) | set(info2)}
        sk = level_feet(sk)
        clips, meta = test_clips(sk, rng, args.per_kind, args.per_seen, args.kinds)
        orders = {j: choose_order(Rot.concatenate([local_rots(sk, A)[j] for _, _, A in clips[::3]]))
                  for j in range(sk.J) if sk.parents[j] >= 0}
        mass = mmul * 15.0 * (sk.tpos[sk.root, 2] / ref.tpos[ref.root, 2]) ** 2 * bone_total(sk) / bone_total(ref)
        r = write_body(sk, clips, os.path.join(out, name), mass, orders, all_test=True)
        json.dump(meta, open(os.path.join(out, name, "meta.json"), "w"), indent=0)
        for key in ("train", "heldout_proportions", "heldout_topology"):
            if name in manifest[key]:
                manifest[key].remove(name)
        manifest[{"train": "train", "proportions": "heldout_proportions", "topology": "heldout_topology"}[role]].append(name)
        nbad = sum(m["reach"] > 0.05 for m in meta.values())
        manifest["info"][name] = dict(topology=topo, family=fam, mass_mult=mmul, **info, **r, unreachable_clips=nbad)
        json.dump(manifest, open(mpath, "w"), indent=1)
        print(f"  {name:16s} {fam:11s} {topo:16s} joints {r['joints']:2d} mass {r['mass']:5.1f} kg  "
              f"{r['clips']} clips ({nbad} with IK reach > 5%)", flush=True)
    print(f"-> {mpath}")


if __name__ == "__main__":
    main()
