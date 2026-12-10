"""Build the set of bodies for the shared (any-skeleton) policy.

Three topologies:
  humanoid   the Mixamo skeleton, driven by the 1,226 feasible Mixamo clips
  quadruped  the Unitree Go2 skeleton from UniMate's examples, driven by procedural gaits
             (walk / trot / pace / bound / turns / standing sway / crouches), a stand-in until
             UniMate-generated Go2 motion is available
  hexapod    a 6-legged body built here, procedural tripod and wave gaits; used ONLY for testing
             (a topology the policy never trains on)

For each topology, proportion variants: limb, spine and body lengths and overall size are drawn
at random (seeded), so the policy sees many bodies and can be tested on proportions it never saw.
Variants of one topology share their joint structure, so the trainer simulates them in one batch.

Output: data/bodies/<name>/{body.xml, refs.npz} and data/bodies/bodies.json
  (which bodies are for training, which are held out).

  python make_bodies.py                       # 10 humanoid + 10 quadruped variants + 1 hexapod
  python make_bodies.py --n-human 3 --n-quad 3 --max-clips 60      # quick test
"""
import argparse, copy, json, os, zlib
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot
from build_skeleton import (Skeleton, load_cond, local_rots, choose_order, build_xml, actuation,
                            joint_radii, C)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FPS = 30.0


# ------------------------------------------------------------------ rotations helpers
def rx(t):
    t = np.asarray(t, dtype=np.float64)
    c, s = np.cos(t), np.sin(t)
    z, o = np.zeros_like(t), np.ones_like(t)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def ry(t):
    t = np.asarray(t, dtype=np.float64)
    c, s = np.cos(t), np.sin(t)
    z, o = np.zeros_like(t), np.ones_like(t)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def rz(t):
    t = np.asarray(t, dtype=np.float64)
    c, s = np.cos(t), np.sin(t)
    z, o = np.zeros_like(t), np.ones_like(t)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


# ------------------------------------------------------------------ skeletons
def rebuild(sk, bone):
    """A copy of skeleton `sk` with new bone vectors."""
    s = copy.copy(sk)
    s.bone = bone.copy()
    s.tpos = np.zeros_like(sk.tpos)
    s.tpos[sk.root] = sk.tpos[sk.root]
    for j in sk.order:
        if sk.parents[j] >= 0:
            s.tpos[j] = s.tpos[sk.parents[j]] + bone[j]
    s.tpos[:, 2] -= s.tpos[:, 2].min()
    s.height = float(s.tpos[:, 2].max())
    return s


def group_of(name):
    n = name.lower()
    for g in ("thigh", "shin", "calf", "foot", "toe"):
        if g in n:
            row = "front" if "front" in n else "back" if "back" in n else "mid" if "mid" in n else ""
            return "leg_" + row
    for g in ("arm", "forearm", "hand", "shoulder"):
        if g in n:
            return "arm"
    for g in ("spine", "neck", "head"):
        if g in n:
            return "trunk"
    if "hip" in n:
        return "hip"
    return "other"


def variant(sk, rng, wide=False):
    """Random proportions: each limb group scaled 0.8-1.25 (wider for held-out), overall size 0.8-1.2."""
    lo, hi = (0.7, 1.4) if wide else (0.8, 1.25)
    groups = sorted({group_of(n) for n in sk.names})
    gs = {g: rng.uniform(lo, hi) for g in groups}
    size = rng.uniform(0.8, 1.2)
    body_len, body_wid = rng.uniform(lo, hi), rng.uniform(0.85, 1.2)
    bone = sk.bone.copy()
    for j in range(sk.J):
        if sk.parents[j] < 0:
            continue
        g = group_of(sk.names[j])
        if g == "hip":          # quadruped/hexapod body: scale its length and width separately
            bone[j] = bone[j] * np.array([body_wid, body_len, 1.0])
        else:
            bone[j] = bone[j] * gs[g]
    bone *= size
    info = dict(size=round(size, 3), **{g: round(v, 3) for g, v in gs.items()},
                body_len=round(body_len, 3), body_wid=round(body_wid, 3))
    return rebuild(sk, bone), info


def level_feet(sk):
    """Put every foot on the floor in the rest pose. variant() scales front, middle and back
    legs separately and rebuild() only puts the LOWEST foot on the floor, so a body with shorter front
    legs ends up with its front feet in the air (and legs_of() then treats those legs as a tail).
    Fix: lower each leg's hip on the body by its foot's gap."""
    feet = [j for j in range(sk.J) if not sk.children[j] and "foot" in sk.names[j].lower()]
    if not feet:
        return sk
    z0 = min(sk.tpos[f, 2] for f in feet)
    bone = sk.bone.copy()
    for f in feet:
        h = f
        while sk.parents[h] != sk.root:
            h = sk.parents[h]
        bone[h, 2] -= sk.tpos[f, 2] - z0
    return rebuild(sk, bone)


def hexapod_cond():
    """A 6-legged body in UniMate's format (Y-up), legs like the Go2's."""
    names, parents, pos = ["Body"], [-1], [np.array([0.0, 0.0, 0.40])]
    for row, y in (("Front", -0.25), ("Mid", 0.0), ("Back", 0.25)):
        for side, x in (("Left", 1.0), ("Right", -1.0)):
            base = len(names)
            names += [f"{side} {row} Hip", f"{side} {row} Thigh", f"{side} {row} Shin", f"{side} {row} Foot"]
            parents += [0, base, base + 1, base + 2]
            pos += [np.array([0.06 * x, y, 0.40]), np.array([0.15 * x, y, 0.40]),
                    np.array([0.15 * x, y, 0.20]), np.array([0.15 * x, y, 0.0])]
    tz = np.array(pos)
    return dict(parents=np.array(parents), joint_names=names, clean_joint_names=names,
                tpos_first_frame=tz @ C)          # Z-up -> UniMate Y-up


def legged_cond(rows=3, tail=0, head=0, leg_len=0.40, spacing=0.25):
    """A many-legged body in UniMate's format (Y-up): `rows` pairs of Go2-like legs, optional tail and neck."""
    names, parents, pos = ["Body"], [-1], [np.array([0.0, 0.0, leg_len])]
    ys = (np.arange(rows) - (rows - 1) / 2) * spacing           # forward is -y
    for r, y in enumerate(ys):
        for side, x in (("Left", 1.0), ("Right", -1.0)):
            base = len(names)
            names += [f"{side} R{r} Hip", f"{side} R{r} Thigh", f"{side} R{r} Shin", f"{side} R{r} Foot"]
            parents += [0, base, base + 1, base + 2]
            pos += [np.array([0.06 * x, y, leg_len]), np.array([0.15 * x, y, leg_len]),
                    np.array([0.15 * x, y, leg_len / 2]), np.array([0.15 * x, y, 0.0])]
    cond = dict(parents=np.array(parents), joint_names=names, clean_joint_names=names, tpos_first_frame=np.array(pos) @ C)
    if tail:
        cond = add_chain(cond, 0, ys[-1] + 0.08, tail, "Tail", back=True)
    if head:
        cond = add_chain(cond, 0, ys[0] - 0.08, head, "Neck", back=False)
    return cond


def add_chain(cond, parent, y0, n, label, back=True, seg=0.07):
    """y0=None: just past the body's back (or front) end."""
    """Append an n-joint chain (tail backward and slightly up, or neck forward and up) to joint `parent`."""
    names = list(cond["clean_joint_names"] if cond.get("clean_joint_names") else cond["joint_names"])
    parents = list(np.asarray(cond["parents"]).astype(int))
    tz = list(np.asarray(cond["tpos_first_frame"], dtype=np.float64) @ C.T)     # Y-up -> Z-up
    p0 = tz[parent]
    if y0 is None:
        ys = np.array(tz)[:, 1]
        y0 = ys.max() + 0.03 if back else ys.min() - 0.03
    d = np.array([0.0, 1.0, 0.12 if back else 0.8])
    d /= np.linalg.norm(d)
    if not back:
        d[1] = -d[1]
    prev = parent
    for i in range(n):
        names.append(f"{label} {i}")
        parents.append(prev)
        tz.append(np.array([p0[0], y0, p0[2]]) + d * seg * (i + 0.3) if i == 0 else tz[-1] + d * seg)
        prev = len(names) - 1
    return dict(parents=np.array(parents), joint_names=names, clean_joint_names=names,
                tpos_first_frame=np.array(tz) @ C)


def subset_cond(cond, keep):
    """Keep only joints `keep` (sorted old indices); a removed joint's children attach to its nearest kept ancestor."""
    keep = sorted(keep)
    par = np.asarray(cond["parents"]).astype(int)
    names = list(cond["clean_joint_names"] if cond.get("clean_joint_names") else cond["joint_names"])
    new_of = {o: i for i, o in enumerate(keep)}
    parents = []
    for o in keep:
        p = par[o]
        while p >= 0 and p not in new_of:
            p = par[p]
        parents.append(-1 if p < 0 else new_of[p])
    return dict(parents=np.array(parents), joint_names=[names[o] for o in keep],
                clean_joint_names=[names[o] for o in keep],
                tpos_first_frame=np.asarray(cond["tpos_first_frame"])[keep])


# ------------------------------------------------------------------ procedural legged motion
def legs_of(sk):
    """Each leg as (hip, thigh, knee, foot) joint indices, with its side (+1 left / -1 right) and row."""
    zmin = sk.tpos[:, 2].min()
    feet = [j for j in range(sk.J) if not sk.children[j] and sk.tpos[j, 2] - zmin < 0.15 * sk.height]
    legs = []
    for f in feet:
        chain = [f]
        while sk.parents[chain[-1]] != sk.root:
            chain.append(sk.parents[chain[-1]])
        chain = chain[::-1]
        if len(chain) != 4:
            raise ValueError(f"leg {sk.names[f]} has {len(chain)} joints; expected hip, thigh, knee, foot")
        legs.append(chain)
    fy = np.array([sk.tpos[l[0], 1] for l in legs])            # forward is -y
    rows = np.unique(np.round(fy, 4))
    out = []
    for l, y in zip(legs, fy):
        side = 1 if sk.tpos[l[0], 0] > sk.tpos[sk.root, 0] else -1
        row = int(np.argmin(np.abs(rows - y)))                  # 0 = front-most
        out.append(dict(chain=l, side=side, row=row, nrows=len(rows)))
    return out


def gait_phase(gait, leg):
    s, r, n = (0 if leg["side"] > 0 else 1), leg["row"], leg["nrows"]
    if gait == "trot":        # diagonal pairs (tripod for six legs)
        return 0.5 * ((s + r) % 2)
    if gait == "pace":        # same-side legs together
        return 0.5 * s
    if gait == "bound":       # front and back together
        return 0.5 * (r % 2)
    if gait == "walk":        # one leg at a time (wave)
        return (0.5 * s + r / (2.0 * n)) % 1.0
    return 0.0


def solve_leg(sk, leg, Rb, p_root, F):
    """Joint rotations (global, T-pose relative) putting this leg's foot at world point F.
    Rb (T,3,3) body rotation, p_root (T,3), F (T,3)."""
    h, t, k, f = leg["chain"]
    r0 = sk.tpos[sk.root]
    hip_w = p_root + np.einsum("tab,b->ta", Rb, sk.tpos[h] - r0)
    q = np.einsum("tba,tb->ta", Rb, F - hip_w)                # foot relative to the hip, body frame
    rest_x = sk.tpos[f, 0] - sk.tpos[h, 0]
    alpha = np.arctan2(-(q[:, 0] - rest_x), np.maximum(-q[:, 2], 1e-3))
    A_hip = Rb @ ry(alpha)
    thigh_w = hip_w + np.einsum("tab,b->ta", A_hip, sk.bone[t])
    d = np.einsum("tba,tb->ta", A_hip, F - thigh_w)           # target in the hip frame
    a, b = sk.bone[k][1:], sk.bone[f][1:]                     # thigh and shin segments, (y, z)
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    D = d[:, 1:]
    beta0 = np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)
    cg = np.clip((np.sum(D * D, -1) - la ** 2 - lb ** 2) / (2 * la * lb), -1.0, 1.0)
    best = None
    for sgn in (1.0, -1.0):                                   # two knee branches: keep knees pointing back
        th2 = sgn * np.arccos(cg) - beta0
        w = a[None] + np.stack([np.cos(th2) * b[0] - np.sin(th2) * b[1], np.sin(th2) * b[0] + np.cos(th2) * b[1]], -1)
        th1 = np.arctan2(D[:, 1], D[:, 0]) - np.arctan2(w[:, 1], w[:, 0])
        knee_y = np.cos(th1) * a[0] - np.sin(th1) * a[1]
        if best is None or np.mean(knee_y) > best[0]:
            best = (np.mean(knee_y), th1, th2)
    _, th1, th2 = best
    A = {h: A_hip, t: A_hip @ rx(th1), k: A_hip @ rx(th1 + th2)}
    A[f] = A[k]
    return A


def legged_clip(sk, legs, rng, kind, T=4.0):
    """One procedural clip. Returns root positions (F,3) and global rotations A (F,J,3,3)."""
    F = int(T * FPS)
    t = np.arange(F) / FPS
    leg_len = sk.tpos[legs[0]["chain"][1], 2] - sk.tpos[legs[0]["chain"][3], 2]
    freq_scale = np.sqrt(0.4 / max(leg_len, 0.05))           # longer legs step slower
    v = vl = w = 0.0
    duty, freq, step_h, hb = 0.55, 2.2 * freq_scale, 0.18 * leg_len, rng.uniform(0.72, 0.85)
    sway_r = sway_p = 0.0
    bob = 0.0
    gait = "trot"
    if kind in ("walk", "trot", "pace", "bound", "turn"):
        gait = {"turn": rng.choice(["trot", "walk"])}.get(kind, kind)
        duty = {"walk": 0.75, "trot": 0.55, "pace": 0.55, "bound": 0.45}[gait]
        freq = {"walk": 1.4, "trot": 2.2, "pace": 2.0, "bound": 2.6}[gait] * freq_scale * rng.uniform(0.85, 1.15)
        vmax = {"walk": 0.8, "trot": 1.6, "pace": 1.4, "bound": 2.2}[gait] * leg_len
        v = rng.uniform(-0.35, 1.0) * vmax if kind != "turn" else rng.uniform(-0.2, 0.4) * vmax
        vl = rng.uniform(-0.25, 0.25) * leg_len if rng.random() < 0.3 else 0.0
        w = rng.uniform(-1.2, 1.2) if kind == "turn" else (rng.uniform(-0.5, 0.5) if rng.random() < 0.3 else 0.0)
        if gait == "walk" and len(legs) == 6:
            duty = 0.8
        bob = 0.02 * leg_len
    elif kind == "stand":       # feet planted: sway, crouch, lean
        hb = rng.uniform(0.6, 0.85)
        sway_r, sway_p = rng.uniform(0.0, 0.15), rng.uniform(0.0, 0.15)
        bob = rng.uniform(0.0, 0.12) * leg_len
        freq = rng.uniform(0.3, 1.0)
    # body trajectory
    yaw = rng.uniform(-np.pi, np.pi) + w * t
    vel_w = np.einsum("tab,b->ta", rz(yaw), np.array([vl, -v, 0.0]))      # forward = -y
    p = np.cumsum(vel_w, 0) / FPS
    root_rest = sk.tpos[sk.root]
    hip_z = np.mean([sk.tpos[l["chain"][1], 2] for l in legs])
    p[:, 2] = root_rest[2] - hip_z + hb * leg_len + bob * np.sin(2 * np.pi * 2 * freq * t if kind != "stand" else 2 * np.pi * freq * t)
    roll = sway_r * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.3))
    pitch = sway_p * np.sin(2 * np.pi * freq * t + rng.uniform(0, 6.3))
    Rb = rz(yaw) @ rx(pitch) @ ry(roll)
    A = np.broadcast_to(Rb[:, None], (F, sk.J, 3, 3)).copy()
    # feet
    off = rng.uniform(0, 1)
    for leg in legs:
        h, _, _, f = leg["chain"]
        nb = sk.tpos[f] - root_rest                         # neutral foot, body frame
        nb[2] = 0
        if kind == "stand":
            Fw = np.einsum("ab,b->a", rz(yaw[0]), nb)[None] + np.r_[p[0, :2], 0.0][None]
            Fw = np.repeat(Fw, F, 0)
        else:
            u = np.array([vl, -v, 0.0]) + np.cross([0, 0, w], nb)          # body-frame velocity at the foot
            stride = u * duty / freq
            ph = (freq * t + gait_phase(gait, leg) + off) % 1.0
            st = ph < duty
            s = np.where(st, 0.0, (ph - duty) / (1 - duty))
            rel = np.where(st[:, None], stride * (0.5 - ph / duty)[:, None],
                           stride * (-0.5 + 0.5 * (1 - np.cos(np.pi * s)))[:, None])
            fb = nb[None] + rel
            fb[:, 2] = np.where(st, 0.0, step_h * np.sin(np.pi * s))
            Fw = np.einsum("tab,tb->ta", rz(yaw), fb * np.array([1, 1, 0])) + np.c_[p[:, :2], fb[:, 2]]
        for j, Aj in solve_leg(sk, leg, Rb, p, Fw).items():
            A[:, j] = Aj
    # joints that are not part of a leg (tail, neck, head): gentle sway relative to their parent
    in_leg = {j for leg in legs for j in leg["chain"]}
    wr = np.random.default_rng(int(off * 1e9))            # own stream: leaves the other bodies' clips unchanged
    amp_z, amp_x, f2 = wr.uniform(0.0, 0.35), wr.uniform(0.0, 0.2), wr.uniform(0.5, 2.0)
    ph0 = wr.uniform(0, 2 * np.pi)
    for k, j in enumerate(sk.order):
        if j == sk.root or j in in_leg:
            continue
        ph = 2 * np.pi * f2 * t + ph0 - 0.6 * k
        A[:, j] = A[:, sk.parents[j]] @ rz(amp_z * np.sin(ph)) @ rx(amp_x * np.sin(ph + 1.0))
    return p, A


def legged_clips(sk, rng, n):
    legs = legs_of(sk)
    kinds = ["walk", "trot", "trot", "pace", "turn", "stand"] + (["bound"] if len(legs) == 4 else [])
    out = []
    for i in range(n):
        kind = kinds[i % len(kinds)]
        p, A = legged_clip(sk, legs, rng, kind)
        out.append((f"{kind}_{i:03d}", p, A))
    return out


# ------------------------------------------------------------------ body + references from rotations
def write_body(sk, clips, out, mass, orders, test_frac=0.1, all_test=False):
    """clips: [(name, root_pos (F,3), A (F,J,3,3))]. Writes body.xml + refs.npz."""
    rots = [(n, sk.positions(A, p), local_rots(sk, A)) for n, p, A in clips]
    hinge = lambda Rj, j: np.unwrap(Rj.as_euler(orders[j]), axis=0)
    ranges = {}
    for j in orders:
        e = np.concatenate([hinge(c[2][j], j) for c in rots])
        for i, ax in enumerate(orders[j]):
            lo, hi = np.percentile(e[:, i], [0.1, 99.9])
            ranges[f"{sk.names[j]}_{ax.lower()}"] = (max(-np.pi, lo - 0.35), min(np.pi, hi + 0.35))
    xml0 = build_xml(sk, orders, ranges, mass)
    act, info, feet = actuation(xml0, sk, mass)
    xml = build_xml(sk, orders, ranges, mass, act)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "body.xml"), "w") as fh:
        fh.write(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    body_ids = np.array([m.body(sk.names[j]).id for j in range(sk.J)])
    rj = joint_radii(sk)
    qs, vs, ps, starts, lens, names, test = [], [], [], [], [], [], []
    off, worst = 0, 0.0
    for name, gp, Rl in rots:
        Fn = len(gp)
        lift = -float(np.percentile((gp[:, :, 2] - rj).min(1), 2))
        q = np.zeros((Fn, m.nq))
        q[:, :3] = gp[:, sk.root]
        q[:, 2] += lift
        quat = Rl[sk.root].as_quat()[:, [3, 0, 1, 2]]
        dots = np.sum(quat[1:] * quat[:-1], -1)
        quat *= np.concatenate([[1.0], np.cumprod(np.where(dots < 0, -1.0, 1.0))])[:, None]
        q[:, 3:7] = quat
        for j in orders:
            e = hinge(Rl[j], j)
            for i, ax in enumerate(orders[j]):
                q[:, m.jnt_qposadr[m.joint(f"{sk.names[j]}_{ax.lower()}").id]] = e[:, i]
        bp = gp.copy()
        bp[:, :, 2] += lift
        for t in range(0, Fn, 11):
            d.qpos[:] = q[t]
            mujoco.mj_kinematics(m, d)
            worst = max(worst, np.abs(d.xpos[body_ids] - bp[t]).max())
        v = np.zeros((Fn, m.nv))
        for t in range(Fn - 1):
            mujoco.mj_differentiatePos(m, v[t], 1.0 / FPS, q[t], q[t + 1])
        v[-1] = v[-2]
        qs.append(q); vs.append(v); ps.append(bp); starts.append(off); lens.append(Fn); names.append(name); off += Fn
        test.append(all_test or zlib.crc32(name.encode()) % 1000 < 1000 * test_frac)
    np.savez_compressed(os.path.join(out, "refs.npz"),
                        qpos=np.concatenate(qs).astype(np.float32), qvel=np.concatenate(vs).astype(np.float32),
                        body_pos=np.concatenate(ps).astype(np.float32), body_ids=body_ids,
                        starts=np.array(starts), lengths=np.array(lens), names=np.array(names),
                        plaus=np.zeros(len(names)), test=np.array(test), fps=FPS,
                        size=sk.height / 1.4, mass=mass, feet=np.array(feet))
    return dict(joints=sk.J, motors=m.nu, mass=round(float(m.body_mass.sum()), 1), height=round(sk.height, 3),
                clips=len(names), minutes=round(off / FPS / 60, 1), conversion_mm=round(worst * 1000, 3))


# ------------------------------------------------------------------ many skeleton types ("zoo")
MIXAMO_ARMS = ["Shoulder", "Arm", "ForeArm", "Hand"]


def human_drop(cond, what):
    """Indices of Mixamo joints to remove for a humanoid skeleton type."""
    names = [str(n) for n in cond["joint_names"]]
    out = []
    for i, n in enumerate(names):
        b = n.split(":")[-1]
        arm = any(b.endswith(a) for a in MIXAMO_ARMS) and ("Left" in b or "Right" in b)
        if "noarms" in what and arm:
            out.append(i)
        if "onearm" in what and arm and "Left" in b:
            out.append(i)
        if "shortspine" in what and b == "Spine1":
            out.append(i)
    return out


def bone_total(sk):
    return float(sum(np.linalg.norm(sk.bone[j]) for j in range(sk.J) if sk.parents[j] >= 0))


def zoo(args, out, manifest):
    """Training: 4 humanoid types (full, no arms, one arm, shorter spine) and 4 legged types (Go2, Go2 without
    head, Go2 with a tail, 8 legs). Held-out types: 6 legs (between 4 and 8), a longer tail than any seen,
    and no-arms + shorter-spine together (two seen changes combined)."""
    rng = np.random.default_rng(args.seed)
    hc = load_cond(os.path.join(HERE, args.human_cond))
    raw = np.load(os.path.join(HERE, args.human_clips))
    keep = feasible_names(args)
    full = Skeleton(hc, 1.0)
    gps = []
    for n in keep:
        gp = raw[n + "|body_pos"].astype(np.float64)
        if len(gp) >= 10:
            gps.append((n, gp))
    H = args.zoo_n                      # training variants per type
    human_types = [("human", 2 * H, 1, "train"), ("human_noarms", H, 1, "train"), ("human_onearm", H, 0, "train"),
                   ("human_shortspine", H, 0, "train"), ("human_noarms_shortspine", 0, 1, "topology")]
    for tname, ntr, nho, role in human_types:
        drop = human_drop(hc, tname)
        kidx = [i for i in range(full.J) if i not in drop]
        sk = Skeleton(subset_cond(hc, kidx), 1.0)
        base = [(n, gp[:, kidx][:, sk.root].copy(),
                 sk.A_from_positions(gp[:, kidx])) for n, gp in gps]
        allR = {j: Rot.concatenate([local_rots(sk, A)[j] for _, _, A in base[::max(1, len(base) // 200)]])
                for j in range(sk.J) if sk.parents[j] >= 0}
        orders = {j: choose_order(R) for j, R in allR.items()}
        L0 = bone_total(full)
        for i in range(ntr + nho):
            held = i >= ntr
            s, info = (sk, dict(size=1.0)) if i == 0 else variant(sk, rng, wide=held)
            leg = np.mean([np.linalg.norm(s.bone[j]) / max(np.linalg.norm(sk.bone[j]), 1e-9)
                           for j in range(sk.J) if group_of(sk.names[j]).startswith("leg")])
            clips = [(n, p * np.array([leg, leg, 1.0]), A) for n, p, A in base]
            name = f"{tname}_{i:02d}"
            mass = 65.0 * (s.tpos[s.root, 2] / full.tpos[full.root, 2]) ** 2 * bone_total(s) / L0
            r = write_body(s, clips, os.path.join(out, name), mass, orders)
            manifest[{"train": "heldout_proportions" if held else "train", "topology": "heldout_topology"}[role]].append(name)
            manifest["info"][name] = dict(topology=tname, **info, **r)
            print(f"  {name}: {r}", flush=True)

    go2 = load_cond(os.path.join(HERE, args.go2_cond))
    g2 = dict(parents=go2["parents"], joint_names=list(go2["joint_names"]), clean_joint_names=list(go2["clean_joint_names"]),
              tpos_first_frame=go2["tpos_first_frame"])
    head = [i for i, n in enumerate(g2["joint_names"]) if "Head" in str(n)]
    legged_types = [("quad", g2, 0.72, 2 * H, 1, "train"),
                    ("quad_nohead", subset_cond(g2, [i for i in range(len(g2["parents"])) if i not in head]), 0.72, H, 0, "train"),
                    ("quad_tail", add_chain(g2, 0, None, 3, "Tail"), 0.72, H, 1, "train"),
                    ("octopod", legged_cond(rows=4), 1.0, H, 1, "train"),
                    ("hexapod", legged_cond(rows=3), 1.0, 0, 2, "topology"),
                    ("quad_longtail", add_chain(g2, 0, None, 6, "Tail"), 0.72, 0, 1, "topology")]
    ref = Skeleton(g2, 0.72)
    gen_sets = {}
    if args.go2_clips:                  # the Go2 types with no added joints can use UniMate-generated motion directly
        for tname, kidx in (("quad", None), ("quad_nohead", [i for i in range(len(g2["parents"])) if i not in head])):
            s0 = Skeleton(g2 if kidx is None else subset_cond(g2, kidx), 0.72)
            gen_sets[tname] = [(n, gp[:, s0.root].copy(), s0.A_from_positions(gp))
                               for n, gp in generated_clips(args.go2_clips, 0.72, kidx)]
        print(f"quadruped: {len(gen_sets['quad'])} UniMate-generated clips for quad / quad_nohead", flush=True)
    for k, (tname, cond, scale, ntr, nho, role) in enumerate(legged_types):
        sk = Skeleton(cond, scale)
        orders = None
        for i in range(ntr + nho):
            held = i >= ntr
            s, info = (sk, dict(size=1.0)) if i == 0 else variant(sk, rng, wide=held)
            if not args.no_level_feet:
                s = level_feet(s)
            nclip = args.quad_clips if role == "train" else 60
            krng = np.random.default_rng(1000 * (k + 1) + i)
            if tname in gen_sets:
                clips = quad_clips(s, sk, gen_sets[tname], krng, nclip // 2)
            else:
                clips = legged_clips(s, krng, nclip)
            if orders is None:
                orders = {j: choose_order(Rot.concatenate([local_rots(s, A)[j] for _, _, A in clips[::4]]))
                          for j in range(s.J) if s.parents[j] >= 0}
            name = f"{tname}_{i:02d}"
            mass = 15.0 * (s.tpos[s.root, 2] / ref.tpos[ref.root, 2]) ** 2 * bone_total(s) / bone_total(ref)
            r = write_body(s, clips, os.path.join(out, name), mass, orders, all_test=(role == "topology"))
            manifest[{"train": "heldout_proportions" if held else "train", "topology": "heldout_topology"}[role]].append(name)
            manifest["info"][name] = dict(topology=tname, **info, **r)
            print(f"  {name}: {r}", flush=True)


def generated_clips(feat_dir, scale, kidx=None):
    """UniMate-generated motion (samples_to_clips.py output: motions/*.npz of global positions, Y-up) ->
    [(name, root_pos, positions)] in meters, Z-up, optionally only joints kidx."""
    import glob
    out = []
    for f in sorted(glob.glob(os.path.join(feat_dir, "motions", "*.npz"))):
        c = np.load(f)
        gp = np.asarray(c["global_positions"], dtype=np.float64) @ C.T * scale
        if kidx is not None:
            gp = gp[:, kidx]
        if len(gp) >= 10 and np.isfinite(gp).all():
            out.append(("gen_" + os.path.basename(f)[:-4], gp))
    if not out:
        raise SystemExit(f"no generated clips in {feat_dir}/motions")
    return out


def quad_clips(sk, base_sk, gen, rng, n_proc):
    """Clips for a Go2-family body: UniMate-generated ones (if any; strides scaled to the legs) + procedural."""
    clips = legged_clips(sk, rng, n_proc) if n_proc else []
    if gen:
        leg = np.mean([np.linalg.norm(sk.bone[j]) / max(np.linalg.norm(base_sk.bone[j]), 1e-9)
                       for j in range(sk.J) if group_of(sk.names[j]).startswith("leg")])
        clips += [(n, p * np.array([leg, leg, 1.0]), A) for n, p, A in gen]
    return clips


def feasible_names(args):
    fz = os.path.join(HERE, args.feasible)
    if os.path.exists(fz):
        keep = sorted(str(n) for n in np.load(fz, allow_pickle=True)["names"])
    else:                                            # same list, from the feasibility report
        import csv
        keep = sorted(r["clip"] for r in csv.DictReader(open(os.path.join(HERE, "data/feasibility_report.csv")))
                      if r["label"] != "reject")
    return keep[:args.max_clips] if args.max_clips else keep


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-human", type=int, default=10, help="humanoid variants (incl. the original), last 2 held out")
    ap.add_argument("--n-quad", type=int, default=10, help="quadruped variants (incl. the Go2), last 2 held out")
    ap.add_argument("--quad-clips", type=int, default=120)
    ap.add_argument("--max-clips", type=int, default=0, help="limit humanoid clips (0 = all feasible)")
    ap.add_argument("--human-cond", default="data/mixamo_cond.npy")
    ap.add_argument("--go2-cond", default="data/go2_cond.npy")
    ap.add_argument("--human-clips", default="data/mixamo_qpos_raw.npz")
    ap.add_argument("--feasible", default="data/refs_feasible.npz", help="clip list from feasibility.py")
    ap.add_argument("--out", default="data/bodies")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--go2-clips", default=None, help="folder from samples_to_clips.py (UniMate-generated Go2 motion)")
    ap.add_argument("--zoo", action="store_true", help="8 training skeleton types + 3 held-out types (default out: data/bodies_zoo)")
    ap.add_argument("--no-level-feet", action="store_true",
                    help="reproduce the bodies built before 2026-12-05 (some quadruped variants had one pair of feet "
                         "in the air in the rest pose, so their motion treated those legs as a tail)")
    ap.add_argument("--zoo-n", type=int, default=3, help="--zoo: training variants per type (main human/quad types get 2x)")
    args = ap.parse_args()
    if args.zoo and args.out == "data/bodies":
        args.out = "data/bodies_zoo"
    out = os.path.join(HERE, args.out)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    manifest = dict(train=[], heldout_proportions=[], heldout_topology=[], info={})
    if args.zoo:
        zoo(args, out, manifest)
        json.dump(manifest, open(os.path.join(out, "bodies.json"), "w"), indent=1)
        types = sorted({manifest["info"][n]["topology"] for n in manifest["train"]})
        print(f"\ntrain on {len(manifest['train'])} bodies of {len(types)} types {types}; held out: "
              f"{manifest['heldout_proportions']} (new proportions), {manifest['heldout_topology']} (new types) -> {out}/bodies.json")
        return

    # ---- humanoid: rotations once from the clips, then each variant by forward kinematics
    sk = Skeleton(load_cond(os.path.join(HERE, args.human_cond)), 1.0)
    raw = np.load(os.path.join(HERE, args.human_clips))
    keep = feasible_names(args)
    print(f"humanoid: {len(keep)} feasible clips; recovering joint rotations ...", flush=True)
    base = []
    for n in keep:
        gp = raw[n + "|body_pos"].astype(np.float64)
        if len(gp) < 10:
            continue
        base.append((n, gp[:, sk.root].copy(), sk.A_from_positions(gp)))
    allR = {j: Rot.concatenate([local_rots(sk, A)[j] for _, _, A in base[::max(1, len(base) // 200)]])
            for j in range(sk.J) if sk.parents[j] >= 0}
    orders = {j: choose_order(R) for j, R in allR.items()}
    for i in range(args.n_human):
        held = i >= args.n_human - 2
        if i == 0:
            s, info = sk, dict(size=1.0)
        else:
            s, info = variant(sk, rng, wide=held)
        leg = np.mean([np.linalg.norm(s.bone[j]) / max(np.linalg.norm(sk.bone[j]), 1e-9)
                       for j in range(sk.J) if group_of(sk.names[j]).startswith("leg")])
        clips = [(n, p * np.array([leg, leg, 1.0]), A) for n, p, A in base]   # stride scales with the legs
        name = f"human_{i:02d}"
        mass = 65.0 * (s.height / sk.height) ** 3        # same density as the original
        r = write_body(s, clips, os.path.join(out, name), mass, orders)
        manifest["heldout_proportions" if held else "train"].append(name)
        manifest["info"][name] = dict(topology="humanoid", **info, **r)
        print(f"  {name}: {r}", flush=True)

    # ---- quadruped: the Go2 at real scale, procedural gaits per variant
    qk = Skeleton(load_cond(os.path.join(HERE, args.go2_cond)), 0.72)
    qgen = [(n, gp[:, qk.root].copy(), qk.A_from_positions(gp)) for n, gp in generated_clips(args.go2_clips, 0.72)] \
        if args.go2_clips else []
    if qgen:
        print(f"quadruped: {len(qgen)} UniMate-generated clips + {args.quad_clips // 2} procedural per body", flush=True)
    qorders = None
    for i in range(args.n_quad):
        held = i >= args.n_quad - 2
        if i == 0:
            s, info = qk, dict(size=1.0)
        else:
            s, info = variant(qk, rng, wide=held)
        if not args.no_level_feet:
            s = level_feet(s)
        clips = quad_clips(s, qk, qgen, np.random.default_rng(1000 + i), args.quad_clips // 2 if qgen else args.quad_clips)
        if qorders is None:
            orders_q = {j: choose_order(Rot.concatenate([local_rots(s, A)[j] for _, _, A in clips[::4]]))
                        for j in range(s.J) if s.parents[j] >= 0}
            qorders = orders_q
        name = f"quad_{i:02d}"
        r = write_body(s, clips, os.path.join(out, name), 15.0 * (s.height / qk.height) ** 3, qorders)
        manifest["heldout_proportions" if held else "train"].append(name)
        manifest["info"][name] = dict(topology="quadruped", **info, **r)
        print(f"  {name}: {r}", flush=True)

    # ---- hexapod: never trained on
    hk = Skeleton(hexapod_cond(), 1.0)
    clips = legged_clips(hk, np.random.default_rng(7), 60)
    horders = {j: choose_order(Rot.concatenate([local_rots(hk, A)[j] for _, _, A in clips[::3]]))
               for j in range(hk.J) if hk.parents[j] >= 0}
    r = write_body(hk, clips, os.path.join(out, "hexapod_00"), 12.0, horders, all_test=True)
    manifest["heldout_topology"].append("hexapod_00")
    manifest["info"]["hexapod_00"] = dict(topology="hexapod", size=1.0, **r)
    print(f"  hexapod_00: {r}", flush=True)

    json.dump(manifest, open(os.path.join(out, "bodies.json"), "w"), indent=1)
    print(f"\ntrain on {len(manifest['train'])} bodies; held out: {manifest['heldout_proportions']} "
          f"(new proportions), {manifest['heldout_topology']} (new topology) -> {out}/bodies.json")


if __name__ == "__main__":
    main()
