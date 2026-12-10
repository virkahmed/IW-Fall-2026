"""Build the simulation character and the reference-motion dataset for RL tracking.

Inputs  (data/):  skeleton_ball.xml       - the 22-joint Mixamo skeleton from clips_to_qpos.py
                  mixamo_qpos_raw.npz     - all converted clips (ball-joint qpos + joint positions)
                  physics_report.csv      - per-clip inverse-dynamics plausibility (physics_check.py)
Outputs (data/):  humanoid.xml            - the character: volumetric body, box feet, 3 hinges per
                                            joint, PD position actuators (one per hinge)
                  refs.npz                - every clip re-expressed in the hinge model's coordinates,
                                            concatenated, with train/test split and plausibility score

Why 3 hinges instead of a ball joint: MuJoCo position actuators (PD servos, integrated implicitly so
they stay stable at large timesteps) only attach to 1-DOF joints, and real robots (G1 etc.) are
also built from hinges. The rotation order of each joint's three hinges is chosen per joint, from
the data, to stay away from gimbal lock (the middle angle near +-90 deg).

Usage: python build_model.py            (prints FK check: hinge model vs original joint positions)
"""
import csv, itertools, os, re
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# ------------------------------------------------------------------ body shape & actuation
# capsule radius from this body to its child, PD stiffness kp (Nm/rad), torque limit (Nm)
# (gains follow the SMPL humanoid used by PHC / ProtoMotions, scaled to a ~65 kg body)
SPEC = {
    "Hips":       dict(r=0.090, kp=0,    tau=0),
    "Spine":      dict(r=0.085, kp=1000, tau=500),
    "Neck":       dict(r=0.045, kp=500,  tau=100),
    "Head":       dict(r=0.095, kp=500,  tau=100),
    "Shoulder":   dict(r=0.050, kp=500,  tau=200),
    "Upper_Arm":  dict(r=0.045, kp=500,  tau=200),
    "Forearm":    dict(r=0.038, kp=300,  tau=150),
    "Hand":       dict(r=0.040, kp=300,  tau=50),
    "Thigh":      dict(r=0.065, kp=800,  tau=500),
    "Shin":       dict(r=0.050, kp=800,  tau=500),
    "Foot":       dict(r=0.0,   kp=800,  tau=300),
    "Toe":        dict(r=0.0,   kp=500,  tau=100),
}
TOTAL_MASS = 65.0
SIM_DT = 1.0 / 240.0          # physics step; policy runs at 30 Hz = 8 physics steps


def part(name):
    n = re.sub(r"^\d+_", "", name)
    n = re.sub(r"^(Left|Right)_", "", n)
    return n


def vec(s):
    return np.array([float(x) for x in s.split()])


def fmt(v):
    return " ".join(f"{x:.4f}" for x in v)


# ------------------------------------------------------------------ rotation-order selection
def choose_orders(names, quats_by_joint):
    """For each joint pick the intrinsic Euler order whose middle angle stays farthest from 90 deg."""
    orders = {}
    for j, name in enumerate(names):
        q = quats_by_joint[j]
        if q is None:
            continue
        R = Rot.from_quat(q[:, [1, 2, 3, 0]])  # wxyz -> scipy xyzw
        best = None
        for perm in itertools.permutations("XYZ"):
            o = "".join(perm)
            mid = np.abs(R.as_euler(o)[:, 1])
            score = np.percentile(mid, 99.9)
            if best is None or score < best[0]:
                best = (score, o)
        orders[name] = best[1]
    return orders


# ------------------------------------------------------------------ MJCF
def build_xml(ball_xml, orders, ranges):
    src = ET.fromstring(ball_xml)
    wb = src.find("worldbody")
    root_src = wb.find("body")

    actuators = []

    def make_body(sb, parent_el):
        name = sb.get("name")
        p = part(name)
        spec = SPEC[p]
        b = ET.SubElement(parent_el, "body", name=name, pos=sb.get("pos"))
        if sb.find("freejoint") is not None:
            ET.SubElement(b, "freejoint", name="root")
        else:
            for ax in orders[name]:
                jn = f"{name}_{ax.lower()}"
                lo, hi = ranges[jn]
                ET.SubElement(b, "joint", name=jn, type="hinge",
                              axis={"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}[ax],
                              range=f"{lo:.3f} {hi:.3f}", **{"class": "body"})
                actuators.append((jn, spec["kp"], spec["tau"], lo, hi))
        kids = sb.findall("body")
        # ---- geometry
        if p == "Foot":       # box from heel to toe joint, sole at the toe joint's height
            toe = vec(kids[0].get("pos"))
            fy0, fy1 = 0.06, toe[1]       # model faces -y: heel at +y, toe at -y
            zc = toe[2] / 2 + 0.005
            ET.SubElement(b, "geom", type="box", name=f"{name}_geom",
                          pos=fmt([toe[0] / 2, (fy0 + fy1) / 2, zc]),
                          size=fmt([0.045, abs(fy0 - fy1) / 2, abs(toe[2]) / 2 - 0.005]))
        elif p == "Toe":
            ET.SubElement(b, "geom", type="box", name=f"{name}_geom",
                          pos="0 -0.03 0.02", size="0.04 0.035 0.02")
        elif p == "Head":
            ET.SubElement(b, "geom", type="sphere", name=f"{name}_geom", pos="0 0 0.08", size=f"{spec['r']}")
        elif p == "Hand":
            side = 1 if "Left" in name else -1
            ET.SubElement(b, "geom", type="sphere", name=f"{name}_geom", pos=f"{side * 0.06} 0 0", size=f"{spec['r']}")
        elif p == "Hips":
            for i, k in enumerate(kids):
                ET.SubElement(b, "geom", type="capsule", name=f"{name}_geom{i}", size=f"{spec['r']}",
                              fromto=fmt(np.r_[np.zeros(3), vec(k.get("pos")) * 0.6]))
        else:
            for i, k in enumerate(kids):
                to = vec(k.get("pos"))
                if p == "Spine" and len(kids) > 1 and "Neck" not in k.get("name"):
                    continue  # chest: one capsule up the middle, shoulders get their own
                r = spec["r"]
                ET.SubElement(b, "geom", type="capsule", name=f"{name}_geom{i}", size=f"{r}",
                              fromto=fmt(np.r_[np.zeros(3), to * (0.85 if p in ("Thigh", "Shin") else 1.0)]))
            if p == "Spine" and len(kids) > 1:   # chest width
                ET.SubElement(b, "geom", type="capsule", name=f"{name}_chest", size="0.08",
                              fromto="-0.08 0.0 0.06 0.08 0.0 0.06")
        for k in kids:
            make_body(k, b)

    root = ET.Element("mujoco", model="mixamo_humanoid")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    ET.SubElement(root, "option", timestep=f"{SIM_DT:.6f}", integrator="implicitfast",
                  iterations="4", ls_iterations="8")
    d =ET.SubElement(root, "default")
    dc = ET.SubElement(d, "default", **{"class": "body"})
    ET.SubElement(dc, "joint", armature="0.02", damping="1.0", limited="true")
    ET.SubElement(dc, "geom", contype="0", conaffinity="1", condim="3", friction="1.0 0.02 0.01",
                  density="1000", rgba="0.85 0.55 0.35 1")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", rgb1=".25 .3 .35",
                  rgb2=".2 .25 .3", width="300", height="300")
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="8 8", reflectance="0")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "light", pos="0 0 4", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="50 50 .1", material="grid",
                  contype="1", conaffinity="0", condim="3", friction="1.0 0.02 0.01")
    ET.SubElement(world, "camera", name="track", mode="trackcom", pos="0 -4.0 1.5", xyaxes="1 0 0 0 0.18 1")
    holder = ET.SubElement(world, "body", name="tmp")
    make_body(root_src, holder)
    world.remove(holder)
    for b in holder:
        b.set("childclass", "body")
        world.append(b)
    act = ET.SubElement(root, "actuator")
    for jn, kp, tau, lo, hi in actuators:
        ET.SubElement(act, "position", name=jn, joint=jn, kp=f"{kp}", kv=f"{kp / 10:.1f}",
                      ctrlrange=f"{lo:.3f} {hi:.3f}", forcerange=f"{-tau} {tau}")
    ET.indent(root)
    xml = ET.tostring(root, encoding="unicode")
    # scale density so the whole body weighs TOTAL_MASS
    m = mujoco.MjModel.from_xml_string(xml)
    k = TOTAL_MASS / m.body_mass[1:].sum()
    xml = xml.replace('density="1000"', f'density="{1000 * k:.1f}"')
    return xml


# ------------------------------------------------------------------ reference conversion
def ball_to_hinge(qpos_ball, ball_model, orders, hinge_model):
    """Ball-joint qpos (F, 7+4J) -> hinge qpos (F, 7+3J) and qvel via finite differences."""
    F = qpos_ball.shape[0]
    out = np.zeros((F, hinge_model.nq))
    out[:, :7] = qpos_ball[:, :7]
    for jb in range(1, ball_model.njnt):
        name = ball_model.joint(jb).name
        a = ball_model.jnt_qposadr[jb]
        q = qpos_ball[:, a:a + 4]
        eul = Rot.from_quat(q[:, [1, 2, 3, 0]]).as_euler(orders[name])
        eul = np.unwrap(eul, axis=0)
        for i, ax in enumerate(orders[name]):
            jh = hinge_model.joint(f"{name}_{ax.lower()}").id
            out[:, hinge_model.jnt_qposadr[jh]] = eul[:, i]
    return out


def qvel_from_qpos(model, q, fps):
    v = np.zeros((q.shape[0], model.nv))
    for t in range(q.shape[0] - 1):
        mujoco.mj_differentiatePos(model, v[t], 1.0 / fps, q[t], q[t + 1])
    v[-1] = v[-2]
    return v


def main():
    raw = np.load(os.path.join(DATA, "mixamo_qpos_raw.npz"))
    names = sorted({k.split("|")[0] for k in raw.files})
    ball_xml = open(os.path.join(DATA, "skeleton_ball.xml")).read()
    mb = mujoco.MjModel.from_xml_string(ball_xml)
    jnames = [mb.joint(j).name for j in range(1, mb.njnt)]

    # plausibility score per clip
    score = {}
    for r in csv.DictReader(open(os.path.join(DATA, "physics_report.csv"))):
        score[r["clip"][:-4]] = float(r["id_resid_p95"]) if r["id_resid_p95"] else np.inf

    # 1. rotation order per joint, from clean clips
    clean = [n for n in names if score.get(n, np.inf) < 0.1]
    allq = np.concatenate([raw[n + "|qpos"] for n in clean])
    quats = [allq[:, mb.jnt_qposadr[j]:mb.jnt_qposadr[j] + 4] for j in range(1, mb.njnt)]
    orders = choose_orders(jnames, quats)

    # 2. joint ranges from the data (+15 deg margin), using a provisional model
    ranges = {f"{n}_{a.lower()}": (-np.pi, np.pi) for n in jnames for a in orders[n]}
    xml0 = build_xml(ball_xml, orders, ranges)
    m0 = mujoco.MjModel.from_xml_string(xml0)
    hq = np.concatenate([ball_to_hinge(raw[n + "|qpos"], mb, orders, m0) for n in clean])
    for j in range(1, m0.njnt):
        a = m0.jnt_qposadr[j]
        lo, hi = np.percentile(hq[:, a], [0.1, 99.9])
        ranges[m0.joint(j).name] = (max(-np.pi, lo - 0.26), min(np.pi, hi + 0.26))
    xml = build_xml(ball_xml, orders, ranges)
    with open(os.path.join(DATA, "humanoid.xml"), "w") as fh:
        fh.write(xml)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    print(f"humanoid.xml: {m.nbody - 1} bodies, {m.nu} actuators, nq={m.nq}, mass={m.body_mass.sum():.1f} kg")
    print("rotation orders:", {k.split('_', 1)[1]: v for k, v in orders.items()})

    # body ids in skeleton joint order (index j = number prefix in body name)
    body_ids = np.zeros(m.nbody - 1, dtype=int)
    for b in range(1, m.nbody):
        body_ids[int(m.body(b).name.split("_")[0])] = b

    # 3. convert every clip, check FK against the original joint positions
    qs, vs, ps, starts, lens, sc = [], [], [], [], [], []
    worst, off = 0.0, 0
    for n in names:
        q = ball_to_hinge(raw[n + "|qpos"], mb, orders, m)
        bp = raw[n + "|body_pos"]
        if len(q) < 10:
            continue
        err = 0.0
        for t in range(0, len(q), 7):
            d.qpos[:] = q[t]
            mujoco.mj_kinematics(m, d)
            err = max(err, np.abs(d.xpos[body_ids] - bp[t]).max())
        worst = max(worst, err)
        qs.append(q); vs.append(qvel_from_qpos(m, q, 30.0)); ps.append(bp)
        starts.append(off); lens.append(len(q)); sc.append(score.get(n, np.inf)); off += len(q)
    kept = [n for n in names if len(raw[n + "|qpos"]) >= 10]
    print(f"converted {len(kept)} clips ({off} frames); worst FK error vs original joints: {worst:.2e} m")

    rng = np.random.default_rng(0)
    test = np.zeros(len(kept), bool)
    test[rng.choice(len(kept), len(kept) // 10, replace=False)] = True   # 10% held out
    np.savez_compressed(os.path.join(DATA, "refs.npz"),
                        qpos=np.concatenate(qs).astype(np.float32), qvel=np.concatenate(vs).astype(np.float32),
                        body_pos=np.concatenate(ps).astype(np.float32), body_ids=body_ids,
                        starts=np.array(starts), lengths=np.array(lens), names=np.array(kept),
                        plaus=np.array(sc), test=test, fps=30.0)
    ok = np.array(sc) < 0.1
    print(f"refs.npz: {ok.sum()} plausible clips (train {np.sum(ok & ~test)}, test {np.sum(ok & test)})")


if __name__ == "__main__":
    main()
