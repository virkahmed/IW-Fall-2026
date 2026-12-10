"""Convert a folder of ball-joint clips (output of clips_to_qpos.py) onto the EXISTING simulated
character (data/humanoid.xml), so policies trained on it still apply. Unlike build_model.py, this
never rebuilds the body: rotation orders come from the hinges already in humanoid.xml.

  python import_clips.py ~/UniMate/dataset/features/mixamo_long/qpos --out data/refs_long.npz
  python feasibility.py --refs data/refs_long.npz --out data/refs_long_feasible.npz

Train/test split: a clip that exists in data/refs.npz keeps its split (so a policy is never tested
on motion it trained on); new clips go to test with 10% probability, decided by a hash of the name.
"""
import argparse, glob, os, zlib
import numpy as np
import mujoco
from build_model import ball_to_hinge, qvel_from_qpos

HERE = os.path.dirname(os.path.abspath(__file__))


def hinge_orders(m):
    """Body name -> the axis order of its three hinges, as built ('ZYX' etc.)."""
    orders = {}
    for j in range(1, m.njnt):
        body = m.body(m.jnt_bodyid[j]).name
        orders[body] = orders.get(body, "") + m.joint(j).name.rsplit("_", 1)[1].upper()
    return orders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qpos_dir", help="folder of clips_to_qpos.py output (*.npz + skeleton.xml)")
    ap.add_argument("--out", default="data/refs_long.npz")
    ap.add_argument("--min-frames", type=int, default=10)
    args = ap.parse_args()

    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "data", "humanoid.xml"))
    d = mujoco.MjData(m)
    mb = mujoco.MjModel.from_xml_path(os.path.join(args.qpos_dir, "skeleton.xml"))
    orders = hinge_orders(m)
    body_ids = np.zeros(m.nbody - 1, dtype=int)
    for b in range(1, m.nbody):
        body_ids[int(m.body(b).name.split("_")[0])] = b
    old_test = {}                                          # original train/test split, by clip name
    for line in open(os.path.join(HERE, "data", "split.txt")):
        n, t = line.rstrip("\n").split("\t")
        old_test[n] = t == "1"

    files = sorted(glob.glob(os.path.join(args.qpos_dir, "*.npz")))
    qs, vs, ps, starts, lens, names, test = [], [], [], [], [], [], []
    off, worst = 0, 0.0
    for f in files:
        c = np.load(f)
        if len(c["qpos"]) < args.min_frames:
            continue
        q = ball_to_hinge(c["qpos"], mb, orders, m)
        bp = c["body_pos"]
        for t in range(0, len(q), 15):                     # check the conversion
            d.qpos[:] = q[t]
            mujoco.mj_kinematics(m, d)
            worst = max(worst, np.abs(d.xpos[body_ids] - bp[t]).max())
        n = os.path.basename(f)[:-4]
        qs.append(q); vs.append(qvel_from_qpos(m, q, float(c["fps"]))); ps.append(bp)
        starts.append(off); lens.append(len(q)); names.append(n); off += len(q)
        test.append(old_test.get(n, zlib.crc32(n.encode()) % 10 == 0))
    np.savez_compressed(os.path.join(HERE, args.out),
                        qpos=np.concatenate(qs).astype(np.float32), qvel=np.concatenate(vs).astype(np.float32),
                        body_pos=np.concatenate(ps).astype(np.float32), body_ids=body_ids,
                        starts=np.array(starts), lengths=np.array(lens), names=np.array(names),
                        plaus=np.zeros(len(names)), test=np.array(test), fps=30.0)
    L = np.array(lens) / 30.0
    print(f"{len(names)} clips, {off / 30 / 60:.0f} min; worst conversion error {worst * 1000:.2f} mm")
    print(f"length (s): median {np.median(L):.1f}, 90th pct {np.percentile(L, 90):.1f}, max {L.max():.1f}; "
          f"{np.sum(L > 10)} clips over 10 s")
    print(f"-> {args.out}   next: python feasibility.py --refs {args.out} --out {args.out.replace('.npz', '_feasible.npz')}")


if __name__ == "__main__":
    main()
