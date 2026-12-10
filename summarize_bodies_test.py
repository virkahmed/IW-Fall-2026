"""Summarize the larger legged test set (make_test_bodies.py + eval_multi.py --bodies data/bodies_test).

  python summarize_bodies_test.py [runs/<run>/eval_bodies_test_step<N>]
Pools clips_*.csv; prints success / tight success with 95% Wilson intervals by body, family, motion kind
and seen-vs-new motion; writes summary_*.csv and a figure next to the CSVs.
"""
import glob, os, sys
import numpy as np
import pandas as pd

d = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("runs/*/eval_bodies_test_step*"))[-1]
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "clips_*.csv")))], ignore_index=True)
df = df.drop_duplicates(["body", "clip"], keep="last")
df["reachable"] = df["reach"].fillna(0) <= 0.05
df["motion"] = np.where(df["seen"].astype(str) == "True", "seen", "new")


def wil(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def table(g, keys):
    rows = []
    for key, x in g.groupby(keys):
        n, k = len(x), int(x["success"].sum())
        lo, hi = wil(k, n)
        rows.append(dict(zip(keys if isinstance(keys, list) else [keys], key if isinstance(key, tuple) else [key]),
                         n=n, success=k / n, ci_lo=lo, ci_hi=hi, tight=x["tight"].mean(),
                         motors_only=x["base_success"].mean()))
    return pd.DataFrame(rows)


fam = {"quad": "Go2 skeleton (seen type)"}
df["group"] = np.where(df["topology"] == "quad", "Go2 skeleton",
                       np.where(df["family"] == "hexapod", "hexapods", "new layouts"))
pd.set_option("display.width", 200, "display.precision", 3)
print(f"{len(df)} clips, {df.body.nunique()} bodies; {(~df.reachable).sum()} clips flagged unreachable (IK > 5% of leg)\n")
for keys in (["group"], ["group", "motion"], ["kind"], ["group", "kind"], ["body"]):
    t = table(df[df.reachable], keys)
    nm = "_".join(keys)
    t.to_csv(os.path.join(d, f"summary_{nm}.csv"), index=False)
    if keys != ["group", "kind"]:
        print(t.sort_values("success", ascending=False).to_string(index=False), "\n")
r = df.groupby("reachable")["success"].mean()
print("success on reachable vs unreachable references:", r.round(3).to_dict())
