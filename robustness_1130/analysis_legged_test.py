"""Figure for the larger legged test set (make_test_bodies.py): success by motion kind and by body.
  python robustness_1130/analysis_legged_test.py   (after summarize_bodies_test.py)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from figstyle import C, style, save
D = os.path.join(HERE, "..", "runs/multi_1118_0043/eval_bodies_test_step249036800")
style()
kind = pd.read_csv(os.path.join(D, "summary_kind.csv")).sort_values("success")
body = pd.read_csv(os.path.join(D, "summary_body.csv"))
SEEN = {"walk", "trot", "pace", "turn", "stand", "bound"}
import glob
clips = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(D, "clips_*.csv"))])
grp = clips.drop_duplicates("body").set_index("body")
gname = lambda b: "Go2 skeleton" if grp.loc[b, "topology"] == "quad" else ("hexapods" if grp.loc[b, "family"] == "hexapod" else "new layouts")
body["group"] = body["body"].map(gname)
gcol = {"Go2 skeleton": C[0], "hexapods": C[2], "new layouts": C[3]}
order = ["Go2 skeleton", "hexapods", "new layouts"]
body = pd.concat([body[body.group == g].sort_values("success") for g in order[::-1]])

fig, (a, b) = plt.subplots(1, 2, figsize=(13, 8.5), gridspec_kw=dict(width_ratios=[1, 1.15]))
y = np.arange(len(kind))
col = [C[0] if k in SEEN else C[1] for k in kind["kind"]]
a.barh(y, kind["success"] * 100, color=col, height=0.7)
a.errorbar(kind["success"] * 100, y, xerr=[(kind["success"] - kind["ci_lo"]) * 100, (kind["ci_hi"] - kind["success"]) * 100],
           fmt="none", ecolor="#444444", capsize=2, lw=1)
a.scatter(kind["motors_only"] * 100, y, marker="|", s=120, color=C["text"], zorder=3, label="motors only")
a.set_yticks(y, [k.replace("_", " ") for k in kind["kind"]]); a.set_xlim(0, 100); a.set_xlabel("clips completed (%)")
a.set_title("(a) By motion, all 32 bodies")
a.bar(0, 0, color=C[0], label="seen in training"); a.bar(0, 0, color=C[1], label="new motion")
a.legend(loc="lower right", frameon=False)
y = np.arange(len(body))
b.barh(y, body["success"] * 100, color=[gcol[g] for g in body["group"]], height=0.7)
b.errorbar(body["success"] * 100, y, xerr=[(body["success"] - body["ci_lo"]) * 100, (body["ci_hi"] - body["success"]) * 100],
           fmt="none", ecolor="#444444", capsize=2, lw=1)
b.scatter(body["tight"] * 100, y, marker="o", s=14, color="white", edgecolor=C["text"], zorder=3, label="tight success")
b.set_yticks(y, [s.replace("_", " ") for s in body["body"]], fontsize=9); b.set_xlim(0, 100); b.set_xlabel("clips completed (%)")
b.set_title("(b) By body, all motions")
for g in order:
    b.bar(0, 0, color=gcol[g], label=g)
b.legend(loc="lower right", frameon=False)
save(fig, os.path.join(HERE, "figs"), "legged_test")
print("ok")
