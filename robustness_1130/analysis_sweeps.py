"""Figures + numbers from the dose-response sweeps (results/sw_*.csv, results/ck_*.csv)."""
import glob, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import style, C, save

style()
OUT = "figs"
S = pd.concat([pd.read_csv(f) for f in glob.glob("results/sw_*.csv") if os.path.getsize(f) > 100], ignore_index=True)
S["success"] = S.success.astype(str).str.lower().eq("true").astype(float)
POL = {"data_only_1104": ("clean data", C[0], "-"), "overnight_1027_0311": ("first policy (400M)", C[1], "-"),
       "scratch_1104": ("new reward, scratch", C[3], "--"), "finetune_1104": ("new reward, fine-tune", C[2], "--"),
       "long_1109_1821": ("long-clip fine-tune", "#666666", ":"), "pd": ("motors only", C["gray"], "-")}
SHOW = [p for p in ["data_only_1104", "overnight_1027_0311", "scratch_1104", "pd"] if p in S.policy.unique()]
AX = [("friction", "Ground friction (× nominal)", 1.0), ("push", "Push strength (m/s kick)", 0.0),
      ("mass", "Body mass (× nominal)", 1.0), ("motors", "Motor strength (× nominal)", 1.0),
      ("delay", "Control delay (frames at 30 Hz)", 0.0), ("obsnoise", "Joint-sensor noise (rad, std)", 0.0)]
M = {}
rng = np.random.default_rng(0)


def ci(x, B=2000):
    x = np.asarray(x)
    b = rng.choice(x, (B, len(x))).mean(1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


g = S.groupby(["policy", "axis", "level"]).agg(success=("success", "mean"), n=("success", "size"),
                                                mpjpe=("mpjpe_mm", "mean"), survival=("survival", "mean")).reset_index()
g.to_csv(os.path.join(OUT, "sweep_summary.csv"), index=False)

# ---------------------------------------------------------------- dose-response small multiples
def panel(ax, axis, xl, nom):
    for p in SHOW:
        d = g[(g.policy == p) & (g.axis == axis)].sort_values("level")
        if not len(d) or (p == "pd" and axis == "obsnoise"):
            continue
        lab, col, ls = POL[p]
        ax.plot(d.level, d.success * 100, color=col, ls=ls, lw=2.2, marker="o", ms=5, label=lab)
        if p == SHOW[0]:
            lo_hi = [ci(S[(S.policy == p) & (S.axis == axis) & (S.level == lv)].success) for lv in d.level]
            ax.fill_between(d.level, [x * 100 for x, y in lo_hi], [y * 100 for x, y in lo_hi], color=col, alpha=0.12, lw=0)
    if axis == "delay":
        d = g[(g.policy == "data_only_1104") & (g.axis == "delaycomp")].sort_values("level")
        d0 = g[(g.policy == "data_only_1104") & (g.axis == "delay") & (g.level == 0)]
        if len(d):
            d = pd.concat([d0, d])
            ln, = ax.plot(d.level, d.success * 100, color=C[0], ls=":", lw=2.2, marker="s", ms=5, label="clean data + look-ahead fix")
            ax.legend(handles=[ln], frameon=False, fontsize=10, loc="upper right")
    ax.axvline(nom, color="#bbbbbb", ls="--", lw=1)
    if axis == "push":
        ax.axvspan(0, 0.5, color="#f0f0f0", zorder=0)
        ax.annotate("pushes seen in training", (0.5, 92), xytext=(0.62, 92), fontsize=10, color="#666666", va="center")
    ax.set_xlabel(xl); ax.set_ylim(0, 100)


for name, axes in (("robustness_env", AX[:3]), ("robustness_hw", AX[3:]), ("robustness_curves", AX)):
    nr = 1 if len(axes) == 3 else 2
    fig, axs = plt.subplots(nr, 3, figsize=(15, 4.8) if nr == 1 else (12, 6.6))
    for ax, (axis, xl, nom) in zip(np.atleast_1d(axs).flat, axes):
        panel(ax, axis, xl, nom)
    for ax in (np.atleast_2d(axs)[:, 0]):
        ax.set_ylabel("Clips completed (%)")
    h, l = np.atleast_1d(axs).flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.06 if nr == 1 else 1.02), fontsize=12)
    save(fig, OUT, name)

# ---------------------------------------------------------------- breaking points (success < 50%)
def crossing(d, thr=0.5, increasing_bad=True):
    d = d.sort_values("level")
    x, y = d.level.values, d.success.values
    nom_side = {"friction": 1.0, "motors": 1.0}
    return x, y


bp = {}
for p in S.policy.unique():
    bp[p] = {}
    for axis, _, nom in AX:
        d = g[(g.policy == p) & (g.axis == axis)].sort_values("level")
        if not len(d):
            continue
        x, y = d.level.values, d.success.values
        if axis in ("friction", "motors"):        # weakening = going below 1
            xs, ys = x[x <= 1.0][::-1], y[x <= 1.0][::-1]
        else:
            xs, ys = x, y
        val = None
        for i in range(1, len(xs)):
            if ys[i - 1] >= 0.5 > ys[i]:
                val = float(xs[i - 1] + (0.5 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1]))
                break
        bp[p][axis] = val if val is not None else ("never below 50%" if ys.min() >= 0.5 else "below 50% at nominal")
M["breaking_points"] = bp

# ---------------------------------------------------------------- accuracy vs robustness (one point per policy)
STD = [("friction", 0.5), ("friction", 1.5), ("mass", 1.15), ("motors", 0.8), ("push", 1.0), ("delay", 1.0), ("obsnoise", 0.05)]
rows = []
for p in S.policy.unique():
    nomd = S[(S.policy == p) & (S.axis == "friction") & (S.level == 1.0)]
    if not len(nomd):
        continue
    pert = [S[(S.policy == p) & (S.axis == a) & (np.isclose(S.level, lv))].success.mean() for a, lv in STD if not (p == "pd" and a == "obsnoise")]
    rows.append(dict(policy=p, nominal=nomd.success.mean(), mpjpe=nomd.mpjpe_mm.mean(), robust=np.nanmean(pert),
                     **{f"{a}_{lv}": S[(S.policy == p) & (S.axis == a) & (np.isclose(S.level, lv))].success.mean() for a, lv in STD}))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "policy_table.csv"), index=False)
M["policy_table"] = T.round(3).to_dict("records")
# robustness profile heatmap: policies x conditions
HC = [("friction", 1.0, "nominal"), ("friction", 0.5, "friction\n×0.5"), ("friction", 1.5, "friction\n×1.5"),
      ("mass", 1.15, "mass\n+15%"), ("motors", 0.8, "motors\n×0.8"), ("motors", 1.25, "motors\n×1.25"),
      ("push", 1.0, "pushes\n1 m/s"), ("delay", 1.0, "delay\n1 frame"), ("obsnoise", 0.05, "sensor\nnoise")]
HP = [p for p in ["data_only_1104", "overnight_1027_0311", "finetune_1104", "scratch_1104", "long_1109_1821"] if p in S.policy.unique()]
H = np.array([[S[(S.policy == p) & (S.axis == a_) & np.isclose(S.level, lv)].success.mean() * 100 for a_, lv, _ in HC] for p in HP])
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("b", ["#F4F8FD", "#9CC3EF", "#257DE0", "#0D3F7A"])
fig, ax = plt.subplots(figsize=(12, 0.75 * len(HP) + 1.6))
ax.imshow(H, cmap=cm, vmin=0, vmax=100, aspect="auto")
best = np.nanmax(H, axis=0)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v = H[i, j]
        ax.text(j, i, f"{v:.0f}%" + (" ▲" if v >= best[j] - 0.5 else ""), ha="center", va="center", fontsize=12,
                color="white" if v > 55 else "#191919", fontweight="bold" if v >= best[j] - 0.5 else "normal")
ax.set_xticks(range(len(HC)), [c[2] for c in HC], fontsize=10)
ax.set_yticks(range(len(HP)), [POL[p][0] for p in HP], fontsize=11)
ax.tick_params(length=0); ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.xaxis.tick_top()
ax.set_xticks(np.arange(-0.5, len(HC)), minor=True); ax.set_yticks(np.arange(-0.5, len(HP)), minor=True)
ax.grid(which="minor", color="white", lw=3)
save(fig, OUT, "robustness_profile")
M["profile"] = {POL[p][0]: dict(zip([c[2].replace(chr(10), " ") for c in HC], map(float, H[i]))) for i, p in enumerate(HP)}

# ---------------------------------------------------------------- compute vs robustness (checkpoints)
ck = [pd.read_csv(f) for f in glob.glob("results/ck_*.csv")]
if ck:
    K = pd.concat(ck, ignore_index=True)
    K["success"] = K.success.astype(str).str.lower().eq("true").astype(float)
    K["steps"] = K.policy.str.replace("ckpt_", "").astype(int)
    fin = S[S.policy == "overnight_1027_0311"].copy(); fin["steps"] = 408944640
    K = pd.concat([K, fin], ignore_index=True)
    conds = [("friction", 1.0, "nominal", C[0]), ("friction", 0.5, "friction ×0.5", C[1]), ("push", 1.0, "1 m/s pushes", C[3]),
             ("motors", 0.8, "motors ×0.8", C[2]), ("mass", 1.15, "mass +15%", "#666666")]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ck_rows = {}
    for a, lv, lab, col in conds:
        d = K[(K.axis == a) & np.isclose(K.level, lv)].groupby("steps").success.mean()
        if len(d) < 2:
            continue
        ax.plot(d.index / 1e6, d.values * 100, marker="o", ms=4, lw=2, color=col, label=lab)
        ck_rows[lab] = {int(k): float(v) for k, v in d.items()}
    ax.set_xlabel("Training steps (millions)"); ax.set_ylabel("Clips completed (%)"); ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="lower right")
    ax.set_title("More training: nominal saturates early, robustness lags")
    save(fig, OUT, "tradeoff_compute")
    M["checkpoints"] = ck_rows

json.dump(M, open(os.path.join(OUT, "metrics_sweeps.json"), "w"), indent=1, default=float)
print(T.round(3).to_string())
print(json.dumps(bp, indent=1, default=float))
