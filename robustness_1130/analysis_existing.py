"""Tradeoff curves and metrics from results that already exist (no new simulation)."""
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figstyle import style, C, save

style()
OUT = "figs"; os.makedirs(OUT, exist_ok=True)
M = {}  # numbers for the slides

# ---------------------------------------------------------------- 1. feasibility filter threshold tradeoff
f = pd.read_csv("data/feasibility_report.csv")
o = pd.read_csv("runs/overnight_1027_0311/eval_step400000000/results.csv")
j = o[o.condition == "nominal"].merge(f[["clip", "label", "impossible_frac"]], on="clip", how="left")
j = j.dropna(subset=["impossible_frac"])
taus = np.linspace(0, 0.6, 61)
kept, succ_kept, succ_rej = [], [], []
for t in taus:
    k = j.impossible_frac <= t
    kept.append(k.mean() * 100)
    succ_kept.append(j.success[k].mean() * 100)
    succ_rej.append(j.success[~k].mean() * 100 if (~k).sum() >= 5 else np.nan)
# share of the full dataset kept at each threshold (2,161 clips)
kept_all = [(f.impossible_frac <= t).mean() * 100 for t in taus]

fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.plot(kept_all, succ_kept, color=C[0], lw=2)
for t in (0.0, 0.1, 0.3):
    i = int(round(t * 100))
    ax.scatter(kept_all[i], succ_kept[i], s=60, color=C[0], zorder=3, edgecolor="white", lw=1.5)
    ax.annotate(f"reject if >{t:.0%} impossible frames" if t else "only perfect clips",
                (kept_all[i], succ_kept[i]), xytext=(8, 6) if t != 0.3 else (-60, -22), textcoords="offset points", fontsize=9)
ax.axhline(j.success.mean() * 100, color=C["gray"], ls="--", lw=1)
ax.text(kept_all[-1], j.success.mean() * 100 + 0.6, f"no filter (old test set): {j.success.mean()*100:.0f}%", ha="right", fontsize=9, color="#666666")
ax.set_xlabel("Share of Mixamo clips kept by the filter (%)")
ax.set_ylabel("Policy success on kept test clips (%)")
ax.set_title("Feasibility filter: stricter keeps less data, tracks better")
save(fig, OUT, "tradeoff_filter_threshold")
i10 = 10
M["filter"] = dict(n_test=len(j), success_all=j.success.mean(), kept_all_10=kept_all[i10], succ_kept_10=succ_kept[i10],
                   succ_rej_10=succ_rej[i10], kept_all_0=kept_all[0], succ_kept_0=succ_kept[0])

# binned success vs impossible fraction (validation of the metric)
bins = [-0.001, 0.0, 0.1, 0.3, 1.0]
lab = ["0%", "0–10%", "10–30%", ">30%"]
j["bin"] = pd.cut(j.impossible_frac, bins, labels=lab)
g = j.groupby("bin", observed=False).success.agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(5.6, 4.0))
x = np.arange(len(g))
ax.bar(x, g["mean"] * 100, color=C[0], width=0.6)
for xi, (m_, n_) in zip(x, g.values):
    ax.text(xi, m_ * 100 + 2, f"{m_*100:.0f}%\n(n={int(n_)})", ha="center", fontsize=9)
ax.set_xticks(x, lab); ax.set_ylim(0, 105)
ax.set_xlabel("Frames the feasibility check flags as impossible")
ax.set_ylabel("Policy success (%)")
ax.set_title("The feasibility score predicts what the policy can track")
save(fig, OUT, "feasibility_validation")
M["feas_bins"] = {k: [float(a), int(b)] for k, (a, b) in zip(lab, g.values)}
# AUC of impossible_frac as a failure predictor
from scipy.stats import mannwhitneyu
fail, ok = j.impossible_frac[~j.success.astype(bool)], j.impossible_frac[j.success.astype(bool)]
M["feas_auc"] = float(mannwhitneyu(fail, ok).statistic / (len(fail) * len(ok)))

# ---------------------------------------------------------------- 2. paired comparisons between runs (same 144 clips)
runs = {"data only": "runs/data_only_1104/eval_step150000000_refs_feasible/results.csv",
        "new reward": "runs/finetune_1104/eval_step150000000_refs_feasible/results.csv",
        "from scratch": "runs/scratch_1104/eval_step400000000_refs_feasible/results.csv"}
D = {k: pd.read_csv(v) for k, v in runs.items()}
rng = np.random.default_rng(0)


def paired(a, b, cond, B=10000):
    x = D[a][D[a].condition == cond].set_index("clip").success.astype(float)
    y = D[b][D[b].condition == cond].set_index("clip").success.astype(float).reindex(x.index)
    d = (x - y).values
    bs = rng.choice(d, (B, len(d))).mean(1)
    # exact McNemar on discordant pairs
    from scipy.stats import binomtest
    n10, n01 = int((d > 0).sum()), int((d < 0).sum())
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    return d.mean() * 100, np.percentile(bs, 2.5) * 100, np.percentile(bs, 97.5) * 100, p


rows = []
for b in ("new reward", "from scratch"):
    for cond in D["data only"].condition.unique():
        m_, lo, hi, p = paired("data only", b, cond)
        rows.append(dict(vs=b, condition=cond, diff=m_, lo=lo, hi=hi, p=p))
P = pd.DataFrame(rows)
P.to_csv(os.path.join(OUT, "paired_tests.csv"), index=False)
M["paired"] = P.round(3).to_dict("records")

# ---------------------------------------------------------------- 3. speed vs length (long clips)
R = np.load("data/refs_long_feasible.npz", allow_pickle=True)
names = list(R["names"])
st, ln, qv = R["starts"], R["lengths"], R["qvel"]
speed = {}
for i, n in enumerate(names):
    v = qv[st[i]:st[i] + ln[i]]
    speed[n] = dict(root=float(np.linalg.norm(v[:, :2], axis=1).mean()), joint=float(np.abs(v[:, 6:]).mean()),
                    secs=ln[i] / 30.0)
L = pd.read_csv("runs/long_1109_1821/eval_step200000000_refs_long_feasible/results.csv")
Ln = L[L.condition == "nominal"].copy()
Ln["joint_speed"] = Ln["clip"].map(lambda c: speed[c]["joint"])
Ln["root_speed"] = Ln["clip"].map(lambda c: speed[c]["root"])
Ln["secs"] = Ln["clip"].map(lambda c: speed[c]["secs"])
from scipy.stats import spearmanr
M["long"] = dict(rho_success_jointspeed=spearmanr(Ln.joint_speed, Ln.success)[0],
                 rho_success_length=spearmanr(Ln.secs, Ln.success)[0],
                 rho_surv_jointspeed=spearmanr(Ln.joint_speed, Ln.survival)[0],
                 rho_surv_length=spearmanr(Ln.secs, Ln.survival)[0], n=len(Ln))
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
for ax, col, xl in ((axs[0], "secs", "Clip length (s, log scale)"), (axs[1], "joint_speed", "Mean joint speed (rad/s)")):
    okm = Ln.success.astype(bool)
    ax.scatter(Ln[col][okm], Ln.survival[okm] * 100, s=22, color=C[0], alpha=0.8, label="completed", edgecolor="white", lw=0.5)
    ax.scatter(Ln[col][~okm], Ln.survival[~okm] * 100, s=22, color=C[1], alpha=0.9, label="fell", edgecolor="white", lw=0.5)
    ax.set_xlabel(xl)
axs[0].set_xscale("log")
axs[0].set_ylabel("Share of clip tracked before falling (%)")
axs[0].set_title(f"Length barely matters (ρ = {M['long']['rho_surv_length']:.2f})")
axs[1].set_title(f"Speed does (ρ = {M['long']['rho_surv_jointspeed']:.2f})")
axs[1].legend(frameon=False, loc="lower left")
save(fig, OUT, "speed_vs_length")

# ---------------------------------------------------------------- 4. shared policy vs specialist
mu = pd.read_csv("runs/multi_1118_0043/eval_step249036800/results.csv")
sp = pd.read_csv("runs/spec_human_00_1118_0043/eval_step300000000_human_00/results.csv")
grp = mu.groupby(["topology", "test"]).apply(
    lambda d: pd.Series(dict(success=np.average(d.success, weights=d.clips), base=np.average(d.base_success, weights=d.clips),
                             n=d.clips.sum())), include_groups=False).reset_index()
M["multi"] = grp.round(3).to_dict("records")
M["specialist_h00"] = dict(nominal=float(sp[sp.condition == "nominal"].success.mean()),
                           pushes=float(sp[sp.condition == "pushes"].success.mean()),
                           n=int((sp.condition == "nominal").sum()),
                           mpjpe=float(sp[sp.condition == "nominal"].mpjpe_mm.mean()))
M["multi_h00"] = float(mu[mu.body == "human_00"].success.iloc[0])
order = [("humanoid", "trained body"), ("humanoid", "new proportions"), ("quadruped", "trained body"),
         ("quadruped", "new proportions"), ("hexapod", "new skeleton type")]
fig, ax = plt.subplots(figsize=(7.6, 4.0))
x = np.arange(len(order)); w = 0.36
gi = grp.set_index(["topology", "test"])
ax.bar(x - w / 2, [gi.loc[k, "base"] * 100 for k in order], w, color=C["gray"], label="motors only (no learning)")
ax.bar(x + w / 2, [gi.loc[k, "success"] * 100 for k in order], w, color=C[0], label="one shared policy")
for xi, k in zip(x, order):
    ax.text(xi + w / 2, gi.loc[k, "success"] * 100 + 2, f"{gi.loc[k,'success']*100:.0f}%", ha="center", fontsize=9)
ax.axhline(M["specialist_h00"]["nominal"] * 100, xmin=0.02, xmax=0.2, color=C[1], lw=2.5)
ax.text(-0.45, M["specialist_h00"]["nominal"] * 100 + 3, f"humanoid specialist {M['specialist_h00']['nominal']*100:.0f}%", fontsize=9, color=C["text"])
ax.set_xticks(x, [f"{a}\n{b}" for a, b in order], fontsize=9)
ax.set_ylabel("Clips completed (%)"); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
ax.set_title("Generality vs specialization")
save(fig, OUT, "multi_vs_specialist")

# ---------------------------------------------------------------- 5. learning curves per family
pr = pd.read_csv("runs/multi_1118_0043/progress.csv")
hcols = [c for c in pr.columns if c.startswith("human_") and c.endswith("fall_rate")]
qcols = [c for c in pr.columns if c.startswith("quad_") and c.endswith("fall_rate")]
spp = pd.read_csv("runs/spec_human_00_1118_0043/progress.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(pr.steps / 1e6, pr[hcols].mean(1), color=C[0], lw=2, label="shared policy: humanoids")
ax.plot(pr.steps / 1e6, pr[qcols].mean(1), color=C[2], lw=2, label="shared policy: quadrupeds")
fr = [c for c in spp.columns if "fall" in c][0]
stc = "steps" if "steps" in spp.columns else "step"
ax.plot(spp[stc] / 1e6, spp[fr], color=C[1], lw=2, label="humanoid specialist")
ax.set_xlabel("Training steps (millions)"); ax.set_ylabel("Fall rate (share of episodes)")
ax.legend(frameon=False); ax.set_title("Training curves")
save(fig, OUT, "learning_curves")
M["curves_final"] = dict(h=float(pr[hcols].mean(1).iloc[-1]), q=float(pr[qcols].mean(1).iloc[-1]), spec=float(spp[fr].iloc[-1]))

json.dump(M, open(os.path.join(OUT, "metrics_existing.json"), "w"), indent=1, default=float)
print(json.dumps(M, indent=1, default=float))
