"""Charts + tables for a shared-policy run (train_multi.py + eval_multi.py), optionally vs specialists.

  python summarize_multi.py runs/multi_1118_0050                                   # newest eval in that run
  python summarize_multi.py runs/multi_1118_0050 --spec runs/spec_human_00_* runs/spec_quad_00_*

Writes <run>/summary/: learning.png, tests.png, bodies.png, summary.md
"""
import argparse, csv, glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
KINDS = ["trained body", "new proportions", "new skeleton type"]
KIND_LABEL = {"trained body": "trained bodies\n(unseen clips)", "new proportions": "unseen\nproportions",
              "new skeleton type": "unseen\nskeleton types"}


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def read(path):
    return list(csv.DictReader(open(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--eval", default=None, help="eval folder (default: newest eval_step* in the run)")
    ap.add_argument("--spec", nargs="*", default=[], help="specialist run folders (train.py + eval.py)")
    args = ap.parse_args()
    out = os.path.join(args.run, "summary")
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(args.run, "config.json")))
    man = json.load(open(os.path.join(HERE, cfg["bodies"], "bodies.json")))
    topo = {n: v["topology"] for n, v in man["info"].items()}
    md = [f"# Shared policy: {os.path.basename(args.run.rstrip('/'))}\n"]

    # ---- learning curve: falls per episode, one line per skeleton type
    prog = read(os.path.join(args.run, "progress.csv"))
    steps = np.array([float(r["steps"]) for r in prog]) / 1e6
    bodies = [c[:-len("_fall_rate")] for c in prog[0] if c.endswith("_fall_rate")]
    types = list(dict.fromkeys(topo[b] for b in bodies))
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURF)
    style(ax)
    ends = []
    for i, t in enumerate(types[:8]):
        cols = [f"{b}_fall_rate" for b in bodies if topo[b] == t]
        y = np.array([[float(r[c]) for c in cols] for r in prog]).mean(1)
        k = max(1, len(y) // 40)
        ys = np.convolve(y, np.ones(k) / k, mode="valid")
        xs = steps[k - 1:]
        ax.plot(xs, ys, color=SERIES[i], lw=2, label=t)
        ends.append([xs[-1], ys[-1], t, SERIES[i]])
    ends.sort(key=lambda e: e[1])                    # spread the end labels so they don't overlap
    gap = 0.035 * max(ax.get_ylim()[1], 0.1)
    for j in range(1, len(ends)):
        ends[j][1] = max(ends[j][1], ends[j - 1][1] + gap)
    for x, y, t, c in ends:
        ax.annotate(t, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, steps[-1] * 1.18)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("training steps (millions)", color=INK2)
    ax.set_ylabel("falls per episode (lower is better)", color=INK2)
    ax.set_title("Falls during training, by skeleton type", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "learning.png"), dpi=160)
    plt.close(fig)
    last = prog[-1]
    md += [f"Trained {float(last['steps']) / 1e6:.0f}M steps in {float(last['minutes']) / 60:.1f} h "
           f"({last['steps_per_s']} steps/s). Final falls per episode {last['fall_rate']}, "
           f"mean joint error {last['err']} x body size.\n", "![learning](learning.png)\n"]

    # ---- tests
    ev = args.eval or (sorted(glob.glob(os.path.join(args.run, "eval_step*")), key=lambda p: int(p.split("eval_step")[1]))[-1:] or [None])[0]
    if ev and os.path.exists(os.path.join(ev, "results.csv")):
        rows = read(os.path.join(ev, "results.csv"))
        for r in rows:
            for k in ("success", "survival", "err", "base_success", "base_survival"):
                r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan
        kinds = [k for k in KINDS if any(r["test"] == k for r in rows)]
        pol = [np.mean([r["success"] for r in rows if r["test"] == k]) * 100 for k in kinds]
        base = [np.nanmean([r["base_success"] for r in rows if r["test"] == k]) * 100 for k in kinds]
        fig, ax = plt.subplots(figsize=(7, 4), facecolor=SURF)
        style(ax)
        x, w = np.arange(len(kinds)), 0.36
        for off, vals, lab, c in ((-w / 2 - 0.01, pol, "shared policy", SERIES[0]), (w / 2 + 0.01, base, "motors only (no learning)", SERIES[1])):
            ax.bar(x + off, vals, w, color=c, label=lab)
            for xi, v in zip(x + off, vals):
                ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x, [KIND_LABEL[k] for k in kinds])
        ax.set_ylim(0, 105)
        ax.set_ylabel("clips finished without falling", color=INK2)
        ax.set_title("One policy, tested on bodies and motions it never trained on", loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "tests.png"), dpi=160)
        plt.close(fig)

        # per body
        rows_s = sorted(rows, key=lambda r: (KINDS.index(r["test"]), r["topology"], r["body"]))
        fig, ax = plt.subplots(figsize=(8, 0.32 * len(rows_s) + 1.2), facecolor=SURF)
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.grid(axis="y", visible=False)
        y = np.arange(len(rows_s))[::-1]
        ax.barh(y + 0.19, [r["success"] * 100 for r in rows_s], 0.36, color=SERIES[0], label="shared policy")
        ax.barh(y - 0.19, [r["base_success"] * 100 for r in rows_s], 0.36, color=SERIES[1], label="motors only")
        ax.set_yticks(y, [f"{r['body']}  ({r['test']})" for r in rows_s], fontsize=8)
        ax.set_xlim(0, 100)
        ax.set_xlabel("clips finished without falling (%)", color=INK2)
        ax.set_title("Per body", loc="left", color=INK, fontsize=11)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "bodies.png"), dpi=160)
        plt.close(fig)

        md += ["## Tests (CPU MuJoCo, a different simulator from training)\n", "![tests](tests.png)\n",
               "| test | bodies | shared policy | motors only |", "|---|---|---|---|"]
        for k, p, b in zip(kinds, pol, base):
            md.append(f"| {k} | {sum(r['test'] == k for r in rows)} | {p:.0f}% | {b:.0f}% |")
        md += ["", "![per body](bodies.png)\n", "| body | type | test | clips | policy success | survival | error (x size) | motors only |",
               "|---|---|---|---|---|---|---|---|"]
        for r in rows_s:
            md.append(f"| {r['body']} | {r['topology']} | {r['test']} | {r['clips']} | {r['success'] * 100:.0f}% | "
                      f"{r['survival'] * 100:.0f}% | {r['err']:.3f} | {r['base_success'] * 100:.0f}% |")
        md.append("")

        # ---- vs specialists
        if args.spec:
            md += ["## Shared policy vs one policy per body (same step budget)\n",
                   "| body | specialist success | shared policy success |", "|---|---|---|"]
            for sp in args.spec:
                b = next((n for n in topo if f"spec_{n}_" in os.path.basename(sp.rstrip("/"))), None)
                evs = sorted(glob.glob(os.path.join(sp, "eval_step*", "results.csv")))
                if not b or not evs:
                    continue
                srows = [r for r in read(evs[-1]) if r["condition"] == "nominal"]
                s_succ = np.mean([r["success"] == "True" for r in srows]) * 100
                mine = next((r for r in rows if r["body"] == b), None)
                md.append(f"| {b} | {s_succ:.0f}% ({len(srows)} clips) | " + (f"{mine['success'] * 100:.0f}% ({mine['clips']} clips) |" if mine else "- |"))
            md.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))
    print(f"\n-> {out}/")


if __name__ == "__main__":
    main()
