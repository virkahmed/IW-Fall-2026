# Robustness sweeps and tradeoff curves (2026-11-30)

Run from `code/rl_tracking/` (needs data/refs_long_feasible.npz, data/humanoid.xml, runs/*/params_*.pkl).

- `sweep.py` — dose-response robustness: success vs perturbation strength, one axis at a time, on the 144 held-out
  feasible clips truncated to their first 200 frames (CPU MuJoCo, same rollout as eval.py).
  Axes: friction, push (m/s kick), mass, motors (PD gain scale), delay (control steps), obsnoise (rad),
  delaycomp (delay + policy reads the reference `delay` frames ahead).
- `run_sweeps.sh`, `run_sweeps2.sh` — the exact sweeps run (5 policies + motors-only, 5 checkpoints of the first run).
- `analysis_existing.py` — figures from results that already existed (filter threshold curve, feasibility validation,
  speed vs length, shared vs specialist, learning curves, paired bootstrap/McNemar tests).
- `analysis_sweeps.py` — robustness curves, robustness profile heatmap, compute curve, breaking points.
- `results_csv.zip` → `results/sw_<policy>_<axis>.csv`, `results/ck_*.csv` — per-clip rows (policy, axis, level, clip, success, mpjpe_mm, survival).
- `figs/` — PNGs used in the talk, plus metrics_existing.json, metrics_sweeps.json, sweep_summary.csv, policy_table.csv, paired_tests.csv.

## Key numbers (144 clips, clean-data policy unless noted)
- Nominal 79.9% (first policy 75.0%, motors only 9.7%); MPJPE 74 mm.
- Friction: 50% at 0.4x, 24% at 0.3x. Mass: 75% even at 2x.
- Pushes: 73% at 0.5 m/s, 48% at 1.0, 18% at 1.5.
- Motors: 81% at 0.5x, 84% at 0.8x, 36% at 1.25x (stronger hurts).
- Delay: 1 frame (33 ms) -> 19%; look-ahead fix -> 28%; 2 frames -> 5%.
- Joint-sensor noise: 69% at 0.05 rad, 42% at 0.1 rad.
- Paired tests (per-clip McNemar): scratch-new-reward beats clean-data at motors x1.25 (+26 pts, p<1e-6) and friction x0.5
  (+11, p=0.009); clean-data's nominal lead over scratch is not significant (+7.6, p=0.07); clean-data vs first policy
  nominal +4.9 (p=0.25), but worse at motors x1.25 (-13.9, p=0.003) and delay 1 (-7.6, p=0.035).
- Compute (first policy checkpoints): nominal 44% @21M, 74% @105M, 75% @409M; 1 m/s pushes 21% -> 39% -> 48%.
- Note: sweep nominal numbers differ by 1-2 pts from the Nov 4 eval (81.2 / 77.1) because clips come from the
  re-imported long set truncated to 200 frames.
