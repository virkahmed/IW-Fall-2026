#!/bin/bash
# Fine-tune a trained policy on the full-length (uncut) Mixamo clips, then test on long held-out clips.
#   RESUME=runs/data_only_1104/params_latest.pkl sbatch neuronic_long.sbatch
# Extra training settings via SETTINGS, e.g. SETTINGS="--gamma 0.99 --fall-penalty 10" (default: none,
# i.e. the original settings, which beat the new ones in the 11/04 sweep).
# Needs data/refs_long_feasible.npz (import_clips.py + feasibility.py, see README).
#SBATCH --job-name=track-long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/long_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl
RESUME=${RESUME:-runs/data_only_1104/params_latest.pkl}
SETTINGS=${SETTINGS:-}
RUN=long_$(date +%m%d_%H%M)
nvidia-smi --query-gpu=name --format=csv,noheader
python train.py --run-name "$RUN" --refs data/refs_long_feasible.npz --resume "$RESUME" \
    --steps ${STEPS:-2e8} $SETTINGS
python eval.py "runs/$RUN/params_latest.pkl" --refs data/refs_long_feasible.npz --videos 6
