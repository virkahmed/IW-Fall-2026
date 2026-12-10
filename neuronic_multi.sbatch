#!/bin/bash
# Overnight: one shared policy for all training bodies, then the test on seen and unseen bodies.
#   sbatch neuronic_multi.sbatch                 (needs data/bodies from make_bodies.py)
#   STEPS=2e8 sbatch neuronic_multi.sbatch
#SBATCH --job-name=track-multi
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/multi_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl
[ -f data/bodies/bodies.json ] || { echo "run make_bodies.py first (see README)"; exit 1; }
RUN=multi_$(date +%m%d_%H%M)
nvidia-smi --query-gpu=name --format=csv,noheader
python train_multi.py --bodies data/bodies --run-name "$RUN" --steps ${STEPS:-3e8}
JAX_PLATFORMS=cpu python eval_multi.py "runs/$RUN/params_latest.pkl" --n 40 --videos 1
