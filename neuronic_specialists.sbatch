#!/bin/bash
# Baselines for the shared policy: one separate policy per body, same step budget.
#   sbatch neuronic_specialists.sbatch           (task 0 = the original humanoid, 1 = the Go2)
#SBATCH --job-name=track-spec
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/spec_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl
BODIES=(human_00 quad_00)
B=${BODIES[$SLURM_ARRAY_TASK_ID]}
RUN=spec_${B}_$(date +%m%d_%H%M)
nvidia-smi --query-gpu=name --format=csv,noheader
python train.py --run-name "$RUN" --body data/bodies/$B --steps ${STEPS:-3e8}
python eval.py "runs/$RUN/params_latest.pkl" --body data/bodies/$B --conditions nominal pushes --videos 2
