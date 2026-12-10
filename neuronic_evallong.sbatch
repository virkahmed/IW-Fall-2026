#!/bin/bash
# Test the policy trained on SHORT clips (data_only) on the LONG feasible clips, on CPU (no GPU needed).
# Compare with the policy fine-tuned on long clips (its own eval, made at the end of neuronic_long.sbatch).
#   sbatch neuronic_evallong.sbatch
#   PARAMS=runs/<other run>/params_latest.pkl sbatch neuronic_evallong.sbatch
#SBATCH --job-name=eval-long
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=logs/evallong_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH" JAX_PLATFORMS=cpu MUJOCO_GL=egl
PARAMS=${PARAMS:-runs/data_only_1104/params_latest.pkl}
python eval.py "$PARAMS" --refs data/refs_long_feasible.npz --conditions nominal pushes --videos 3 \
    --out "$(dirname "$PARAMS")/eval_longclips"
