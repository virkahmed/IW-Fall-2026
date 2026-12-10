#!/bin/bash
# One shared policy over 8 skeleton types (4 humanoid, 4 legged), tested on 3 skeleton types it never saw.
#   sbatch neuronic_zoo.sbatch                       (builds data/bodies_zoo first if it isn't there)
#   STEPS=1e8 sbatch neuronic_zoo.sbatch
#   RESUME=runs/zoo_<date>/params_latest.pkl sbatch neuronic_zoo.sbatch     (continue a run that hit the time limit)
#SBATCH --job-name=track-zoo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/zoo_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl
[ -f data/bodies_zoo/bodies.json ] || JAX_PLATFORMS=cpu python make_bodies.py --zoo
RUN=zoo_$(date +%m%d_%H%M)
nvidia-smi --query-gpu=name --format=csv,noheader
python train_multi.py --bodies data/bodies_zoo --run-name "$RUN" --steps ${STEPS:-2e8} ${RESUME:+--resume $RESUME}
JAX_PLATFORMS=cpu python eval_multi.py "runs/$RUN/params_latest.pkl" --n 30 --videos 1
