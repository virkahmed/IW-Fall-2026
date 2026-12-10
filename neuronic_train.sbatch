#!/bin/bash
# Overnight tracking-policy training on Neuronic.   Submit with:  sbatch neuronic_train.sbatch
# Check it:  squeue -u $USER        Watch it:  tail -f logs/train_<jobid>.out
#SBATCH --job-name=unimate-track
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/train_%j.out
## If Neuronic needs a partition or account (see `sinfo -s` and
## `sacctmgr show assoc user=$USER format=account,partition`), uncomment and fill in:
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"     # env created by setup_neuronic.sh

nvidia-smi --query-gpu=name,memory.total --format=csv
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export MUJOCO_GL=egl

RUN=${RUN:-overnight_$(date +%m%d_%H%M)}
python train.py --run-name "$RUN" --steps ${STEPS:-4e8} --num-envs ${NUM_ENVS:-4096}

# test the final policy right away: CPU MuJoCo, 171 held-out clips x 6 conditions, 6 videos
python eval.py "runs/$RUN/params_latest.pkl" --videos 6
