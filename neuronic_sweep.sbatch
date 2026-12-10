#!/bin/bash
# Three training variants at once, one GPU each:   sbatch neuronic_sweep.sbatch
# Check:  squeue -u $USER        Logs:  logs/sweep_<jobid>_<0|1|2>.out
#
#   0 finetune   from the 400M checkpoint, feasible clips, new reward/termination   150M steps (~3.5 h)
#   1 data_only  from the 400M checkpoint, feasible clips, OLD reward/termination   150M steps (~3.5 h)
#                (the ablation: does the cleaner data alone explain any gain?)
#   2 scratch    from zero, feasible clips, new reward/termination                  400M steps (~9 h)
#
# "new" = discount 0.99 (plans ~3 s ahead instead of ~1 s), fall penalty 10, fall threshold
# 0.3 m instead of 0.5 m, adaptive learning rate.
#SBATCH --job-name=track-sweep
#SBATCH --array=0-2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/sweep_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl
[ -f data/refs_feasible.npz ] || { echo "run feasibility.py first (see README)"; exit 1; }

BASE=runs/overnight_1027_0311/params_latest.pkl
NEW="--gamma 0.99 --fall-penalty 10 --term-dist 0.3 --adaptive-lr"
TAG=$(date +%m%d)
case $SLURM_ARRAY_TASK_ID in
  0) RUN=finetune_$TAG;  ARGS="--resume $BASE --steps 1.5e8 $NEW" ;;
  1) RUN=data_only_$TAG; ARGS="--resume $BASE --steps 1.5e8" ;;
  2) RUN=scratch_$TAG;   ARGS="--steps 4e8 $NEW" ;;
esac
nvidia-smi --query-gpu=name --format=csv,noheader
echo "run $RUN: $ARGS"
python train.py --run-name "$RUN" --refs data/refs_feasible.npz $ARGS

# test on the 144 feasible held-out clips (the same set the 400M policy scored 77.1% on), 6 videos
python eval.py "runs/$RUN/params_latest.pkl" --refs data/refs_feasible.npz --videos 6
