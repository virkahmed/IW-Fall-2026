#!/bin/bash
# Generate Go2 quadruped motion with UniMate (30 text prompts x REPS), convert it for rl_tracking.
#   sbatch neuronic_go2.sbatch            (REPS=8 -> 240 clips of 2 s; first run also installs the env, ~20 min)
#   REPS=1 sbatch neuronic_go2.sbatch     (quick look)
# Output: ~/UniMate/dataset/features/go2_gen  -> then:  python make_bodies.py --zoo --go2-clips ~/UniMate/dataset/features/go2_gen
#SBATCH --job-name=unimate-go2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --output=logs/go2_%j.out

set -euo pipefail
RL=$SLURM_SUBMIT_DIR
UNIMATE_DIR=${UNIMATE_DIR:-$HOME/UniMate}
UNIMATE_ENV=${UNIMATE_ENV:-$HOME/envs/unimate}
[ -x "$UNIMATE_ENV/bin/python" ] && "$UNIMATE_ENV/bin/python" -c "import torch, tyro, torch_geometric" 2>/dev/null \
    || bash "$RL/setup_unimate_neuronic.sh"
export PATH="$UNIMATE_ENV/bin:$PATH"
cd "$UNIMATE_DIR"
nvidia-smi --query-gpu=name --format=csv,noheader
time bash "$RL/generate_go2.sh" "${REPS:-8}"
ls dataset/features/go2_gen/motions | wc -l
