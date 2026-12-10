#!/bin/bash
# Train and test a tracking policy for one body built by build_skeleton.py.
#   BODY=data/go2 sbatch neuronic_body.sbatch            (default 200M steps)
#   BODY=data/go2 STEPS=1e8 sbatch neuronic_body.sbatch
# Trains on the feasible clips if <BODY>/refs_feasible.npz exists (python feasibility.py --body <BODY>).
#SBATCH --job-name=track-body
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/body_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$(cat .env_path)/bin:$PATH"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 MUJOCO_GL=egl
BODY=${BODY:?set BODY, e.g. BODY=data/go2}
REFS=$BODY/refs.npz; [ -f $BODY/refs_feasible.npz ] && REFS=$BODY/refs_feasible.npz
RUN=$(basename $BODY)_$(date +%m%d_%H%M)
nvidia-smi --query-gpu=name --format=csv,noheader
echo "body $BODY, clips $REFS, run $RUN"
python eval.py --pd-only --body $BODY --refs $REFS --videos 0          # motors-only baseline
python train.py --run-name "$RUN" --body $BODY --refs $REFS --steps ${STEPS:-2e8}
python eval.py "runs/$RUN/params_latest.pkl" --refs $REFS --videos 6
