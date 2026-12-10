#!/bin/bash
# One-time: a Python 3.10 env for running UniMate inference on Neuronic (separate from the JAX env).
# Run inside an allocation (neuronic_go2.sbatch calls this automatically if the env is missing).
# Needs ~8 GB in your home (check: df -h ~). Override:  UNIMATE_ENV=/n/fs/<group>/<you>/envs/unimate
set -euo pipefail
UNIMATE_DIR=${UNIMATE_DIR:-$HOME/UniMate}
UNIMATE_ENV=${UNIMATE_ENV:-$HOME/envs/unimate}
[ -f "$UNIMATE_DIR/requirements.txt" ] || { echo "copy the UniMate code to $UNIMATE_DIR first (see README)"; exit 1; }
if command -v conda >/dev/null 2>&1; then CONDA=conda
else
    MF=$HOME/envs/miniforge3
    [ -x "$MF/bin/conda" ] || { curl -fsSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh; bash /tmp/mf.sh -b -p "$MF"; }
    CONDA=$MF/bin/conda
fi
[ -x "$UNIMATE_ENV/bin/python" ] || $CONDA create -y -p "$UNIMATE_ENV" python=3.10
PY=$UNIMATE_ENV/bin/python
# everything UniMate lists except Blender (only needed for rendering/export, not for generating motion)
grep -v -E "^bpy|download.blender.org" "$UNIMATE_DIR/requirements.txt" > /tmp/unimate_req_$$.txt
$PY -m pip install --no-cache-dir "setuptools<81"
$PY -m pip install --no-cache-dir -r /tmp/unimate_req_$$.txt --no-build-isolation
$PY -c "import torch; print('torch', torch.__version__, 'GPU:', torch.cuda.is_available())"
echo "UniMate env OK: $UNIMATE_ENV"
