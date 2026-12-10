#!/bin/bash
# One-time setup on Neuronic. Run it INSIDE an allocation, not on the login node:
#   salloc --gres=gpu:1 -c 4 --mem=16G -t 0:45:00 srun --pty $SHELL -l
#   bash setup_neuronic.sh
# The Python env needs ~5 GB. Default: ~/envs/rl_tracking. If your home quota is too small
# (check with: df -h ~), point it at project space:  ENV_DIR=/n/fs/<group>/<you>/envs/rl bash setup_neuronic.sh
# (Don't use /scratch: it's local to one node and gets purged.)
set -euo pipefail
cd "$(dirname "$0")"
ENV_DIR=${ENV_DIR:-$HOME/envs/rl_tracking}
mkdir -p "$(dirname "$ENV_DIR")"

# JAX 0.12 needs Python >= 3.11 (your UniMate conda env is 3.10, so this is a separate env)
if command -v conda >/dev/null 2>&1; then
    conda create -y -p "$ENV_DIR" python=3.12
    PYBIN="$ENV_DIR/bin/python"
else
    MF=$(dirname "$ENV_DIR")/miniforge3
    if [ ! -x "$MF/bin/python3" ]; then
        curl -fsSL -o /tmp/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
        bash /tmp/mf.sh -b -p "$MF"
    fi
    "$MF/bin/conda" create -y -p "$ENV_DIR" python=3.12
    PYBIN="$ENV_DIR/bin/python"
fi
echo "$ENV_DIR" > .env_path          # neuronic_train.sbatch reads this
"$PYBIN" -m pip install --upgrade pip
"$PYBIN" -m pip install -r requirements.txt
"$PYBIN" -m pip install "jax[cuda12]==0.12.0.1"

"$PYBIN" - <<'EOF'
import jax
print("JAX devices:", jax.devices())
assert any(d.platform == "gpu" for d in jax.devices()), "No GPU visible to JAX: are you inside a GPU allocation?"
EOF

# build the simulated character + reference dataset (needs data/mixamo_qpos_raw.npz, ~30 s)
[ -f data/refs.npz ] || "$PYBIN" build_model.py
mkdir -p logs
echo
echo "Setup OK. Activate with:  export PATH=$ENV_DIR/bin:\$PATH"
echo "2-5 minute check:         python train.py --smoke"
echo "Then leave the allocation (exit) and:  sbatch neuronic_train.sbatch"
