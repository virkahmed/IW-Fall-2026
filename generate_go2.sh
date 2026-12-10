#!/bin/bash
# Generate quadruped motions for the Unitree Go2 skeleton with UniMate.
# Run from the UniMate repo (~/UniMate) in its conda env:   bash /path/to/rl_tracking/generate_go2.sh [repetitions]
# Start with 1 repetition to see how long it takes; 8 gives 240 clips of 2 seconds.
set -euo pipefail
REPS=${1:-1}
EXP=outputs/unimate_uniml3d_f60_v3
if [ ! -f $EXP/checkpoints/checkpoint_step_150000.pt ]; then
  hf download Linzhan/UniMate --repo-type model --local-dir outputs \
    --include "unimate_uniml3d_f60_v3/*.json" --include "unimate_uniml3d_f60_v3/*.npy" \
    --include "unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt"
fi
python -m unimate.inference.sample --exp_dir $EXP --asset assets/examples/unitree_go2 \
  --num_repetitions "$REPS" --only_save_motion --output_dir outputs/samples/go2 --prompt \
  "An object walks forward." "An object walks forward slowly." "An object trots forward." \
  "An object walks backward." "An object walks in place." "An object trots in place." \
  "An object turns left." "An object turns right." "An object walks forward and turns left." \
  "An object walks forward and turns right." "An object stands still." "An object stands and looks around." \
  "An object shifts its weight from side to side." "An object lowers its body and stands back up." \
  "An object crouches down." "An object stretches forward." "An object sits down." \
  "An object lies down." "An object stands up." "An object shakes its body." \
  "An object nods its head." "An object lifts its front right leg." "An object lifts its front left leg." \
  "An object paws at the ground." "An object steps sideways to the left." "An object steps sideways to the right." \
  "An object sniffs the ground." "An object rears up on its hind legs." "An object hops in place." \
  "An object runs forward."
python "$(dirname "$0")/samples_to_clips.py" --samples outputs/samples/go2 --asset assets/examples/unitree_go2 --out dataset/features/go2_gen
