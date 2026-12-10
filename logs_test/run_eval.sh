#!/bin/bash
# usage: run_eval.sh tag1:body,body tag2:body,body ...   (parallel, one process per tag)
cd "$(dirname "$0")/.."
export MUJOCO_GL=disable JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for spec in "$@"; do
  tag=${spec%%:*}; bodies=${spec#*:}
  python3 eval_multi.py runs/multi_1118_0043/params_latest.pkl --bodies data/bodies_test --n 0 --videos 0 \
      --tag $tag --only ${bodies//,/ } > logs_test/eval_$tag.log 2>&1 &
done
wait
