#!/usr/bin/env bash
set -euo pipefail
[[ "$1" != *,* && -n "$1" && ( "$2" == spalding || "$2" == pge ) ]] || exit 2
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && ",$CUDA_VISIBLE_DEVICES," != *",$1,"* ]]; then
    echo "Requested GPU outside allocation" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=$1 LBM_GPU_MAP=$1
law=$2
for d in 48 72 96; do
  rate=$((d*5/4))
  prior="$L/$law-$d/state_$((rate*50))"
  test -s "$prior/Complete"
  mkdir "$law-$d-more";cd "$law-$d-more"
  sed -e "s/run.max_steps = .*/run.max_steps = $((75*rate))/" -e "s/log.wall_interval_steps = .*/log.wall_interval_steps = $((rate/6))/" -e "s/probe.cuts.interval_steps = .*/probe.cuts.interval_steps = $((rate/10))/" -e 's/probe.cuts\./probe.dense./g' -e 's/probe.groups = cuts/probe.groups = dense/' "../$law-$d/run.inputs" > run.inputs
  echo "restart.path = $prior" >> run.inputs
  date > timing
  "$ROOT/gpu/exaflow" --config run.inputs > run.log 2>&1 </dev/null || { tail -18 run.log;exit 1; }
  date >>timing
  grep -E '^# completed' run.log
  cd ..
done
