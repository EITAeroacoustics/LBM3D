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
  name=$law-$d
  mkdir "$name";cd "$name"
  cat > run.inputs <<EOF
package.directory = $ROOT/d$d/package
fluid.kinematic_viscosity = 1.2e-05
turbulence.model = smagorinsky
turbulence.cs = 0.16
wall.model = eb_wmles
wall.law = $law
run.max_steps = $((d*125/2))
log.metrics_interval_steps = 1
loads.interval_steps = 1
log.wall_interval_steps = $((d*5/4))
wall.output = wall
log.open_mass_balance = 1
log.progress_interval_steps = $((d*5/4))
probe.groups = cuts
probe.cuts.points_file = ../d$d.csv
probe.cuts.output_file = cuts.csv
probe.cuts.fields = density velocity_x velocity_y velocity_z
probe.cuts.interval_steps = $((d*5/8))
checkpoint.prefix = state
EOF
  date > timing
  "$ROOT/gpu/exaflow" --config run.inputs > run.log 2>&1 </dev/null || { tail -18 run.log;exit 1; }
  date >>timing
  grep -E '^# completed' run.log
  cd ..
done
