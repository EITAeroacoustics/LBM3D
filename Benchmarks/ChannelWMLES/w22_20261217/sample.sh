set -eu
export CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=1
name=$1
step=$2
base=../w21long
case "$name" in
h*) input=$base/h170.inputs; checkpoint=$base/h48_$step; low=6; high=89;;
*) base=$base/$name; input=$base/t280.inputs; checkpoint=$base/state_$step; low=3; high=66;;
esac
if test "$name" = h120; then checkpoint=$base/formal_1440000; fi
test -f "$checkpoint/Complete"
sed -e '/^checkpoint/d;/^plane/d;/^series/d' -e "s|^package.directory .*|package.directory = $base/channel|;s|^restart.path .*|restart.path = $checkpoint|;s/^run.max_steps .*/run.max_steps = $step/" "$input" > "$name.inputs"
for side in low high; do
  prefix=plane
  index=$low
  if test "$side" = high; then prefix=plane2; index=$high; fi
  echo "$prefix.output_file = $name$side.h5"
  echo "$prefix.axis = y"
  echo "$prefix.cell_index = $index"
done >> "$name.inputs"
echo 'series.interval_steps = 1' >> "$name.inputs"
../w21c/install/bin/exaflow --config "$name.inputs" > "$name.log" 2>&1
