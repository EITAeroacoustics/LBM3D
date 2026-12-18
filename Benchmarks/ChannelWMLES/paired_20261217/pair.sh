set -eu
begin=$1
end=$((begin+10))
exe=$PWD/../w21c/install/bin/exaflow
run_one() {
    (
    cd "$1"
    export CUDA_VISIBLE_DEVICES=$2
    sed -e "s/^restart.path.*/restart.path = state_$((begin*8750))/" \
        -e "s/^run.max_steps.*/run.max_steps = $((end*8750))/" \
        -e '/^wall.model/a wall.reflection = shifted_centered' export.inputs >"t$end.inputs"
    cat >>"t$end.inputs" <<EOF
plane.output_file = low$end.h5
plane.axis = y
plane.cell_index = 3
plane2.output_file = high$end.h5
plane2.axis = y
plane2.cell_index = 66
series.interval_steps = 17500
EOF
    python3 ../watch.py "$exe" "t$end"
    )
}
run_one long 3 &
first=$!
run_one reverse 2 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
test "$status" = 0
for name in long reverse; do
    python3 assess.py "$name/t$end" 35 "$begin"
    python3 tabulate_runs.py "$name/t$end"
done
