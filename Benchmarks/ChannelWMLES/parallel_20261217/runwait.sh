set -eu
cd main
for name in old same full edge;do
 exe=../$name; config=../same.inputs
 if [ "$name" = full ];then exe=../full/exaflow;fi
 if [ "$name" = edge ];then config=../center.inputs;fi
 mpirun -np 2 env LD_PRELOAD="$PWD/../waits.so" "$exe" --config "$config" > "../$name.wait" 2>&1
 grep '^WAITS' "../$name.wait"
done
