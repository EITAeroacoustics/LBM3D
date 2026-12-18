set -eu
cd balanced
for name in same edge;do
 exe=../$name; config=../same.inputs
 if [ "$name" = full ];then exe=../full/exaflow;fi
 if [ "$name" = edge ];then config=../center.inputs;fi
 mpirun -np 2 env LD_PRELOAD="$PWD/../waits.so" "$exe" --config "$config" > "../balanced-$name.wait" 2>&1
 grep '^WAITS' "../balanced-$name.wait"
done
