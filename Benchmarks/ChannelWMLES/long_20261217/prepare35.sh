set -eu
python3 verify35.py >original.json
test -x exporter || python3 build35.py
for name in long reverse; do
    mkdir "$name"
    (
    cd "$name"
    ln -s "../../v32/$name/channel" channel
    ln -s "../../v32/$name/state_1225000" source_1225000
    sed 's/^restart.path.*/restart.path = source_1225000/' "../../v32/$name/t140.inputs" >export.inputs
    ../exporter --config export.inputs >export.log 2>&1
    grep '^LBM_CHECKPOINT path' export.log
    )
done
python3 verify35.py exported >verified.json
cmp original.json verified.json
