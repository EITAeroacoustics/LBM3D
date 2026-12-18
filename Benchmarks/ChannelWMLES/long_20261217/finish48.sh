set -eu
name=$1
start=$2
python3 assess.py "$name" 48 "$start"
python3 - "$name" "$start" <<'PY'
import json,sys
from pathlib import Path
from channel_reuse import archive
name=sys.argv[1]
step=(int(sys.argv[2])+10)*12000
d=archive(Path(f"h48_{step}"),step,48)
Path(name+"_state.json").write_text(json.dumps(d,indent=2)+"\n")
flags=json.load(open(name+".json"))["flags"]
if flags:raise ValueError(flags)
PY
shift 2
python3 assess.py "through${name#h}" 48 110 ../w21h/formal "$@"
python3 confidence.py "through${name#h}" 48 ../w21h/formal "$@"
