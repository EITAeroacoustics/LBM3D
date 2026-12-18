from pathlib import Path
import json
import sys
from channel_parallel import digest

end = int(sys.argv[1])
for name in ("long", "reverse"):
    path = Path(name)
    state = digest(path, end * 8750)
    if state != json.loads((path / f"modes{end}.json").read_text())["state"]:
        raise ValueError(name)
    print(name, state)
