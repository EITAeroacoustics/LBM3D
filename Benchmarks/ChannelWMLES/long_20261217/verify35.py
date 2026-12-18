"""Require documented, separate old same-cell production origins, never mirror-study states."""

import json
import sys
from pathlib import Path
from channel_high_re_repeat import initial, ROOT
from channel_parallel import digest

source = Path("../v32")
frozen = json.loads((ROOT / "installed_restart.json").read_text())
result = dict(initial=initial(source))
for name in ("long", "reverse"):
    folder = source / name
    if (folder / "pre.inputs").read_bytes() != (
        ROOT / name / "pre.inputs"
    ).read_bytes():
        raise ValueError(name)
    state = digest(folder, 1225000)
    if state != frozen[name]["initial"]:
        raise ValueError((name, state))
    if len(sys.argv) > 1:
        new = Path(name)
        if digest(new, 1225000) != state:
            raise ValueError("changed AA")
        before = (folder / "state_1225000/Header").read_text()
        after = (new / "state_1225000/Header").read_text()
        if (
            before.replace(
                " layer=4 static", " layer=4 reflection=shifted_centered_v1 static"
            )
            != after
        ):
            raise ValueError("identity")
    result[name] = state
print(json.dumps(result, indent=2))
