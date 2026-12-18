"""Check the complete even AA state against the frozen production source."""

from pathlib import Path
import json
import channel_reuse as reuse

old = Path("mature_1200000")
new = Path("seed_1200000")
ref = json.loads(
    (Path(reuse.__file__).parent / "v31_holdout_20261216/run.json").read_text()
)["final"]
a = reuse.archive(old, 1200000, 48)
b = reuse.archive(new, 1200000, 48)
token = " reflection=shifted_centered_v1"
if (
    a != ref
    or b["sha256"] != a["sha256"]
    or (new / "Header").read_text()
    != (old / "Header")
    .read_text()
    .replace(" layer=7 static", " layer=7" + token + " static")
):
    raise ValueError((a, b, ref))
print(json.dumps(dict(source=a, seed=b), indent=2))
