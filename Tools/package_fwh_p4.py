"""Build the stationary sampling companion from a matching runtime installation."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def package(runtime, output):
    examples = runtime / "share/exaflow"
    files = {"README.md": ROOT / "Docs/FWH-P4.md"}
    for tool in ("replay.py", "repair.py", "subfiles.py"):
        files[tool] = ROOT / "Postprocess/FWH" / tool
    for case in ("Single", "Dual", "Mixed"):
        single = case == "Single"
        base = examples / ("FixedSTL" if single else "Assembly")
        files[f"{case}/run.inputs"] = ROOT / "Examples/FWH" / (case + ".inputs")
        geometry = ["body.stl", "layout.txt"] if single else ["lower.stl", "upper.stl"]
        for name in ["preprocess.inputs", *geometry]:
            files[f"{case}/{name}"] = base / name
    for src in files.values():
        if not src.is_file():
            raise FileNotFoundError(src)
    # Reserve a new directory. Never merge with a previously run example.
    output.mkdir()
    try:
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp)
            hashes = []
            for name, src in sorted(files.items()):
                dst = stage / name
                dst.parent.mkdir(exist_ok=True)
                shutil.copyfile(src, dst)
                hashes.append(
                    f"{hashlib.sha256(dst.read_bytes()).hexdigest()}  {name}\n"
                )
            (stage / "SHA256SUMS").write_text("".join(hashes), encoding="utf-8")
            for item in list(stage.iterdir()):
                item.rename(output / item.name)
    except BaseException:
        shutil.rmtree(output)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.runtime, args.output)
