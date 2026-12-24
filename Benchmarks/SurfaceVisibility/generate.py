"""Generate one VS3 baseline, VS4.0 profile or VS4.3 bitmap outside the checkout."""

import argparse
import hashlib
from pathlib import Path

import bitmap_vs
import profile_vs

ROOT = Path(__file__).resolve().parents[2]
VS3 = "48b3c1df018ded097863a1f6afe72ac5c22e5e4bf3ab2e5029bba1acc2fff05c"


def sources(name):
    source = (ROOT / "Source/Sampling/SurfaceSupport.cpp").read_text()
    if hashlib.sha256(source.encode()).hexdigest() != VS3:
        raise ValueError("Review VS3 source and all generator anchors before rebasing")
    if name == "profile":
        entry = (ROOT / "Source/Preprocess/preprocess.cpp").read_text()
        return {
            "SurfaceSupport.cpp": profile_vs.transform(source),
            "preprocess.cpp": profile_vs.time_write(entry),
        }
    if name == "list":
        source = bitmap_vs.transform(source)
    elif name != "base":
        raise ValueError(f"unknown trial {name}")
    return {"SurfaceSupport.cpp": source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("base", "profile", "list"))
    parser.add_argument("out", type=Path, help="new directory outside the checkout")
    args = parser.parse_args()
    directory = args.out.resolve()
    if ROOT in directory.parents or ROOT == directory:
        parser.error("select an output directory outside the checkout")
    files = sources(args.name)
    directory.mkdir()
    for name, text in files.items():
        with (directory / name).open("x") as f:
            f.write(text)


if __name__ == "__main__":
    main()
