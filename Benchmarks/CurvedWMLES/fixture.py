"""Generate the original or matched sphere inputs for the V24 reflection control."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "RefinedSphere3D"))
from T33_sparse_sphere import (  # noqa: E402
    D48_BINARY_STL_SHA256,
    DEFAULT_LAYOUT,
    input_text,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--matched", type=int, choices=[48, 72, 96])
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True)
    layout = root / "layout.txt"
    shutil.copyfile(DEFAULT_LAYOUT, layout)
    inputs = input_text(root / "package", layout, 5)
    if sha256_file(root / "sphere.stl") != D48_BINARY_STL_SHA256:
        raise ValueError("D48 sphere geometry differs from the reference surface")
    if args.matched:
        d = args.matched
        template = Path(__file__).with_name("matched48.txt")
        lines = template.read_text(encoding="ascii").splitlines()
        for j in range(2, len(lines)):
            level, *bounds = map(int, lines[j].split())
            if len(bounds) != 6 or any(v * d % 48 for v in bounds):
                raise ValueError("Grid cannot preserve the physical patch footprint")
            lines[j] = " ".join(map(str, [level] + [v * d // 48 for v in bounds]))
        layout.write_text("\n".join(lines) + "\n", encoding="ascii")
        inputs = inputs.replace(
            "amr.n_cell = 192 96 96", f"amr.n_cell = {4 * d} {2 * d} {2 * d}"
        ).replace("amr.max_grid_size = 32", f"amr.max_grid_size = {32 * d // 48}")
    if args.slow:
        inputs = inputs.replace("sphere.ux = 0.1\n", "sphere.ux = 0.05\n").replace(
            "perturbation_amplitude = 0.01\n", "perturbation_amplitude = 0.005\n"
        )
    (root / "pre.inputs").write_text(inputs, encoding="utf-8")
    nu = (0.05 if args.slow else 0.1) * 12 / 250
    (root / "test.inputs").write_text(
        f"package.path = {root / 'package'}\nphysics.nu = {nu}\n"
        "test.smagorinsky_cs = 0.16\namrex.the_arena_init_size = 0\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
