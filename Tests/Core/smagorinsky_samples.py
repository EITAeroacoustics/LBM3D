"""Feed the independent single-cell fixtures to the CUDA contract on stdin."""

from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Reviews"))
from test_turbulence_reference import cells  # noqa: E402


def main(binary):
    samples = list(cells())
    rows = [str(len(samples))]
    for sample in samples:
        values = [
            sample["tau0"],
            sample["cs"],
            sample["tau"],
            *sample["impulse"],
            *sample["incoming"],
        ]
        rows.append(" ".join(map(str, values)))
    subprocess.run(
        [str(Path(binary).resolve(strict=True)), "amrex.the_arena_init_size=0"],
        input="\n".join(rows) + "\n",
        text=True,
        check=True,
        timeout=120,
    )


if __name__ == "__main__":
    main(sys.argv[1])
