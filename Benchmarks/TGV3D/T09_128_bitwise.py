"""Compare packaged 128^3 AA storage with the frozen field SHA-256."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from T11_mpi_bitwise import run


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference_tgv128_bits_20261130.json"
INPUT = HERE / "inputs_dns_re1600_128"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="lbm3d_solver_contract")
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--preprocess", type=Path, required=True, help="lbm3d_preprocess_contract")
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    preprocess = args.preprocess.resolve(strict=True)
    reference = json.loads(REFERENCE.read_text())
    if sha256(INPUT) != reference["input_sha256"]:
        raise ValueError("128^3 input differs from the accepted baseline")
    args.run_root.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="lbm3d-bits-") as temporary:
        package = Path(temporary) / "case"
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        env.pop("LBM_GPU_MAP", None)
        with (args.run_root / "preprocess.log").open("w") as output:
            subprocess.run(
                [
                    str(preprocess),
                    str(INPUT),
                    "case.kind=tgv",
                    f"package.path={package}",
                ],
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )
        result, _ = run(
            binary,
            args.run_root,
            reference["final_step"],
            1,
            None,
            package,
        )
    passed = (
        result["bytes"] == reference["expected_bytes"]
        and result["sha256"] == reference["sha256"]
    )
    report = {
        "status": "passed" if passed else "failed",
        "solver_sha256": sha256(binary),
        "preprocess_sha256": sha256(preprocess),
        "reference_sha256": sha256(REFERENCE),
        "expected_distribution_sha256": reference["sha256"],
        "run": result,
    }
    (args.run_root / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['status']}: {args.run_root / 'result.json'}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
