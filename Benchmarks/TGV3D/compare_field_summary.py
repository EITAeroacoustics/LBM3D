"""Compare compact final-field statistics without writing full fields."""

import hashlib
import math
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Optional


CONFIGS = {
    1: ("0", []),
    2: ("0,2", ["mpirun", "--map-by", "ppr:1:numa", "--bind-to", "numa", "-np", "2"]),
    4: ("0,1,2,3", ["mpirun", "--map-by", "ppr:2:numa", "--bind-to", "numa", "-np", "4"]),
}
SUMMARY = re.compile(r"^FIELD_SUMMARY lev=(\d+) comp=(\d+) "
                     r"sum=(\S+) norm2=(\S+) min=(\S+) max=(\S+) "
                     r"hash0=(\d+) hash1=(\d+)$", re.M)
HALO_SEND = re.compile(r"LBM_HALO_EXCHANGE active=1 .*?"
                       r"rank0_send_values=(\d+)/(\d+)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def max_numeric_difference(baseline: dict, optimized: dict) -> float:
    if baseline.keys() != optimized.keys():
        return math.inf
    differences = [abs(float(baseline[key][i]) - float(optimized[key][i]))
                   for key in baseline for i in range(4)]
    return max(differences) if all(math.isfinite(value) for value in differences) else math.inf


def run(binary: Path, inputs: Path, root: Path, ranks: int,
        mpirun: str, mpi_options: str, rank_wrapper: Optional[Path],
        input_options: list[str], expected_fields: int, steps: int) -> dict:
    visible, launcher = CONFIGS[ranks]
    root.mkdir(parents=True, exist_ok=True)
    log = root / "run.log"
    mpi_launcher = ([mpirun, *shlex.split(mpi_options), *launcher[1:]]
                    if launcher else [])
    application = [str(binary), str(inputs), *input_options,
                   f"max_step={steps}"]
    if launcher and rank_wrapper:
        application = ["python3", str(rank_wrapper), *application]
    command = [*mpi_launcher, *application]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible
    if rank_wrapper:
        env["LBM_GPU_MAP"] = visible
    with log.open("w") as output:
        result = subprocess.run(command, cwd=root, env=env, stdout=output,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"run failed ({result.returncode}): {log}")
    full_fields = sorted(str(path.relative_to(root)) for path in root.iterdir()
                         if path.name.startswith(("plt", "chk")))
    if full_fields:
        raise RuntimeError(f"unexpected full-field output in {root}: {full_fields}")
    log_text = log.read_text(errors="replace")
    summaries = {f"{lev}:{comp}": [total, norm, minimum, maximum,
                                   hash0, hash1]
                 for lev, comp, total, norm, minimum, maximum, hash0, hash1
                 in SUMMARY.findall(log_text)}
    if len(summaries) != expected_fields:
        raise RuntimeError(f"expected {expected_fields} final-field summaries, "
                           f"got {len(summaries)}: {log}")
    for field, values in summaries.items():
        if not all(math.isfinite(float(value)) for value in values[:4]):
            raise RuntimeError(f"non-finite final-field summary {field}: {log}")
    halo_send = HALO_SEND.search(log_text)
    return {"command": command, "visible_devices": visible,
            "full_field_outputs": full_fields,
            "log": str(log.resolve()), "log_sha256": sha256(log),
            "halo_exchange_active": halo_send is not None,
            "rank0_halo_send_values": int(halo_send.group(1)) if halo_send else None,
            "fields": summaries}
