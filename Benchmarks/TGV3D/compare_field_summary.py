"""Compare compact final-field statistics without writing full fields."""

import hashlib
import math
import os
import re
import shlex
import subprocess
from pathlib import Path
from typing import Optional

if __package__:
    from .rank_gpu import selected_devices
else:
    from rank_gpu import selected_devices


SUMMARY_MARKER = re.compile(r"(?<!\S)FIELD_SUMMARY\b")
NUMBER = r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
SUMMARY = re.compile(
    r"FIELD_SUMMARY lev=([0-9]+) comp=([0-9]+) "
    rf"sum={NUMBER} norm2={NUMBER} min={NUMBER} max={NUMBER} "
    r"hash0=([0-9]{1,20}) hash1=([0-9]{1,20})"
)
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


def parse_summaries(log: Path, text: str, expected_fields: frozenset[str]) -> dict:
    """Validate every record before indexing so duplicates cannot mask failures."""
    summaries = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not SUMMARY_MARKER.search(line):
            continue
        match = SUMMARY.fullmatch(line)
        if not match:
            raise RuntimeError(f"malformed FIELD_SUMMARY at {log}:{number}")
        level, component, *values = match.groups()
        field = f"{level}:{component}"
        if field not in expected_fields:
            raise RuntimeError(f"unexpected FIELD_SUMMARY {field} at {log}:{number}")
        if field in summaries:
            raise RuntimeError(f"duplicate FIELD_SUMMARY {field} at {log}:{number}")
        stats = [float(value) for value in values[:4]]
        if (
            not all(map(math.isfinite, stats))
            or stats[1] < 0
            or stats[2] > stats[3]
            or any(int(value) >= 1 << 64 for value in values[4:])
        ):
            raise RuntimeError(f"invalid FIELD_SUMMARY {field} at {log}:{number}")
        summaries[field] = values
    missing = expected_fields - summaries.keys()
    if missing:
        raise RuntimeError(f"missing FIELD_SUMMARY {sorted(missing)} in {log}")
    return summaries


def run(
    binary: Path,
    root: Path,
    ranks: int,
    mpirun: str,
    mpi_options: str,
    rank_wrapper: Optional[Path],
    expected_fields: frozenset[str],
    *,
    two_gpu: bool = False,
    cpu: bool = False,
) -> dict:
    if ranks not in ((1, 2) if two_gpu else (1, 2, 4)):
        raise ValueError("unsupported rank count or GPU budget exceeded")
    env = os.environ.copy()
    if cpu:
        visible = ""
        rank_wrapper = None
        env.pop("LBM_GPU_MAP", None)
        env.setdefault("OMP_NUM_THREADS", "1")
    else:
        visible = ",".join(selected_devices(env, ranks, "0,1,2,3"))
    root.mkdir(parents=True, exist_ok=True)
    log = root / "run.log"
    command = []
    if ranks > 1:
        command = [mpirun, *shlex.split(mpi_options), "-np", str(ranks)]
        if rank_wrapper:
            command.extend(["python3", str(rank_wrapper)])
    command.extend([str(binary), "--config", "run.inputs"])
    env["CUDA_VISIBLE_DEVICES"] = visible
    env["AMREX_THE_ARENA_INIT_SIZE"] = "0"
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
    expected = "cpu" if cpu else "cuda"
    backends = re.findall(r"^# solver_backend=(.*)$", log_text, re.M)
    if backends != [expected] or cpu == ("Initializing CUDA..." in log_text):
        raise RuntimeError(f"solver backend mismatch: {log}")
    summaries = parse_summaries(log, log_text, expected_fields)
    halo_send = HALO_SEND.search(log_text)
    return {"command": command, "visible_devices": visible,
            "full_field_outputs": full_fields,
            "log": str(log.resolve()), "log_sha256": sha256(log),
            "halo_exchange_active": halo_send is not None,
            "rank0_halo_send_values": int(halo_send.group(1)) if halo_send else None,
            "fields": summaries}
