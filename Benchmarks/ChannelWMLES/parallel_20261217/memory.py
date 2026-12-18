"""Separate MPI trace and process device memory sampling from the timed runs."""

import json
import subprocess
import tempfile
from pathlib import Path

from matrix import root, run

records = {}
for variant, exe in [
    ("old", "old"),
    ("same", "same"),
    ("full", "full/exaflow"),
    ("edge", "edge"),
]:
    for n in (1, 2):
        key = f"memory{variant}{n}"
        with tempfile.TemporaryDirectory(dir=root) as temp:
            work = Path(temp)
            (work / "channel").symlink_to(root / "main/channel")
            if variant == "same":
                exe = "same"
            cmd = [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
                "-lms",
                "50",
            ]
            with Path(key + ".csv").open("w") as f:
                monitor = subprocess.Popen(cmd, stdout=f)
                try:
                    run(work, exe, n, key, 9, trace=n == 2)
                finally:
                    monitor.terminate()
                    monitor.wait()
            peaks = {}
            for line in Path(key + ".csv").read_text().splitlines():
                if not line.strip():
                    continue
                uuid, pid, path, used = line.split(", ")
                if path.startswith(str(root.parent) + "/"):
                    peaks[uuid] = max(int(used), peaks.get(uuid, 0))
            print(key, peaks, flush=True)
            records[key] = peaks
            Path("memory.json").write_text(json.dumps(records, indent=2) + "\n")
