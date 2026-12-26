"""Time one regression command, forwarding its output and exit status."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("build", "select", "test"))
    parser.add_argument("--label", required=True, help="Stable comparison group")
    parser.add_argument("--candidate", required=True, help="Revision or manifest ID")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        parser.error("expected a command after --")
    with args.log.open("a", encoding="utf-8") as log:
        started = datetime.now(timezone.utc).isoformat()
        start = time.monotonic()
        try:
            rc = subprocess.run(cmd).returncode
        except OSError as exc:
            print(exc, file=sys.stderr)
            rc = 127 if isinstance(exc, FileNotFoundError) else 126
        except KeyboardInterrupt:
            rc = 130
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        record = dict(
            started=started,
            candidate=args.candidate,
            stage=args.stage,
            label=args.label,
            retry=args.retry,
            cwd=str(Path.cwd()),
            command=cmd,
            returncode=rc,
            wall_s=time.monotonic() - start,
            cpu_s=usage.ru_utime + usage.ru_stime,
            max_rss_kib=usage.ru_maxrss // 1024
            if sys.platform == "darwin"
            else usage.ru_maxrss,
        )
        log.write(json.dumps(record, ensure_ascii=False) + "\n")
    return rc if rc >= 0 else 128 - rc


if __name__ == "__main__":
    sys.exit(main())
