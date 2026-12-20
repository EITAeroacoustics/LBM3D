"""Check an exported P5 candidate without Git, a solver or historical files."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[3]


def check_manifest(name):
    files = set()
    for row in (ROOT / "Tests/FWH" / name).read_text().splitlines():
        digest, filename = row.split("  ", 1)
        path = (ROOT / filename).resolve()
        if not path.is_relative_to(ROOT) or path in files:
            raise ValueError(f"{name} invalid or duplicate entry {filename}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{name} mismatch {filename}")
        files.add(path)
    if not files:
        raise ValueError(f"{name} empty")
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, help="optional external history.tgz")
    history = parser.parse_args().history
    archived = set()
    files = check_manifest("P5_candidate.sha256")
    check_manifest("exaflow-fwh.sha256")
    links = 0
    for path in sorted(files):
        if path.suffix != ".md":
            continue
        for target in re.findall(r"\]\(([^)#\s]+)", path.read_text()):
            if ":" in target:
                continue
            dest = (path.parent / target).resolve()
            if not dest.is_relative_to(ROOT) or not dest.exists():
                raise ValueError(f"{path} missing link {target}")
            links += 1
    with (ROOT / "Docs/fwh-acceptance.csv").open(encoding="utf-8-sig") as stream:
        table = csv.reader(stream)
        header = next(table)
        for row in table:
            if len(row) != len(header):
                raise ValueError(f"invalid ledger row {table.line_num}")
            for ref in row[header.index("证据路径")].split("、"):
                if ref.startswith("history.tgz!"):
                    archived.add(ref.split("!", 1)[1])
                elif not (ROOT / ref).is_file():
                    raise ValueError(f"{row[0]} missing evidence {ref}")
    if history:
        with tarfile.open(history, "r:gz") as archive:
            missing = archived - {item.name for item in archive if item.isfile()}
        if missing:
            raise ValueError(f"missing historical evidence {sorted(missing)}")
    print(f"PASS {len(files)} candidate files, {links} local links, ledger and P6")
    print(f"External records {len(archived)}, checked={bool(history)}")


if __name__ == "__main__":
    main()
