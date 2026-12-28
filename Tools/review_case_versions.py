"""Compare LBM3D case markers in two Git snapshots without changing either tree.

A shared new number requires reviewing its meaning. This cannot certify a codec.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

HEADER = "Source/CaseIO/CasePackagePrivate.H"
ASSIGNMENT = r"\bcase_version_v(\d+)\s*=(?!=)\s*"
DECLARATION = re.compile(ASSIGNMENT + r'"LBM3D_CASE_V(\d+)"\s*;')


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"git {args[0]} failed in {root}")
    return result.stdout.rstrip("\n")


def commit(root: Path, ref: str) -> str:
    return git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")


def versions(source: str) -> set[str]:
    # This project declares one string constant per version in a private header.
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)
    pairs = DECLARATION.findall(source)
    native = re.findall(
        r'\bcase_version_vismf\s*=\s*"LBM3D_CASE_VISMF_(\d+)"\s*;', source
    )
    if (
        not pairs
        or len(pairs) + len(native) != source.count('"LBM3D_CASE_V')
        or len(native) > 1
        or len(native) != len(re.findall(r"\bcase_version_vismf\s*=(?!=)", source))
        or len(pairs) != len(re.findall(ASSIGNMENT, source))
    ):
        raise ValueError(f"Unrecognized case declarations in {HEADER}")
    numbers = {int(value) for _, value in pairs}
    if len(numbers) != len(pairs) or any(key != value for key, value in pairs):
        raise ValueError(f"Duplicate or mismatched case declarations in {HEADER}")
    return {f"V{n}" for n in numbers} | {f"VISMF_{n}" for n in native}


def local_versions(root: Path, staged: bool = False) -> set[str]:
    if git(root, "ls-files", "-u", "--", HEADER):
        raise ValueError(f"Unmerged {root / HEADER}")
    if staged:
        return versions(git(root, "show", ":" + HEADER))
    return versions((root / HEADER).read_text(encoding="utf-8"))


def labels(numbers: set[str]) -> str:
    return ", ".join(sorted(numbers)) or "-"


def compare(args: argparse.Namespace) -> int:
    root = Path(git(args.root, "rev-parse", "--show-toplevel"))
    head = commit(root, "HEAD")
    current = local_versions(root, args.staged)
    if args.peer:
        peer = Path(git(args.peer, "rev-parse", "--show-toplevel"))
        if peer == root:
            raise ValueError("Select a different worktree or use --against REF")
        target = commit(peer, "HEAD")
        other = local_versions(peer)
        description = f"{peer} (working tree)"
    else:
        target = commit(root, args.against)
        other = versions(git(root, "show", f"{target}:{HEADER}"))
        description = args.against

    bases = git(root, "merge-base", "--all", head, target).splitlines()
    if len(bases) != 1:
        raise ValueError("No unique merge base. Review history manually.")
    base = versions(git(root, "show", f"{bases[0]}:{HEADER}"))
    print(f"Merge base {bases[0]}   {labels(base)}")
    print(f"Candidate {root} ({'index' if args.staged else 'working tree'}) {head}")
    print(f"  Added {labels(current - base)}   Removed {labels(base - current)}")
    print(f"Peer {description} {target}")
    print(f"  Added {labels(other - base)}   Removed {labels(base - other)}")
    shared = (current & other) - base
    print(f"New on both sides   {labels(shared)}")
    print("Compare layouts, readers, writers and rejection tests separately.")
    return int(bool(shared))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="candidate checkout"
    )
    parser.add_argument("--staged", action="store_true", help="read candidate index")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--peer", type=Path, help="other checkout, including local edits"
    )
    target.add_argument(
        "--against", metavar="REF", help="other commit available locally"
    )
    try:
        return compare(parser.parse_args())
    except (ValueError, OSError) as error:
        print(f"Version check incomplete: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
