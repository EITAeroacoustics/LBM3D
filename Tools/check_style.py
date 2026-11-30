"""Check formatting and basic Python lint for files changed from a Git ref.

Stage files before running locally. The pre-commit hook supplies a staged-only
working tree; CI compares the pull request against its base commit.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLANG_FORMAT_VERSION = "23.1.5"
RUFF_VERSION = "0.17.6"
CPP_SUFFIXES = {".cpp", ".H", ".hpp", ".cc", ".cu", ".cuh"}
TEXT_SUFFIXES = CPP_SUFFIXES | {".py", ".md", ".json", ".yml", ".yaml", ".toml", ".txt"}
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.M)


def git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)


def changed_files(base: str) -> list[Path]:
    result = git("diff", "--name-only", "-z", "--diff-filter=ACMR", base, "--")
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return [ROOT / name.decode() for name in result.stdout.split(b"\0") if name]


def changed_ranges(base: str, path: Path) -> list[tuple[int, int]]:
    result = git("diff", "--unified=0", "--no-color", base, "--", str(path))
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    ranges = []
    for match in HUNK.finditer(result.stdout.decode(errors="replace")):
        start = int(match.group(1))
        count = int(match.group(2) or "1")
        if count > 0:
            ranges.append((start, start + count - 1))
    return ranges


def require_tool(name: str, version: str) -> str:
    binary = shutil.which(name)
    if binary is None:
        raise RuntimeError(f"{name} is missing; install Tools/style-requirements.txt")
    actual = subprocess.check_output([binary, "--version"], text=True).strip()
    if version not in actual.split():
        raise RuntimeError(f"{name} must be {version}; found {actual}")
    return binary


def run(*command: str) -> bool:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        print(f"failed: {' '.join(command)}")
        print(result.stdout, end="")
        print(result.stderr, end="")
        return False
    return True


def check_text_layout(path: Path) -> bool:
    if path.suffix not in TEXT_SUFFIXES and path.name not in {
        ".editorconfig",
        ".clang-format",
    }:
        return True
    content = path.read_bytes()
    if b"\r" in content or (content and not content.endswith(b"\n")):
        print(f"{path}: expected LF line endings and a final newline")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD", help="Git revision to compare")
    args = parser.parse_args()

    whitespace = git("diff", "--check", args.base, "--")
    if whitespace.returncode:
        print(whitespace.stdout.decode(errors="replace"), end="")
        print(whitespace.stderr.decode(errors="replace"), end="")
        return 1

    files = [path for path in changed_files(args.base) if path.is_file()]
    cpp = [path for path in files if path.suffix in CPP_SUFFIXES]
    python = [path for path in files if path.suffix == ".py"]
    clang_format = require_tool("clang-format", CLANG_FORMAT_VERSION) if cpp else None
    ruff = require_tool("ruff", RUFF_VERSION) if python else None

    passed = all(check_text_layout(path) for path in files)
    for path in cpp:
        ranges = changed_ranges(args.base, path)
        if ranges:
            passed = (
                run(
                    clang_format,
                    "--dry-run",
                    "--Werror",
                    "--style=file",
                    "--fallback-style=none",
                    *(f"--lines={start}:{end}" for start, end in ranges),
                    str(path),
                )
                and passed
            )
    for path in python:
        ranges = changed_ranges(args.base, path)
        for start, end in ranges:
            passed = (
                run(ruff, "format", "--check", f"--range={start}-{end}", str(path))
                and passed
            )
        passed = run(ruff, "check", str(path)) and passed

    if passed:
        print(f"style passed: {len(cpp)} C++ and {len(python)} Python files")
    return 0 if passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(f"style check: {error}", file=sys.stderr)
        raise SystemExit(2) from error
