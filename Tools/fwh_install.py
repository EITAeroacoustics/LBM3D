"""Install a verified acoustic kit into an unused private prefix. No build step."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import sys


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def checked(root, files):
    for key, expected in files.items():
        path = root / key
        if (
            not path.resolve().is_relative_to(root.resolve())
            or path.is_symlink()
            or not path.is_file()
            or fingerprint(path) != expected
        ):
            raise SystemExit(f"missing or modified file: {path}")


def launcher(module, worker=None):
    # Isolated mode ignores cwd, user packages and PYTHONPATH.
    code = """import runpy,sys
from pathlib import Path
bin_dir = Path(sys.argv.pop(1)).resolve().parent
sys.path.insert(0,str(bin_dir.parent/'lib'))
defaults = dict(_worker_dir=bin_dir, _installed_worker=%r)
runpy.run_module('Postprocess.FWH.%s',init_globals=defaults,run_name='__main__')""" % (
        worker,
        module,
    )
    return f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -IB -c {shlex.quote(code)} "$0" "$@"\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("--with-repair", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--uninstall", action="store_true")
    mode.add_argument("--amrex", type=Path, help="bind an external AMReX kernel to fwh")
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    kit = json.loads((source / "manifest.json").read_text())
    if (
        kit.get("name") != "exaflow-fwh"
        or kit.get("version") != "2.0"
        or kit.get("format") != "EXAFLOW_FWH_V2"
    ):
        parser.error("expected ExaFlow FW-H kit 2.0 and EXAFLOW_FWH_V2")
    checked(source, kit["files"])
    root = args.prefix.absolute()
    if root.is_symlink():
        parser.error("use a dedicated directory")
    receipt = root / "installed.json"
    if args.uninstall:
        info = json.loads(receipt.read_text())
        if info["kit"] != fingerprint(source / "manifest.json"):
            parser.error("use the matching kit")
        paths = info["files"]
        checked(root, paths)
        for key in paths:
            (root / key).unlink()
        receipt.unlink()
        for folder in sorted(
            {
                d
                for name in paths
                for d in (root / name).parents
                if d.is_relative_to(root)
            },
            key=lambda d: len(d.parts),
            reverse=True,
        ):
            if not any(folder.iterdir()):
                folder.rmdir()
        return
    import h5py
    import numpy

    if not (
        sys.version_info[:2] == (3, 10)
        and numpy.__version__ == "1.26.4"
        and h5py.__version__ == "3.12.1"
    ):
        parser.error("use the tested Python 3.10 environment listed in INSTALL.md")
    commands = {"fwh": "acoustic", "fwh-replay": "replay"}
    if args.with_repair:
        commands["fwh-repair"] = "repair"
    worker = None
    if args.amrex is not None:
        path = args.amrex.resolve()
        if not path.is_file() or not os.access(path, os.X_OK):
            parser.error(f"not an executable AMReX worker: {path}")
        worker = (str(path), fingerprint(path))
    root.mkdir()
    try:
        for key in kit["files"]:
            if key == "install.py" or (
                not args.with_repair and key.endswith("/repair.py")
            ):
                continue
            dest = root / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / key, dest)
        (root / "bin").mkdir()
        for name, module in commands.items():
            cmd = root / "bin" / name
            cmd.write_text(launcher(module, worker if name == "fwh" else None))
            cmd.chmod(0o755)
        files = {
            str(p.relative_to(root)): fingerprint(p)
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }
        receipt.write_text(
            json.dumps(
                dict(
                    kit=fingerprint(source / "manifest.json"),
                    version=kit["version"],
                    files=files,
                ),
                indent=2,
            )
        )
    except BaseException:
        shutil.rmtree(root)
        raise


if __name__ == "__main__":
    main()
