"""Core multi-region publication. Input packages are read-only."""

import argparse
import os
import sys
from pathlib import Path
import tempfile


from check_joint import exercise, launch, prepare
from verify import close, read_frames, same


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_p3 import archive_fixture  # noqa: E402

sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "Benchmarks/RefinedSphere3D")
)
from block_archive import blocks, digest  # noqa: E402


def test(args, folder):
    def run(tag, mode, ranks=1, reject=None):
        proc = launch(folder, args.owner, tag, "live-" + mode, ranks, cpu=args.cpu)
        xml = folder / (tag + ".xdmf")
        if reject:
            assert proc.returncode and reject in proc.stdout, proc.stdout
            assert not xml.exists()
        elif mode == "stop":
            assert proc.returncode == 47 and not xml.exists(), proc.stdout
        else:
            assert not proc.returncode, proc.stdout
            if mode == "off":
                assert not list(folder.glob(tag + "*"))
            else:
                frames = list(read_frames(xml))
                assert [f.step for f in frames] == [2, 4, 6]
                starts = [f.step for f in frames if f.segment_start]
                assert starts == (
                    [2, 4] if mode in ("child", "even", "resume") else [2]
                )
                return frames
        print("PASS", tag, reject or mode, flush=True)

    link = folder / "package"
    link.symlink_to(args.single / "package")
    assert len(run("single", "full")[0].fields) == 1
    link.unlink()
    link.symlink_to(args.dual / "package")
    run("disabled", "off")
    run("invalid", "invalid", 2, "invalid joint domain")
    full = run("continuous", "full")
    for frame in full:
        assert frame.integrity == "P5_ROWS_1" and frame.time == frame.step
        assert set(frame.fields) == {"rotor_2", "rotor_7"}
        for rid in (2, 7):
            field = frame.fields[f"rotor_{rid}"]
            rho = field["density"]
            assert rho.shape == (2626,)
            # Region tags exceed the imposed weak spatial variation.
            close(rho.mean(), 1 + rid * 0.0001, 0.00008)
            close(field["velocity"][:, 0].mean(), rid * 0.001, 0.0001)
            close(field["pressure_fluctuation"], (rho - 1) / 3, 0)
    print("PASS single and dual online fields", flush=True)
    same(full, run("parent", "save"))
    for mode, domain, step in (("bad-base", 0, 1), ("bad-rotor", 7, 2)):
        run(mode, mode, 2, f"invalid physical state in domain={domain} step={step}")
        assert not (folder / f"rejected_{step}").exists()
        assert not list(folder.glob(mode + "*"))
    for mode in ("first", "even", "child"):
        same(full, run(mode, mode, 2))
        print("PASS bitwise", mode, flush=True)
    run("duplicate", "save", 1, "cannot reserve joint checkpoint")
    path = folder / "state_3"
    header = path / "Header"
    original = header.read_bytes()
    assert original.startswith(b"LBM3D_JOINT_3 mpio ")
    # Remap complete odd AA states and the sealed surface prefix together.
    same(full, run("remapped", "remap", 2))
    remapped = folder / "remapped_3"
    same(full, run("resumed", "resume"))
    resumed = folder / "resumed_4"
    for checkpoint in (remapped, resumed):
        assert (checkpoint / "Header").read_bytes().startswith(b"LBM3D_JOINT_3 mpio ")
        for domain in ("Domain_0", "Domain_2", "Domain_7"):
            with archive_fixture(checkpoint / domain / "State.h5") as archive:
                assert archive.attrs["exaflow_mpio"] == 2
    for domain in ("Domain_0", "Domain_2", "Domain_7"):
        # Physical offsets vary across writers, logical records do not.
        assert [(b.length, b.digest) for b in blocks(path / domain)] == [
            (b.length, b.digest) for b in blocks(remapped / domain)
        ]
    print("PASS joint 1->2->1 MPIO", flush=True)
    # Reseal the outer marker to exercise the version and driver contract.
    complete = path / "Complete"
    marker = complete.read_bytes()
    try:
        for prefix in (
            b"LBM3D_JOINT_1 ",
            b"LBM3D_JOINT_2 mpio ",
            b"LBM3D_JOINT_3 ",
            b"LBM3D_JOINT_3 bad ",
        ):
            damaged = original.replace(b"LBM3D_JOINT_3 mpio ", prefix, 1)
            header.write_bytes(damaged)
            complete.write_text(f"{digest(damaged)}\n")
            run(
                "badversion",
                "child",
                1,
                "unsupported joint checkpoint version or driver",
            )
    finally:
        header.write_bytes(original)
        complete.write_bytes(marker)
    header.write_bytes(header.read_bytes() + b"x")
    run("badheader", "child", 1, "joint checkpoint marker mismatch")
    header.write_bytes(header.read_bytes()[:-1])
    with archive_fixture(path / "Domain_7/State.h5", "r+") as data:
        data["AA"][0] += 1
    run("corrupt", "child", 2, "checksum")
    (path / "Complete").unlink()
    run("missing", "child", 1, "missing joint checkpoint")
    path.rename(folder / "retired")
    # Use a separate, unpublished fixture. No writer will open this FIFO.
    path.mkdir()
    (path / "Complete").write_bytes(marker)
    os.mkfifo(path / "Header")
    run("pipe", "child", 1, "Archive metadata is not a regular file: state_3/Header")
    path.rename(folder / "rejected")
    run("stopped", "stop")
    same(full, run("recovered", "child", 2))
    print("PASS abrupt exit + 1->2 bitwise", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("owner", "preprocess"):
        parser.add_argument(
            "--" + name, type=lambda x: Path(x).resolve(), required=True
        )
    parser.add_argument(
        "--with-joint",
        action="store_true",
        help="reuse both blade packages for the four-rank restart checks",
    )
    parser.add_argument("--cpu", action="store_true")
    if not __debug__:
        parser.error("enable assertions")
    with tempfile.TemporaryDirectory() as tmp:
        args = parser.parse_args()
        root = Path(tmp)
        prepare(root, args.preprocess)
        if args.with_joint:
            exercise(root, args.owner, True, cpu=args.cpu)
        args.single = root / "single"
        args.dual = root / "dual"
        test(args, root)
