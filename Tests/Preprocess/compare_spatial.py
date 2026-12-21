"""Compare same-layout V24 EB2 packages with native surface stencils."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import checked_records, digest, open_archive  # noqa: E402


def identity(folder: Path) -> bytes:
    # The row checksum includes the physical offset. Reconstruct the local
    # archive binding even when the other package uses a different rank count.
    with open_archive(folder / "Blocks.h5") as archive:
        index = archive["Index"][:].reshape((-1, 6))
        size = archive["Records"].nbytes
    checksum = 0
    for row in index:
        checksum ^= int(row[5])
    line = f"LBM3D_HDF5_1 Records {len(index)} {size} {checksum}".encode()
    if (folder / "Identity").read_bytes() != line + b"\n":
        raise ValueError(f"{folder}: identity differs from index")
    # checked_records subsequently verifies each row and payload checksum.
    return line


def tables(package: Path) -> dict[str, bytes]:
    levels = int((package / "Manifest").read_text().split()[1].removeprefix("levels="))
    eb = identity(package / "EB2")
    fluid = identity(package / f"Level{levels - 1}" / "Surfels")
    result = {"EbWork": (package / "EbWork").read_bytes()}
    for name, binding in (("EbRoutes", eb), ("EbSamples", eb + b" " + fluid)):
        data = (package / name).read_bytes()
        header, _, rows = data.partition(b"\n")
        body, end, trailer = rows.rpartition(b"end ")
        # Match ReadEbRoutes (seeded with EB2 identity, no row separators)
        # and ReadEbSamples (unseeded, includes each newline).
        checksum = (
            digest(body.replace(b"\n", b""), digest(eb))
            if name == "EbRoutes"
            else digest(body)
        )
        if (
            header != b"AA1 " + binding
            or not end
            or trailer != f"{checksum}\n".encode()
        ):
            raise ValueError(f"{package}: invalid {name} binding or checksum")
        result[name] = body
    return result


def compare(reference: Path, candidate: Path) -> None:
    if reference.samefile(candidate):
        raise ValueError("Reference and candidate must be distinct packages")
    actual = tables(candidate)
    for name, data in tables(reference).items():
        if (name == "EbWork" and not data) or data != actual[name]:
            raise ValueError(f"{candidate}: missing or different {name}")

    # Ignore physical file offsets, HDF5 metadata and rank-dependent shard layout.
    required = {"EB2", "SurfelFacets", "SurfaceSupportV2"}
    count = 0
    for left, right in zip(
        checked_records(reference), checked_records(candidate), strict=True
    ):
        key, data = left
        if key != right[0]:
            raise ValueError(f"{candidate}: expected {key}, got {right[0]}")
        if data != right[1]:
            raise ValueError(f"{candidate}: record differs at {key}")
        required.discard(key.parent.name)
        count += 1
    if required:
        raise ValueError(f"{candidate}: missing records in {sorted(required)}")
    print(f"{candidate}: {count} matching records and 3 matching EB tables")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.candidates:
        compare(args.reference, path)
