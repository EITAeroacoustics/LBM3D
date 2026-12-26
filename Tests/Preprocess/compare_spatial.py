"""Compare V24 EB2 packages with the same grid, initial data and native stencils.

Use after package validation. Writer partitions and physical offsets may differ.
Compare logical fields and EB data, without replacing the reader's checks of
Header, Complete and Manifest bindings.
"""

import argparse
from math import prod
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Benchmarks/RefinedSphere3D"))
from block_archive import HdfBlock, checked_records, digest, open_archive  # noqa: E402


def check_identity(folder: Path, key: str, index, size: int) -> bytes:
    # The row checksum includes the physical offset. Reconstruct the local
    # archive binding even when the other package uses a different rank count.
    checksum = 0
    for row in index:
        checksum ^= int(row[5])
    line = f"LBM3D_HDF5_1 {key} {len(index)} {size} {checksum}".encode()
    if (folder / "Identity").read_bytes() != line + b"\n":
        raise ValueError(f"{folder}: identity differs from index")
    return line


def identity(folder: Path) -> bytes:
    # checked_records subsequently verifies each row and payload checksum.
    with open_archive(folder / "Blocks.h5") as archive:
        index = archive["Index"][:].reshape((-1, 6))
        return check_identity(folder, "Records", index, archive["Records"].nbytes)


def field_layout(package: Path) -> tuple[int, bool]:
    with (package / "Manifest").open() as manifest:
        version, levels, eb, sponge, *_ = manifest.readline().split()
    count = int(levels.removeprefix("levels="))
    if (
        version != "LBM3D_CASE_V24"
        or count < 1
        or eb != "eb2=1"
        or sponge not in ("sponge=0", "sponge=1")
    ):
        raise ValueError(f"{package}: expected a V24 EB2 manifest")
    return count, sponge == "sponge=1"


def field_blocks(folder: Path, components: int, checksum):
    # checked_records deliberately skips Values. Index and Boxes use global FAB
    # order. Only offsets in Values follow the writers' rank-local packing.
    file = folder / "Blocks.h5"
    with open_archive(file) as archive:
        rows, boxes, values = archive["Index"], archive["Boxes"], archive["Values"]
        if (
            rows.ndim != 1
            or rows.dtype != "uint64"
            or not rows.size
            or rows.size % 6
            or boxes.shape != rows.shape
            or boxes.dtype != "int64"
            or values.ndim != 1
            or values.dtype != "float64"
        ):
            raise ValueError(f"{file}: invalid field layout")
        index = rows[:].reshape((-1, 6))
        check_identity(folder, "Values", index, values.nbytes)
        blocks = [
            HdfBlock(file, "Values", i, row.tobytes(), values.nbytes)
            for i, row in enumerate(index)
        ]
        cursor = 0
        for block in sorted(blocks, key=lambda b: b.offset):
            if block.offset != cursor:
                raise ValueError(f"{file}: gap or overlap in Values")
            cursor += block.length
        if cursor != values.nbytes:
            raise ValueError(f"{file}: unindexed Values")
        for block, row in zip(blocks, boxes[:].reshape((-1, 6)), strict=True):
            bounds = tuple(map(int, row))
            shape = [bounds[d + 3] - bounds[d] + 1 for d in range(3)]
            if min(shape) <= 0 or block.length != prod(shape) * components * 8:
                raise ValueError(f"{file}: invalid size for {block.name}")
            yield bounds, block.read_record(values, checksum)


def compare_field(reference: Path, candidate: Path, components, checksum) -> int:
    left = field_blocks(reference, len(components), checksum)
    right = field_blocks(candidate, len(components), checksum)
    count = 0
    for (box, data), (other, actual) in zip(left, right, strict=True):
        if box != other:
            raise ValueError(f"{candidate}: different bounds for Box_{count}")
        if data != actual:
            # AMReX stores each component contiguously, with no ghost cells.
            width = len(data) // len(components)
            for i, name in enumerate(components):
                span = slice(i * width, (i + 1) * width)
                if memoryview(data)[span] != memoryview(actual)[span]:
                    raise ValueError(f"{candidate}/Box_{count}: {name} differs")
        count += 1
        del data, actual
    return count


def tables(package: Path, levels=None) -> dict[str, bytes]:
    if levels is None:
        levels, _ = field_layout(package)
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


def compare(reference: Path, candidate: Path, *, checksum=digest) -> None:
    if reference.samefile(candidate):
        raise ValueError("Reference and candidate must be distinct packages")
    levels, sponge = field_layout(reference)
    if field_layout(candidate) != (levels, sponge):
        raise ValueError(f"{candidate}: different levels or sponge setting")
    fields = 0
    for level in range(levels):
        name = f"InitialMacros_{level}" if level else "InitialMacros"
        fields += compare_field(
            reference / name, candidate / name, ("rho", "ux", "uy", "uz"), checksum
        )
    if sponge:
        fields += compare_field(
            reference / "SpongeStrength",
            candidate / "SpongeStrength",
            ("strength",),
            checksum,
        )

    actual = tables(candidate, levels)
    for name, data in tables(reference, levels).items():
        if (name == "EbWork" and not data) or data != actual[name]:
            raise ValueError(f"{candidate}: missing or different {name}")

    # Ignore physical file offsets, HDF5 metadata and rank-dependent shard layout.
    required = {"EB2", "SurfelFacets", "SurfaceSupportV2"}
    count = 0
    for left, right in zip(
        checked_records(reference, checksum=checksum),
        checked_records(candidate, checksum=checksum),
        strict=True,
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
    print(
        f"{candidate}: {count} matching records and 3 matching EB tables, "
        f"{fields} matching field blocks"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    parser.add_argument(
        "--build", type=Path, help="Trusted CPU build for T72 checksums if available"
    )
    args = parser.parse_args()
    checksum = digest
    if args.build:
        from T72_eb_scale import archive_checksum

        checksum = archive_checksum(args.build.resolve(strict=True))
    for path in args.candidates:
        compare(args.reference, path, checksum=checksum)
