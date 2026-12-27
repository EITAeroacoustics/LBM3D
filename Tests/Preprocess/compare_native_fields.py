"""Check one native test package against its bindings, in global FAB order."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from math import prod
from pathlib import Path
import re
import struct
import sys

if __package__:
    from . import compare_spatial as spatial
else:
    import compare_spatial as spatial

NATIVE = "LBM3D_CASE_VISMF_1"
FP64 = "((8,(641152011201023)),(8,(87654321)))"
BOX = re.compile(r"\(\((-?\d+),(-?\d+),(-?\d+)\)\((-?\d+),(-?\d+),(-?\d+)\)\(0,0,0\)\)")


def require(ok, where):
    if not ok:
        raise ValueError(str(where))


def manifest(root):
    marker = (NATIVE + "\n").encode()
    require((root / "Complete").read_bytes() == marker, root / "Complete")
    header = (root / "Header").read_bytes()
    require(header.startswith(marker) and len(header) > len(marker), root / "Header")
    first, *entries = (root / "Manifest").read_text().splitlines()
    match = re.fullmatch(
        rf"{NATIVE} levels=([1-9]|1[0-7]) eb2=([01]) sponge=([01])"
        r"( coarse_fine=chen2006_v1)? storage=vismf records=mpio",
        first,
    )
    require(match and (match[1] != "1") == bool(match[4]), first)
    levels = int(match[1])
    fields, records = {}, []
    names = ["Header"]

    def record(folder, optional=False):
        if not optional or (root / folder).exists():
            records.append(folder)
            names.append(folder + "/Identity")

    for i in range(levels):
        field = f"InitialMacros_{i}" if i else "InitialMacros"
        fields[field] = 4
        names.append(field + "/Identity")
        if match[2] == "1":
            record(f"Level{i}/Surfels")
            record(f"Level{i}/SurfelFacets", optional=True)
    if records:
        record("EB2")
        names.extend(("EbWork", "EbRoutes", "EbSamples"))
        record("SurfaceSupportV2", optional=True)
    if match[3] == "1":
        fields["SpongeStrength"] = 1
        names.append("SpongeStrength/Identity")
    groups = {
        p.name
        for p in root.iterdir()
        if p.name.startswith("InitialMacros") or p.name == "SpongeStrength"
    }
    require(groups == fields.keys(), f"{root}: unexpected field groups {groups}")
    require(len(entries) == len(names), f"{root}: incomplete or extra bindings")
    for name, line in zip(names, entries):
        value = spatial.digest(name.encode())
        with (root / name).open("rb") as file:
            for chunk in iter(lambda: file.read(65536), b""):
                value = spatial.digest(chunk, value)
        require(line == f"{name} {value}", f"{root}: invalid binding for {name}")
    return fields, levels, records


def read_layout(folder, components):
    """Read NoFabHeader_v1 and its offsets. Only little-endian native REAL*8."""
    head = (folder / "Data_H").read_bytes()
    rows = [line.strip() for line in head.decode("ascii").splitlines() if line.strip()]
    require(
        rows[:4] == ["2", "1", str(components), "0"],
        f"{folder}: VisMF mode, type, ghosts",
    )
    count, zero = rows[4].removeprefix("(").split()
    n = int(count)
    require(
        n > 0 and zero == "0" and rows[5 + n : 7 + n] == [")", str(n)],
        f"{folder}: BoxArray",
    )
    boxes = []
    for line in rows[5 : 5 + n]:
        match = BOX.fullmatch("".join(line.split()))
        require(match, f"{folder}: invalid cell box {line}")
        box = tuple(map(int, match.groups()))
        require(all(box[d + 3] >= box[d] for d in range(3)), box)
        boxes.append(box)
    require(len(set(boxes)) == n, f"{folder}: duplicate box")
    desc = "".join("".join(rows[7 + 2 * n :]).split())
    require(desc == FP64, f"{folder}: VisMF numeric descriptor {desc!r}")
    identity = (folder / "Identity").read_text().splitlines()
    tag, channels, size, length, header_digest = identity[0].split()
    require(
        tag == "LBM3D_VISMF_1"
        and int(channels) == components
        and int(size) == n
        and len(identity) == n + 1
        and spatial.digest(head) == int(header_digest),
        f"{folder}: Identity",
    )
    indexed = defaultdict(list)
    entries = []
    total = 0
    for i, box in enumerate(boxes):
        location = re.fullmatch(r"FabOnDisk:\s+(Data_D_\d+)\s+(\d+)", rows[7 + n + i])
        require(location, f"{folder}: FAB {i} address")
        path, offset = folder / location[1], int(location[2])
        byte_count = 8 * components * prod(box[d + 3] - box[d] + 1 for d in range(3))
        number, declared, checksum = map(int, identity[i + 1].split())
        require(number == i and declared == byte_count, f"{folder}: FAB {i} identity")
        indexed[path].append((offset, byte_count))
        entries.append((box, path, offset, byte_count, checksum))
        total += byte_count
    require(total == int(length), f"{folder}: total field length")
    require(not (folder / "Blocks.h5").exists(), f"{folder}: mixed formats")
    require(set(indexed) == set(folder.glob("Data_D_*")), f"{folder}: payload file set")
    for path, extents in indexed.items():
        next_byte = 0
        for start, length in sorted(extents):
            require(
                start == next_byte,
                f"{path}: gap/overlap at {start}, expected {next_byte}",
            )
            next_byte += length
        require(
            path.is_file() and path.stat().st_size == next_byte, f"{path}: byte count"
        )
    return entries


def check(root: Path):
    fields, levels, records = manifest(root)
    if records:
        spatial.tables(root, levels)
        for folder in records:
            require(sum(1 for _ in spatial.checked_records(root / folder)) > 0, folder)
    for name, components in fields.items():
        entries = read_layout(root / name, components)
        canonical = sha256()
        total = 0
        for i, (box, path, offset, size, expected) in enumerate(entries):
            canonical.update(struct.pack("<QQ6q", i, components, *box))
            with path.open("rb") as file:
                file.seek(offset)
                value, remaining = spatial.digest(b""), size
                while remaining:
                    chunk = file.read(min(65536, remaining))
                    require(chunk, f"{path}: short FAB {i}")
                    canonical.update(chunk)
                    value = spatial.digest(chunk, value)
                    remaining -= len(chunk)
            require(value == expected, f"{path}: FAB {i} checksum")
            total += size
        print(
            f"PASS field={name} blocks={len(entries)} channels={components} bytes={total} sha256={canonical.hexdigest()}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    args = parser.parse_args()
    require(sys.byteorder == "little", "little-endian native FP64 only")
    check(args.package)
