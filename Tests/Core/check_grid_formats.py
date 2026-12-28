"""Compare small AMReX/CGNS fixtures against a snapshot or series volume.h5."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "Benchmarks/RefinedSphere3D")
)
from block_archive import open_archive  # noqa: E402


def attr(group, key):
    return np.asarray(group.attrs[key]).item()


def vector(group, key):
    return np.array([attr(group, f"{key}_{d}") for d in range(3)])


def overlap(lo, size, other, shape):
    """Return matching [k,j,i] slices for an intersection in absolute indices."""
    first, end = np.maximum(lo, other), np.minimum(lo + size, other + shape)
    if np.any(first >= end):
        return None

    def slices(offset):
        return tuple(slice(a, b) for a, b in zip(first - offset, end - offset))[::-1]

    return slices(lo), slices(other)


def reference(frame, static):
    assert set(frame) == set(static) and len(frame)
    regions = {}
    for name, group in frame.items():
        level = attr(group, "level")
        lo = vector(group, "lower")
        size = np.array(group["rho"].shape[::-1])
        for key in ("lower", "spacing", "origin"):
            np.testing.assert_array_equal(vector(group, key), vector(static[name], key))
        fields = [group["rho"][:], *np.moveaxis(group["velocity"][:], -1, 0)]
        for key in (
            "fluid_fraction",
            "cell_kind",
            "fluid_valid",
            "refinement_level",
            "cell_width",
        ):
            fields.append(static[name][key][:])
        values = np.stack(fields)
        kind = fields[5]
        assert np.isin(kind, [0, 1, 2, 3]).all()
        assert np.array_equal(fields[6], kind >= 2)
        assert (fields[7] == level).all() and (
            fields[8] == attr(group, "spacing_0")
        ).all()
        assert np.isfinite(values[:4, kind >= 2]).all()
        assert np.isnan(values[:4, kind < 2]).all()
        assert np.array_equal(np.isnan(fields[4]), kind == 0)
        regions.setdefault(level, []).append((group, lo, size, values))
    assert regions and set(regions) == set(range(len(regions)))
    # Covered cells must agree with actual next-level footprints, even if
    # both encoders were to share the same erroneous masking logic.
    for lev, grids in regions.items():
        for group, lo, size, values in grids:
            covered = np.zeros(values.shape[1:], bool)
            for _, fine, width, _ in regions.get(lev + 1, []):
                assert not np.any(fine % 2) and not np.any(width % 2)
                hit = overlap(lo, size, fine // 2, width // 2)
                if hit:
                    covered[hit[0]] = True
            np.testing.assert_array_equal(covered, values[5] == 0, err_msg=group.name)
    return regions


def compare(stream, regions, step, time):
    seen = {
        g.name: np.zeros(values.shape[1:], bool)
        for grids in regions.values()
        for g, _, _, values in grids
    }
    layout = {}
    ids = {lev: set() for lev in regions}
    while header := stream.readline():
        coarse, physical, lev, substep, block, *axes = header.split()
        lev, block = int(lev), int(block)
        assert (
            lev in regions and int(coarse) == step and int(substep) == step * (2**lev)
        )
        assert float(physical) == time and len(axes) == 12
        assert block >= 0 and block not in ids[lev], (lev, block)
        ids[lev].add(block)
        lo = np.array(axes[::4], dtype=np.int64)
        size = np.array(axes[1::4], dtype=np.int64)
        origin = np.array(axes[2::4], dtype=float)
        dx = np.array(axes[3::4], dtype=float)
        assert np.all(size > 0) and np.all(dx > 0)
        layout[lev, block] = tuple(lo), tuple(size)
        cells = int(size.prod())
        data = np.fromfile(stream, dtype=np.float64, count=9 * cells)
        data = data.reshape(9, *size[::-1])
        matched = 0
        for group, lower, shape, values in regions[lev]:
            hit = overlap(lo, size, lower, shape)
            if not hit:
                continue
            here, there = hit
            assert not seen[group.name][there].any(), (group.name, block, "overlap")
            seen[group.name][there] = True
            want = values[(slice(None), *there)]
            matched += want[0].size
            context = f"step={step} level={lev} block={block} region={group.name}"
            np.testing.assert_allclose(dx, vector(group, "spacing"), rtol=1e-14, atol=0)
            expected = vector(group, "origin") + (lo - lower) * dx
            np.testing.assert_allclose(origin, expected, rtol=1e-14, atol=1e-14)
            got = data[(slice(None), *here)]
            # Native FP64 values include signed zero. Invalid cells must
            # remain NaN but readers may canonicalize their payload bits.
            finite = np.isfinite(want)
            np.testing.assert_array_equal(
                np.isnan(got), np.isnan(want), err_msg=context
            )
            np.testing.assert_array_equal(
                got[finite].view(np.uint64),
                want[finite].view(np.uint64),
                err_msg=context,
            )
        assert matched == cells, (lev, block, matched, cells)
    assert all(group.all() for group in seen.values()), "Missing grid cells"
    assert all(blocks == set(range(len(blocks))) for blocks in ids.values())
    return sum(m.size for m in seen.values()), layout


def volume_manifest(root):
    fmt = {".plt": "plotfile", ".cgns": "cgns"}[root.suffix]
    magic, *rows = (root / "Complete").read_text().splitlines()
    assert magic == f"EXAFLOW_VOLUME_2 {fmt}" and rows, (root, magic)
    return fmt, rows


def check(reader, h5, root, ranks, required):
    fmt, rows = volume_manifest(root)
    with open_archive(h5) as source, tempfile.TemporaryDirectory() as tmp:
        layout = attr(source, "layout_version")
        assert layout in (4, 5)
        frames = (
            [source]
            if layout == 4
            else sorted(source.values(), key=lambda g: attr(g, "coarse_step"))
        )
        steps = [attr(f, "coarse_step") for f in frames]
        assert len(rows) == len(steps) == len(set(steps)) and rows
        names = {f"Step_{step}" for step in steps}
        assert {p.name for p in root.glob("Step_*")} == names
        if layout == 5:
            assert set(source) == names
        target = Path(tmp) / "blocks"
        identity = None
        for frame, step, row in zip(frames, steps, rows):
            number, physical, levels, writers = row.split()
            if layout == 5:
                assert frame.name == f"/Step_{step}"
            time = attr(frame, "time")
            assert int(number) == step and np.isfinite(time) and float(physical) == time
            assert int(writers) > 0 and (ranks is None or int(writers) == ranks)
            regions = reference(frame, frames[0])
            assert len(regions) == int(levels)
            kinds = set()
            for grids in regions.values():
                for _, _, _, data in grids:
                    kinds.update(map(int, np.unique(data[5])))
            assert required <= kinds, (required, kinds)
            path = root / f"Step_{step}"
            if fmt == "cgns":
                shards = [
                    re.fullmatch(r"rank_(0|[1-9]\d*)\.cgns", p.name)
                    for p in path.glob("*.cgns")
                ]
                assert shards and all(m and int(m[1]) < int(writers) for m in shards)
            subprocess.run([reader, root.suffix[1:], path, target], check=True)
            with target.open("rb") as stream:
                cells, layout_ids = compare(stream, regions, step, time)
            assert identity is None or identity == layout_ids, (
                "Changed static block IDs"
            )
            identity = layout_ids
            target.unlink()
            print(
                f"PASS {root} step={step} time={time} levels={levels} blocks={len(identity)} cells={cells} kinds={sorted(kinds)}",
                flush=True,
            )

        return identity


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification requires enabled Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--ranks", type=int)
    parser.add_argument("--require-kinds", default="")
    args = parser.parse_args()
    required = {int(k) for k in args.require_kinds.split(",") if k}
    baseline = None
    for root in args.outputs:
        ids = check(args.reader.resolve(), args.reference, root, args.ranks, required)
        assert baseline is None or baseline == ids, "Inconsistent block IDs"
        baseline = ids
