"""Exercise V24 field comparisons with small striped HDF5 images."""

import io
from math import nextafter
from pathlib import Path
import struct
import tempfile
import unittest

import h5py

if __package__:
    from .compare_spatial import compare, compare_field, digest
else:
    from compare_spatial import compare, compare_field, digest


def write_field(folder, components, last, reverse):
    # Two unequal FABs, a single cell followed by a two-cell box.
    first = [1.0] * components
    second = [0.1] * (2 * components - 1) + [last]
    offsets = (8 * len(second), 0) if reverse else (0, 8 * len(first))
    index = []
    identity = 0
    for i, block in enumerate((first, second)):
        raw = struct.pack(f"={len(block)}d", *block)
        row = [i + 1, 0, offsets[i], len(raw), digest(raw)]
        checksum = digest(struct.pack("=5Q", *row))
        identity ^= checksum
        index.extend([*row, checksum])
    data = second + first if reverse else first + second
    image = io.BytesIO()
    with h5py.File(image, "w") as archive:
        archive.create_dataset("Values", data=data, dtype="float64")
        archive.create_dataset("Index", data=index, dtype="uint64")
        bounds = [0, 0, 0, 0, 0, 0, 2, 0, 0, 3, 0, 0]
        archive.create_dataset("Boxes", data=bounds, dtype="int64")
    folder.mkdir()
    (folder / "Identity").write_text(
        f"LBM3D_HDF5_1 Values 2 {8 * len(data)} {identity}\n"
    )
    stub = folder / "Blocks.h5"
    stub.touch()
    prefix = f"Blocks.h5.subfile_{stub.stat().st_ino}"
    count = 2 if reverse else 1
    names = [f"{prefix}_{i + 1}_of_{count}" for i in range(count)]
    image.seek(0)
    parts = list(iter(lambda: image.read(64), b""))
    for i, name in enumerate(names):
        (folder / name).write_bytes(b"".join(parts[i::count]))
    (folder / f"{prefix}.config").write_text(
        f"stripe_size=64\nsubfile_count={count}\n" + "\n".join(names) + "\n"
    )
    return folder


class SpatialFields(unittest.TestCase):
    def test_physical_reordering(self):
        for names, value in (
            (("rho", "ux", "uy", "uz"), 0.0),
            (("strength",), 0.125),
        ):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as work:
                root = Path(work)
                reference = write_field(root / "ref", len(names), value, False)
                moved = write_field(root / "moved", len(names), value, True)
                self.assertEqual(compare_field(reference, moved, names, digest), 2)

    def test_compare_checks_declared_fields(self):
        # Each valid field difference must be diagnosed before the EB tables.
        with tempfile.TemporaryDirectory() as work:
            reference = Path(work) / "ref"
            fine = Path(work) / "fine"
            sponge = Path(work) / "sponge"
            for folder in (reference, fine, sponge):
                folder.mkdir()
                (folder / "Manifest").write_text(
                    "LBM3D_CASE_V24 levels=2 eb2=1 sponge=1\n"
                )
                reverse = folder != reference
                uz = -0.0 if folder == fine else 0.0
                strength = nextafter(0.125, 1.0) if folder == sponge else 0.125
                write_field(folder / "InitialMacros", 4, 0.0, reverse)
                write_field(folder / "InitialMacros_1", 4, uz, reverse)
                write_field(folder / "SpongeStrength", 1, strength, reverse)
            with self.assertRaisesRegex(
                ValueError, "InitialMacros_1/Box_1: uz differs"
            ):
                compare(reference, fine)
            with self.assertRaisesRegex(
                ValueError, "SpongeStrength/Box_1: strength differs"
            ):
                compare(reference, sponge)


if __name__ == "__main__":
    unittest.main()
