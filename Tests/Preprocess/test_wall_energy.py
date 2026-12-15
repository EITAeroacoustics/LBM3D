"""Manufactured kinetic transfers and failures of the signed energy ledger."""

import json
import math
import unittest

import numpy as np

from wall_energy import (
    FIELDS,
    WINDOWS,
    budget,
    increment,
    parse,
    state,
    summary,
    validate,
)
from wall_receiver import BENCH, REFERENCE, close, table


class EnergyTest(unittest.TestCase):
    def setUp(self):
        self.rest = np.full((1, 19), 1 / 32)
        self.zero = self.rest * 0
        self.impulse = self.zero.copy()
        self.impulse[0, 1:3] = [1 / 64, -1 / 64]

    def test_rest_reverse_and_mass_term(self):
        a = state(self.rest)
        b = state(self.rest + self.impulse)
        c = state(self.rest - self.impulse)
        self.assertEqual(a[3][0], 0)
        self.assertEqual(increment(b, c)[0], 0)
        self.assertEqual(increment(b, a)[0], -increment(a, b)[0])
        changed = self.rest + self.impulse
        changed[0, 0] += 1 / 32
        # Same momentum, strictly lower energy.
        self.assertLess(increment(b, state(changed))[0], 0)
        with self.assertRaises(ValueError):
            state(self.zero)

    def test_pure_couple_and_cancellation(self):
        u = self.impulse
        rest = self.rest
        # Equal and opposite impulses on the two cells, with zero net force.
        spin = np.vstack([u, -u])
        a = np.vstack([rest, rest])
        b = a + spin
        result = budget(a, 0 * a, spin, -spin, b, b)
        np.testing.assert_allclose(result["neighbor"], 2 * result["feedback"])
        np.testing.assert_allclose(result["local"], -result["feedback"])
        self.assertTrue(np.all(result["feedback"] > 0))
        for k in ("direct", "rounding"):
            self.assertFalse(result[k].any())
        with self.assertRaisesRegex(ValueError, "mass"):
            budget(a, 0 * a, spin, a, b, b)
        with self.assertRaisesRegex(ValueError, "spin"):
            budget(a, 0 * a, spin, spin, a, b)

    def test_tiny_volume_and_readback(self):
        c = (self.rest + self.impulse * 0.01) * 2**-24
        d = c.astype(np.float32).astype(float)
        a = state(c)
        b = state(d)
        self.assertNotEqual(increment(a, b)[0], 0.0)
        self.assertAlmostEqual(
            float(increment(a, b)[0]), -float(increment(b, a)[0]), places=26
        )

    def test_signed_ledger_and_invalid_frames(self):
        row = dict.fromkeys(FIELDS, 0)
        row.update(
            fine=1,
            facets=1,
            receivers=1,
            limited=1,
            reflection=-4,
            request=3,
            applied=-2,
            withheld=1,
            applied_neg=-2,
            withheld_abs=1,
            target=-1,
            base=1,
            direct=2,
            direct_work=2,
            corrected=3,
            decoded=3,
            gain=2,
        )
        line = "WALL_ENERGY " + " ".join(f"{k}={v}" for k, v in row.items())
        validate(parse(line), None)
        self.assertEqual(summary([row])["change"], 3)
        for bad in (
            line + " fine=1",
            line.replace("base=1", "base=nan"),
            line.rsplit(" ", 1)[0],
        ):
            with self.assertRaises(ValueError):
                parse(bad)
        for k in (
            "direct",
            "target",
            "withheld",
            "spin_work",
            "gain",
            "round_abs",
            "dm",
            "max_error",
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                validate(dict(row, **{k: row[k] - 1}), None)
        with self.assertRaisesRegex(ValueError, "AA"):
            validate(row, row)

    def test_archived_energy(self):
        folder = BENCH / "energy_20261215"
        results = json.loads((folder / "results.json").read_text())
        for name in ("far", "base"):
            rows = [
                parse("WALL_ENERGY " + " ".join(f"{k}={v}" for k, v in r.items()))
                for r in table(folder / f"{name}.csv")
            ]
            self.assertEqual([r["fine"] for r in rows], list(range(1, 81)))
            for i, row in enumerate(rows):
                validate(row, rows[i - 1] if i else None)
            for a, b in WINDOWS:
                expected = results[name]["windows"][f"{a}-{b}"]
                for k, v in summary(rows[a - 1 : b]).items():
                    self.assertTrue(close(v, expected[k]), k)
            self.assertEqual(results[name]["mach_target_met"], name == "base")

    def test_archived_pairing(self):
        folder = BENCH / "energy_20261215"
        results = json.loads((folder / "results.json").read_text())
        pairs = table(folder / "hotspots.csv")

        def key(row):
            return tuple(int(row[k]) for k in ("fine", "i", "j", "k"))

        events = {key(r) for r in table(REFERENCE / "far.csv") if float(r["ma"]) >= 0.3}
        self.assertEqual([key(r) for r in pairs], sorted(events))
        for name in ("base", "far"):
            for r in pairs:

                def value(k):
                    return float(r[f"{name}_{k}"])

                self.assertTrue(
                    close(value("spin"), value("local") + value("neighbor"))
                )
                self.assertTrue(
                    close(value("feedback"), value("direct") + value("spin"))
                )
                self.assertTrue(
                    close(
                        value("decoded"),
                        value("base") + value("feedback") + value("rounding"),
                    )
                )
            for k, total in results[name]["paired"]["sum"].items():
                self.assertTrue(
                    close(math.fsum(float(r[f"{name}_{k}"]) for r in pairs), total)
                )


if __name__ == "__main__":
    unittest.main()
