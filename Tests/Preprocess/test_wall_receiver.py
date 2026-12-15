"""Small CPU-only counterexamples for the sparse receiver inverse."""

import tempfile
from pathlib import Path
import unittest

import numpy as np

from wall_receiver_plan import ReceiverPlan, trace, replay, VELOCITY


class ReceiverTest(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        self.cell = [(0, 0, 0)]
        # Two centers reference one group, only the first deposits directly.
        self.local = (
            "L 0 0 0 0 0 0 1 1 1 0 0 0 1 0 0 0 1\nD 0 0 0 4 5 6 1 0.5 0 0 0 0\n"
        )
        self.remote = (
            "L 0 0 0 1 0 0 1 1 1 0 0 0 1 0 0 0 1\nD 1 0 0 4 5 6 1 0.2 1 0 1 0\n"
        )

    def plan(self, *shards):
        for i, text in enumerate(shards):
            (self.path / f"links.{i}").write_text(text)
        return ReceiverPlan(self.path, len(shards), self.cell)

    def test_transpose_and_partition(self):
        a = self.plan(self.local, self.remote)
        b = self.plan(self.remote + self.local)
        self.assertEqual(a.summary, b.summary)
        self.assertEqual(a.summary["receiver_group_pairs"], 1)
        direct, couple, own = a.apply(np.array([1.0, 2.0]), split=True)
        self.assertEqual(direct[0, 2], 0.5)
        np.testing.assert_allclose(couple @ VELOCITY, [[0, 0, 2]])
        self.assertFalse(own.any())
        self.assertAlmostEqual(couple.sum(), 0)
        self.assertAlmostEqual(a.bound(np.array([-1.0, 2.0]))[0, 2], 0.5 + 2 / 6)

    def test_missing_or_replicated_rows(self):
        for bad in (
            self.local + self.local,
            self.local.splitlines()[0],
            self.local.splitlines()[1],
        ):
            with self.assertRaises(ValueError):
                self.plan(bad)
        plan = self.plan(self.local)
        (self.path / "trace.0").write_text("P 0 1 1 0 0\nG 1 0 1 1 0 0 0\n")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            list(trace(self.path, 1, plan, [1]))

    def test_local_cap_must_reach_group(self):
        plan = self.plan(self.local)
        # Delta = -1. Cost 0.5, room 0.25, hence alpha <= 0.5.
        mass = np.ones((1, 19, 4))
        mass[0, 2, 1] = 0.25
        for alpha in (0.5, 0.75):
            mass[0, 2, 2:] = 1 - 0.5 * alpha
            data = replay(
                plan, 1, np.array([[1, alpha, -1, 0, 0]]), mass, np.array([[1, 0, 0]])
            )
            if alpha == 0.5:
                (row,) = data
                self.assertEqual((row["limited"], row["cap"], row["q"]), (1, 0.5, 2))
            else:
                with self.assertRaisesRegex(ValueError, "bound"):
                    list(data)


if __name__ == "__main__":
    unittest.main()
