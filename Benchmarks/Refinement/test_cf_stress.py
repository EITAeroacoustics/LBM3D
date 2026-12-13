import tempfile
import unittest
from pathlib import Path

from chen_stress import analyze, read_trace


def constant_state():
    eq = (1 / 3,) + (1 / 18,) * 6 + (1 / 36,) * 12
    return {
        (mode, t, i): (eq, eq, eq)
        for mode, start in (("C", 38), ("F", 80), ("U", 79))
        for t in (range(19, 35) if mode == "C" else range(38, 69))
        for i in (start, start + 1)
    }


class StressTrace(unittest.TestCase):
    def test_uniform(self):
        result = analyze(constant_state(), 0.06, 0)
        self.assertEqual(result["max_balance"], [0] * 4)
        self.assertEqual(result["paired_delta"], 0)
        self.assertEqual(result["stress_pair_mean"], 0)

    def test_unbalanced_link(self):
        for key, q in [(("F", 39, 80), 7), (("C", 20, 39), 8)]:
            data = constant_state()
            pre, eq, post = data[key]
            values = list(pre)
            values[q] += 1e-6
            data[key] = (tuple(values), eq, post)
            with self.assertRaisesRegex(ValueError, "closure"):
                analyze(data, 0.06, 0)

    def test_canceling_substeps(self):
        data = constant_state()
        for step, sign in [(39, 1), (40, -1)]:
            pre, eq, post = data["F", step, 80]
            values = list(pre)
            values[7] += sign * 1e-6
            data["F", step, 80] = (tuple(values), eq, post)
        with self.assertRaisesRegex(ValueError, "closure"):
            analyze(data, 0.06, 0)

    def test_missing_and_duplicate_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "stress.log"
            row = "CF_STRESS 0.06 0 C 19 38 0.68" + " 0.01" * 57 + "\n"
            for count, reason in [(1, "Incomplete"), (2, "Invalid")]:
                log.write_text(row * count)
                with self.assertRaisesRegex(ValueError, reason):
                    read_trace(log)
