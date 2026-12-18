import copy
import json
import math
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import tgv_release_spectrum as audit
else:
    import tgv_release_spectrum as audit


class ReleaseSpectra(unittest.TestCase):
    def test_archived_shells_and_changed_tail(self):
        path = audit.DATA / "v2_20261216/tgv128.json"
        previous = json.loads(path.read_text())["runs"]["smagorinsky"]["spectra"]
        ref = audit.fourier.parse(
            audit.DATA / "v2_fourier_20261216/n512f200.txt", 512, 200
        )
        new = copy.deepcopy(previous)
        checked = audit.shell_checks(new, previous, ref, 128)
        self.assertEqual(set(checked), {"5", "9", "10"})
        self.assertEqual(checked["9"]["last_shell"], 63)
        self.assertAlmostEqual(checked["9"]["l1"], checked["9"]["l1_through_63"])
        new["9"]["shells"][-1] += 1e-14
        with self.assertRaisesRegex(ValueError, "Different FFT"):
            audit.shell_checks(new, previous, ref, 128)

    def test_phase_zero_is_not_tunable(self):
        rows = [
            dict(time=i * 0.01, mean_kinetic=1 - 0.0001 * i * i) for i in range(1, 51)
        ]
        t = 45 * 0.01 * audit.dns.U0
        verdict = dict(dissipation_peak_time=t, dns_dissipation_peak_time=t)
        self.assertEqual(audit.phase_range(rows, 5, verdict)["outside"], 0)
        verdict["dissipation_peak_time"] = 0.0
        with self.assertRaisesRegex(ValueError, "Offset zero"):
            audit.phase_range(rows, 5, verdict)

    def test_dense_selection_and_intermediate_peak(self):
        with tempfile.TemporaryDirectory() as tmp:
            dense = Path(tmp) / "dense.log"
            sparse = Path(tmp) / "sparse.log"
            lines = ["LBM_STORAGE " + audit.dns.STORAGE]
            for i in range(1, 5094):
                ma = 0.22 if i == 102 else 0.07
                # Quadratic decline, giving a unique interior peak.
                energy = 0.0002 - 1.0e-12 * i * i
                lines.append(
                    f"LBM_METRICS step={i} time={i * 2 * math.pi / 128} cells={128**3} mean_rho=1 mean_kinetic={energy} nonfinite=0 min_rho=1 min_f=0.01 max_ma={ma}"
                )
            lines.extend(["LBM STEP 5093 ends.", "AMReX (26.11) finalized"])
            dense.write_text("\n".join(lines))
            audit.spectrum.select_samples(dense, sparse, 128)
            peak = 5050 * 2 * math.pi / 128 * audit.dns.U0
            verdict = dict(dissipation_peak_time=peak, dns_dissipation_peak_time=peak)
            result = audit.verify_clock(dense, sparse, 128, verdict)
            self.assertEqual(result["mach"]["peak_step"], 102)
            self.assertNotIn("max_ma=0.22", sparse.read_text())
            sparse.write_text("# different build\n" + sparse.read_text())
            with self.assertRaisesRegex(ValueError, "not from this run"):
                audit.verify_clock(dense, sparse, 128, verdict)
            del lines[102]
            dense.write_text("\n".join(lines))
            with self.assertRaisesRegex(ValueError, "Mach clock"):
                audit.verify_clock(dense, sparse, 128, verdict)

    def test_changed_inputs_stop_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            (source / "pre.inputs").write_text("case.type = tgv")
            with self.assertRaisesRegex(ValueError, "Unexpected release input"):
                audit.generate(source, source, source / "out", 192, source, False)
            self.assertFalse((source / "out").exists())
