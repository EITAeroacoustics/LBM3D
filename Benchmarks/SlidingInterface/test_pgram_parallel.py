"""Check the split-domain audit reader independently of MPI availability."""

import unittest

from .pgram_parallel import inspect


class DomainAudit(unittest.TestCase):
    def test_both_phases_and_failure(self):
        config = (0.500144, 0.16, -0.001, 0.08)
        log = "\n".join(
            [
                "PG_CONFIG 0 .500144 .16 -.001 .08 4",
                "PG_CONFIG 1 .500144 .16 -.001 .08 4",
                "PG_NATIVE 0 8 2 152 4 7",
                "PG_NATIVE 1 6 3 114 4 7",
                "PG_WIRE 0 100 200 100",
                "PG_WIRE 1 120 200 100",
                *(f"PG_PAIR_AUDIT {t} 0 0 0" for t in (0, 1, 2, 4)),
                "PG_PAIR_COMPLETE 2 4",
            ]
        )
        self.assertEqual(len(inspect(log, 2, 4, config)["audit"]), 4)
        study = log + "\nPG_INCIDENT 0 1 4800\nPG_INCIDENT 1 1 4800"
        inspect(study, 2, 4, config, incident=True)
        cap = study + "\nPG_GEOMETRY 0 2\nPG_GEOMETRY 1 2"
        inspect(cap, 2, 4, config, incident=True, shape=2)
        for bad in (
            study,
            cap.replace("PG_GEOMETRY 1 2", "PG_GEOMETRY 1 1"),
            cap + "\nPG_GEOMETRY 0 2",
        ):
            with self.assertRaises(ValueError):
                inspect(bad, 2, 4, config, incident=True, shape=2)
        with self.assertRaises(ValueError):
            inspect(cap, 2, 4, config, incident=True)
        with self.assertRaises(ValueError):
            inspect(study, 2, 4, config)
        for bad in (
            log,
            study.replace("1 1 4800", "1 1 4802"),
            study.replace("0 1 4800", "0 2 4800"),
            study.replace("4800", "0"),
        ):
            with self.assertRaises(ValueError):
                inspect(bad, 2, 4, config, incident=True)
        reference = log.replace(".500144 .16", "1 0")
        with self.assertRaises(ValueError):
            inspect(reference, 2, 4, (1.0, 0.0, -0.001, 0.08))
        inspect(reference.replace(" 4 7", " 0 7"), 2, 4, (1.0, 0.0, -0.001, 0.08))
        resumed = log.replace("PG_PAIR_AUDIT 1 0 0 0\n", "")
        self.assertEqual(len(inspect(resumed, 2, 4, config, first=2)["audit"]), 3)
        with self.assertRaises(ValueError):
            inspect(resumed, 2, 4, config)
        with self.assertRaises(ValueError):
            inspect(log, 2, 4, config, first=2)
        for a, b in (
            ("PG_CONFIG 1", "PG_CONFIG 0"),
            ("-.001", ".001"),
            (".500144 .16", "1 0"),
            (".08 4", ".081 4"),
            ("114 4 7", "114 0 7"),
            ("PG_NATIVE 1", "PG_NATIVE 0"),
            ("152", "151"),
            ("PG_WIRE 1", "PG_MISSING 1"),
            ("AUDIT 1", "AUDIT 2"),
            ("AUDIT 2 0", "AUDIT 2 nan"),
            ("AUDIT 4 0", "AUDIT 4 1e-12"),
            ("COMPLETE 2 4", "COMPLETE 1 4"),
        ):
            with self.assertRaises(ValueError):
                inspect(log.replace(a, b), 2, 4, config)
