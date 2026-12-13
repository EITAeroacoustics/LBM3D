"""A completed step is insufficient evidence of an orderly MPI shutdown."""

import unittest

from Tests.Core.trace_mpi_exit import inspect_exit


class ExitTest(unittest.TestCase):
    def setUp(self):
        self.log = "CASE PACKAGE completed step=60 time=1.875\n" + "".join(
            f"LBM_EXIT pid={100 + rank} rank={rank} t={time}.0 {event} rc=0\n"
            for rank in range(4)
            for time, event in enumerate(("init", "enter", "return", "atexit"))
        )
        self.waits = "".join(
            f"99 10.0 wait4(-1, [{{WIFEXITED(s) && WEXITSTATUS(s) == 0}}], WNOHANG, NULL) = {100 + rank}\n"
            for rank in range(4)
        )

    def test_normal(self):
        self.assertEqual(inspect_exit(self.log, self.waits, 0)["issues"], [])

    def test_incomplete_or_abnormal(self):
        for log, waits, code in (
            (self.log, self.waits, 1),
            (self.log + "exiting improperly", self.waits, 0),
            (self.log.replace("return rc=0", "return rc=1", 1), self.waits, 0),
            (self.log.replace("enter rc=0", "missing", 1), self.waits, 0),
            (self.log.replace("pid=103", "pid=100"), self.waits, 0),
            (self.log, self.waits.replace(" = 103", " = 999"), 0),
            (
                self.log,
                self.waits.replace("WEXITSTATUS(s) == 0", "WTERMSIG(s) == SIGKILL"),
                0,
            ),
        ):
            with self.subTest(log=log, waits=waits, code=code):
                self.assertTrue(inspect_exit(log, waits, code)["issues"])
