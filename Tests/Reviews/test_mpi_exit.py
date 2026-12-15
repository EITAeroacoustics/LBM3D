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
        self.log += "".join(
            f"[node:99] [[8,0],0] ACTIVATE PROC [[8,1],{rank}] STATE {state} AT test:1\n"
            for rank in range(4)
            for state in (
                "RUNNING",
                "SYNC REGISTERED",
                "IOF COMPLETE",
                "WAITPID FIRED",
                "NORMALLY TERMINATED",
            )
        )

    def test_normal(self):
        self.assertEqual(inspect_exit(self.log, self.waits, 0)["issues"], [])

    def test_two_rank_surfel(self):
        log = "REFINED_SURFEL_PASS\n" + "\n".join(
            line
            for line in self.log.splitlines()
            if any(f"rank={i} " in line or f"],{i}] STATE" in line for i in range(2))
        )
        waits = "\n".join(self.waits.splitlines()[:2])
        result = inspect_exit(log, waits, 0, rank_count=2, surfel=True)
        self.assertEqual(result["issues"], [])
        self.assertTrue(inspect_exit(log, waits, 0, rank_count=2)["issues"])
        self.assertTrue(
            inspect_exit(log, waits, 0, rank_count=4, surfel=True)["issues"]
        )

    def test_incomplete_or_abnormal(self):
        for log, waits, code in (
            (self.log, self.waits, 1),
            (self.log, self.waits, None),
            (self.log.replace("step=60 ", "step=600 "), self.waits, 0),
            (self.log.replace("SYNC REGISTERED", "MISSING", 1), self.waits, 0),
            (self.log.replace("NORMALLY TERMINATED", "ABORTED", 1), self.waits, 0),
            (self.log.replace("[node:99]", "[node:97]", 1), self.waits, 0),
            (self.log.replace("[[8,1]", "[[9,1]", 1), self.waits, 0),
            (self.log, self.waits.replace("99 10.", "98 10.", 1), 0),
            (self.log, self.waits.replace("== 0", "== 01", 1), 0),
            (self.log, self.waits.replace("WIFEXITED", "WIFSIGNALED", 1), 0),
            (self.log, self.waits * 2, 0),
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
