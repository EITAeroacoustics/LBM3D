"""A completed step is insufficient evidence of an orderly MPI shutdown."""

import unittest

from Tests.Core.trace_mpi_exit import inspect_exit, trace_command


class ExitTest(unittest.TestCase):
    def setUp(self):
        self.log = "CASE PACKAGE completed step=30 time=1.875\n" + "".join(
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

    def test_prrte_launcher_and_job_must_match(self):
        log = self.log.replace("[[8,0],0]", "[prterun-node-99@0,0] [10.123]").replace(
            "[[8,1],", "[prterun-node-99@1,"
        )
        self.assertEqual(inspect_exit(log, self.waits, 0)["issues"], [])
        for bad in (
            log.replace("node-99@", "node-98@"),
            log.replace("node-99@1", "other-99@1", 1),
            log.replace("NORMALLY TERMINATED", "ABORTED", 1),
            log + "[mpirun:merged] STATE TERMINATED WITHOUT SYNC\n",
            log + "CASE PACKAGE completed step=600 time=2\n",
        ):
            with self.subTest(log=bad):
                self.assertTrue(inspect_exit(bad, self.waits, 0)["issues"])

    def test_split_wait4_requires_same_launcher_and_normal_status(self):
        waits = self.waits.replace(
            "wait4(-1, ",
            "wait4(-1,  <unfinished ...>\n102 10.1 exit_group(0) = ?\n"
            "99 10.2 <... wait4 resumed>",
            1,
        )
        self.assertEqual(inspect_exit(self.log, waits, 0)["issues"], [])
        for bad in (
            waits.replace("99 10.2", "98 10.2"),
            waits.replace("== 0", "== 1", 1),
            waits.split("\n", 1)[1],
        ):
            self.assertTrue(inspect_exit(self.log, bad, 0)["issues"])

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

    def test_pmix_timeout_can_coexist_with_normal_exit(self):
        callbacks = "".join(
            f"[node:{pid}] pmix:client finwait_cbfunc received\n"
            for pid in range(100, 104)
        )
        log = self.log + callbacks
        self.assertFalse(inspect_exit(log, self.waits, 0, require_pmix=True)["issues"])
        for bad in (
            log.replace("_cbfunc received", " timeout fired", 1),
            log + "finwait timeout fired\n",
            log.replace("finwait_cbfunc", "finalize sync", 1),
            log.replace("node:101", "node:100"),
            log + callbacks,
        ):
            self.assertTrue(
                inspect_exit(bad, self.waits, 0, require_pmix=True)["issues"]
            )

    def test_late_deregistration_with_clean_rank_exits(self):
        command = trace_command(["mpirun"], "exit.so", ["contract"], "wait.log")
        self.assertIn("PMIX_MCA_pmix_client_base_verbose=3", command)
        log = self.log.replace(
            "1] STATE WAITPID FIRED", "1] STATE TERMINATED WITHOUT SYNC"
        )
        log += "[node:101] pmix:client finwait timeout fired\n"
        result = inspect_exit(log, self.waits, 1, require_pmix=True)
        self.assertEqual(result["ranks"]["1"]["pmix"], ["timeout"])
        self.assertIn(
            "rank 1 pid 101 Open MPI reported TERMINATED WITHOUT SYNC", result["issues"]
        )

    def test_replay_completion(self):
        for case, markers in (
            (
                "t21",
                [f"SYMMETRY_MIRROR step={step} mismatches=0" for step in (0, 1, 2, 10)],
            ),
            (
                "t16-preprocess",
                ["CASE PACKAGE written=package", "# completed package=package"],
            ),
        ):
            log = self.log.replace(self.log.splitlines()[0], "\n".join(markers))
            self.assertFalse(inspect_exit(log, self.waits, 0, case=case)["issues"])
            self.assertTrue(
                inspect_exit(log.replace(markers[-1], ""), self.waits, 0, case=case)[
                    "issues"
                ]
            )

    def test_incomplete_or_abnormal(self):
        for log, waits, code in (
            (self.log, self.waits, 1),
            (self.log, self.waits, None),
            (self.log.replace("step=30 ", "step=600 "), self.waits, 0),
            (self.log + "CASE PACKAGE completed step=600 time=2\n", self.waits, 0),
            (self.log + "STATE TERMINATED WITHOUT SYNC\n", self.waits, 0),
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
