"""Check regression selection without running any benchmark."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from Tools import plan_regression as regression


class ReviewTest(unittest.TestCase):
    def test_tier_cli(self):
        def invoke(*args):
            return subprocess.run(
                [sys.executable, "-B", regression.__file__, "--json", *args],
                capture_output=True,
                text=True,
            )

        planned = invoke("--tier", "t2", "--paths", "AGENTS.md")
        self.assertEqual(planned.returncode, 0, planned.stderr)
        self.assertEqual(json.loads(planned.stdout)["tier"], "T2")
        for args in (
            ("--tier", "T4", "--paths", "AGENTS.md"),
            ("--release", "--tier", "T1"),
            ("--tier", "T0", "--paths", "Benchmarks/RefinedSphere3D/ACCEPTANCE.md"),
        ):
            with self.subTest(args=args):
                self.assertEqual(invoke(*args).returncode, 2)

    def test_acceptance_tiers(self):
        paths = [
            "Benchmarks/TGV3D/T08_gpu_smoke.py",
            "Tests/Core/T84_step_observer.py",
            "Benchmarks/Sphere3D/T24_open_boundary.py",
            "Benchmarks/Refinement/T30_four_level_physics.py",
            "Source/LBM3D/AdvanceAA.cpp",
        ]
        self.assertEqual(regression.plan(paths), regression.plan(paths, tier="T1"))
        self.assertEqual(regression.plan([], full=True), regression.plan([], tier="T4"))
        self.assertEqual(regression.plan(["AGENTS.md"], tier="T0")["tier"], "T0")
        for path in [*paths, "Tests/Reviews/test_plan_regression.py", "new.cpp"]:
            with self.assertRaises(ValueError):
                regression.plan([path], tier="T0")
        with self.assertRaises(ValueError):
            regression.plan([], full=True, tier="T1")
        unrelated = regression.plan(["Source/LBM3D/AdvanceAA.cpp"], tier="T3")
        self.assertNotIn("long", unrelated["jobs"])
        self.assertNotIn("long", unrelated["deferred"])
        for tier in ("T1", "T2", "T3", "T4"):
            plan = regression.plan(paths if tier != "T4" else [], tier=tier)
            self.assertEqual(plan["tier"], tier)
            for job in ("08", "T84"):
                self.assertIn(job, plan["selection"]["required"])
                self.assertEqual(
                    "--quick" in plan["arguments"].get(job, []), tier == "T1"
                )
            smoke = plan["additional_commands"].get(
                "backend-smoke", regression.EXTRA["backend-smoke"]
            )
            self.assertEqual(smoke.count("--quick"), 2 if tier == "T1" else 0)
            self.assertEqual("long" in plan["jobs"], tier in ("T3", "T4"))
            self.assertEqual("long" in plan["deferred"], tier in ("T1", "T2"))
            self.assertEqual("24" in plan["arguments"], tier in ("T3", "T4"))
            if tier != "T4":
                self.assertNotIn("72", plan["jobs"])

    def test_probe_dependencies_and_cpu_hooks(self):
        for path in (
            *regression.PROBE_HEADERS,
            "CMakeLists.txt",
            "cmake/LBM3DBackend.cmake",
        ):
            self.assertTrue((regression.ROOT / path).is_file(), path)
            self.assertIn("backend-probe", regression.plan([path])["additional"], path)
        self.assertNotIn(
            "backend-probe",
            regression.plan(["Source/LBM3D/AAWorkPlan.cpp"])["additional"],
        )
        self.assertIn("backend-probe", regression.plan([], full=True)["additional"])
        plan = regression.plan(["Source/LBM3D/Collision.H"])
        batch = regression.build_batch(plan, ["backend-probe", "11"])
        for slot in ("CPU", "GPU"):
            self.assertIn("lbm3d_backend_probe", batch["targets"][slot])
        for slot in ("TEST", "CPU_TEST"):
            self.assertEqual(batch["targets"][slot], ["lbm3d_solver_contract"])
        self.assertIn("lbm3d_preprocess_contract", batch["targets"]["CPU"])
        self.assertIn("$CPU_TEST/", batch["fixture_commands"]["11"])
        self.assertIn("$TEST/", batch["fixture_commands"]["11"])
        self.assertEqual(batch["fixture_commands"]["11"].count("--cpu"), 1)
        self.assertTrue(
            batch["fixture_commands"]["11"].startswith(regression.gpu_preflight(4))
        )

    def test_backend_smoke_retry_covers_both_windows(self):
        plan = regression.plan([], review={"failed": {"backend-smoke": "step 3"}})
        command = regression.build_batch(plan, [])["fixture_commands"]["backend-smoke"]
        self.assertTrue(command.startswith(regression.gpu_preflight(2)))
        self.assertEqual(command.count("--quick"), 2)
        self.assertEqual(command.count("--cuda-reference"), 2)
        self.assertLess(
            command.index("/cuda-quick/result.json"), command.index("/cuda/result.json")
        )
        self.assertIn("/cpu-quick", command)

    def test_parity_recheck_keeps_long_window(self):
        path = "Source/Sampling/SamplePointPlan.H"
        for kind in ("failed", "require"):
            plan = regression.plan([], review={kind: {"backend-parity": "64 steps"}})
            self.assertIn("--continuous", plan["additional_commands"]["backend-parity"])
        stage = regression.plan([path], tier="T3")
        self.assertIn("--continuous", stage["additional_commands"]["backend-parity"])
        blocked = regression.plan([path], review={"pending": {"backend-parity": "GPU"}})
        batch = regression.build_batch(blocked, ["backend-parity"])
        self.assertNotIn("backend-parity", batch["fixture_commands"])
        self.assertIn("backend-parity", batch["remaining"])

    def test_backend_solver_builds(self):
        for path in (
            "Source/LBM3D/AdvanceAA.cpp",
            "Source/LBM3D/InitializeState.cpp",
            "Source/Input/InputSession.cpp",
            "cmake/LBM3DBackend.cmake",
            "CMakeLists.txt",
        ):
            with self.subTest(path=path):
                plan = regression.plan([path])
                group = regression.build_batch(plan, ["backend-smoke"])
                self.assertEqual(
                    group["targets"],
                    {
                        "CPU": ["exaflow_preprocess"],
                        "CPU_SOLVER": ["exaflow"],
                        "GPU": ["exaflow"],
                    },
                )
                command = group["fixture_commands"]["backend-smoke"]
                for flag in ("--two-gpu", "--cpu", "--cuda-reference", "$CPU_SOLVER/"):
                    self.assertIn(flag, command)
        cuda = regression.build_batch(plan, ["08"])
        self.assertNotIn("CPU_SOLVER", cuda["targets"])
        self.assertNotIn(
            "backend-smoke",
            regression.plan(["Tools/AcousticTunnel/view.py"])["additional"],
        )

    def test_curved_backend_parity(self):
        for path in (
            "Source/Sampling/SamplePointPlan.H",
            "Source/Refinement/CoarseFineExchange.H",
            "Source/IBM/WallVelocityPlan.cpp",
            "Source/CaseIO/Mpio.H",
            "Tests/Core/backend_parity.py",
            "Examples/RefinedSphere3D/preprocess.inputs",
            "Benchmarks/CurvedWMLES/production_check.py",
            "Tools/verification/compare_state.cpp",
        ):
            with self.subTest(path=path):
                plan = regression.plan([path])
                group = regression.build_batch(plan, ["backend-parity"])
                targets = group["targets"]
                self.assertEqual(targets["CPU"], ["exaflow_preprocess"])
                self.assertEqual(targets["CPU_SOLVER"], ["exaflow"])
                self.assertEqual(targets["GPU"], ["exaflow"])
                self.assertEqual(targets["TEST"], ["lbm3d_compare_state"])
                self.assertIn(
                    "--compare-state", group["fixture_commands"]["backend-parity"]
                )
                core = regression.plan([path], core_only=True)
                self.assertIn("backend-parity", core["excluded"])

    def test_rounding_changes_need_the_continuous_window(self):
        for path in (
            "Source/LBM3D/Equilibrium.H",
            "Source/LBM3D/Smagorinsky.H",
            "Source/IBM/PressurePlan.H",
            "Source/IBM/PressurePlan.cpp",
            "Source/IBM/ReflectedPopulationGpu.cpp",
            "Source/IBM/WallReturn.cpp",
            "Source/Sampling/SamplePointPlan.H",
        ):
            with self.subTest(path=path):
                plan = regression.plan([path])
                group = regression.build_batch(plan, ["backend-parity"])
                command = group["fixture_commands"]["backend-parity"]
                self.assertIn('/parity"', command)
                extended = "Sampling" not in path
                self.assertEqual("/continuous" in command, extended)
                self.assertEqual("--continuous" in command, extended)

    def test_local_checks_and_omissions(self):
        paths = [
            "Tools/plan_regression.py",
            "Tests/Reviews/test_plan_regression.py",
            ".codex/agents/exaflow-hpc.toml",
            "Docs/BE-review.md",
        ]
        result = regression.plan(paths)
        decision = result["selection"]
        self.assertEqual(len(decision["required"]), 3)
        self.assertCountEqual(sum(decision["required"].values(), []), paths)
        self.assertIn("T16", decision["omitted"])
        self.assertFalse(decision["reuse"] or decision["pending"])
        self.assertFalse(regression.build_batch(result, [])["targets"])
        for path in ("Docs/FWH-install.md", "Docs/fwh-acceptance.csv"):
            self.assertTrue(regression.plan([path])["additional"])

    def test_grid_format_consumers(self):
        for source in (
            "Source/Input/StagedTextFile.H",
            "Source/Application/RunDiagnostics.H",
            "Source/Application/RunDiagnostics.cpp",
            "Source/Output/GridStaging.H",
            "Source/Output/GridPlotfile.cpp",
            "Source/Output/GridCgns.cpp",
            "Source/Application/RunPlan.cpp",
            "Tests/Core/grid_publish_failure.py",
            "Tests/Core/read_grid_paraview.py",
        ):
            plan = regression.plan([source])
            self.assertIn("grid-formats", plan["additional"], source)
            self.assertEqual(
                regression.build_batch(plan, ["grid-formats"])["targets"],
                {"CPU": ["read_grid_formats"], "GPU": ["exaflow"]},
            )

    def test_failure_survives_empty_diff_and_quick_windows(self):
        failed = dict.fromkeys(("long", "08", "24", "T84"), "上轮失败")
        result = regression.plan(
            [], review={"failed": failed, "require": {"T16": "热路径"}}
        )
        required = result["selection"]["required"]
        self.assertTrue({"28", "29", "T16", *failed} <= required.keys())
        self.assertEqual(result["arguments"], {"24": ["--release"]})
        for tier in ("T1", "T2", "T3"):
            replay = regression.plan([], tier=tier, review={"failed": failed})
            self.assertEqual(
                replay["replay_arguments"],
                {"08": ["--quick"], "T84": ["--quick"], "24": []},
            )
            self.assertEqual(replay["arguments"], {"24": ["--release"]})
        blocked = regression.plan(
            [], review={"failed": failed, "pending": {"08": "GPU"}}
        )
        self.assertNotIn("08", blocked["replay_arguments"])
        self.assertNotIn("replay_arguments", regression.plan([], review={"require": failed}))
        self.assertFalse(result["deferred"])
        self.assertIn("未结失败", required["long"][0])
        self.assertIn("影响补测", required["T16"][0])
        self.assertNotIn("long", regression.plan([])["jobs"])

    def test_forced_job_replaces_subset_and_preserves_build(self):
        paths = ["Source/Sampling/PointGather.H", "Source/Sampling/SamplePoints.cpp"]
        result = regression.plan(paths, review={"failed": {"82": "断点回读异常"}})
        self.assertNotIn("82", result["arguments"])
        self.assertIn(
            "lbm3d_solver_contract",
            regression.build_batch(result, ["82"])["targets"]["GPU"],
        )
        paths = [
            "Source/Solver/CompositeMetrics.cpp",
            "Tests/Core/refinement_hierarchy_contract.cpp",
        ]
        self.assertIn("structure", regression.plan(paths)["selection"]["omitted"])
        waiting = regression.plan(paths, review={"pending": {"28": "缺少输入"}})
        self.assertIn("structure", waiting["selection"]["pending"])
        self.assertNotIn("structure", waiting["selection"]["omitted"])
        forced = regression.plan(
            paths, review={"failed": {"structure": "独立入口失败"}}
        )
        self.assertIn("structure", forced["selection"]["required"])

    def test_pending_propagates_without_losing_coverage(self):
        review = {
            "require": {"80": "输出变更", "30": "层间传递"},
            "pending": {"78write": "无卡", "28": "缺少输入"},
        }
        result = regression.plan([], review=review)
        decision = result["selection"]
        self.assertEqual(
            set(decision["pending"]), {"28", "29", "30", "78write", "80", "pv"}
        )
        self.assertFalse(decision["required"])
        self.assertIn("80", result["jobs"])
        self.assertIn("pv", result["additional"])
        self.assertFalse(decision["pending"].keys() & decision["omitted"].keys())

    def test_review_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "review.json"
            for text in (
                '{"failed":{"08":"a","08":"b"}}',
                '{"failed":{"missing":"x"}}',
                '{"require":{"82@restart":"x"}}',
                '{"pending":{"28":" "}}',
                '{"omit":{"08":"x"}}',
                '{"failed":[]}',
                '{"reuse":{"08":"pass"}}',
            ):
                source.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    regression.read_review(source, None)
        for scope in ({"core_only": True}, {"full": True}):
            with self.assertRaises(ValueError):
                regression.plan([], review={"failed": {"long": "漂移"}}, **scope)

    def test_verified_evidence_and_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, log, source = (
                root / f for f in ("source.sha256", "run.log", "review.json")
            )
            manifest.write_text("a" * 64 + "  result.py\n")
            log.write_text("PASS 30\n")
            record = {
                "manifest_sha256": regression.file_digest(manifest),
                "reuse": {
                    "30": {
                        "log": log.name,
                        "sha256": regression.file_digest(log),
                        "basis": "同制品、输入和判据",
                    }
                },
            }
            source.write_text(json.dumps(record))
            review = regression.read_review(source, manifest)
            self.assertEqual(
                regression.plan([], review=review)["selection"]["reuse"],
                record["reuse"],
            )
            for paths, extra in (
                (["Benchmarks/Refinement/T30_four_level_physics.py"], {}),
                (["Source/NewModule.cpp"], {}),
                ([], {"failed": {"30": "失败"}}),
                ([], {"require": {"28": "前置变化"}}),
            ):
                result = regression.plan(paths, review={**review, **extra})
                self.assertIn("30", result["selection"]["required"])
                self.assertFalse(result["selection"]["reuse"])
            for data in (b"modified", b"", None):
                if data is None:
                    log.unlink()
                else:
                    log.write_bytes(data)
                result = regression.plan(
                    [], review=regression.read_review(source, manifest)
                )
                self.assertEqual(set(result["jobs"]), {"28", "29", "30"})
            manifest.write_text("b" * 64 + "  result.py\n")
            for candidate in (None, manifest):
                with self.assertRaises(ValueError):
                    regression.read_review(source, candidate)

    def test_review_cli_preserves_pending_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "review.json"
            source.write_text('{"pending":{"82":"无卡"},"failed":{"fwh-p5":"超时"}}')
            for paths in (["AGENTS.md"], ["AGENTS.md", "new.cpp"]):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(regression.ROOT / "Tools/plan_regression.py"),
                        "--paths",
                        *paths,
                        "--review",
                        str(source),
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                decision = json.loads(result.stdout)["selection"]
                self.assertIn("fwh-p5", decision["required"])
                self.assertEqual(decision["pending"]["82"], "无卡")
                if "new.cpp" in paths:
                    self.assertIn("path:new.cpp", decision["pending"])
                    self.assertFalse(decision["omitted"])

    def test_retest_uses_production_pair_once(self):
        plan = regression.plan([], review={"failed": {"14": "收敛检查未通过"}})
        self.assertEqual(
            regression.build_batch(plan, [])["targets"],
            {"CPU": ["exaflow_preprocess"], "GPU": ["exaflow"]},
        )
        self.assertNotIn("14", plan["arguments"])


class BatchReviewTest(unittest.TestCase):
    plane = "Source/Output/SamplePlane.cpp"
    volume = "Source/Output/VolumeOutput.cpp"
    items = {"fields": [plane, volume], "rounds": [volume], "mask": [volume]}

    def test_complete_diff_shared_paths_and_build_union(self):
        paths = [self.plane, self.volume]
        initial = regression.plan(paths)
        plan = regression.plan(paths, review={"batch": {"items": self.items}})
        self.assertEqual(
            regression.build_batch(plan, []), regression.build_batch(initial, [])
        )
        batch = plan.pop("batch")
        self.assertEqual(plan, initial)
        self.assertEqual(batch["items"], self.items)
        self.assertFalse(batch["split"] or batch["isolate"])
        self.assertIn("field-io", plan["additional"])
        self.assertIn("14", plan["jobs"])

    def test_independent_checks_survive_dedup_and_reuse(self):
        separate = {"rounds": {"82": "读回"}, "mask": {"82": "恢复"}}
        review = {
            "batch": {"items": self.items, "independent": separate},
            "reuse": {"82": {"log": "old.log"}},
        }
        plan = regression.plan([self.plane, self.volume], review=review)
        self.assertEqual(plan["batch"]["independent"], separate)
        self.assertNotIn("82", plan["arguments"])
        self.assertNotIn("82", plan["selection"]["reuse"])
        self.assertIn("分项独立验证 rounds · 读回", plan["jobs"]["82"])
        self.assertIn("分项独立验证 mask · 恢复", plan["jobs"]["82"])
        build = regression.build_batch(plan, ["82"])
        self.assertEqual(build["jobs"].count("82"), 1)
        self.assertIn("--contract-solver", build["fixture_commands"]["82"])

    def test_recheck_before_split_and_keep_original_failure(self):
        paths = [self.plane, self.volume]
        batch = {"items": self.items, "recheck": {"74": "耗时波动"}}
        plan = regression.plan(paths, review={"batch": batch})
        self.assertFalse(plan["batch"]["split"])
        self.assertIn("74", plan["selection"]["required"])
        self.assertIn("74run", plan["jobs"])
        batch = {"items": self.items, "confirmed": {"74": "复测确认"}}
        review = {
            "batch": batch,
            "failed": {"long": "漂移"},
            "pending": {"28": "缺资源"},
        }
        plan = regression.plan(paths, review=review)
        self.assertEqual(plan["batch"]["isolate"], ["74", "long"])
        self.assertEqual(plan["batch"]["split"], [["fields"], ["rounds", "mask"]])
        self.assertIn("long", plan["selection"]["pending"])
        self.assertIn("long", plan["jobs"])
        self.assertNotIn("long", plan["deferred"])

    def test_failed_single_item_and_unknown_path(self):
        review = {
            "batch": {"items": {"one": ["new.cpp"]}},
            "failed": {"08": "数值不符"},
        }
        plan = regression.plan(["new.cpp"], review=review)
        self.assertEqual(plan["batch"]["isolate"], ["08"])
        self.assertFalse(plan["batch"]["split"])
        self.assertNotIn("08", plan["arguments"])
        self.assertIn("path:new.cpp", plan["selection"]["pending"])

    def test_reject_incomplete_or_ambiguous_batch(self):
        items = {"a": [self.plane]}
        for batch in (
            None,
            {},
            {"items": {"a": []}},
            {"items": {"a": [1]}},
            {"items": {"a": [self.volume]}},
            {"items": self.items},
            {"items": items, "omit": ["08"]},
            {"items": items, "independent": {"other": {"08": "漂移"}}},
            {"items": items, "independent": {"a": {}}},
            {"items": items, "confirmed": {"08": ""}},
            {"items": items, "recheck": {"unknown": "复测"}},
            {"items": items, "recheck": {"74": "复测"}, "confirmed": {"74": "确认"}},
        ):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                regression.plan([self.plane], review={"batch": batch})

    def test_cli_batch_status_and_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "review.json"
            command = [
                sys.executable,
                "-B",
                str(regression.ROOT / "Tools/plan_regression.py"),
                "--paths",
                self.plane,
                self.volume,
                "--review",
                str(source),
                "--build-for",
            ]
            for key, status, message in (
                (None, 0, "整批验证"),
                ("recheck", 2, "先交错复测"),
                ("confirmed", 2, "建议拆查"),
                ("failed", 2, "按原场景定位"),
            ):
                review = {"batch": {"items": self.items}}
                if key:
                    target = review if key == "failed" else review["batch"]
                    target[key] = {"74": "异常"}
                source.write_text(json.dumps(review))
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertIn(message, result.stdout)
                self.assertIn("本批构建对应任务", result.stdout)
                self.assertEqual(
                    "建议拆查" in result.stdout, key in ("failed", "confirmed")
                )


class SelectionTest(unittest.TestCase):
    def test_layout_callback_and_spatial_contracts(self):
        for path, tasks in {
            "Source/Input/DeviceTelemetry.H": {"81", "74", "T76", "fwh-p5"},
            "Source/CaseIO/CaseInput.H": {"75", "83", "T84", "fwh-p5"},
            "Source/CaseIO/CasePackageWriter.cpp": {"consumer", "15", "83"},
            "Source/Case/ArchiveCollectives.H": {"consumer", "75", "83"},
            "Source/IBM/SurfelGpuSampler.cpp": {"81"},
            "Source/IBM/CompositeFluidVolumeCorrection.cpp": {"81"},
            "Source/Application/SurfelRunAdapter.cpp": {"81"},
            "Benchmarks/RefinedSphere3D/block_archive.py": {"81"},
            "Tests/Core/backend_probe.cpp": {"backend-probe"},
            "Tests/Core/check_backend_probe.py": {"backend-probe"},
            "Source/LBM3D/PhysicalPopulationValidation.H": {
                "layout-limits",
                "composite-force",
                "structure",
                "31",
            },
            "Source/LBM3D/CheckedRefinement.H": {"layout-limits", "T76", "thin"},
            "Source/LBM3D/FixedLevelClock.H": {
                "10",
                "75",
                "82",
                "83",
                "T84",
                "thin",
                "eb-wmles",
            },
            "Source/LBM3D/CollectiveCallback.H": {"callback-mpi", "T16", "fwh-p5"},
            "Source/LBM3D/MassReduction.H": {
                "consumer",
                "layout-limits",
                "13",
                "27",
                "34",
                "61-mixed-sponge",
                "71",
            },
            "Source/IBM/ReflectedStorage.H": {
                "81",
                "34",
                "routes1",
                "routes4",
                "gradient-contract",
            },
            "Source/IBM/PressurePlan.cpp": {"74", "eb-wmles", "71", "T71-les"},
            "Source/IBM/WallVelocityPlan.cpp": {"74", "eb-wmles", "71", "T71-les"},
            "Source/IBM/ReflectedTargetRoutes.cpp": {"74", "T76", "eb-wmles"},
            "Source/Case/BlockCellLookup.H": {
                "27",
                "31",
                "34",
                "58",
                "69",
                "70",
                "72",
                "82",
                "routes4",
                "61-base",
                "T76",
            },
            "Source/Case/OwnedBoxes.H": {
                "regions",
                "34",
                "72",
                "78",
                "T76",
                "fwh-p4",
                "fwh-p5",
            },
            "Source/Case/BodyLookup.H": {"bodies", "34", "71", "fwh-p4", "fwh-p5"},
            "Source/Case/GridQuery.H": {
                "bodies",
                "routes4",
                "T16",
                "fwh-p5",
                "field-io",
            },
            "Source/LBM3D/DeviceTable.H": {
                "composite-force",
                "78",
                "11",
                "18",
                "22",
                "31",
                "34",
                "82",
                "routes2",
                "61-mixed-sponge",
            },
            "Source/Solver/PhysicalStateDiagnostics.cpp": {"layout-limits", "fwh-p5"},
            "Source/Solver/CompositeMetrics.cpp": {"composite-force"},
            "Source/Solver/MetricReduction.H": {"composite-force"},
            "Tests/Core/composite_force_contract.cpp": {"composite-force"},
            "Source/Solver/FixedHierarchyDriver.cpp": {"sponge-guard"},
            "Tests/Core/interface_diagnostics.cpp": {"diag", "sponge-guard"},
            "Source/Input/StagedTextFile.H": {"T77", "75", "probe-fault"},
            "Tests/Preprocess/compare_spatial.py": {"67", "70", "stl-contract"},
        }.items():
            with self.subTest(path=path):
                plan = regression.plan([path])
                self.assertLessEqual(tasks, set(plan["jobs"]) | set(plan["additional"]))

    def test_reflected_exchange(self):
        consumers = regression.plan(
            [
                "Source/IBM/ReflectedPopulationGather.H",
                "Source/IBM/ReflectedTargetRoutes.H",
            ]
        )
        for name in ("ReflectedExchange", "ReflectedSampleIndex"):
            shared = regression.plan([f"Source/IBM/{name}.H"])
            for group in ("jobs", "additional"):
                self.assertEqual(set(shared[group]), set(consumers[group]))

    def test_population_messages(self):
        shared = regression.plan(["Source/LBM3D/PopulationMessages.H"])
        callers = regression.plan(
            ["Source/LBM3D/HaloExchange.H", "Source/Refinement/CoarseFineExchange.H"]
        )
        for group in ("jobs", "additional"):
            self.assertEqual(set(shared[group]), set(callers[group]))

    def test_implied_targets(self):
        plan = regression.plan(
            ["Source/Sampling/PointGather.H", "Source/Sampling/SamplePoints.cpp"]
        )
        self.assertEqual(plan["arguments"]["82"], ["--only", "segments"])
        for name in ("run", "preprocess"):
            paths = [f"Examples/ChannelWMLES/{name}.inputs"]
            plan = regression.plan(paths)
            self.assertEqual(
                plan["arguments"]["channel"], ["--only", "input", "--only", "restart"]
            )
            self.assertEqual(
                regression.build_batch(plan, ["channel"])["targets"]["GPU"], ["exaflow"]
            )
            for broad in (
                regression.plan(paths, full=True),
                regression.plan(paths, core_only=True),
                regression.plan(paths + ["Tests/Core/channel_wmles.py"]),
            ):
                self.assertNotIn("channel", broad["arguments"])
            self.assertIn(
                "lbm3d_channel_wmles",
                regression.build_batch(broad, ["channel"])["targets"]["GPU"],
            )

    def test_generated_commands_keep_default_mapping(self):
        plan = regression.plan(["Source/Application/RunPlan.cpp"])
        batch = regression.build_batch(plan, ["75", "83"])
        for job, focus in (("75", "restart"), ("83", "control")):
            with self.subTest(job=job):
                first = regression.first_pass(plan, focus)
                for selected in (batch, first):
                    command = selected["fixture_commands"][job]
                    self.assertEqual(command.split().count("--default-mapping-only"), 1)

    def test_focus_preserves_obligations_and_layout(self):
        plan = regression.plan(["Source/Solver/FixedHierarchyDriver.cpp"])
        initial = json.dumps(plan)
        batch = regression.first_pass(plan, "restart")
        self.assertEqual(json.dumps(plan), initial)
        self.assertEqual(
            set(batch["remaining"]), plan["jobs"].keys() | plan["additional"].keys()
        )
        self.assertEqual(
            batch["targets"],
            {"CPU": ["lbm3d_preprocess_contract"], "GPU": ["lbm3d_solver_contract"]},
        )
        self.assertIn(
            "--only refined --section restart", batch["fixture_commands"]["75"]
        )
        self.assertNotIn(
            "lbm3d_solver_contract",
            regression.first_pass(plan, "segments")["targets"]["GPU"],
        )
        self.assertIn(
            "lbm3d_solver_contract",
            regression.first_pass(plan, "restart-paths")["targets"]["GPU"],
        )

    def test_startup_reproduction_and_driver_focus(self):
        for paths in (
            ["Source/Solver/RunControl.cpp"],
            ["Source/Application/Checkpoint.cpp"],
            ["Source/Solver/RunControl.H", "Source/Application/Checkpoint.cpp"],
        ):
            plan = regression.plan(paths)
            self.assertTrue(
                {"restart-time", "restart"}.intersection(plan["arguments"]["user"])
            )
            self.assertEqual(
                regression.first_pass(plan, "restart-time")["jobs"], ["user"]
            )
        plan = regression.plan(
            ["Tests/Core/T75_checkpoint.py", "Tests/Core/T10_lifecycle_contract.py"]
        )
        full = regression.build_batch(plan, [])["fixture_commands"]
        self.assertNotIn("--subfiling", full["75"])
        self.assertIn(
            "--section restart",
            regression.first_pass(plan, "restart")["fixture_commands"]["75"],
        )
        self.assertIn(
            '"$T10_RUN-control"',
            regression.first_pass(plan, "control")["fixture_commands"]["10"],
        )
        self.assertIn('"$T10_RUN"', full["10"])

    def test_archive_migration_and_surface_dependencies(self):
        paths = [
            "Source/CaseIO/Subfiles.H",
            "Source/CaseIO/Subfiling.H",
            "Postprocess/FWH/subfiles.py",
        ]
        for old in paths:
            replacement = (
                "Postprocess/FWH/mpio.py"
                if old.endswith(".py")
                else "Source/CaseIO/Mpio.H"
            )
            self.assertEqual(regression.affected(old), regression.affected(replacement))
        paths.extend(["Source/CaseIO/Mpio.H", "Postprocess/FWH/mpio.py"])
        self.assertFalse(regression.plan(paths)["unmapped"])
        for name in ("Case/PeerCounts", "Case/PeerPayload", "Sampling/SampleStorage"):
            self.assertIn("fwh-p3", regression.plan([f"Source/{name}.H"])["additional"])
        self.assertIsNone(regression.affected("Source/CaseIO/Unregistered.H"))

    def test_mpio_only_storage_selection(self):
        for plan in (
            regression.plan([], full=True),
            regression.plan(["Source/CaseIO/Mpio.H"]),
        ):
            self.assertIn("75", plan["jobs"])
            self.assertIn("fwh-p3", plan["additional"])
            self.assertIn("fwh-p5", plan["additional"])
            command = json.dumps(plan["additional_commands"])
            self.assertNotIn("--subfiling", command)
            self.assertNotIn("--mpio-only", command)
        plan = regression.plan(["Tests/Core/T75_checkpoint.py"])
        self.assertIn(
            "--section integrity",
            regression.first_pass(plan, "integrity")["fixture_commands"]["75"],
        )

    def test_caseio_storage_consumers(self):
        series = "Source/CaseIO/ParallelSeries.H"
        for other in (
            "Source/Output/ParallelSeries.H",
            "Source/CaseIO/SeriesScalar.H",
            "Source/CaseIO/ParallelSeries.cpp",
        ):
            self.assertEqual(regression.affected(other), regression.affected(series))
        self.assertEqual(
            regression.affected("Source/CaseIO/ArchiveIO.H"),
            regression.affected("Source/CaseIO/Mpio.H"),
        )
        selected = regression.plan([series])
        self.assertLessEqual({"78", "79", "80", "82"}, selected["jobs"].keys())
        self.assertLessEqual(
            {"field-io", "mesh-contract", "fwh-p3", "fwh-p4", "fwh-p5"},
            selected["additional"].keys(),
        )
        shared = regression.plan(["Source/CaseIO/Hdf5Storage.H"])
        consumers = regression.plan([series, "Source/CaseIO/Hdf5Archive.cpp"])
        self.assertFalse(shared["unmapped"] or consumers["unmapped"])
        for group in ("jobs", "additional"):
            self.assertEqual(set(shared[group]), set(consumers[group]))
        self.assertEqual(shared["arguments"], consumers["arguments"])

    def test_single_repair_tool_change_also_selects_checkpoint_fixtures(self):
        for path in (
            "Postprocess/FWH/Pack.cpp",
            "Source/CaseIO/RepairImage.H",
            "Source/CaseIO/RepairImage.cpp",
        ):
            with self.subTest(path=path):
                selected = regression.plan([path])
                self.assertFalse(selected["unmapped"])
                required = {"build", "verify-state", "fwh-p3", "fwh-p4"}
                if regression.ACOUSTIC_JOBS:
                    required.update({"fwh-p4-p6", "fwh-p6-delivery"})
                self.assertLessEqual(required, selected["additional"].keys())
                core = regression.plan([path], core_only=True)
                self.assertIn("verify-state", core["additional"])

    def test_focus_rejects_ineligible_jobs(self):
        paths = ["Tests/Core/T75_checkpoint.py"]
        for plan, focus in (
            (regression.plan([], full=True), "model"),
            (regression.plan(paths, core_only=True), "model"),
            (regression.plan(paths, review={"pending": {"75": "blocked"}}), "restart"),
            (regression.plan(["Source/Output/ProbeSeries.cpp"]), "restart-paths"),
            (regression.plan([*paths, "unknown.cpp"]), "restart"),
        ):
            with self.assertRaises(ValueError):
                regression.first_pass(plan, focus)

    def test_incremental_build_batches(self):
        plan = regression.plan(["Source/Output/ProbeSeries.cpp"])
        initial = json.dumps(plan)
        first = regression.build_batch(plan, ["22", "22"])
        self.assertEqual(
            first["targets"],
            {"CPU": ["lbm3d_preprocess_contract"], "GPU": ["lbm3d_solver_contract"]},
        )
        self.assertEqual(
            first["remaining"],
            ["17", "82", "T84", "backend-parity", "probe-fault", "user"],
        )
        batch = regression.build_batch(plan, [])
        self.assertEqual(batch["remaining"], [])
        self.assertEqual(batch["targets"]["TEST"], ["exaflow", "lbm3d_compare_state"])
        self.assertEqual(batch["targets"]["CPU_SOLVER"], ["exaflow"])
        self.assertEqual(
            batch["targets"]["GPU"],
            ["exaflow", "lbm3d_final_state_contract", "lbm3d_solver_contract"],
        )
        self.assertEqual(json.dumps(plan), initial)

    def test_sphere_checkpoint_and_output_batch(self):
        jobs = "15 17 22 33 34 70 75 78 78write 79 80 82 83 user T77 pv".split()
        manual = "fault fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-p5".split()
        paths = ["Source/CaseIO/Hdf5Archive.cpp"]
        plan = regression.plan(paths)
        plan["jobs"] = {key: paths for key in jobs + manual if key in regression.JOBS}
        plan["additional"] = {
            key: paths for key in jobs + manual if key in regression.EXTRA
        }
        plan["arguments"] = {
            "82": ["--only", "paths", "--only", "restart"],
            "user": ["--only", "fields", "--only", "probes"],
            "17": ["--only", "probes"],
        }
        initial = json.dumps(plan)
        batch = regression.build_batch(plan, [])
        self.assertEqual(batch["jobs"], sorted(jobs))
        self.assertEqual(batch["remaining"], manual)
        self.assertEqual(batch["manual"], manual)
        self.assertEqual(
            batch["external"],
            {
                "pv": ["pvpython"],
                "79": ["numpy", "h5py", "pvpython"],
                "T77": ["mpicxx"],
            },
        )
        self.assertEqual(
            batch["targets"],
            {
                "CPU": [
                    "exaflow_preprocess",
                    "lbm3d_eb_package_contract",
                    "lbm3d_preprocess_contract",
                ],
                "GPU": [
                    "exaflow",
                    "lbm3d_final_state_contract",
                    "lbm3d_refinement_package_contract",
                    "lbm3d_reflected_transport_distributed_contract",
                    "lbm3d_solver_contract",
                ],
                "TEST": ["lbm3d_refined_surfel_contract", "lbm3d_solver_contract"],
            },
        )
        self.assertIn("--only fields --only probes", batch["fixture_commands"]["user"])
        self.assertEqual(json.dumps(plan), initial)
        for item, expected in (
            ("34", ["33", "34"]),
            ("T77", ["78write", "T77"]),
            ("80", ["78write", "80"]),
        ):
            self.assertEqual(
                regression.build_batch(plan, [item, item])["jobs"], expected
            )
        with self.assertRaisesRegex(ValueError, "单独核对"):
            regression.build_batch(plan, ["fault"])
        plan["jobs"]["unregistered"] = paths
        with self.assertRaisesRegex(ValueError, "unregistered"):
            regression.build_batch(plan, [])

    def test_checkpoint_build_inputs(self):
        probe = "Source/Output/ProbeSeries.cpp"
        for paths, contract in (
            ([probe], False),
            ([probe, "Source/Input/StagedTextFile.H"], True),
            (["Tests/Core/T82_probe_checkpoint.py"], True),
        ):
            batch = regression.build_batch(regression.plan(paths), ["82"])
            self.assertEqual(batch["targets"]["CPU"], ["exaflow_preprocess"])
            expected = ["exaflow", "lbm3d_solver_contract"] if contract else ["exaflow"]
            self.assertEqual(batch["targets"]["GPU"], expected)

    def test_one_invocation_per_fixture(self):
        plan = regression.plan(
            [
                "Source/Solver/SingleLevelDriver.cpp",
                "Source/Output/ProbeSeries.cpp",
                "Source/Model/BoundaryConditions.H",
            ]
        )
        runs = regression.build_batch(plan, ["82", "83", "user", "82"])[
            "fixture_commands"
        ]
        self.assertEqual(set(runs), {"82", "83", "user"})
        for job, command in runs.items():
            self.assertEqual(command.count("python3"), 1)
            self.assertTrue(command.endswith(" ".join(plan["arguments"][job])))
        self.assertIn("--only control --only segments", runs["82"])
        self.assertNotIn("--contract-solver", runs["82"])
        self.assertIn("--only inlet --only input", runs["83"])

    def test_agent_config_only_needs_local_checks(self):
        configs = [
            ".codex/agents/exaflow-architect.toml",
            ".codex/agents/exaflow-engineering.toml",
            ".codex/agents/exaflow-hpc.toml",
            ".codex/agents/exaflow-numerics.toml",
            ".codex/agents/lbm3d-stabilization.toml",
            ".codex/config.toml",
        ]
        plan = regression.plan(configs)
        self.assertEqual(plan["local_only"], configs)
        self.assertFalse(plan["jobs"] or plan["additional"] or plan["unmapped"])

        source = "Source/Output/ProbeSeries.cpp"
        unknown = ".codex/agents/new-role.toml"
        combined = regression.plan([*configs, source, unknown])
        self.assertEqual(combined["unmapped"], [unknown])
        expected = regression.plan([source])
        for field in ("jobs", "additional", "arguments"):
            self.assertEqual(combined[field], expected[field])

    def test_build_scope(self):
        for path in (
            "Tools/plan_regression.py",
            "Benchmarks/TGV3D/T08_gpu_smoke_unit.py",
        ):
            self.assertEqual(
                regression.build_batch(regression.plan([path]), [])["targets"], {}
            )
        for plan, jobs in (
            (regression.plan(["Source/Output/ProbeSeries.cpp"]), ["08"]),
            (regression.plan(["CMakeLists.txt"]), []),
            (regression.plan(["Source/Unknown/New.cpp"]), []),
            (regression.plan([], full=True), ["22"]),
        ):
            with self.assertRaises(ValueError):
                regression.build_batch(plan, jobs)

    def test_named_body_sdk_reader(self):
        for script in ("T70_eb_package.py", "named_bodies.py", "eb_package.cpp"):
            plan = regression.plan([f"Tests/Preprocess/{script}"])
            batch = regression.build_batch(plan, ["bodies"])
            reader = "lbm3d_eb_package_contract"
            self.assertIn(reader, batch["targets"]["CPU"])
            self.assertIn(reader, batch["fixture_commands"]["bodies"])

    def test_gather_contract(self):
        target = "lbm3d_reflected_population_gather_contract"
        test = regression.plan(["Tests/IBM/reflected_population_gather.cpp"])
        self.assertTrue({"33", "73"} <= test["jobs"].keys())
        self.assertIn(target, regression.build_batch(test, [])["targets"]["GPU"])
        for path in (
            "Source/IBM/LocalBoxJobs.H",
            "Source/IBM/ReflectedStorage.H",
            "Source/IBM/ReflectedPopulationGather.cpp",
            "Source/IBM/PostCollisionCellSampler.H",
            "Source/LBM3D/BoundaryPlan.H",
            "Tests/Core/TestMesh.H",
            "Tests/IBM/inputs_reflected_16",
        ):
            plan = regression.plan([path])
            self.assertEqual(
                regression.build_batch(plan, ["gather-contract"])["targets"],
                {"GPU": [target]},
                path,
            )
        self.assertIn("gather-contract", regression.plan([], full=True)["additional"])

    def test_gradient_contracts(self):
        test = regression.plan(["Tests/IBM/population_gradient_plan.cpp"])
        self.assertEqual(set(test["additional"]), {"gradient-contract"})
        self.assertFalse(test["jobs"] or test["unmapped"])
        shared = regression.plan(["Source/Preprocess/PopulationGradientPlan.H"])
        self.assertIn("gradient-contract", shared["additional"])
        self.assertIn("69", shared["jobs"])
        kernel = regression.plan(["Source/IBM/ReflectedPopulationGpu.cpp"])
        self.assertIn("gradient-contract", kernel["additional"])

    def test_stl_contracts(self):
        test = regression.plan(["Tests/Preprocess/distributed_records.cpp"])
        self.assertEqual(set(test["additional"]), {"stl-contract"})
        self.assertFalse(test["jobs"] or test["unmapped"])
        shared = regression.plan(["Source/Preprocess/DistributedRecords.cpp"])
        self.assertIn("stl-contract", shared["additional"])
        self.assertIn("69", shared["jobs"])

    def test_tunnel_scope(self):
        for file, required in {
            "test_plan.py": {"p0-unit"},
            "report.py": {"p0-report"},
            "view.py": {"p0-unit", "p0-report"},
            "plan.py": {"p0-unit", "p0-run", "p0-report"},
            "trial.py": {"p0-unit", "p0-run", "p0-report"},
            "verify_substeps.py": {"p0-substeps"},
            "workflow.py": {"p0-unit", "p0-run"},
            "trial.json": {"p0-unit", "p0-run"},
        }.items():
            path = "Tools/AcousticTunnel/" + file
            with self.subTest(path=path):
                result = regression.plan([path])
                self.assertEqual(set(result["additional"]), required)
                self.assertFalse(result["jobs"] or result["unmapped"])
                self.assertEqual(
                    set(regression.plan([path], core_only=True)["excluded"]), required
                )
        for template in ("FixedSTL/external.inputs", "NonconvexSTL/body.stl"):
            result = regression.plan(["Examples/" + template])
            self.assertIn("installed", result["jobs"])
            self.assertIn("p0-run", result["additional"])
        self.assertNotIn(
            "p0-run", regression.plan(["Examples/FixedSTL/body.stl"])["additional"]
        )
        unknown = "Tools/AcousticTunnel/unknown.py"
        self.assertEqual(regression.plan([unknown])["unmapped"], [unknown])

    def test_planar_les_fwh(self):
        paths = [
            "Source/Application/Checkpoint.cpp",
            "Source/Application/PlanarProfile.cpp",
            "Source/Application/RunDiagnostics.cpp",
            "Source/Application/RunPlan.cpp",
            "Tests/FWH/check_planar_les.py",
        ]
        self.assertEqual(regression.plan(paths)["additional"]["fwh-planar"], paths)
        self.assertIn("fwh-planar", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-planar", regression.plan(paths, core_only=True)["excluded"])

    def test_field_plans(self):
        for name in ("MeshLayout", "FieldBuffer"):
            mesh = regression.plan([f"Source/Output/{name}.H"])
            self.assertLessEqual(
                {"mesh-contract", "field-io"}, mesh["additional"].keys()
            )
        sampler = regression.plan(["Source/Sampling/SurfelSampler.cpp"])
        self.assertLessEqual({"67", "73", "78", "80"}, sampler["jobs"].keys())

    def test_preprocess_eb_dependencies(self):
        for path in (
            "Tests/Preprocess/archive_contract.cpp",
            "Source/Case/ArchiveCollectives.H",
            "Source/CaseIO/Mpio.H",
            "Source/CaseIO/Hdf5Archive.cpp",
        ):
            self.assertIn("70", regression.plan([path])["jobs"], path)
        for path in ("Preprocess/EbSubdivisions.H", "CaseIO/GeneratedPackage.H"):
            plan = regression.plan(["Source/" + path])
            self.assertLessEqual(
                {"regions", "58", "69", "70", "83"}, plan["jobs"].keys()
            )
            self.assertLessEqual(
                {"preprocess-capacity", "bodies"}, plan["additional"].keys()
            )
        writer = regression.plan(["Source/CaseIO/GeneratedPackage.H"])
        self.assertLessEqual({"33", "67", "78", "80"}, writer["jobs"].keys())
        self.assertLessEqual({"T76", "fwh-p4"}, writer["additional"].keys())

    def test_owned_record_index(self):
        plan = regression.plan(["Source/CaseIO/OwnedRecordIndex.H"])
        self.assertLessEqual({"33", "58", "67", "70", "78", "80"}, plan["jobs"].keys())
        self.assertLessEqual({"T76", "fwh-p4"}, plan["additional"].keys())

    def test_surface_support_lifecycle(self):
        for path in (
            "Sampling/SurfaceSupport.cpp",
            "Case/SurfaceStencil.H",
            "Sampling/CentroidBudget.H",
            "CaseIO/SurfaceSupportArchive.cpp",
            "CaseIO/RecordView.H",
        ):
            jobs = regression.plan(["Source/" + path])["jobs"]
            self.assertLessEqual({"67", "78", "80"}, jobs.keys())

    def test_fwh_solid_r0(self):
        scripts = ["Tests/FWH/check_p4_r0.py", "Tests/FWH/p4_r0_fixture.py"]
        self.assertEqual(
            regression.plan(scripts)["additional"],
            {"fwh-p4-r0": scripts, "fwh-p4-r4": [scripts[1]]},
        )
        for stem in ("SolidSurface", "CentroidFit", "SurfelSampler", "OutputMask"):
            paths = [f"Source/Sampling/{stem}.H"]
            self.assertIn("fwh-p4-r0", regression.plan(paths)["additional"])
            self.assertIn(
                "fwh-p4-r0", regression.plan(paths, core_only=True)["excluded"]
            )
        self.assertIn("fwh-p4-r0", regression.plan([], full=True)["additional"])

    def test_local_box_job_consumers(self):
        shared = regression.plan(["Source/IBM/LocalBoxJobs.H"])
        consumers = regression.plan(
            [
                "Source/IBM/PostCollisionCellSampler.cpp",
                "Source/IBM/ReflectedTargetWriter.cpp",
            ]
        )
        self.assertFalse(shared["unmapped"] or consumers["unmapped"])
        for group in ("jobs", "additional"):
            self.assertEqual(set(shared[group]), set(consumers[group]))
        self.assertEqual(shared["arguments"], consumers["arguments"])

    def test_peer_layout_consumers(self):
        shared = regression.plan(["Source/Case/PeerLayout.H"])
        consumers = regression.plan(
            [
                "Source/IBM/MpiOffsets.H",
                "Source/Preprocess/DistributedRecords.cpp",
                "Source/Output/ScientificOutput.cpp",
                "Source/Sampling/SamplePointPlan.cpp",
                "Source/Sampling/IntegrationSurfaceObserver.H",
                "Source/Sampling/SolidSurface.H",
                "Tests/Core/layout_limits.cpp",
            ]
        )
        self.assertFalse(shared["unmapped"] or consumers["unmapped"])
        for group in ("jobs", "additional"):
            self.assertEqual(set(shared[group]), set(consumers[group]))
        self.assertEqual(shared["arguments"], consumers["arguments"])

    def test_peer_payload_consumers(self):
        plan = regression.plan(["Source/Case/PeerPayload.H"])
        self.assertFalse(plan["unmapped"])
        consumers = regression.plan(
            [
                "Source/Preprocess/DistributedRecords.cpp",
                "Tests/Preprocess/distributed_records.cpp",
                "Source/IBM/MpiOffsets.H",
                "Source/Sampling/SurfaceSupport.cpp",
                "Source/Sampling/IntegrationSurfaceObserver.H",
            ]
        )
        for group in ("jobs", "additional"):
            self.assertEqual(set(plan[group]), set(consumers[group]))
        self.assertEqual(plan["arguments"], consumers["arguments"])

    def test_peer_exchange_consumers(self):
        shared = regression.plan(["Source/Case/PeerExchange.H"])
        consumers = regression.plan(
            [
                "Source/IBM/ReflectedExchange.H",
                "Source/Sampling/IntegrationSurfaceObserver.H",
                "Source/Sampling/SolidSurface.H",
            ]
        )
        self.assertFalse(shared["unmapped"] or consumers["unmapped"])
        for group in ("jobs", "additional"):
            self.assertEqual(set(shared[group]), set(consumers[group]))
        self.assertEqual(shared["arguments"], consumers["arguments"])

    def test_surface_exchange_consumers(self):
        jobs = regression.plan(["Source/Sampling/SurfaceExchange.H"])["additional"]
        for name in ("fwh-p3", "fwh-p4", "fwh-p4-r3", "fwh-p5"):
            self.assertIn(name, jobs)

    def test_fwh_solid_r3(self):
        paths = [
            "Source/Sampling/CentroidFit.H",
            "Source/Sampling/SolidSurface.H",
            "Source/Sampling/SurfelSampler.cpp",
            "Source/CaseIO/ParallelSeries.H",
            "Tests/FWH/check_p4_r3.py",
        ]
        self.assertEqual(
            regression.plan(paths)["additional"]["fwh-p4-r3"], sorted(paths)
        )
        self.assertIn("fwh-p4-r3", regression.plan(paths, core_only=True)["excluded"])
        self.assertIn("fwh-p4-r3", regression.plan([], full=True)["additional"])

    def test_fwh_solid_r4(self):
        paths = [
            "Source/Sampling/CentroidFit.H",
            "Source/Sampling/SolidSurface.H",
            "Source/Sampling/SurfelSampler.cpp",
            "Examples/FixedSTL/body.stl",
            "Tests/FWH/check_p4_r4.py",
            "Tests/FWH/p4_r0_fixture.py",
        ]
        self.assertEqual(
            regression.plan(paths)["additional"]["fwh-p4-r4"], sorted(paths)
        )
        self.assertIn("fwh-p4-r4", regression.plan(paths, core_only=True)["excluded"])
        self.assertIn("fwh-p4-r4", regression.plan([], full=True)["additional"])
        for key, expected in [
            ("Tests/IBM/centroid_reference.sha256", {"67", "78", "80"}),
            ("Tests/Core/centroid_samples.sha256", {"67", "80"}),
        ]:
            self.assertLessEqual(expected, regression.plan([key])["jobs"].keys())

    def test_rotor_delivery(self):
        paths = [
            "Tests/FWH/P5_C1.md",
            "Tests/FWH/P5_C2.md",
            "Tests/FWH/P5_C3.md",
            "Tests/FWH/P5_C31.md",
            "Tests/FWH/P5_C4_C5.md",
            "Tests/FWH/P5_C6.md",
            "Tests/FWH/P5_F4.md",
            "Docs/FWH-P5-release-review.md",
            "Tests/FWH/P5_candidate.sha256",
            "Tests/FWH/p5/check_delivery.py",
            "Tests/FWH/p5/check_joint.py",
            "Tests/FWH/p5/check_online.py",
            "Tests/FWH/p5/check_c3.py",
            "Tests/FWH/p5/region_case.cpp",
            "Tests/FWH/p5/verify.py",
            "Tests/FWH/p5/supports.sh",
            "Tests/FWH/p5/supports.cpp",
            "Tests/FWH/p5/clock.cpp",
            "Docs/FWH-P5-independent.md",
        ]
        for path in paths:
            self.assertTrue((regression.ROOT / path).is_file(), path)
        self.assertEqual(regression.plan(paths)["additional"], {"fwh-p5": sorted(paths)})
        self.assertIn("fwh-p5", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-p5", regression.plan(paths, core_only=True)["excluded"])

    def test_odd_links_include_checkpoint_consumers(self):
        plan = regression.plan(["Source/LBM3D/OddBoundaryLinks.H"])
        self.assertTrue({"13", "24", "75", "82"} <= plan["jobs"].keys())
        self.assertTrue({"fwh-p5", "T84"} <= plan["additional"].keys())
        self.assertEqual(
            set(plan["arguments"]["user"][1::2]), {"boundary", "walls", "restart"}
        )

    def test_region_contract(self):
        for path in (
            "Source/Application/JointSurfacePlan.cpp",
            "Source/Application/CheckpointBlocks.H",
            "Source/Application/JointSurfacePlan.H",
            "Source/Sampling/StepObserver.H",
            "Source/Model/CaseRegion.H",
            "Source/CaseIO/CasePackage.cpp",
            "Source/Solver/MultiRegionDriver.H",
            "Source/Application/RunDiagnostics.cpp",
            "Tests/PackageConsumer/regions.cpp",
        ):
            self.assertIn("fwh-p5", regression.plan([path])["additional"], path)

    def test_fwh_box(self):
        jobs = regression.plan(["Source/Sampling/SurfaceRows.H"])["additional"]
        self.assertEqual(
            jobs.keys(),
            regression.plan(["Source/Sampling/SurfaceCollectives.H"])[
                "additional"
            ].keys(),
        )
        self.assertTrue(
            {"fwh-p3", "fwh-p4", "fwh-p4-r3", "fwh-p4-r4", "fwh-p5"} <= jobs.keys()
        )
        inputs = [
            "Source/Sampling/IntegrationBox.H",
            "Source/Sampling/IntegrationSurfaceObserver.H",
            "Tests/FWH/check_p3.py",
            "Source/Output/SurfaceSeries.cpp",
            "Source/Application/SurfacePlan.cpp",
            "Tests/FWH/check_p3_archive.py",
            "Tests/FWH/check_p3_r0.py",
            "Tests/FWH/check_p3_r1.py",
            "Tests/FWH/check_p3_r2.py",
            "Tests/FWH/P3Archive.cpp",
            "Tests/FWH/P3Fault.cpp",
            "Tests/FWH/P3Traffic.cpp",
            "Tests/FWH/check_p3_history.py",
            "Tests/FWH/check_p3_r3.py",
            "Source/Sampling/SurfaceData.H",
            "Postprocess/FWH/repair.py",
            "Tests/FWH/read_p3_paraview.py",
            "Tests/FWH/P3Geometry.cpp",
        ]
        result = regression.plan(inputs)
        self.assertEqual(
            result["additional"],
            {
                "fwh-p5": sorted([inputs[3], inputs[4], inputs[14], inputs[15]]),
                "backend-parity": sorted([inputs[2], inputs[3]]),
                "fwh-p3": sorted(inputs),
                "fwh-planar": sorted([inputs[2], inputs[4]]),
                "fwh-p4": sorted([*inputs[:6], *inputs[14:17]]),
                "fwh-p4-r0": [inputs[4]],
                "T76": [inputs[4]],
                **(
                    {"fwh-p4-p6": [inputs[2]], "fwh-p6-delivery": [inputs[15]]}
                    if regression.ACOUSTIC_JOBS
                    else {}
                ),
                "fwh-p4-r3": sorted(inputs[2:5]),
                "fwh-p4-r4": sorted([*inputs[2:5], inputs[14]]),
            },
        )
        self.assertEqual(set(result["jobs"]), {"82", "consumer"})
        self.assertFalse(result["unmapped"])
        self.assertIn("fwh-p3", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-p3", regression.plan(inputs, core_only=True)["excluded"])

    def test_les_restart_selection(self):
        model = "Source/LBM3D/Smagorinsky.H"
        helper = "Tests/Core/T75_checkpoint.py"
        for path in (model, helper, "Benchmarks/RefinedSphere3D/block_archive.py"):
            plan = regression.plan([path])
            self.assertEqual(
                plan["additional_commands"]["fwh-p3"], regression.P3_COMMANDS["les"]
            )
        self.assertIn("75", regression.plan([helper])["jobs"])
        self.assertIn("fwh-planar", regression.plan([helper])["additional"])
        self.assertIn("fwh-p3", regression.plan([model], core_only=True)["excluded"])
        for other in ("Tests/FWH/check_p3.py", "Tests/FWH/check_p3_r0.py"):
            plan = regression.plan([model, other, model])
            cmd = plan["additional_commands"]["fwh-p3"]
            self.assertIn("--with-p3-r0", cmd)
            self.assertNotIn("--les-restart", cmd)

    def test_native_density_selection(self):
        source = "Source/Output/SurfelSurfaceDensity.cpp"
        inputs = "Examples/FixedSTL/run.inputs"
        for path in (source, inputs, "Source/Application/SurfelRunAdapter.cpp"):
            plan = regression.plan([path])
            self.assertEqual(
                plan["additional_commands"]["fwh-p4"], regression.P4_NATIVE
            )
        for changes in ([source, "Tests/FWH/check_p4.py"], [inputs, "unknown.xyz"]):
            plan = regression.plan(changes)
            self.assertIn("fwh-p4", plan["additional"])
            self.assertNotIn("fwh-p4", plan["additional_commands"])
        self.assertIn("fwh-p4", regression.plan([source], core_only=True)["excluded"])

    def test_observer_cross_checks_build_only_production_pair(self):
        observer = "Source/Sampling/StepObserver.H"
        jobs = ["fwh-p3", "fwh-p4"]
        plan = regression.plan([observer, observer])
        batch = regression.build_batch(plan, jobs)
        self.assertEqual(
            batch["targets"], {"CPU": ["exaflow_preprocess"], "GPU": ["exaflow"]}
        )
        self.assertIn("T84", batch["remaining"])
        with patch("builtins.print") as output:
            regression.show({**plan, "build_batch": batch}, explain=False)
        for job, flag in zip(jobs, ["--les-restart", "--native-only"]):
            command = batch["fixture_commands"][job]
            self.assertEqual(str(output.call_args_list).count(flag), 1)
            self.assertEqual(command.count(flag), 1)
            self.assertIn('"$CPU/exaflow_preprocess"', command)
            self.assertIn('"$GPU/exaflow"', command)
            self.assertIn(job, regression.plan([observer], core_only=True)["excluded"])
        for script in ("check_p3.py", "P3Geometry.cpp", "check_p4.py"):
            combined = regression.plan([observer, "Tests/FWH/" + script])
            with self.assertRaisesRegex(ValueError, "单独核对构建入口"):
                regression.build_batch(combined, jobs)

    def test_p3_quick_dependencies(self):
        def commands(*files, full=False):
            paths = ["Tests/FWH/" + name for name in files]
            result = regression.plan(paths, full=full)
            return result["additional_commands"]["fwh-p3"].split(" && ")

        p3 = regression.P3_COMMANDS
        self.assertIn("--with-p3", p3["r0"])
        self.assertEqual(commands("check_p3_r1.py"), [p3["r1"]])
        self.assertEqual(commands("check_p3_r3.py"), [p3["r2"], p3["history"]])
        geometry = commands("P3Geometry.cpp")
        tool = regression.plan(["Tools/incremental_build.py"])
        self.assertEqual(
            tool["additional_commands"]["fwh-p3"].split(" && "),
            geometry + [p3["r2"], p3["history"]],
        )
        self.assertEqual(len(geometry), 2)
        self.assertTrue(all("lbm3d_p3_geometry" in step for step in geometry))
        self.assertEqual(
            commands("P3Geometry.cpp", "P3Fault.cpp"), geometry + [p3["r2"]]
        )
        self.assertEqual(
            commands("P3Geometry.cpp", "check_p3_r0.py"), commands("check_p3_r0.py")
        )
        shared = p3["r1"] + " --with-p3-r0"
        self.assertEqual(commands("check_p3_r0.py"), [shared, p3["history"]])
        self.assertEqual(
            commands("P3Fault.cpp", "P3Archive.cpp", "P3Traffic.cpp"),
            [p3["r2"], p3["history"]],
        )
        all_jobs = [shared, p3["archive"], p3["r2"], p3["history"]]
        self.assertEqual(commands("check_p3.py", "P3Fault.cpp"), all_jobs)
        release = commands("P3Fault.cpp", full=True)
        self.assertEqual(len(release), 6)
        self.assertNotIn("--with-p3", " ".join(release))
        self.assertEqual(commands("P3Fault.cpp", "unknown.cpp"), release)

    def test_model_fixture_inputs(self):
        sphere = "Examples/RefinedSphere3D/body.stl"
        tgv = "Examples/TGV3D/run.inputs"

        def models(*paths, full=False, core_only=False):
            result = regression.plan(list(paths), full=full, core_only=core_only)
            return result["arguments"].get("smaginput", [])[1::2]

        batch = regression.build_batch(regression.plan([sphere]), ["smaginput"])
        self.assertEqual(batch["targets"]["GPU"], ["lbm3d_solver_contract"])
        self.assertIn(
            'lbm3d_solver_contract" --only sponge',
            batch["fixture_commands"]["smaginput"],
        )
        for name in ("Tests/Core/T84_step_observer.py", "Benchmarks/TGV3D/rank_gpu.py"):
            self.assertIn("fwh-p3", regression.plan([name])["additional"])
        self.assertEqual(models(sphere), ["sponge"])
        self.assertEqual(models(tgv), ["eb", "invalid", "models"])
        self.assertEqual(models(tgv, sphere), ["eb", "invalid", "models", "sponge"])
        self.assertFalse(models(sphere, "Tests/Core/smagorinsky_inputs.py"))
        self.assertFalse(models(sphere, "unknown.cpp"))
        self.assertFalse(models(sphere, full=True))
        self.assertFalse(models(sphere, core_only=True))

    def test_fwh_reference_scope(self):
        inputs = [
            "Tests/FWH/reference/dual_rotor.json",
            "Tests/FWH/reference/analytic.jsonl",
            "Docs/fwh-task.md",
            "Docs/fwh-acceptance.csv",
            "Source/SurfaceSampling.md",
            "Tests/FWH/check_p2a.py",
            "Tests/FWH/p2a_fixture.py",
            "Tests/FWH/p2a_reference.py",
        ]
        result = regression.plan(inputs + ["Docs/fwh-handoff.csv"] + inputs)
        self.assertEqual(result["local_only"], ["Docs/fwh-handoff.csv"])
        self.assertEqual(
            result["additional"],
            {
                "fwh-p5": sorted(inputs[2:5]),
                "fwh-p2a": sorted(inputs),
                "fwh-p2b": sorted(inputs),
                "fwh-p2c": sorted(inputs),
                "fwh-p2d": sorted(inputs),
                "fwh-p3": sorted(inputs[2:5]),
                "fwh-p4": sorted(inputs[2:5]),
                "fwh-p4-r4": sorted(inputs[2:5]),
                **({"fwh-p6": sorted(inputs[2:5])} if regression.ACOUSTIC_JOBS else {}),
            },
        )
        self.assertFalse(result["jobs"] or result["unmapped"])
        self.assertIn("fwh-p2a", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-p2a", regression.plan(inputs, core_only=True)["excluded"])
        unknown = "Tests/FWH/future.py"
        self.assertEqual(regression.plan([unknown])["unmapped"], [unknown])

    def test_fwh_pair_scope(self):
        inputs = [
            "Tests/FWH/write_p2b.py",
            "Tests/FWH/check_p2b.py",
            "Tests/FWH/read_p2b_paraview.py",
            "Tests/FWH/sample/fwh.h5",
            "Tests/FWH/sample/fwh.xdmf",
        ]
        result = regression.plan(inputs)
        self.assertEqual(
            result["additional"],
            {
                **{
                    key: [inputs[0]]
                    for key in regression.ACOUSTIC_JOBS
                    if key != "fwh-p4-p6"
                },
                "fwh-p5": [inputs[2]],
                "fwh-p2b": sorted(inputs),
                "fwh-p2c": sorted(inputs[-2:]),
                "fwh-p2d": sorted([inputs[0], *inputs[-2:]]),
                "fwh-p3": [inputs[2]],
                "fwh-p4": [inputs[2]],
            },
        )
        self.assertFalse(result["jobs"] or result["unmapped"])
        self.assertIn("fwh-p2b", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-p2b", regression.plan(inputs, core_only=True)["excluded"])

    def test_fwh_replay_scope(self):
        inputs = ["Postprocess/FWH/replay.py", "Tests/FWH/check_p2c.py"]
        result = regression.plan(inputs)
        self.assertEqual(
            result["additional"],
            {
                "backend-parity": [inputs[0]],
                "fwh-p5": [inputs[0]],
                "fwh-p2c": sorted(inputs),
                "fwh-p2d": sorted(inputs),
                "fwh-p3": [inputs[0]],
                "fwh-p4": [inputs[0]],
                "fwh-p4-r4": [inputs[0]],
                **{key: [inputs[0]] for key in regression.ACOUSTIC_JOBS},
            },
        )
        self.assertFalse(result["jobs"] or result["unmapped"])
        self.assertIn("fwh-p2c", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-p2c", regression.plan(inputs, core_only=True)["excluded"])

    def test_fwh_motion_scope(self):
        inputs = ["Postprocess/FWH/motion.py", "Tests/FWH/check_p2d.py"]
        result = regression.plan(inputs)
        self.assertEqual(
            result["additional"],
            {
                **{
                    key: [inputs[0]]
                    for key in regression.ACOUSTIC_JOBS
                    if key != "fwh-p4-p6"
                },
                "fwh-p5": [inputs[0]],
                "fwh-p2d": sorted(inputs),
            },
        )
        self.assertFalse(result["jobs"] or result["unmapped"])
        self.assertIn("fwh-p2d", regression.plan([], full=True)["additional"])
        self.assertIn("fwh-p2d", regression.plan(inputs, core_only=True)["excluded"])

    def test_fwh_active_archive_gates(self):
        gates = regression.plan([], full=True)["additional"]
        for label in ("fwh-p3", "fwh-p5", "fwh-p6-delivery"):
            self.assertIn(label, gates)
        for suffix in "efg":
            self.assertNotIn("fwh-p2" + suffix, gates)

    def test_kernel_policy_headers(self):
        for name, jobs in (
            ("RelaxationPolicy", {"consumer", "aa", "08", "61-sparse-sponge"}),
            ("WallLaw", {"13", "14", "spalding", "channel"}),
        ):
            with self.subTest(name=name):
                plan = regression.plan([f"Source/LBM3D/{name}.H"])
                self.assertFalse(plan["unmapped"])
                self.assertLessEqual(jobs, plan["jobs"].keys())

    def test_shared_array_budget(self):
        plan = regression.plan(["Source/Sampling/ArrayBudget.H"])
        self.assertFalse(plan["unmapped"])
        self.assertLessEqual({"81", "22", "67", "75", "80", "82"}, plan["jobs"].keys())
        self.assertLessEqual(
            {"grid-formats", "fwh-p3", "fwh-p4", "fwh-p5"}, plan["additional"].keys()
        )
        self.assertNotIn("consumer", plan["jobs"])

    def test_sampling_storage(self):
        plan = regression.plan(["Source/Sampling/SampleStorage.H"])
        self.assertFalse(plan["unmapped"])
        self.assertLessEqual({"22", "67", "78", "80"}, plan["jobs"].keys())
        self.assertIn("field-io", plan["additional"])

    def test_volume_and_series_select_field_io(self):
        for source in (
            "VolumeOutput.cpp",
            "VolumeStrips.H",
            "ScientificOutput.H",
            "FieldReadback.H",
            "GridFrame.H",
            "ScientificFields.H",
        ):
            with self.subTest(source=source):
                result = regression.plan([f"Source/Output/{source}"])
                self.assertIn("field-io", result["additional"])
                self.assertLessEqual({"78", "79", "80"}, result["jobs"].keys())

        strips = regression.plan(["Source/Output/VolumeStrips.H"])
        self.assertIn("layout-limits", strips["additional"])

    def test_field_fifo_requires_hooks(self):
        plan = regression.plan(["Source/CaseIO/Hdf5Archive.cpp"])
        for jobs in (["15"], ["62"], ["15", "62"]):
            with self.subTest(jobs=jobs):
                self.assertEqual(
                    regression.build_batch(plan, jobs)["targets"],
                    {
                        "CPU": ["lbm3d_preprocess_contract"],
                        "TEST": ["lbm3d_solver_contract"],
                    },
                )

    def test_archive_consumer_closure(self):
        plane = "Benchmarks/TGV3D/plane_hdf5.py"
        reader = "Postprocess/FWH/mpio.py"
        header = "Source/CaseIO/Mpio.H"
        selected = regression.plan([plane])
        self.assertEqual(set(selected["jobs"]), {"14", "17", "24"})
        self.assertEqual(set(selected["additional"]), {"verify"})
        self.assertEqual(
            selected["arguments"],
            {"17": ["--only", "plane"], "verify": ["--case", "duct"]},
        )
        selected = regression.plan([reader])
        self.assertEqual(selected["arguments"]["verify"], ["--case", "duct"])
        self.assertTrue(
            {"fwh-p4-r3", "fwh-p5", "fwh-p6-delivery"} <= selected["additional"].keys()
        )
        selected = regression.plan([header])
        self.assertEqual(selected["arguments"]["verify"], ["--case", "sphere"])
        self.assertEqual(selected["arguments"]["user"], ["--only", "fields"])
        self.assertTrue(
            {
                "build",
                "verify-state",
                "fwh-p3",
                "fwh-p4",
                "fwh-p4-r3",
                "fwh-p4-r4",
                "fwh-p5",
                "fwh-p6-delivery",
            }
            <= selected["additional"].keys()
        )
        self.assertLess(
            list(selected["jobs"]).index("78write"), list(selected["jobs"]).index("78")
        )
        mixed = regression.plan([reader, plane, header, header])
        self.assertNotIn("verify", mixed["arguments"])
        self.assertNotIn("82", mixed["arguments"])
        self.assertEqual(mixed["additional"]["verify"], sorted([reader, plane, header]))
        for key in ("jobs", "additional"):
            self.assertEqual(
                set(mixed[key]),
                set(selected[key]) | set(regression.plan([reader])[key]),
            )
        core = regression.plan([header], core_only=True)
        self.assertIn("fwh-p5", core["excluded"])
        self.assertIn("verify-state", core["additional"])

    def test_shared_fixture_consumers(self):
        for header, count in (("Core/TestMesh.H", 11), ("Preprocess/TestCheck.H", 4)):
            includes = [
                path.relative_to(regression.ROOT).as_posix()
                for path in (regression.ROOT / "Tests").rglob("*.cpp")
                if f'#include "{Path(header).name}"' in path.read_text()
            ]
            self.assertEqual(len(includes), count)
            expected = regression.plan(includes)
            actual = regression.plan(["Tests/" + header])
            self.assertFalse(actual["unmapped"] or expected["unmapped"])
            for key in ("jobs", "additional"):
                self.assertEqual(set(actual[key]), set(expected[key]))
        for suffix in ("H", "cpp"):
            selected = regression.plan(["Tests/Core/StateStream." + suffix])
            self.assertEqual(
                set(selected["jobs"]), set("11 13 15 19 23 24 27 31 33 34 62".split())
            )
        grid = regression.plan(
            ["Benchmarks/RefinedSphere3D/T56_rectangular_sphere_grid.py"]
        )
        self.assertEqual(set(grid["additional"]), {"sphere-layout-unit"})

    def test_offline_sphere_checks_discover_direct_tests(self):
        for name in (
            "sphere_layout_reference.py",
            "T42_l5_surface_shell.py",
            "T48_re300_periodic.py",
            "T50_near_wall_patches.py",
            "test_t40_re250_fixed_gates.py",
            "test_t53_re100_re300_fixed_gates.py",
        ):
            plan = regression.plan([f"Benchmarks/RefinedSphere3D/{name}"])
            self.assertFalse(plan["jobs"] or plan["unmapped"])
            self.assertEqual(set(plan["additional"]), {"sphere-layout-unit"})
        self.assertIn(
            "discover -s Benchmarks/RefinedSphere3D -p 'test_*.py'",
            regression.EXTRA["sphere-layout-unit"],
        )

    def test_device_and_package_script_checks(self):
        rank_gpu = "Benchmarks/TGV3D/rank_gpu.py"
        t27 = "Benchmarks/Refinement/T27_fixed_refinement.py"
        for path in (rank_gpu, t27, "Tools/amrex_layout.cpp"):
            self.assertIn("sphere-layout-unit", regression.plan([path])["additional"])
        self.assertIn("density", regression.plan([t27])["jobs"])
        for path, check in (
            (t27, "discover -s Benchmarks/Refinement"),
            ("Benchmarks/SquareDuct/T14_square_duct.py", "test_duct_log"),
            (rank_gpu, "test_duct_log"),
            (rank_gpu, "test_compare_scaling"),
            ("Tests/Core/resource_summary.py", "test_checkpoint_io"),
            ("Tests/Preprocess/compare_spatial.py", "test_compare_spatial"),
            ("Tests/Core/T76_d96_mapping.py", "test_d96_mapping"),
            ("Tests/Core/T76_d96_mapping.py", "test_eb_scale"),
            ("Tests/Core/trace_mpi_exit.py", "test_mpi_exit"),
            ("Tests/IBM/test_curved_shear.py", "Tests.IBM.test_curved_shear"),
            ("Tests/Reviews/test_verification_mode.py", "test_verification_mode"),
            (rank_gpu, "discover -s Benchmarks/Refinement"),
            ("Tools/runtime_candidate.py", "test_runtime_candidate"),
        ):
            tasks = regression.plan([path])["selection"]["required"]
            self.assertTrue(
                any(check in task and path in tasks[task] for task in tasks)
            )

    def test_local_unit_changes_are_checked_once(self):
        module = "Tests.Preprocess.test_compare_spatial"
        paths = [
            "Tests/Preprocess/compare_spatial.py",
            "Tests/Preprocess/test_compare_spatial.py",
        ]
        checks = regression.plan(paths)["selection"]["required"]
        self.assertEqual(checks[f"local:python3 -B -m unittest {module}"], paths)
        removed = "Tests/IBM/test_removed.py"
        self.assertIn(
            f"path:{removed}", regression.plan([removed])["selection"]["pending"]
        )
        for name in ("regression_assets", "user_input"):
            test = f"Tests/Reviews/test_{name}.py"
            exists = Path.is_file
            with patch.object(
                Path, "is_file", lambda p: p != regression.ROOT / test and exists(p)
            ):
                result = regression.plan([test])["selection"]
            self.assertIn(f"path:{test}", result["pending"])
            self.assertFalse(result["required"])

    def test_archive_change_selects_checkpoint_and_field_checks(self):
        view = regression.plan(["Source/CaseIO/RecordView.H"])
        self.assertLessEqual(
            {"15", "34", "61-mixed-sponge", "75", "82", "fault"}, view["jobs"].keys()
        )
        stream = regression.plan(["Source/CaseIO/MemoryInputBuffer.H"])
        self.assertLessEqual({"34", "67"}, stream["jobs"].keys())
        self.assertIn("fwh-p4", stream["additional"])
        self.assertIn("T77", view["additional"])
        for unit in (
            "ArchiveDriver",
            "BlockArchive",
            "Hdf5Archive",
            "Mpio",
        ):
            with self.subTest(unit=unit):
                plan = regression.plan([f"Source/CaseIO/{unit}.cpp"])
                checks = {"15", "62", "75", "fault", "78write", "78", "79", "80", "82"}
                self.assertLessEqual(checks, plan["jobs"].keys())
                self.assertLessEqual({"T77", "pv"}, plan["additional"].keys())

    def test_case_registry_and_local_case_readers(self):
        shared = regression.plan(["Source/Preprocess/CaseRegistry.cpp"])
        self.assertFalse(shared["unmapped"])
        self.assertIn("build", shared["additional"])
        self.assertTrue(
            {"user", "23", "regions", "installed", "83"} <= shared["jobs"].keys()
        )
        for folder, prefix, templates in (
            ("TGV3D", "TGV", {"TGV3D", "RefinedTGV"}),
            ("Sphere3D", "Sphere", {"RefinedSphere3D"}),
            ("SquareDuct", "SquareDuct", {"SquareDuct"}),
        ):
            for suffix in ("Input", "Case"):
                path = f"Benchmarks/{folder}/{prefix}{suffix}.H"
                with self.subTest(path=path):
                    plan = regression.plan([path], core_only=True)
                    self.assertFalse(plan["unmapped"])
                    self.assertEqual(
                        set(plan["arguments"]["installed"][1::2]), templates
                    )
                    self.assertNotIn("user", plan["jobs"])
        hooks = regression.plan(["Tests/PackageConsumer/TestObservers.H"])
        self.assertIn("T84", hooks["additional"])

    def test_driver_and_interface_selection(self):
        for path in (
            "Source/Solver/Driver.H",
            "Source/Refinement/CoarseFineBoundary.cpp",
        ):
            with self.subTest(path=path):
                self.assertEqual(regression.plan([path])["unmapped"], [path])
        single = regression.plan(["Source/Solver/SingleLevelDriver.H"])
        self.assertTrue({"consumer", "10", "75"} <= single["jobs"].keys())
        self.assertEqual(single["arguments"]["75"], ["--only", "single"])
        for name in (
            "CoarseFineInterface",
            "CoarseFineInterfacePlan",
            "CoarseFineExchange",
        ):
            selected = regression.plan([f"Source/Refinement/{name}.cpp"])
            self.assertTrue(
                {"diag", "shear", "27", "31", "81"} <= selected["jobs"].keys()
            )

    def test_correction_contract_and_mesh(self):
        mesh = regression.plan(["Tests/Core/inputs_contract_16"])
        self.assertEqual(set(mesh["jobs"]), {"10", "17", "75"})
        self.assertEqual(mesh["arguments"]["75"], ["--only", "single"])
        self.assertIn("correction", mesh["additional"])
        for path in (
            "Tests/Core/step_correction_contract.cpp",
            "Source/LBM3D/PopulationStepCorrection.H",
        ):
            self.assertIn("correction", regression.plan([path])["additional"])

    def test_wmles_paths_keep_shared_coverage(self):
        rules = regression.wmles_regression
        paths = [*rules.SCRIPTS, *rules.EXTRA, *rules.REPORTS]
        core = regression.plan(paths, core_only=True)
        self.assertFalse(core["unmapped"])
        self.assertIn("wmles", core["excluded"])
        self.assertNotIn("wmles", core["additional"])
        self.assertTrue({"13", "14", "34", "75"} <= core["jobs"].keys())
        selected = regression.plan(paths)
        self.assertEqual(set(selected["local_only"]), rules.REPORTS)
        self.assertEqual(
            set(selected["additional"]["wmles"]),
            rules.SCRIPTS.keys() | rules.EXTRA.keys(),
        )
        expanded = rules.supplement(paths, selected)
        self.assertNotIn("wmles", expanded["additional"])
        self.assertTrue(
            {
                "channel",
                "window-unit",
                "flat-replay",
                "a5-decay",
                "m3-windows",
            }
            <= expanded["jobs"].keys()
        )
        unknown = "Benchmarks/ChannelWMLES/receiver_20261215/new.csv"
        self.assertEqual(regression.plan([unknown])["unmapped"], [unknown])

    def test_wmles_native_job_precedes_argument_and_build_selection(self):
        for paths in (
            ["Source/Application/RunPlan.cpp"],
            ["Examples/ChannelWMLES/run.inputs", "Benchmarks/ChannelWMLES/channel.cpp"],
        ):
            with self.subTest(paths=paths):
                plan = regression.plan(paths)
                self.assertNotIn("channel", plan["arguments"])
                batch = regression.build_batch(plan, ["channel"])
                self.assertIn("lbm3d_channel_wmles", batch["targets"]["GPU"])
                self.assertNotIn("--only", batch["fixture_commands"]["channel"])
                self.assertIn("channel", plan["selection"]["required"])
                self.assertNotIn("channel", plan["selection"]["omitted"])

    def test_wmles_expansion_preserves_decisions_and_build_scope(self):
        paths = [
            "Benchmarks/ChannelWMLES/statistics_window.py",
            "Tests/Core/T10_lifecycle_contract.py",
        ]
        tasks = {"flat-replay", "window-unit"}
        for requested in ([], ["10"]):
            plan = regression.plan(paths)
            plan["build_batch"] = regression.build_batch(plan, requested)
            # The two command-line tools exchange JSON, not shared list objects.
            copy = json.loads(json.dumps(plan))
            result = regression.wmles_regression.supplement(paths, copy)
            decision, batch = result["selection"], result["build_batch"]
            self.assertNotIn("wmles", decision["required"])
            self.assertNotIn("wmles", result["additional"])
            self.assertTrue(tasks <= decision["required"].keys())
            self.assertEqual(set(batch["remaining"]), tasks)
            self.assertEqual(set(batch["manual"]), set() if requested else tasks)
            self.assertEqual(batch["targets"], plan["build_batch"]["targets"])

    def test_wmles_review_obligations_survive_expansion(self):
        paths = ["Benchmarks/ChannelWMLES/channel.cpp"]

        def expand(changes, review):
            plan = regression.plan(changes, review=review)
            return regression.wmles_regression.supplement(changes, plan)

        result = expand([], {"failed": {"wmles": "prior failure"}})
        self.assertIn("wmles", result["additional"])
        self.assertIn("wmles", result["selection"]["required"])
        waiting = expand(paths, {"pending": {"wmles": "missing input"}})["selection"]
        self.assertTrue({"channel", "window-unit"} <= waiting["pending"].keys())
        self.assertFalse(waiting["required"].keys() & waiting["pending"].keys())
        selected = expand(paths, {"reuse": {"channel": {"log": "old.log"}}})[
            "selection"
        ]
        self.assertIn("channel", selected["required"])
        self.assertNotIn("channel", selected["reuse"])

    def test_release_and_external_examples(self):
        for core in (False, True):
            inventory = regression.plan([], full=True, core_only=core)
            self.assertIn("bodies", inventory["additional"])
            self.assertIn("71", inventory["jobs"])
            self.assertIn("T71-les", inventory["excluded" if core else "additional"])
            self.assertLessEqual(
                {"mesh-contract", "field-io", "field-replay"},
                inventory["additional"].keys(),
            )
            sample = regression.plan(
                ["Tests/Core/smagorinsky_contract.cpp"], core_only=core
            )
            self.assertFalse(sample["unmapped"])
            self.assertIn("smagsamples", sample["excluded" if core else "jobs"])
        for name in ("rotors.inputs", "regions.cpp", "kernel.cpp", "fwh.cpp"):
            path = f"Tests/PackageConsumer/{name}"
            result = regression.plan([path], core_only=True)
            self.assertEqual(result["jobs"], {"consumer": [path]})
            self.assertEqual(result["additional"], {})

    def test_quick_and_release_windows(self):
        quick = regression.plan(
            [
                "Benchmarks/TGV3D/T08_gpu_smoke.py",
                "Tests/Core/T84_step_observer.py",
                "Benchmarks/Sphere3D/T24_open_boundary.py",
            ]
        )
        self.assertEqual(quick["profile"], "quick")
        self.assertEqual(quick["arguments"]["08"], ["--quick"])
        self.assertEqual(quick["arguments"]["T84"], ["--quick"])
        self.assertIn("24", quick["jobs"])
        self.assertNotIn("24", quick["arguments"])
        for core in (False, True):
            release = regression.plan([], full=True, core_only=core)
            self.assertEqual(release["profile"], "release")
            self.assertIn("long", release["jobs"])
            self.assertFalse(release["deferred"])
            self.assertEqual(release["arguments"]["24"], ["--release"])
            self.assertNotIn("08", release["arguments"])
            self.assertNotIn("T84", release["arguments"])

    def test_stationary_delivery(self):
        targets = regression.plan([], full=True)["additional"]
        self.assertNotIn("acoustic", regression.EXTRA["fwh-p4"])
        for path in [
            "Examples/FWH/Mixed.inputs",
            "Tools/package_fwh_p4.py",
            "Tests/FWH/P4_candidate.txt",
        ]:
            self.assertEqual(regression.plan([path])["additional"], {"fwh-p4": [path]})
        if (regression.ROOT / "Postprocess/FWH/acoustic.py").is_file():
            self.assertEqual(
                set(regression.plan(["Postprocess/FWH/acoustic.py"])["additional"]),
                {
                    "fwh-p6",
                    "fwh-p6-reference",
                    "fwh-p6-delivery",
                    "fwh-p4-p6",
                    "fwh-native",
                },
            )
            self.assertIn("fwh-p4-p6", targets)
            for path, job in [
                ("Tools/package_fwh.py", "fwh-p6-delivery"),
                ("Docs/FWH-install.md", "fwh-p6-delivery"),
                ("Docs/FWH.html", "fwh-p6-delivery"),
                ("Tests/FWH/exaflow-fwh.sha256", "fwh-p6-delivery"),
                ("Tests/FWH/check_p4_p6.py", "fwh-p4-p6"),
            ]:
                self.assertIn(job, regression.plan([path])["additional"])
        else:
            self.assertFalse({"fwh-p6", "fwh-p4-p6"} & targets.keys())

    def test_inventory_and_rules(self):
        full = regression.plan([], full=True)
        self.assertEqual(len(regression.JOBS), 79)
        self.assertEqual(full["covered"], {"structure": "28"})
        self.assertEqual(set(full["jobs"]) | set(full["covered"]), set(regression.JOBS))
        self.assertEqual(full["arguments"], {"24": ["--release"]})
        self.assertEqual(full["sphere_max_d"], 96)
        self.assertNotIn("D192", json.dumps(full))
        self.assertTrue({"T16", "T76", "T77"} <= full["additional"].keys())
        for name in regression.JOBS + list(regression.EXTRA):
            for required in regression.NEEDS.get(name, "").split():
                self.assertIn(required, full["jobs"])
        for path in regression.SCRIPTS:
            with self.subTest(path=path):
                self.assertTrue((regression.ROOT / path).is_file())
                self.assertFalse(regression.plan([path])["unmapped"])

    def test_all_current_source_units_have_a_rule(self):
        for file in (regression.ROOT / "Source").rglob("*"):
            if file.suffix in {".cpp", ".H", ".cu", ".cuh", ".cc", ".hpp"}:
                path = file.relative_to(regression.ROOT).as_posix()
                with self.subTest(path=path):
                    selected = regression.plan([path])
                    # The standalone repair executable has only offline and
                    # FW-H checks. All other units still need a core job.
                    if path in {
                        "Source/CaseIO/RepairImage.H",
                        "Source/CaseIO/RepairImage.cpp",
                    }:
                        self.assertIn("verify-state", selected["additional"])
                    else:
                        self.assertTrue(selected["jobs"])

    def test_sliding_research_dependencies(self):
        for name, expected in (
            ("Benchmarks/SlidingInterface/pgram_acoustics.py", {"pgram-flow"}),
            ("Benchmarks/SlidingInterface/test_pgram_acoustics.py", {"si-operators"}),
            ("Benchmarks/SlidingInterface/pulse_reference.py", {"si-operators"}),
            (
                "Benchmarks/SlidingInterface/run.py",
                {
                    "si-operators",
                    "pgram-flow",
                    "pgram-eb-flow",
                    "pgram-parallel",
                    "pgram-stator",
                },
            ),
            (
                "Source/SlidingInterface/Meridian.H",
                {
                    "si-operators",
                    "pgram-revolution",
                    "pgram-flow",
                    "pgram-eb-flow",
                    "pgram-parallel",
                    "pgram-stator",
                },
            ),
            (
                "Benchmarks/SlidingInterface/refinement.py",
                {"si-operators"},
            ),
            (
                "Benchmarks/SlidingInterface/acoustics.py",
                {"si-operators", "pgram-flow"},
            ),
            (
                "Benchmarks/SlidingInterface/tail.py",
                {"si-operators", "pgram-flow"},
            ),
            (
                "Benchmarks/SlidingInterface/axial.py",
                {"si-operators", "pgram-flow"},
            ),
            (
                "Benchmarks/SlidingInterface/shear.py",
                {"si-operators", "pgram-flow"},
            ),
            ("Benchmarks/SlidingInterface/test_shear.py", {"si-operators"}),
            ("Tests/SlidingInterface/PgramPeer.H", {"pgram-parallel", "pgram-stator"}),
            ("Tests/SlidingInterface/PgramStatorSlots.H", {"pgram-stator"}),
            ("Tests/SlidingInterface/PgramCheckpoint.H", {"pgram-parallel"}),
            ("Tests/SlidingInterface/PgramPorts.H", {"pgram-flow", "pgram-eb-flow"}),
            (
                "Tests/SlidingInterface/Pgram3D.H",
                {"pgram-revolution", "pgram-flow", "pgram-eb-flow"},
            ),
            ("Tests/SlidingInterface/PgramAllCheck.H", {"pgram-revolution"}),
            (
                "Tests/SlidingInterface/PgramAll.H",
                {"pgram-revolution", "pgram-flow", "pgram-eb-flow"},
            ),
            (
                "Tests/SlidingInterface/PgramSweep.H",
                {"pgram-revolution", "pgram-flow", "pgram-eb-flow"},
            ),
            (
                "Benchmarks/SlidingInterface/pgram_remap.py",
                {"pgram-flow", "pgram-eb-flow"},
            ),
            ("Benchmarks/SlidingInterface/pgram_parallel.py", {"pgram-parallel"}),
            ("Benchmarks/SlidingInterface/pgram_stator.py", {"pgram-stator"}),
            ("Benchmarks/SlidingInterface/pgram_eb.py", {"pgram-eb-flow"}),
            ("Benchmarks/SlidingInterface/pgram_open.py", {"pgram-eb-flow"}),
            ("Benchmarks/SlidingInterface/pgram_attribution.py", {"pgram-eb-flow"}),
            ("Benchmarks/SlidingInterface/pgram_consistency.py", {"pgram-eb-flow"}),
            ("Tests/SlidingInterface/PgramOpen.H", {"pgram-eb-flow"}),
            (
                "Benchmarks/SlidingInterface/sphere_pressure.py",
                {"si-operators", "pgram-flow", "pgram-eb-flow"},
            ),
            (
                "Benchmarks/SlidingInterface/sphere_fixture.py",
                {"pgram-eb-flow"},
            ),
            ("Benchmarks/SlidingInterface/test_sphere_pressure.py", {"si-operators"}),
            (
                "Benchmarks/SlidingInterface/qualification.py",
                {
                    "si-operators",
                    "pgram-flow",
                    "pgram-eb-flow",
                },
            ),
            (
                "Benchmarks/SlidingInterface/parallel.py",
                {
                    "si-operators",
                    "pgram-parallel",
                    "pgram-stator",
                },
            ),
            ("Benchmarks/SlidingInterface/test_qualification.py", {"si-operators"}),
            ("Benchmarks/SlidingInterface/restart.py", {"si-operators"}),
            ("Benchmarks/SlidingInterface/test_restart.py", {"si-operators"}),
            (
                "Benchmarks/SlidingInterface/stability.py",
                {"si-operators", "pgram-flow"},
            ),
        ):
            with self.subTest(name=name):
                jobs = regression.plan([name])
                self.assertFalse(jobs["unmapped"])
                self.assertEqual(set(jobs["additional"]), expected)
        retired = {"si-restart", "si-stability", "si-parallel", "si-dynamic"}
        self.assertTrue(retired.isdisjoint(regression.EXTRA))
        self.assertIn(
            "pg.all_check=1 pg.ring_sampling=1", regression.EXTRA["pgram-revolution"]
        )

    def test_pgram_research_dependencies(self):
        targets = {
            "pgram-geometry": ("Geometry", "CPU", "lbm3d_pgram_geometry"),
            "pgram-eb": ("EbReference", "CPU", "lbm3d_pgram_eb_reference"),
            "pgram-revolution": ("Revolution", "CPU", "lbm3d_pgram_revolution"),
            "pgram-aligned": ("Aligned", "GPU", "lbm3d_pgram_aligned"),
            "pgram-parallel": ("Parallel", "GPU", "lbm3d_pgram_parallel"),
            "pgram-eb-flow": ("EbFlow", "GPU", "lbm3d_pgram_eb_flow"),
            "pgram-stator": ("Stator", "GPU", "lbm3d_pgram_stator"),
            "pgram-flow": ("Flow", "GPU", "lbm3d_pgram_flow"),
        }
        for job, (stem, backend, target) in targets.items():
            with self.subTest(job=job):
                path = f"Tests/SlidingInterface/Pgram{stem}.cpp"
                plan = regression.plan([path])
                self.assertEqual(plan["additional"], {job: [path]})
                self.assertFalse(plan["jobs"])
                self.assertEqual(
                    regression.build_batch(plan, [])["targets"], {backend: [target]}
                )
        transport = {"pgram-flow", "pgram-eb-flow", "pgram-parallel", "pgram-stator"}
        for name, expected in (
            ("PgramGeometry.H", set(targets)),
            ("PgramRevolution.H", transport | {"pgram-revolution"}),
            ("PgramTransit.H", transport | {"pgram-revolution"}),
            ("PgramLayout.H", transport | {"pgram-revolution"}),
            ("PgramMotion.H", transport | {"pgram-revolution"}),
            ("PgramCollision.H", transport | {"pgram-aligned", "pgram-revolution"}),
            ("PgramFlow.H", transport | {"pgram-revolution"}),
            ("PgramStress.H", transport | {"pgram-revolution"}),
        ):
            with self.subTest(name=name):
                plan = regression.plan([f"Source/SlidingInterface/{name}"])
                self.assertIn("aa", plan["jobs"])
                self.assertEqual(set(plan["additional"]), expected)
        for name in ("Arc.H", "Meridian.H", "Stress.H", "Transfer.H"):
            plan = regression.plan([f"Source/SlidingInterface/{name}"])
            shared = transport | {"pgram-revolution"}
            self.assertTrue(shared <= plan["additional"].keys())
        script = "Benchmarks/SlidingInterface/pgram.py"
        self.assertEqual(
            regression.plan([script])["additional"], {"pgram-flow": [script]}
        )
        self.assertIn(
            "Benchmarks.SlidingInterface.pgram", regression.EXTRA["pgram-flow"]
        )
        mixed = regression.plan([script, "Source/SlidingInterface/PgramGeometry.H"])
        batch = regression.build_batch(mixed, list(targets))
        self.assertEqual(
            batch["targets"],
            {
                "CPU": [
                    "lbm3d_pgram_eb_reference",
                    "lbm3d_pgram_geometry",
                    "lbm3d_pgram_revolution",
                ],
                "GPU": [
                    "lbm3d_pgram_aligned",
                    "lbm3d_pgram_eb_flow",
                    "lbm3d_pgram_flow",
                    "lbm3d_pgram_parallel",
                    "lbm3d_pgram_stator",
                ],
            },
        )
        self.assertIn("aa", batch["remaining"])
        full = regression.plan([], full=True)
        self.assertTrue(targets.keys().isdisjoint(full["additional"]))

    def test_sliding_research_is_offline(self):
        paths = [
            f"Benchmarks/SlidingInterface/{name}.py"
            for name in (
                "cylinder",
                "frame",
                "periodic",
                "test_operators",
                "test_periodic",
            )
        ]
        result = regression.plan(paths)
        self.assertEqual(result["local_only"], paths)
        self.assertFalse(result["unmapped"] or result["jobs"] or result["additional"])

    def test_no_change_or_documentation(self):
        for paths in ([], ["Examples/README.md", "Tests/Reviews/test_eb_scale.py"]):
            result = regression.plan(paths)
            self.assertEqual(result["local_only"], paths)
            self.assertFalse(
                result["jobs"] or result["additional"] or result["unmapped"]
            )

    def test_prose_does_not_suppress_contract_or_source_jobs(self):
        prose = "Tools/regression_selection.md"
        contract = "Docs/fwh-task.md"
        source = "Source/IBM/ReflectedExchange.H"
        self.assertEqual(regression.plan([prose])["local_only"], [prose])
        acceptance = regression.plan(["Docs/fwh-acceptance.csv"])["additional"]
        tasks = regression.plan([contract])["additional"]
        self.assertEqual(set(tasks), set(acceptance))
        self.assertIn("fwh-p5", tasks)
        self.assertIn(
            "fwh-p6-delivery", regression.plan(["Docs/FWH-install.md"])["additional"]
        )
        code = regression.plan([source])
        self.assertIn("34", code["jobs"])
        for paths in ([contract], [source], [source, contract]):
            mixed = regression.plan([prose, *paths])
            self.assertEqual(mixed["local_only"], [prose])
            self.assertEqual(mixed["jobs"], code["jobs"] if source in paths else {})
            self.assertEqual(
                mixed["additional"],
                (code["additional"] if source in paths else {})
                | (tasks if contract in paths else {}),
            )

    def test_probe_layout_and_gather_have_different_consumers(self):
        for stem in ("PointGather", "PointLayout", "SamplePointPlan"):
            with self.subTest(header=stem):
                path = f"Source/Sampling/{stem}.H"
                plan = regression.plan([path])
                self.assertEqual(plan["arguments"]["82"], ["--only", "segments"])
                self.assertIn("22", plan["jobs"])
                for job in ("fwh-p3", "fwh-p4"):
                    self.assertEqual(job in plan["additional"], stem != "PointGather")
                mixed = regression.plan([path, "Source/Application/Checkpoint.cpp"])
                self.assertEqual(
                    set(mixed["arguments"]["82"][1::2]), {"paths", "restart"}
                )

    def test_probe_and_shared_file_publication(self):
        probe = "Source/Output/ProbeSeries.cpp"
        writer = "Source/Input/StagedTextFile.H"
        narrow = regression.plan([probe])
        self.assertEqual(set(narrow["jobs"]), {"17", "22", "82", "user"})
        self.assertEqual(set(narrow["additional"]), {"probe-fault", "T84", "backend-parity"})
        self.assertEqual(narrow["arguments"]["17"], ["--only", "probes"])
        self.assertEqual(narrow["arguments"]["82"], ["--only", "segments"])
        self.assertEqual(
            set(narrow["arguments"]["user"][1::2]),
            {"probes", "probe-fault", "continuation"},
        )
        combined = regression.plan([probe, writer, writer])
        self.assertEqual(
            set(combined["jobs"]) - set(narrow["jobs"]),
            {"14", "75", "78write", "78", "79", "80", "regions"},
        )
        self.assertEqual(combined["arguments"]["82"], ["--only", "restart"])
        self.assertEqual(combined["jobs"]["22"], sorted([probe, writer]))
        self.assertEqual(len(combined["jobs"]["78write"]), 3)
        self.assertEqual(
            set(combined["additional"]),
            {"probe-fault", "pv", "T84", "T77", "fwh-p5", "mesh-contract", "grid-formats", "backend-parity"},
        )
        self.assertIn("fields", combined["arguments"]["user"])
        self.assertIn("plane", combined["arguments"]["17"])

    def test_diagnostic_options_and_file_plan(self):
        for stem in ("Application/DiagnosticOptions", "Input/FilePlan"):
            for suffix in (".H", ".cpp"):
                path = f"Source/{stem}{suffix}"
                with self.subTest(path=path):
                    selected = regression.plan([path], core_only=True)
                    jobs = {"user", "17", "22", "67", "78write", "78", "79", "80", "82"}
                    extra = {"probe-fault", "pv", "T84"}
                    controls = {
                        "input",
                        "probes",
                        "probe-fault",
                        "fields",
                        "continuation",
                    }
                    targets = selected["arguments"]
                    if stem == "Input/FilePlan":
                        jobs.add("regions")
                    else:
                        jobs.add("08")
                        extra.update({"verify", "field-replay", "grid-formats"})
                        controls.add("control")
                        self.assertEqual(targets["verify"], ["--case", "tgv"])
                    self.assertEqual(set(selected["jobs"]), jobs)
                    self.assertEqual(set(selected["additional"]), extra)
                    self.assertEqual(set(targets["17"][1::2]), {"plane", "probes"})
                    self.assertEqual(set(targets["82"][1::2]), {"paths", "restart"})
                    self.assertEqual(
                        set(targets["user"][1::2]),
                        controls,
                    )

    def test_model_options(self):
        for suffix in (".H", ".cpp"):
            path = "Source/Application/ModelOptions" + suffix
            core = regression.plan([path], core_only=True)
            self.assertIn("75", core["jobs"])
            self.assertEqual(core["arguments"]["75"], ["--core-only"])
            self.assertEqual(core["arguments"]["17"], ["--only", "state"])
            self.assertEqual(core["arguments"]["user"], ["--only", "input"])
            for job in ("smaginput", "channel"):
                self.assertIn(job, core["excluded"])
                self.assertIn(job, regression.plan([path])["jobs"])

    def test_broad_request_overrides_subsets_in_both_orders(self):
        for paths in (
            ["Source/Output/ProbeSeries.cpp", "Tests/Core/user_config.py"],
            ["Source/Input/UserInput.cpp", "Source/Model/BoundaryConditions.H"],
        ):
            self.assertNotIn("user", regression.plan(paths)["arguments"])
        installed = regression.plan(
            ["Examples/FixedSTL/run.inputs", "Examples/FixedSTL/body.stl"]
        )
        self.assertEqual(installed["arguments"]["installed"], ["--only", "FixedSTL"])

    def test_boundary_plan_covers_domain_and_ibm_consumers(self):
        shared = regression.plan(["Source/LBM3D/BoundaryPlan.H"])
        consumers = regression.plan(
            [
                "Source/LBM3D/ReflectingBoundary.cpp",
                "Source/LBM3D/OpenBoundary.cpp",
                "Source/IBM/ReflectedPopulationGather.cpp",
                "Source/IBM/ReflectedTargetWriter.cpp",
            ]
        )
        self.assertEqual(shared["jobs"].keys(), consumers["jobs"].keys())
        self.assertEqual(shared["arguments"], consumers["arguments"])

    def test_face_input_contract_runs_both_readers(self):
        for path in (
            "LBM3D/OpenBoundary.cpp",
            "LBM3D/ReflectingBoundary.cpp",
            "CaseIO/CasePackageWriter.cpp",
            "Case/CaseData.H",
            "Preprocess/UniformCase.cpp",
        ):
            with self.subTest(path=path):
                plan = regression.plan(["Source/" + path])
                self.assertTrue({"user", "23"} <= plan["jobs"].keys())
                if "user" in plan["arguments"]:
                    self.assertIn("boundary", plan["arguments"]["user"])

    def test_core_excludes_model_jobs_and_filters_mixed_runners(self):
        core = regression.plan([], full=True, core_only=True)
        self.assertFalse({"channel", "smaginput", "spalding"} & core["jobs"].keys())
        self.assertEqual(core["arguments"]["75"], ["--core-only"])
        self.assertEqual(core["arguments"]["install"], ["--core-only"])
        self.assertEqual(
            set(core["arguments"]["installed"][1::2]),
            regression.TEMPLATES - {"ChannelWMLES"},
        )
        self.assertIn("75@smagorinsky", core["excluded"])
        self.assertEqual(core["arguments"]["aa"], ["test.core_only=1"])
        self.assertIn("aa@smagorinsky", core["excluded"])
        aa_path = "Tests/Core/aa_double_buffer_contract.cpp"
        aa = regression.plan([aa_path], core_only=True)
        self.assertEqual(aa["arguments"], {"aa": ["test.core_only=1"]})
        self.assertFalse(regression.plan([aa_path])["arguments"])
        self.assertIn("installed@ChannelWMLES", core["excluded"])
        only_model = regression.plan(
            ["Examples/ChannelWMLES/run.inputs"], core_only=True
        )
        self.assertNotIn("installed", only_model["jobs"])
        self.assertNotIn("installed", only_model["arguments"])
        self.assertNotIn("install", only_model["additional"])
        single = regression.plan(
            ["Source/Solver/SingleLevelDriver.cpp"], core_only=True
        )
        self.assertEqual(single["arguments"]["75"], ["--only", "single", "--core-only"])
        self.assertIn("channel", regression.plan([], full=True)["jobs"])

    def test_observer_and_external_consumer(self):
        for path in (
            "Source/Sampling/StepObserver.H",
            "Source/Application/RunPlan.cpp",
            "Source/Application/RunDiagnostics.cpp",
            "Tests/Core/T84_step_observer.py",
            "Tests/PackageConsumer/VelocityObserver.cpp",
        ):
            with self.subTest(path=path):
                selected = regression.plan([path], core_only=True)
                self.assertIn("T84", selected["additional"])
                self.assertNotIn("T16", selected["additional"])
        public = regression.plan(["Source/Sampling/StepObserver.H"])
        self.assertTrue({"consumer", "10", "22"} <= public["jobs"].keys())

    def test_installed_header_changes_select_consumer_once(self):
        backends, findings = regression.installed_header_sets(regression.ROOT)
        self.assertEqual(findings, [])
        cpu, cuda = backends
        self.assertTrue(cpu - cuda and cuda - cpu and cpu & cuda)
        public = sorted(p.relative_to(regression.ROOT).as_posix() for p in cpu | cuda)
        for core in (True, False):
            result = regression.plan(public + public, core_only=core)
            self.assertEqual(result["jobs"]["consumer"], public)
            self.assertFalse(result["unmapped"])
        for path in ("Source/Input/UserInput.H", "Source/Solver/SingleLevelDriver.cpp"):
            self.assertNotIn("consumer", regression.plan([path])["jobs"])

    def test_new_export_still_needs_feature_specific_coverage(self):
        name = "Source/Solver/NewDriver.H"
        with patch.object(
            regression,
            "installed_header_sets",
            return_value=([set(), {regression.ROOT / name}], []),
        ):
            result = regression.plan([name])
            self.assertEqual(result["unmapped"], [name])
            self.assertEqual(result["jobs"]["consumer"], [name])
        with (
            patch.object(
                regression,
                "installed_header_sets",
                return_value=([], ["missing install"]),
            ),
            self.assertRaisesRegex(ValueError, "missing install"),
        ):
            regression.plan([name])

    def test_template_consumers(self):
        for file in (regression.ROOT / "Examples").rglob("*"):
            if file.is_file():
                path = file.relative_to(regression.ROOT).as_posix()
                with self.subTest(path=path):
                    self.assertFalse(regression.plan([path])["unmapped"])
        for path, expected in {
            "RefinedTGV/preprocess.inputs": {"regions", "81"},
            "ChannelWMLES/run.inputs": {"channel"},
            "SquareDuctScaling/preprocess.inputs": {"74write", "74run", "74"},
            "FixedSTL/layout.txt": {"82", "70", "71", "73"},
            "NonconvexSTL/body.stl": {"regions", "70", "71", "73"},
            "RefinedSphere3D/body.stl": {"78write", "78", "80", "81", "83", "fault"},
        }.items():
            with self.subTest(path=path):
                jobs = regression.plan([f"Examples/{path}"])["jobs"]
                self.assertTrue(expected <= jobs.keys())
        run = regression.plan(["Examples/RefinedSphere3D/run.inputs"])
        self.assertEqual(set(run["jobs"]), {"installed", "smaginput"})
        for name in ("run.inputs", "preprocess.inputs", "body.stl"):
            with self.subTest(name=name):
                selected = regression.plan(
                    [f"Examples/RefinedSphere3D/{name}"], core_only=True
                )
                self.assertIn("verify", selected["additional"])
                self.assertEqual(selected["arguments"]["verify"], ["--case", "sphere"])
        wall = regression.plan(["Examples/WallComparison/probes.csv"])
        self.assertEqual(wall["arguments"]["user"], ["--only", "walls"])
        restart = regression.plan(["Examples/UniformFlow/restart.inputs"])
        self.assertEqual(restart["arguments"]["user"], ["--only", "continuation"])

    def test_mpi_log_consumers(self):
        path = "Benchmarks/TGV3D/mpi_log.py"
        checks = regression.plan([path])["selection"]["required"]
        for name in (
            "compare_scaling",
            "d96_mapping",
            "field_io",
            "mpi_exit",
            "wmles_targets",
        ):
            command = f"local:python3 -B -m unittest Tests.Reviews.test_{name}"
            self.assertEqual(checks[command], [path])

    def test_package_checks_are_grouped(self):
        script = "Tests/Core/T83_package_contract.py"
        unit = "Tests/Reviews/test_package_targets.py"
        command = "local:python3 -B -m unittest Tests.Reviews.test_package_targets"
        for paths in ([script], [unit], [script, unit]):
            result = regression.plan(paths)
            self.assertCountEqual(result["selection"]["required"][command], paths)
            self.assertEqual("83" in result["jobs"], script in paths)

    def test_shared_test_helpers(self):
        for path, expected in {
            "Benchmarks/TGV3D/mpi_log.py": {
                "T16",
                "T76",
                "eb-wmles",
                "field-io",
                "backend-parity",
                "34",
                "61-sparse-sponge",
                "trace",
            },
            "Tests/Core/trace_mpi_exit.py": {"34", "61-sparse-sponge", "trace"},
            "Tests/Core/mpi_exit_trace.cpp": {"34", "61-sparse-sponge", "trace"},
            "Benchmarks/Refinement/T28_four_level.py": {
                "28",
                "thin",
                "29",
                "bits",
                "density",
            },
            "Benchmarks/TGV3D/compare_field_summary.py": {
                "21",
                "trace",
                "T76",
                "08",
                "10",
                "11",
                "15",
                "17",
                "18",
                "19",
                "23",
                "24",
                "62",
                "verify",
            },
            "Benchmarks/TGV3D/T08_gpu_smoke.py": {"08", "verify"},
            "Benchmarks/TGV3D/T11_mpi_bitwise.py": set(
                "tgv-unit 11 13 15 19 23 24 62".split()
            ),
            "Tests/Core/T13_wall_boundary.py": {"tgv-unit", "13"},
            "Benchmarks/RefinedSphere3D/block_archive.py": {
                "channel",
                "field-replay",
                "78",
                "80",
                "67",
                "T59",
                "sphere-layout-unit",
                "verify-state",
            },
            "Benchmarks/RefinedSphere3D/T44_compact_support_shell.py": {
                "sphere-layout-unit"
            },
            "Benchmarks/TGV3D/rank_gpu.py": {
                "13",
                "21",
                "trace",
                "71",
                "72",
                "73",
                "regions",
                "installed",
                "field-replay",
                "T76",
                "81",
                "channel",
                "tgv-unit",
                "08",
                "11",
                "15",
                "17",
                "22",
                "67",
                "75",
                "80",
                "82",
                "83",
                "T84",
                "user",
                "install",
                "verify",
            },
            "Benchmarks/TGV3D/T08_gpu_smoke_unit.py": {"tgv-unit"},
            "Benchmarks/RefinedSphere3D/T58_fluid_routing.py": {
                "58",
                "T59",
                "71",
                "73",
                "75",
            },
            "Tests/IBM/T67_surfel_centroid_density.py": {"67", "73", "pv"},
            "Tests/Preprocess/eb_package.cpp": {"70", "71", "T71-les", "72", "bodies"},
            "Tests/Core/T74_mpi_profile.py": {"74", "T76", "T77", "78write"},
            "Tests/Core/T77_checkpoint_io.py": {"T77", "78write", "installed"},
        }.items():
            with self.subTest(path=path):
                plan = regression.plan([path])
                self.assertTrue(
                    expected <= plan["jobs"].keys() | plan["additional"].keys()
                )

    def test_chen_density_uses_helpers_without_a_t28_run(self):
        plan = regression.plan(["Benchmarks/Refinement/chen_density.py"])
        self.assertEqual(set(plan["jobs"]), {"density"})

    def test_installed_verifier_is_distinct_from_template_checks(self):
        duct = "Benchmarks/SquareDuct/T14_square_duct.py"
        tgv = "Benchmarks/TGV3D/compare_field_summary.py"
        for path, case in ((duct, "duct"), (tgv, "tgv")):
            selected = regression.plan([path], core_only=True)
            self.assertEqual(selected["arguments"]["verify"], ["--case", case])
            self.assertNotIn("install", selected["additional"])
        smoke = regression.plan(["Benchmarks/TGV3D/inputs_smoke_64"])
        self.assertIn("15", smoke["jobs"])
        self.assertNotIn("08", smoke["jobs"])
        current = regression.plan(["Examples/TGV3D/preprocess.inputs"])
        self.assertIn("08", current["jobs"])
        self.assertEqual(current["arguments"]["verify"], ["--case", "tgv"])
        self.assertEqual(smoke["arguments"]["installed"], ["--only", "TGV3D"])
        for selected in (
            regression.plan([], full=True, core_only=True),
            regression.plan([duct, tgv]),
            regression.plan([tgv, "Tools/verification/exaflow_verify.py"]),
        ):
            self.assertIn("verify", selected["additional"])
            self.assertNotIn("verify", selected["arguments"])

    def test_installed_checkpoint_consumers(self):
        for path in (
            "Source/Application/Checkpoint.cpp",
            "Source/Application/RunPlan.cpp",
            "Tests/Core/ArchiveDigest.H",
            "Tools/verification/compare_state.cpp",
        ):
            with self.subTest(path=path):
                selected = regression.plan([path], core_only=True)
                self.assertEqual(selected["arguments"]["verify"], ["--case", "sphere"])
        for path in (
            "CMakeLists.txt",
            "Tools/verification/CMakeLists.txt",
            "Tools/package_runtime.sh",
            "Tests/Core/ArchiveDigest.H",
            "Tools/verification/compare_state.cpp",
            "Benchmarks/RefinedSphere3D/block_archive.py",
        ):
            with self.subTest(path=path):
                selected = regression.plan([path], core_only=True)
                self.assertIn("verify-state", selected["additional"])
                if "install" in selected["additional"]:
                    self.assertIn("verify", selected["additional"])
                    self.assertNotIn("verify", selected["arguments"])
        offline = regression.plan(["Tests/Core/verify_state_contract.py"])
        self.assertEqual(set(offline["additional"]), {"verify-state"})
        self.assertFalse(offline["jobs"])
        self.assertIn("verify-state", regression.plan([], full=True)["additional"])

    def test_separate_short_sphere_and_d96(self):
        sphere = regression.plan(
            ["Benchmarks/RefinedSphere3D/T61_side_far_field_sphere.py"]
        )
        self.assertEqual(set(sphere["jobs"]), set(regression.SPHERE.split()))
        self.assertFalse(sphere["additional"])
        scale = regression.plan(["Tests/Preprocess/T72_eb_scale.py"])
        self.assertEqual(list(scale["jobs"]), ["72cpu", "72solve", "72"])
        self.assertNotIn("T16", scale["additional"])

    def test_halo_and_aa(self):
        halo = regression.plan(["Source/LBM3D/HaloExchange.cpp"])
        self.assertTrue(
            {"08", "18", "74write", "74run", "74", "81"} <= halo["jobs"].keys()
        )
        self.assertTrue({"T16", "T76"} <= halo["additional"].keys())
        self.assertNotIn("aa", halo["jobs"])
        self.assertIn("aa", regression.plan(["Source/LBM3D/Collision.H"])["jobs"])

    def test_aa_input_dependencies_and_build(self):
        for name in ("PhysicalPopulations", "Forcing", "Smagorinsky"):
            for core in (False, True):
                with self.subTest(name=name, core=core):
                    result = regression.plan([f"Source/LBM3D/{name}.H"], core_only=core)
                    self.assertIn("aa", result["jobs"])
                    batch = regression.build_batch(result, ["aa"])
                    target = "lbm3d_aa_double_buffer_contract"
                    self.assertEqual(batch["targets"], {"GPU": [target]})
                    command = f'"$GPU/{target}"'
                    if core:
                        command += " test.core_only=1"
                    self.assertEqual(batch["fixture_commands"], {"aa": command})

    def test_launcher_and_duct_consumers(self):
        for core in (False, True):
            launch = regression.plan(["Benchmarks/TGV3D/rank_gpu.py"], core_only=core)
            self.assertLessEqual(
                {
                    "14",
                    "27",
                    "thin",
                    "28",
                    "29",
                    "30",
                    "bits",
                    "31",
                    "33",
                    "34",
                    "78",
                    "density",
                },
                launch["jobs"].keys(),
            )
            self.assertIn("long", launch["deferred"])
            self.assertLessEqual(
                {"T16", "T77", "field-io", "bodies", "verify"},
                launch["additional"].keys(),
            )
            self.assertEqual("T71-les" in launch["additional"], not core)
            self.assertNotIn("verify", launch["arguments"])
            for name in ("SquareDuctInput", "SquareDuctCase"):
                duct = regression.plan(
                    [f"Benchmarks/SquareDuct/{name}.H"], core_only=core
                )
                self.assertLessEqual({"14", "74"}, duct["jobs"].keys())
                self.assertIn("T16", duct["additional"])

    def test_load_parser_consumers(self):
        for path in (
            "Benchmarks/RefinedSphere3D/sphere_test_common.py",
            "Benchmarks/Refinement/T27_fixed_refinement.py",
        ):
            plan = regression.plan([path])
            self.assertIn("75", plan["jobs"])
            self.assertLessEqual({"bodies", "fwh-p4-r4"}, plan["additional"].keys())

    def test_shared_sphere_and_field_helpers(self):
        for path in (
            "Benchmarks/TGV3D/rank_gpu.py",
            "Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py",
        ):
            self.assertLessEqual(
                set(regression.SPHERE.split()), regression.plan([path])["jobs"].keys()
            )
        archive = regression.plan(["Postprocess/FWH/mpio.py"])
        self.assertLessEqual(
            {"field-io", "mesh-contract"}, archive["additional"].keys()
        )
        self.assertLessEqual(
            {"14", "15", "17", "24", "78", "80", "82", "regions"},
            archive["jobs"].keys(),
        )

    def test_scaling_profile_consumers(self):
        for profile, expected in (
            ("workstation.json", {"T16", "field-io"}),
            ("grids.json", {"T16"}),
        ):
            plan = regression.plan([f"Benchmarks/SquareDuctScaling/{profile}"])
            self.assertEqual(set(plan["additional"]), expected)
            self.assertFalse(plan["jobs"])

    def test_initial_and_restored_clocks_select_lifecycle(self):
        for source in ("LBM3D.cpp", "InitializeState.cpp", "InitialStateWriter.H"):
            with self.subTest(source=source):
                plan = regression.plan([f"Source/LBM3D/{source}"], core_only=True)
                self.assertIn("10", plan["jobs"])

    def test_coarse_fine_prerequisites_and_thin_domain(self):
        result = regression.plan(
            [
                "Source/Refinement/CoarseFineInterface.cpp",
                "Source/Solver/CompositeMetrics.cpp",
            ]
        )
        jobs = list(result["jobs"])
        self.assertTrue(
            {"27", "thin", "28", "29", "30", "bits", "31", "33", "34"} <= set(jobs)
        )
        self.assertNotIn("long", jobs)
        self.assertIn("long", result["deferred"])
        self.assertNotIn("structure", jobs)
        for earlier, later in [
            ("28", "29"),
            ("29", "30"),
            ("29", "bits"),
            ("33", "34"),
        ]:
            self.assertLess(jobs.index(earlier), jobs.index(later))
        self.assertNotIn("72", jobs)

    def test_new_module_needs_review_even_with_known_paths(self):
        unknown = "Source/Solver/NewDriver.cpp"
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(regression.ROOT / "Tools/plan_regression.py"),
                "--paths",
                unknown,
                "Source/Solver/SingleLevelDriver.cpp",
                "--json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["unmapped"], [unknown])
        self.assertIn("10", plan["jobs"])

    def test_git_diff_keeps_both_sides_and_untracked_files(self):
        with patch.object(
            regression,
            "git",
            side_effect=[["abc\n"], ["before", "after"], ["new file"]],
        ) as git:
            self.assertEqual(
                regression.changed_paths(Path("."), "HEAD"),
                ["before", "after", "new file"],
            )
        self.assertIn("--no-renames", git.call_args_list[1].args)
        self.assertIn("--others", git.call_args_list[2].args)

    def test_candidate_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "candidate.sha256"
            digest = hashlib.sha256(b"same").hexdigest()
            (root / "a").write_bytes(b"same")
            (root / "b").write_bytes(b"new")
            (root / "d").write_bytes(b"new")
            manifest.write_text("".join(f"{digest}  {name}\n" for name in "abc"))
            with patch.object(regression, "git", return_value=["a", "b", "d"]):
                self.assertEqual(
                    regression.manifest_changes(root, manifest), ["b", "c", "d"]
                )
            for invalid in [
                "",
                "not-a-hash  a",
                f"{digest}  ../a",
                f"{digest}  a\n{digest}  ./a",
            ]:
                manifest.write_text(invalid)
                with self.assertRaises(ValueError):
                    regression.manifest_changes(root, manifest)


class SelectionCoverageTest(unittest.TestCase):
    def test_accounting_units_and_integration(self):
        for job, name in (("74", "mpi_profile"), ("81", "population_budget")):
            with self.subTest(job=job):
                script = f"Tests/Core/T{job}_{name}.py"
                test = f"Tests/Reviews/test_{name}.py"
                command = f"local:python3 -B -m unittest Tests.Reviews.test_{name}"
                unit = regression.plan([test])
                self.assertEqual(unit["selection"]["required"], {command: [test]})
                for paths in ([script], [test, script]):
                    required = regression.plan(paths)["selection"]["required"]
                    self.assertEqual(required[command], sorted(paths))
                    self.assertIn(job, required)

    def test_input_reader_unit_precedes_integration(self):
        command = "local:python3 -B -m unittest Tests.Reviews.test_user_input"
        test = "Tests/Reviews/test_user_input.py"
        unit = regression.plan([test])
        self.assertEqual(unit["selection"]["required"], {command: [test]})
        self.assertFalse(unit["jobs"] or unit["additional"])
        source = "Source/Input/UserInput.cpp"
        consumers = regression.plan([source])
        self.assertEqual(consumers["selection"]["required"][command], [source])
        self.assertIn("user", consumers["jobs"])
        self.assertIn("T84", consumers["additional"])
        paths = [test, source, "Source/Preprocess/CaseRegistry.H"]
        mixed = regression.plan([*paths, source])
        self.assertEqual(mixed["selection"]["required"][command], sorted(paths))
        self.assertIn("regions", mixed["jobs"])
        self.assertNotIn(
            command, regression.plan(["README.md"])["selection"]["required"]
        )

    def test_ledger_move_and_mixed_diff(self):
        paths = ["Docs/phase-acceptance.csv", regression.PHASE_LEDGER]
        doc = regression.plan(paths)
        self.assertFalse(doc["unmapped"] or doc["jobs"] or doc["additional"])
        [(check, files)] = doc["selection"]["required"].items()
        self.assertTrue(check.endswith(".test_phase_ledger"))
        self.assertCountEqual(files, paths)
        observer = "Source/Sampling/StepObserver.H"
        mixed = regression.plan([observer, *paths])
        self.assertEqual(
            regression.build_batch(mixed, []),
            regression.build_batch(regression.plan([observer]), []),
        )
        self.assertEqual(
            mixed["additional_commands"]["fwh-p3"], regression.P3_COMMANDS["les"]
        )
        self.assertEqual(mixed["additional_commands"]["fwh-p4"], regression.P4_NATIVE)
        new = "Docs/Archive/DevelopmentPlans/new.csv"
        self.assertEqual(regression.plan(paths + [new])["unmapped"], [new])
        self.assertIn(
            "fwh-p5", regression.plan(["Docs/fwh-acceptance.csv"])["additional"]
        )

    def test_release_and_core_inventory(self):
        full = regression.plan([], full=True)
        self.assertTrue(
            {"layout-limits", "callback-mpi", "eb-wmles"} <= full["additional"].keys()
        )
        self.assertNotIn("eb-long75", full["additional"])
        paths = ["Source/IBM/CurvedWall.cpp", "Benchmarks/CurvedWMLES/long75/launch.sh"]
        for release in (True, False):
            core = regression.plan(paths, full=release, core_only=True)
            self.assertTrue({"eb-wmles", "eb-long75"} <= set(core["excluded"]))
            self.assertFalse(set(core["additional"]) & set(core["excluded"]))
            self.assertTrue({"33", "34"} <= core["jobs"].keys())
            self.assertEqual(regression.wmles_regression.exit_status(core), 0)

    def test_pending_blocks_only_affected_builds(self):
        plan = regression.plan(
            [],
            review={
                "require": {"78": "read", "22": "probe"},
                "pending": {"78write": "writer", "user": "fixture"},
            },
        )
        batch = regression.build_batch(plan, [])
        self.assertEqual(batch["jobs"], ["22"])
        self.assertEqual(set(batch["remaining"]), {"78", "78write", "pv", "user"})
        self.assertFalse(batch["fixture_commands"])
        self.assertFalse(regression.build_batch(plan, ["78"])["targets"])
        self.assertEqual(regression.wmles_regression.exit_status(plan), 2)

    def test_model_cli_preserves_blockers(self):
        path = "Benchmarks/ChannelWMLES/channel.cpp"
        plan = regression.plan([path], review={"pending": {"wmles": "waiting"}})
        plan["build_batch"] = regression.build_batch(plan, [])
        self.assertFalse(plan["build_batch"]["targets"])
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "plan.json"
            for cause in ("pending", "recheck", "isolate", "ok"):
                candidate = plan if cause == "pending" else regression.plan([path])
                if cause in {"recheck", "isolate"}:
                    candidate["batch"] = {cause: ["channel"]}
                file.write_text(json.dumps(candidate))
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        regression.ROOT / "Tools/wmles_regression.py",
                        "--plan",
                        file,
                        "--paths",
                        path,
                    ],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(
                    proc.returncode, 0 if cause == "ok" else 2, proc.stderr
                )
                if cause == "pending":
                    after = json.loads(proc.stdout)
                    self.assertIn("channel", after["selection"]["pending"])
                    self.assertNotIn(
                        "channel", after["build_batch"]["fixture_commands"]
                    )

    def test_template_consumers_and_combined_commands(self):
        assembly = "Examples/Assembly/"
        run = regression.plan([assembly + "run.inputs"])
        self.assertEqual(
            run["additional_commands"],
            {
                "fwh-p4": regression.P4_STL + " && " + regression.P4_MIXED,
                "fwh-p5": regression.P5_DELIVERY,
            },
        )
        self.assertFalse(
            {"fwh-p4-r3", "fwh-p4-r0", "fwh-p4-p6"} & run["additional"].keys()
        )
        for name in ("upper.stl", "lower.stl", "preprocess.inputs"):
            plan = regression.plan([assembly + name, "Source/Sampling/StepObserver.H"])
            command = plan["additional_commands"]["fwh-p4"]
            self.assertEqual(command.count(regression.P4_STL), 1)
            self.assertIn(regression.P4_R2, command)
            self.assertNotIn("--native-only", command)
            self.assertIn("fwh-p4-r3", plan["additional"])
            self.assertEqual(
                "fwh-p4-r0" in plan["additional"], name == "preprocess.inputs"
            )
        for name in ("preprocess.inputs", "layout.txt", "run.inputs", "body.stl"):
            plan = regression.plan(["Examples/FixedSTL/" + name])
            self.assertEqual(
                "fwh-p4-r0" in plan["additional"],
                name in {"preprocess.inputs", "layout.txt"},
            )
            self.assertEqual(
                "fwh-p4-p6" in plan["additional"], bool(regression.ACOUSTIC_JOBS)
            )
        for other in (
            ["unknown.file"],
            ["Tests/FWH/check_p4.py", "Tests/FWH/p5/check_delivery.py"],
        ):
            plan = regression.plan([assembly + "run.inputs", *other])
            commands = plan["additional_commands"]
            self.assertNotIn("fwh-p4", commands)
            if "unknown.file" in other:
                self.assertNotIn("fwh-p5", commands)
            else:
                self.assertNotIn("fwh-p5", commands)

    def test_full_box_covers_les_and_is_covered_by_r0(self):
        for name in ("run.inputs", "preprocess.inputs", "body.stl"):
            paths = [
                "Examples/RefinedSphere3D/" + name,
                "Source/Sampling/StepObserver.H",
            ]
            self.assertEqual(
                regression.plan(paths)["additional_commands"]["fwh-p3"],
                regression.P3_BOX,
            )
            geometry = regression.plan(paths + ["Tests/FWH/P3Geometry.cpp"])
            self.assertEqual(
                geometry["additional_commands"]["fwh-p3"], regression.P3_BOX
            )
            combined = regression.plan(paths + ["Tests/FWH/check_p3_r0.py"])[
                "additional_commands"
            ]["fwh-p3"]
            self.assertIn("--with-p3-r0", combined)
            self.assertNotIn(regression.P3_BOX, combined)

    def test_fixture_transitive_consumers(self):
        for path, jobs in {
            "Core/RefinementPerturbation.H": "density 27 28 thin",
            "Core/RefinementFieldStream.H": "density 27 28 thin 31 diag sponge-guard 34 61-sparse-sponge eb-wmles",
            "Core/ValidBoxPack.H": "density 31 diag 11 13 34 routes1 routes2 routes3 routes4",
            "IBM/reflected_population_gpu.cpp": "build 33 73 gradient-contract",
            "IBM/ReflectedPopulationReference.H": "gradient-contract",
            "IBM/ReflectedPopulationReference.cpp": "gradient-contract",
            "IBM/inputs_reflected_16": "gradient-contract gather-contract",
            "Core/inputs_wall_box_16": "13",
            "Core/inputs_far_field_response": regression.FAR_FIELD,
            "Core/inputs_equilibrium_sponge_response": regression.EQUILIBRIUM,
            "Core/inputs_edge_sponge_response": "multiface-response",
            "Preprocess/make_l_shape_stl.py": "70 71 T71-les 73 regions",
        }.items():
            with self.subTest(path=path):
                plan = regression.plan(["Tests/" + path])
                self.assertTrue(
                    set(jobs.split()) <= plan["selection"]["required"].keys()
                )

    def test_associated_diagnostics(self):
        for path, job in {
            "Tests/Core/ContractInput.cpp": "11",
            "Tests/Core/inputs_equilibrium_sponge_response": "T64",
            "Tests/Core/equilibrium_sponge_response.cpp": "T64",
            "Tests/Core/inputs_oblique_sponge_response": "T66",
            "Tests/Core/oblique_sponge_response.cpp": "T66",
            "Benchmarks/RotatingSphere/conditions.py": "rotating-unit",
            "Benchmarks/Sphere3D/T63_sponge_reflection_spectrum.py": "T64",
            "Benchmarks/Sphere3D/T66_oblique_sponge_spectrum.py": "T66",
            "Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py": "T60",
            "Benchmarks/RefinedSphere3D/sphere_rectangular_l4_layout.txt": "layout-replay",
            "Benchmarks/RefinedSphere3D/T37_re250_load_plot.py": "offline-plot",
            "Benchmarks/RefinedSphere3D/T35_re250_sparse.py": "sphere-layout-unit",
            "Benchmarks/RefinedSphere3D/T36_near_wall.py": "eb-analysis",
            "Benchmarks/Refinement/refinement_macro_compare.cpp": "30",
        }.items():
            self.assertIn(job, regression.plan([path])["selection"]["required"], path)
        plan = regression.plan(["Tests/Preprocess/plane_reference.cpp"])
        self.assertEqual(
            regression.build_batch(plan, [])["targets"],
            {"CPU": ["lbm3d_plane_reference"]},
        )

    def test_missing_single_file_unit_blocks_execution(self):
        exists = Path.is_file
        for job, path in regression.SINGLE_FILE_UNITS.items():
            with (
                self.subTest(job=job),
                patch.object(
                    Path, "is_file", lambda p: p != regression.ROOT / path and exists(p)
                ),
            ):
                result = regression.plan([str(path)], tier="T2")
                self.assertIn(job, result["selection"]["pending"])
                self.assertEqual(regression.wmles_regression.exit_status(result), 2)
                batch = regression.build_batch(result, [])
                self.assertIn(job, batch["remaining"])
                self.assertNotIn(job, batch["fixture_commands"])

    def test_resolution_report_reaches_physical_comparison(self):
        for script in ("T28_four_level.py", "T29_four_level_resolution.py"):
            plan = regression.plan(["Benchmarks/Refinement/" + script], tier="T2")
            jobs = list(plan["jobs"])
            self.assertLess(jobs.index("28"), jobs.index("29"))
            self.assertLess(jobs.index("29"), jobs.index("30"))
            self.assertIn("bits", jobs)
            self.assertEqual("thin" in jobs, script.startswith("T28"))
        macro = regression.plan(
            ["Benchmarks/Refinement/refinement_macro_compare.cpp"], tier="T3"
        )
        self.assertEqual(list(macro["jobs"]), ["28", "29", "30"])

    def test_retired_assets_and_active_cases(self):
        retired = sorted(regression.RETIRED_TESTS)
        plan = regression.plan(retired)
        self.assertEqual(plan["local_only"], retired)
        self.assertFalse(plan["unmapped"] or plan["jobs"] or plan["additional"])
        with patch("os.path.lexists", return_value=True):
            for name in retired:
                self.assertNotEqual(regression.affected(name), "", name)
        cases = regression.plan(
            [
                "Benchmarks/TGV3D/T08_gpu_smoke.py",
                "Benchmarks/TGV3D/T15_case_package.py",
                "Benchmarks/SquareDuct/T14_square_duct.py",
                "Benchmarks/RefinedSphere3D/side_far_field_small_layout.txt",
            ]
        )
        self.assertTrue(
            {"08", "14", "15", *regression.SPHERE.split()} <= cases["jobs"].keys()
        )
        sphere = "Benchmarks/RefinedSphere3D/"
        self.assertEqual(
            set(regression.plan([sphere + "sphere_shell_r5_8_layout.txt"])["jobs"]),
            {"33", "34"},
        )
        for header in ("D96", "D96-V25"):
            self.assertIn(
                "sphere-layout-unit",
                regression.plan([sphere + f"l0_probe_headers/{header}.Header"])[
                    "additional"
                ],
            )

    def test_benchmark_reference_inputs(self):
        for name in ("T07_dns_re1600.py", "T09_128_bitwise.py"):
            plan = regression.plan(["Benchmarks/TGV3D/" + name])
            self.assertTrue(
                any(
                    key.endswith(".test_dns_inputs")
                    for key in plan["selection"]["required"]
                )
            )
            if name.startswith("T09"):
                self.assertIn("11", plan["jobs"])
        for name, check in (
            ("Benchmarks/TGV3D/reference_tgv128_bits_20261130.json", "test_dns_inputs"),
            ("Tests/FWH/v1/expected.json", "test_fwh_v1_reference"),
            (
                "Benchmarks/SquareDuctScaling/cell_collision_20261212_n128.json",
                "test_compare_scaling",
            ),
        ):
            plan = regression.plan([name])
            self.assertFalse(plan["unmapped"] or plan["jobs"] or plan["additional"])
            self.assertTrue(any(job.endswith(check) for job in plan["selection"]["required"]))
        for grid in (128, 256, 512):
            path = f"Benchmarks/TGV3D/inputs_dns_re1600_{grid}"
            plan = regression.plan([path])
            self.assertFalse(plan["unmapped"])
            self.assertTrue(
                any(
                    k.endswith(".test_dns_inputs")
                    for k in plan["selection"]["required"]
                )
            )
            expanded = regression.wmles_regression.supplement([path], plan)
            self.assertEqual(
                set(expanded["jobs"]),
                {"11", "15", "a5-decay"} if grid == 128 else set(),
            )
        capacity = [
            "Benchmarks/TGV3D/" + name
            for name in (
                "inputs_physics_64",
                "make_inputs.py",
                "T02_capacity_unit.py",
                "T02_capacity_gate.py",
                "T03_single_gpu_limit.py",
            )
        ]
        plan = regression.plan(capacity)
        self.assertFalse(plan["jobs"] or plan["unmapped"])
        self.assertEqual(plan["additional"], {"capacity-unit": sorted(capacity)})
        batch = regression.build_batch(plan, [])
        self.assertEqual(batch["targets"], {})
        self.assertIn(
            "T02_capacity_unit.py", batch["fixture_commands"]["capacity-unit"]
        )
        combined = regression.plan(
            capacity + ["Benchmarks/TGV3D/inputs_dns_re1600_128"]
        )
        self.assertEqual(set(combined["jobs"]), {"11", "15"})
        duct = regression.plan(["Benchmarks/SquareDuct/inputs_duct_32"])
        self.assertEqual(duct["arguments"]["installed"], ["--only", "SquareDuct"])

    def test_active_protocols_have_specific_checks(self):
        for name, method in (
            ("ACCEPTANCE.md", "test_re250_protocol"),
            ("RE100_RE300_ACCEPTANCE.md", "test_re100_re300_protocol"),
        ):
            plan = regression.plan(["Benchmarks/RefinedSphere3D/" + name])
            self.assertTrue(
                any(k.endswith(method) for k in plan["selection"]["required"])
            )
            self.assertFalse(plan["jobs"] or plan["additional"])

    @unittest.skipUnless(regression.ACOUSTIC_JOBS, "FW-H kit not present")
    def test_kit_members_checked_once_without_losing_delivery(self):
        manifest = regression.FWH_MANIFEST
        members = regression.read_checksums(regression.ROOT / manifest)
        paths = [manifest, *members]
        for path in paths:
            plan = regression.plan([path])
            self.assertTrue(
                any(
                    k.endswith(".test_fwh_manifest")
                    for k in plan["selection"]["required"]
                ),
                path,
            )
        combined = regression.plan(paths)
        self.assertIn("fwh-p6-delivery", combined["additional"])
        self.assertEqual(
            [
                v
                for k, v in combined["selection"]["required"].items()
                if k.endswith(".test_fwh_manifest")
            ],
            [sorted(paths)],
        )
        with patch.object(
            regression, "read_checksums", side_effect=ValueError("bad digest")
        ):
            invalid = regression.plan([manifest])
            self.assertEqual(regression.wmles_regression.exit_status(invalid), 2)
            self.assertIn("fwh-p6-delivery", invalid["additional"])

    def test_c2_replay_covers_all_three_studies(self):
        for name in ("c2.patch", "replay.py"):
            plan = regression.plan([f"Benchmarks/CurvedWMLES/Collision/{name}"])
            self.assertEqual(
                set(plan["additional"]),
                {"collision-study", "pressure-study", "hydro-study"},
            )

    def test_isolated_collision_experiments_keep_solver_obligations(self):
        base = "Benchmarks/CurvedWMLES/Collision/"
        paths = [
            base + name
            for name in ("entropy.patch", "ports.patch", "paired.patch", "spectrum.py")
        ]
        for path in paths:
            self.assertEqual(
                set(regression.plan([path])["additional"]), {"collision-study"}
            )
        self.assertTrue(regression.plan([base + "unknown.py"])["unmapped"])
        source = "Source/LBM3D/Collision.H"
        mixed = regression.plan([source, *paths])
        self.assertIn("collision-study", mixed["additional"])
        self.assertTrue(set(regression.plan([source])["jobs"]) <= set(mixed["jobs"]))

    def test_pressure_study_keeps_open_boundary_obligations(self):
        folder = "Benchmarks/CurvedWMLES/Pressure/"
        for name in (
            "check.py",
            "fd.patch",
            "outward.patch",
            "gates.csv",
            "holdout.py",
            "unit.patch",
            "unit-storage.patch",
            "mixed.patch",
            "mixed-storage.patch",
            "selection_gates.csv",
            "selection_sphere.csv",
            "selection_spectrum.csv",
            "selection_modes.csv",
            "selection_start.csv",
            "spin.patch",
            "re300.py",
            "selection_re300.csv",
            "selection_re300.png",
            "selection_layers.png",
            "selection_tail.csv",
        ):
            self.assertEqual(
                set(regression.plan([folder + name])["additional"]), {"pressure-study"}
            )
        self.assertTrue(regression.plan([folder + "future.patch"])["unmapped"])
        source = "Source/LBM3D/OpenBoundary.cpp"
        mixed = regression.plan([source, folder + "guard.patch"])
        self.assertIn("pressure-study", mixed["additional"])
        self.assertTrue(set(regression.plan([source])["jobs"]) <= set(mixed["jobs"]))

    def test_hydrodynamics_study_keeps_real_driver_obligations(self):
        base = "Benchmarks/CurvedWMLES/Collision/Hydro/"
        for name in (
            "check.py",
            "waves.py",
            "boost.py",
            "boost.patch",
            "fixture.patch",
            "eq2.patch",
            "q2.patch",
            "h6e.patch",
        ):
            self.assertEqual(
                set(regression.plan([base + name])["additional"]), {"hydro-study"}
            )
        self.assertTrue(regression.plan([base + "future.patch"])["unmapped"])
        core = regression.plan(["Source/LBM3D/Collision.H"])
        for header in ("Transport", "Hydro6E"):
            result = regression.plan([f"Source/LBM3D/{header}.H"])
            self.assertFalse(result["unmapped"])
            self.assertIn("hydro-study", result["additional"])
            self.assertTrue(set(core["jobs"]) <= set(result["jobs"]))
        driver = "Source/LBM3D/AdvanceAA.cpp"
        mixed = regression.plan([base + "check.py", driver])
        self.assertIn("hydro-study", mixed["additional"])
        self.assertTrue(set(regression.plan([driver])["jobs"]) <= set(mixed["jobs"]))

    def test_offline_curved_analysis_keeps_real_driver_obligations(self):
        base = "Benchmarks/CurvedWMLES/"
        readers = list(regression.CURVED_READERS)
        self.assertEqual(
            set(regression.plan(readers)["additional"]),
            {"eb-analysis", "eb-long75-analysis"},
        )
        for file, task in (
            ("production_check.py", "eb-wmles"),
            ("j_fixed.py", "eb-wmles"),
            ("fixture.py", "eb-wmles"),
            ("long75/points.py", "eb-long75"),
            ("long75/launch.sh", "eb-long75"),
        ):
            mixed = regression.plan([*readers, base + file])
            self.assertIn(task, mixed["additional"])
        self.assertFalse(regression.plan(readers, core_only=True)["additional"])

    def test_channel_installation_and_offline_statistics(self):
        base = "Examples/ChannelWMLES/"
        page = regression.plan([base + "Statistics.html"])
        self.assertFalse(page["jobs"] or page["additional"] or page["unmapped"])
        self.assertFalse(regression.build_batch(page, [])["targets"])
        for file in (
            "W22/h35",
            "W22/reverse",
            "W22/h35-run",
            "W22/h48",
            "W22/h48-run",
            "restart",
            "statistics",
            "perturbed",
        ):
            plan = regression.plan([base + file + ".inputs"])
            self.assertIn("install", plan["additional"])
            self.assertNotIn("channel", plan["jobs"])
            self.assertEqual(
                "installed" in plan["jobs"], file in {"W22/h35", "W22/reverse"}
            )
        high = "Benchmarks/ChannelWMLES/high_re_20261216/long/t140.inputs"
        self.assertEqual(set(regression.plan([high])["additional"]), {"channel-re5200"})
        plan = regression.plan([base + "Statistics.html", base + "run.inputs"])
        self.assertEqual(
            plan["arguments"]["channel"], ["--only", "input", "--only", "restart"]
        )
        self.assertIn(
            "channel",
            regression.plan(
                [base + "Statistics.html"], review={"failed": {"channel": "failure"}}
            )["jobs"],
        )


if __name__ == "__main__":
    unittest.main()
