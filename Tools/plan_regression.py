"""Plan LBM3D regression coverage from a local diff. Never launch a job."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess

if __package__:
    from . import wmles_regression
    from .check_module_boundaries import HEADER_SUFFIXES, installed_header_sets
else:
    import wmles_regression
    from check_module_boundaries import HEADER_SUFFIXES, installed_header_sets

ROOT = Path(__file__).resolve().parents[1]
TIERS = {
    "T0": "静态检查",
    "T1": "开发自测",
    "T2": "合入回归",
    "T3": "阶段验收",
    "T4": "关键定版",
}
DOC_CHECK = "核对内容、引用及是否改变验收约定"

# Keep the historical job IDs so a plan can be reconciled with a status log.
# A job may include a whole rank/step matrix. Do not split those matrices.
FAMILIES = {
    "构建与安装": "consumer checkdeps installed",
    "输入与布局": "user regions 23 83",
    "状态与推进": "08 10 11 17 aa",
    "壁面、体积力与开放面": "13 14 19 21 24",
    "缓冲与远场响应": (
        "62 65 sponge_force_exclusion-1 sparse_sponge_contract-1 "
        "sparse_sponge_contract-2 sparse_sponge_contract-4 "
        "far_field_response-1 far_field_response-2 far_field_response-4 "
        "equilibrium_sponge_response-1 equilibrium_sponge_response-2 "
        "equilibrium_sponge_response-4"
    ),
    "通信与内存": "18 74write 74run 74 81",
    "固定加密与层间传递": "vol diag shear density 27 thin structure 28 29 30 bits long 31",
    "几何、分片与案例包": "15 58 69 70",
    "曲面输运与小球": (
        "routes1 routes2 routes3 routes4 33 34 71 73 "
        "61-base 61-side-symmetry 61-sparse-sponge 61-mixed-sponge"
    ),
    "D96 规模复核": "72cpu 72solve 72",
    "探针与科学场": "22 67 78write 78 79 80 82",
    "断点与故障注入": "75 fault",
    "湍流与壁面模型": "spalding smaginput smagsamples channel",
}
JOBS = [job for group in FAMILIES.values() for job in group.split()]
P3_BOX = "python3 -B Tests/FWH/check_p3.py --preprocess <preprocess> --solver <exaflow>"
P4_STL = "python3 -B Tests/FWH/check_p4.py --preprocess <preprocess> --solver <exaflow>"
P4_NATIVE = P4_STL + " --native-only"
P4_MIXED = "python3 -B Tests/FWH/check_p4_mixed.py <preprocess> <exaflow>"
P4_R2 = "python3 -B Tests/FWH/check_p4_r2.py <preprocess> <exaflow> <pvpython>"
P5_DELIVERY = "python3 -B Tests/FWH/p5/check_delivery.py --preprocess <preprocess> --solver <installed-exaflow> --owner <build>/fwh_region_case"
P3_R0 = (
    "python3 -B Tests/FWH/check_p3_r0.py --preprocess <preprocess> --solver <exaflow>"
)
P3_COMMANDS = {
    "les": P3_BOX + " --les-restart",
    "r0": P3_R0 + " --with-p3",
    "archive": "python3 -B Tests/FWH/check_p3_archive.py --preprocess <preprocess> --solver <exaflow> --pvpython <pvpython>",
    "r1": "python3 -B Tests/FWH/check_p3_r1.py --preprocess <preprocess> --solver <exaflow>",
    "r2": "python3 -B Tests/FWH/check_p3_r2.py --preprocess <preprocess> --build <cuda-build> --hdf5 <parallel-hdf5-prefix> --cpu-amrex <cpu-amrex-prefix>",
    "history": "python3 -B Tests/FWH/check_p3_history.py --preprocess <preprocess> --build <cuda-build> --hdf5 <parallel-hdf5-prefix>",
}


def gpu_preflight(count):
    return (
        "python3 -B -c 'import os; from Benchmarks.TGV3D.rank_gpu import selected_devices; "
        f"selected_devices(os.environ, {count})' && "
    )


def backend_smoke_command(quick, suffix=""):
    window = " --quick" if quick else ""
    return (
        gpu_preflight(2)
        + 'python3 -B Benchmarks/TGV3D/T08_gpu_smoke.py "$GPU/exaflow" '
        f'"${{BACKEND_RUN:?}}/cuda{suffix}" --preprocess "$CPU/exaflow_preprocess"'
        f"{window} --two-gpu && "
        "OMP_NUM_THREADS=1 python3 -B Benchmarks/TGV3D/T08_gpu_smoke.py "
        f'"$CPU_SOLVER/exaflow" "$BACKEND_RUN/cpu{suffix}" --preprocess "$CPU/exaflow_preprocess"'
        f'{window} --cpu --mpi-options="--bind-to none" --cuda-reference "$BACKEND_RUN/cuda{suffix}/result.json"'
    )


def backend_parity_command(continuous=False):
    folder = "continuous" if continuous else "parity"
    return (
        f'python3 -B Tests/Core/backend_parity.py "${{BACKEND_RUN:?}}/{folder}" '
        '--preprocess "$CPU/exaflow_preprocess" --cpu "$CPU_SOLVER/exaflow" '
        '--cuda "$GPU/exaflow" --compare-state "$TEST/Tools/verification/lbm3d_compare_state"'
    ) + (" --continuous" if continuous else "")


SINGLE_FILE_UNITS = {
    "tgv-unit": PurePosixPath("Benchmarks/TGV3D/T08_gpu_smoke_unit.py"),
    "capacity-unit": PurePosixPath("Benchmarks/TGV3D/T02_capacity_unit.py"),
    "rotating-unit": PurePosixPath("Benchmarks/RotatingSphere/test_conditions.py"),
}

EXTRA = {
    "pressure-study": "OPENBLAS_NUM_THREADS=1 python3 -B Benchmarks/CurvedWMLES/Pressure/check.py，按 pressure.md 和 selection.md 复核受影响的谱、独立构建与同输入出口对照",
    "hydro-study": "OPENBLAS_NUM_THREADS=1 python3 -B Benchmarks/CurvedWMLES/Collision/Hydro/check.py，按 hydrodynamics.md 复核受影响的独立构建、同题波和失败路径",
    "collision-study": "OPENBLAS_NUM_THREADS=1 python3 -B Benchmarks/CurvedWMLES/Collision/spectrum.py，另按 collision.md 和 open_stability.md 核对有改动的试验构建及同题复测",
    "pgram-geometry": '"$CPU/lbm3d_pgram_geometry"',
    "pgram-eb": '启用 AMReX_EB 的 CPU 构建，单秩运行 "$CPU/lbm3d_pgram_eb_reference"',
    "pgram-revolution": '"$CPU/lbm3d_pgram_revolution" 及 pg.layout=1 pg.scale=3 pg.shape=3 细小切格检查，交体改动运行 pg.all_check=1 pg.ring_sampling=1',
    "pgram-stator": '无钩子构建并单卡运行 "$GPU/lbm3d_pgram_stator"，核对 AA 写回、应力和收支，另用两卡 python3 -B -m Benchmarks.SlidingInterface.pgram_stator --build <gpu> --output <new-dir> 对照跨块读写、定转域快照和双向扰动',
    "pgram-aligned": '单卡无钩子构建运行 "$GPU/lbm3d_pgram_aligned"',
    "pgram-parallel": "两卡 python3 -B -m Benchmarks.SlidingInterface.pgram_parallel --build <gpu> --output <new-dir>，核对分域奇偶步及单侧失败，另用独立目录加 --steps 9 --shape 2 --incident --restart 核对封口圆柱跨卡续算",
    "pgram-eb-flow": '复用 SI06 的 D24 V25 案例包，单卡运行 "$GPU/lbm3d_pgram_eb_flow" pg.package=<case>，按 PGRAM.md 核对体积、奇偶步及壁面收支，涉及声压时用 pgram_eb 回放整转对照，开放边界按需补 pg.open 双层六组与 pgram_open 回放，重映射改动核对 Pgram-3D 短窗',
    "pgram-flow": "单卡无钩子构建运行 python3 -B -m Benchmarks.SlidingInterface.pgram --build <gpu> --output <new-dir>，按改动补 --reference、--stability、--bgk、--tau/--cs、张量试验或 pgram_acoustics，重映射改动另按 Benchmarks/SlidingInterface/README.md 运行 Pgram-3D 剪切和应力检查",
    "si-operators": "python3 -B -m unittest Benchmarks/SlidingInterface/test_*.py",
    "backend-probe": "CPU 与 CUDA 分别构建 lbm3d_backend_probe，单秩运行后用 Tests/Core/check_backend_probe.py cpu.log gpu.log 对照",
    "backend-parity": backend_parity_command(),
    "backend-smoke": backend_smoke_command(quick=True),
    "eb-analysis": "在既有曲壁结果副本上复核受影响的读回、载荷和近壁统计。J 两律用 j_fixed.py 回读，省略 --solver，环通量用 ring_flux.py 单独核对",
    "eb-long75-analysis": "按 long75/REPRODUCE.md 在副本上从变更的归约、统计或绘图步骤回放，使用已有输出或 NPZ，核对受影响的下游结果，原档只读",
    "channel-re5200": "按 Examples/ChannelWMLES/README.md 核对 Re5200 受影响的原始或反号续算链、安装映射和统计证据，延长窗单列",
    "multiface-response": "运行 1、2、4 秩 lbm3d_multiface_sponge_response，使用 Tests/Core/inputs_{edge,corner,six_face}_sponge_response，按 Benchmarks/Sphere3D/README.md 核对衰减",
    "eb-long75": "按 Benchmarks/CurvedWMLES/long75/REPRODUCE.md 核对运行输入、时间窗与统计回读，保留原始参考",
    "eb-wmles": "按 Benchmarks/CurvedWMLES/README.md 运行 D48 两律单卡、双卡与续算检查。涉及压力梯度或跨后端舍入时加 --cpu-solver，另用验证构建复核 J 双卡启动段",
    "sponge-guard": "运行 1、2 秩 lbm3d_interface_diagnostics test.study=sponge_guard，核对稠密海绵守护区及空秩",
    "composite-force": "运行 1、2 秩 lbm3d_composite_force_contract，核对体积力、全空子域和全覆盖粗格",
    "layout-limits": "CPU_AMREX=<CPU前缀> bash Tests/Core/layout_limits.sh",
    "callback-mpi": "CPU_AMREX=<CPU前缀> bash Tests/Core/collective_callback_contract.sh",
    **{
        job: f"python3 -B -m unittest discover -s {path.parent} -p {path.name}"
        for job, path in SINGLE_FILE_UNITS.items()
    },
    "plane-reference": "用 CPU 目标 lbm3d_plane_reference 读取 Benchmarks/RefinedSphere3D/sphere_d96_box_layout.txt，核对 y、z 两个截面各 54816 格",
    "T60": "按 T60_preprocess_multinode.py 的输入和进程配置复核 CPU 前处理。多节点结论须在目标机器验证实际主机数",
    "T64": "按 Benchmarks/Sphere3D/README.md 执行 T64 的正入射扫描及 T63 频谱读回",
    "T66": "按 Benchmarks/Sphere3D/README.md 执行 T66 的三方向、45° 三探针及尾窗频谱诊断",
    "offline-plot": "按触发脚本用已有数据副本核对读回和绘图，保留原档，不启动求解",
    "layout-replay": "按 RefinedSphere3D/README.md 核对历史布局、版本和块序，只读原始记录，禁止生成或运行超 D96 工况",
    "p0-unit": "python3 -B -m unittest discover -s Tools/AcousticTunnel",
    "p0-report": "在 B、D 归档副本上用候选 report.py 和 view.py 复核，原档只读",
    "p0-run": "按 Docs/P0.7-independent-replay.md 从空目录复跑并核对历史。后端入口改动时按 Tools/AcousticTunnel/README.md 另验 CPU 1→2→1 秩，CUDA 最多两卡",
    "p0-substeps": "按 Tools/AcousticTunnel/README.md 核对细步证据与候选身份，仅补受影响的诊断",
    "p0-evidence": "核对 P0 归档的输入、程序、结果摘要及可追溯性，不覆盖原始证据",
    "gradient-contract": "CPU 运行 lbm3d_population_gradient_plan_contract，CUDA 运行 lbm3d_reflected_population_gpu_contract Tests/IBM/inputs_reflected_16",
    "gather-contract": "CUDA 以 1、2、4 秩运行 lbm3d_reflected_population_gather_contract Tests/IBM/inputs_reflected_16，核对局部顺序、单向收发和空任务",
    "preprocess-capacity": 'python3 -B Tools/incremental_build.py "$CPU" lbm3d_preprocess_capacity_contract && "$CPU/lbm3d_preprocess_capacity_contract"',
    "stl-contract": "CPU 运行 lbm3d_surface_intersection_contract，1／2／4 进程运行 lbm3d_{distributed_records,distributed_surface_validation,stl_shard}_contract，分片测试传入临时 STL 路径",
    "mesh-contract": "运行四进程 lbm3d_mesh_field_contract 及 Tests/Core/check_mesh_field.py，覆盖空进程与新增字段",
    "grid-formats": "匹配 CPU read_grid_formats 与 GPU exaflow 的 CGNS 开关，执行 grid_formats.py、grid_publish_failure.py 和独立体场回读",
    "field-io": "运行 Tests/Core/field_io_benchmark.py，在独立诊断中用 lbm3d_field_io_trace 核实分片写入字节、空选择、打开、写入、刷新和关闭耗时",
    "field-replay": "python3 Tests/Core/installed_fields.py <install-prefix>",
    "fwh-p5": f"CPU_AMREX=<CPU前缀> bash Tests/FWH/p5/supports.sh，{P5_DELIVERY}。多域执行 python3 -B Tests/FWH/p5/check_online.py --preprocess <preprocess> --owner <build>/fwh_joint_case --with-joint，复用两份 V25 包，最多四卡。历史 P5 清单只核对原封存版本",
    "fwh-p4-r4": "按 Tests/FWH/P4_R4.md 构建隔离程序，再执行 OPENBLAS_NUM_THREADS=1 python3 -B Tests/FWH/check_p4_r4.py --preprocess <preprocess> --solver <exaflow> --fixture <exaflow_p4_r4_test>",
    "fwh-p4-r3": "python3 -B Tests/FWH/check_p4_r3.py --preprocess <preprocess> --solver <exaflow> --ranks 2 --repeat 2",
    "fwh-p4-r0": "按 Tests/FWH/P4_R0.md 生成隔离构建，再执行 python3 -B Tests/FWH/check_p4_r0.py --preprocess <preprocess> --solver <exaflow_p4_r0_test> --dual",
    "fwh-p4": f"bash Tests/FWH/check_p4_affine.sh <cuda-build> && {P4_STL} && {P4_MIXED} && {P4_R2} && python3 -B Tests/FWH/check_p4_delivery.py <runtime>",
    "fwh-planar": "python3 -B Tests/FWH/check_planar_les.py --preprocess <preprocess> --solver <exaflow>",
    "fwh-p3": " && ".join(
        [
            P3_BOX,
            P3_COMMANDS["archive"],
            P3_R0,
            P3_COMMANDS["r1"],
            P3_COMMANDS["r2"],
            P3_COMMANDS["history"],
        ]
    ),
    "fwh-p2d": "python3 -B Tests/FWH/check_p2d.py",
    "fwh-p2c": "python3 -B Tests/FWH/check_p2c.py",
    "fwh-p2b": "python3 -B Tests/FWH/check_p2b.py --pvpython <pvpython>",
    "fwh-p2a": "python3 -B Tests/FWH/check_p2a.py",
    "bodies": (
        'python3 -B Tests/Preprocess/named_bodies.py "$CPU/exaflow_preprocess" '
        '"$GPU/exaflow" "$CPU/lbm3d_eb_package_contract"'
    ),
    "correction": "运行 lbm3d_step_correction_contract Tests/Core/inputs_contract_16，核对单步修正和 AA 奇偶步",
    "wmles": "用 Tools/wmles_regression.py 展开本次变更涉及的模型专项",
    "T16": "方管强弱扩展，本机四卡选 workstation.json（UCX），128 效率仅参考，256 和 512 用于验收",
    "sphere-layout-unit": "在仓库根目录设置 LBM3D_LAYOUT 后执行 python3 -B -m unittest discover -s Benchmarks/RefinedSphere3D -p 'test_*.py'",
    "T59": "python3 -B Benchmarks/RefinedSphere3D/T59_batched_transport.py <CPU>/lbm3d_preprocess_contract",
    "T76": "五层 D96 四卡负载和通信，使用 --default-mapping-only",
    "T71-les": 'python3 -B Tests/Preprocess/T71_eb_gpu.py "$CPU" "$TEST" --smagorinsky-cs 0.1',
    "T77": "跨分区断点 I/O、驱动与故障传播",
    "T84": "只读观察者的独立采样、预检、关闭与跨分区恢复",
    "pv": "用 ParaView 实读本次所选的科学场或表面输出",
    "install": "从解包目录运行 installed_delivery.sh 模板检查",
    "verify": "运行解包后的 verification/bin/exaflow_verify.py，默认 standard",
    "verify-state": "用 verify_state_contract.py 检查解包后的断点比较器",
    "trace": "退出链取证及完整场后非零退出负例，不纳入计时",
    "build": "核对构建选项、实际受影响的目标及其运行路径",
    "probe-fault": "写入中的替换、截断和发布冲突，核查断点与最终文件",
}
# Prerequisites assume a fresh run without reusable fixtures.
NEEDS = {
    "checkdeps": "consumer",
    "29": "28",
    "30": "29",
    "bits": "29",
    "long": "29",
    "34": "33",
    "72solve": "72cpu",
    "72": "72solve",
    "74run": "74write",
    "74": "74run",
    "78": "78write",
    "80": "78write",
    "fault": "78write",
    "T77": "78write",
}

# A suffix narrows a job to --only targets or the verifier's single --case.
# A bare job requests all targets and takes precedence over narrower requests.
PROBE = "17@probes 22 user@probes,probe-fault,continuation probe-fault T84"
PROBE_RESTART = f"{PROBE} 82@restart"
PROBE_SERIES = f"{PROBE} 82@segments"
FIELDS = "78 79 80"
DIAGNOSTIC_FILES = f"{PROBE_RESTART} 17@plane user@input,fields 82@paths 67 {FIELDS}"
STAGED_TEXT = (
    f"{PROBE_RESTART} 14 17@plane user@fields {FIELDS} regions 75 T77 mesh-contract grid-formats"
)
RESTART = "75 82@paths,restart fault T77"
BLOCK_ARCHIVE = f"15 33 34 62 70 83 {RESTART} {FIELDS}"
PARALLEL_SERIES = (
    f"{FIELDS} 82@probes user@fields mesh-contract field-io "
    "fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-p5"
)
CHECKPOINT_IO = (
    RESTART + " user@restart T84 verify@sphere fwh-p3 fwh-p4 fwh-p5 fwh-planar"
)
REFLECTING_FACES = (
    "13 14 19@reflection 21 23@reflection 24 61-side-symmetry user@boundary,walls T16"
)
TEMPLATES = {
    "ChannelWMLES",
    "FixedSTL",
    "NonconvexSTL",
    "RefinedTGV",
    "RefinedSphere3D",
    "SquareDuct",
    "TGV3D",
}
REFINEMENT = "vol 27 thin 28 29 30 bits long 31"
PACKAGE_IO = f"bodies 15 19 23 24 {REFINEMENT} 33 34 62 70 83 user@boundary"
COARSE_FINE = f"{REFINEMENT} diag shear density 34 74 T76"
ROUTES = "routes1 routes2 routes3 routes4"
SPHERE = "61-base 61-side-symmetry 61-sparse-sponge 61-mixed-sponge"
REFLECTION = f"{ROUTES} 33 34 71 73 61-sparse-sponge"
REFLECTED_EXCHANGE = f"bodies {REFLECTION} {SPHERE} 74 T76 eb-wmles gather-contract backend-parity"
RECORD_EXCHANGE = (
    "stl-contract 33 34 58 67 69 70 71 72 73 78 80 82@probes fwh-p3 "
    "fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4 fwh-p5"
)
SURFACE_EXCHANGE = "67 82@probes fwh-p3 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4"
FAR_FIELD = "far_field_response-1 far_field_response-2 far_field_response-4"
OPEN_FACES = f"19@inlet,far-field 21 23@inlet,far-field 24 83@inlet user@boundary {SPHERE} {FAR_FIELD}"
EQUILIBRIUM = "equilibrium_sponge_response-1 equilibrium_sponge_response-2 equilibrium_sponge_response-4"
SPONGE = f"24 61-sparse-sponge 61-mixed-sponge {FAMILIES['缓冲与远场响应']}"
CORE = "08 backend-smoke aa 11 13 14 17 18 21 24 27 31 34 74 81 T16"

# Match exact module and stem. Unknown source files must remain visible.
SOURCE = {
    "Application": {
        "SurfacePlan": "T76 82@probes,restart-paths fwh-p3 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4 fwh-planar",
        "JointSurfacePlan": "82@probes fwh-p5",
        # Former paths still occur as deletions in a baseline diff.
        "ProbeSeries": PROBE_SERIES,
        "StepObserver": f"10 {PROBE_RESTART} fwh-p3@les fwh-p4@native",
        "DiagnosticOptions": DIAGNOSTIC_FILES
        + " field-replay 08 verify@tgv user@control fwh-p3 fwh-p4 grid-formats",
        "SamplePointPlan SamplePoints": "17@probes 22 82@probes user@probes",
        # Diffs against the pre-move baseline include the deleted header.
        "StagedTextFile": STAGED_TEXT,
        "SamplePlane": "14 17@plane 24 75@refined user@fields 78 80 82@probes",
        "ScientificFile ScientificOutput OutputMask VolumeOutput": f"{FIELDS} 82@probes user@fields",
        "SurfelSurfaceDensity": "67 78 80 fwh-p4-r4 fwh-p4@native",
        "Checkpoint CheckpointBlocks NativeCheckpoint": f"{CHECKPOINT_IO} backend-parity",
        "GridMappingPlan": "15 27 33 34 74 T76 81 T16 fwh-p4-r3",
        "PackageInitialState": "08 15 27 33 34 83",
        "EbWallOutput": "eb-wmles 17@state 67 75@refined user@fields",
        "SurfelRunAdapter": f"bodies {REFLECTION} 67 78 81 82@restart fwh-p4-r4 fwh-p4@native eb-wmles",
        "RunDiagnosticsInput": f"user 17 22 82 {FIELDS} installed T84 grid-formats",
        "RunDiagnostics": f"08 17 22 27 67 82 {FIELDS} 75 probe-fault T84 fwh-planar grid-formats",
        "StateMetrics": "08 11 17@state 27 81",
        "StateSummary": "08 11 17@state 27",
        "SolverInput": "user 10 17 82 83 smaginput channel installed fwh-p3@les",
        "ModelOptions": "user@input 17@state 75 82@restart 83 smaginput channel installed fwh-planar fwh-p3@les eb-wmles",
        "PlanarProfile": "channel installed fwh-planar",
        "RunPlan run": "08 10 17 22 27 34 75 80 81 82 83 user installed T84 verify@sphere fwh-p3 fwh-p4 fwh-planar grid-formats",
    },
    "Sampling": {
        "ArrayBudget": "81 22 67 75 80 82 grid-formats fwh-p3 fwh-p4 fwh-p5",
        "SampleStorage": f"{FIELDS} {PROBE_SERIES} 67 82@probes field-io fwh-p3 fwh-p4 fwh-p5",
        "SurfelSampler CentroidFit SurfaceSupport CentroidBudget": "67 73 78 80 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4",
        # Keep selection for the old header when a baseline diff deletes it.
        "SurfaceExchange": SURFACE_EXCHANGE,
        "SolidSurface": "67 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4",
        "IntegrationBox IntegrationCylinder IntegrationSurfaceObserver": "82@probes fwh-p3 fwh-p4",
        "SurfaceData": "82@probes fwh-p3 fwh-p4 fwh-p4-r4",
        "SurfaceRows SurfaceCollectives": "82@probes fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-p5",
        "PointGather": "17@probes 22 82@segments user@probes backend-parity",
        "PointLayout SamplePointPlan": "17@probes 22 82@segments user@probes fwh-p3 fwh-p4 backend-parity",
        "OutputMask": f"{FIELDS} 82@probes user@fields fwh-p4-r0 fwh-p4-r4",
        "StepObserver": f"10 {PROBE_RESTART} fwh-p3@les fwh-p4@native",
        "SamplePoints": "17@probes 22 82@probes user@probes backend-parity",
    },
    "Output": {
        "SurfaceSeries": "82@probes fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-p5 backend-parity",
        "ProbeSeries": PROBE_SERIES + " backend-parity",
        "SamplePlane": "14 17@plane 24 75@refined user@fields 78 80 82@probes",
        "GridFrame FieldReadback": f"14 17@plane 24 75@refined {FIELDS} 82@probes user@fields field-io grid-formats",
        "ScientificOutput VolumeOutput": f"{FIELDS} 82@probes user@fields field-io grid-formats",
        "VolumeFormat VolumeTiles GridStaging GridSeries GridPlotfile GridCgns": "user@fields 78 80 grid-formats mesh-contract",
        "VolumeStrips": f"{FIELDS} 82@probes user@fields field-io layout-limits",
        "ScientificFile ScientificFields MeshFile MeshLayout FieldBuffer": f"{FIELDS} 82@probes user@fields mesh-contract field-io grid-formats",
        "SurfelSurfaceDensity": "67 78 80 fwh-p4-r4 fwh-p4@native",
    },
    "Solver": {
        "MultiRegionDriver": "consumer callback-mpi T16",
        "RunControl": "08 10 17@state 22 75 82@control,paths,restart 83@control user@control,restart-time callback-mpi T16",
        "SingleLevelDriver": "08 10 17@state 22 75@single 82@control callback-mpi T16",
        "HierarchyStepProbe": "eb-wmles 34",
        "FixedHierarchyDriver": f"sponge-guard 10 17@state 22 {REFINEMENT} 34 75@refined 82@restart T76 callback-mpi T16",
        "MetricReduction": "composite-force 08 11 17 27 structure 31 34 78 82@probes layout-limits fwh-p5",
        "CompositeMetrics CompositeMetricsPlan CoveredCellPlan": "composite-force 17@state 27 structure 31 34 78 82@probes",
        "PhysicalStateDiagnostics PhysicalStateDiagnosticsPlan": "08 17 27 34 layout-limits fwh-p5",
        "SolverParameters": CORE + " 10 smaginput",
    },
    "Input": {
        "FilePlan": DIAGNOSTIC_FILES + " regions",
        "StagedTextFile": STAGED_TEXT,
        "InputSession": "user regions 23 81 82 83 smaginput installed T84 backend-smoke",
        "UserInput ConfigEntry": "user regions 23 81 82 83 smaginput installed T84",
        "MpiRuntime": "build consumer installed user 08 10 11 18 65 verify-state T16 backend-smoke backend-parity",
        "DeviceTelemetry": "81 74 T76 fwh-p5",
        "ResourceLog": "81 74 T76",
    },
    "LBM3D": {
        "CollectiveCallback": (
            f"08 10 11 15 17 22 {REFINEMENT} 34 T76 {RESTART} "
            "82@control 83@control user@control consumer fwh-p5 T16 callback-mpi"
        ),
        "MassReduction": f"consumer layout-limits 13 27 31 33 34 71 82 {SPHERE}",
        "PopulationMessages": f"08 11 18 21 74 81 T76 T16 {REFINEMENT} diag shear density 34 backend-parity",
        "HaloExchange HaloExchangePlan": "08 11 18 21 31 74 81 T76 T16",
        "AAWorkPlan AdvanceAA Collision Distribution Equilibrium Moments": CORE
        + " backend-parity",
        # Only present when the matching research patch is applied. Their
        # callers still carry all production obligations.
        "Transport": f"{CORE} {COARSE_FINE} {RESTART} consumer smagsamples eb-wmles hydro-study",
        "Hydro6E": f"{CORE} {OPEN_FACES} {RESTART} consumer 10 smagsamples hydro-study",
        "CellOffset": CORE + " 18 21 31 74 81 T76 T16",
        "RelaxationPolicy": f"{CORE} consumer smagsamples 61-sparse-sponge fwh-p3@les",
        "LBM3D": CORE + " 10",
        "InitialStateWriter InitializeState CaseDefinition": "08 backend-smoke 10 11 15 17 27 layout-limits",
        "GridLayout": "15 18 27 33 34 74 T76 81 T16",
        "CheckedRefinement": f"{COARSE_FINE} layout-limits",
        "FixedLevelClock": f"{COARSE_FINE} 10 75 82@restart 83@control {PROBE} eb-wmles",
        "PhysicalPopulationValidation": "08 11 14 17 22 27 34 78 82 layout-limits composite-force structure 31",
        "PhysicalPopulations": "aa 08 11 14 17 22 27 34 78 82",
        "Forcing": "aa 08 14 sponge_force_exclusion-1 24",
        "BoundaryPlan": f"{REFLECTING_FACES} {OPEN_FACES} {REFLECTION} bodies 74 T76 gather-contract",
        "ArrayCapacity": (
            f"{CORE} {COARSE_FINE} {REFLECTION} {FIELDS} {PROBE_SERIES} "
            "bodies 18 67 81 82@probes field-io fwh-p3 fwh-p4 fwh-p5"
        ),
        "DeviceTable": (
            f"{CORE} {COARSE_FINE} {REFLECTING_FACES} {OPEN_FACES} {REFLECTION} "
            "bodies 22 82@segments user@probes composite-force 78"
        ),
        "ReflectingBoundary SpecularSource": REFLECTING_FACES,
        "OddBoundaryLinks": f"{REFLECTING_FACES} {CHECKPOINT_IO}",
        "OpenBoundary": OPEN_FACES,
        "EquilibriumSponge SpongeForceMask": SPONGE,
        "PhysicsParameters": "08 14 spalding smaginput smagsamples channel installed fwh-planar fwh-p3@les",
        "Smagorinsky": "aa T71-les 08 14 smaginput smagsamples channel fwh-p3@les backend-parity",
        "EbWallParameters": "eb-wmles 17@state 75@refined user@input,walls",
        "ChannelWall Spalding WallLaw WallEdge": "13 14 spalding channel fwh-planar",
        "PopulationStepCorrection": f"08 10 31 correction {REFLECTION}",
        "PopulationReserve": "08 81",
        "MpiProfile": "74 T76",
    },
    "Refinement": {
        "CoarseFineInterface CoarseFineInterfacePlan CoarseFineExchange": f"{COARSE_FINE} 81 backend-parity",
        "CoarseFineStateAccess VolumetricTransfer": COARSE_FINE,
    },
    "IBM": {
        "CurvedWall IncidentReturn WallReturn WallStressProjection": f"eb-wmles {REFLECTION} T71-les backend-parity",
        "PressurePlan WallVelocityPlan": f"eb-wmles {REFLECTION} T71-les 74 backend-parity",
        "WallObservation": "eb-wmles 67 75@refined",
        "ReflectedLoadProbe": "eb-wmles 34 gradient-contract",
        "ReflectedStorage": f"81 34 {ROUTES} gradient-contract gather-contract",
        "ReflectedSampleIndex ReflectedExchange LocalBoxJobs MpiOffsets": REFLECTED_EXCHANGE,
        "ReflectedTargetRoutes": f"{REFLECTION} {SPHERE} 74 T76 eb-wmles backend-parity",
        "ReflectedTargetRows ReflectedTargetWriter SurfelGrid": f"{REFLECTION} {SPHERE} T76 eb-wmles backend-parity",
        "ReflectedPopulationGather PostCollisionCellSampler": f"bodies {REFLECTION} 74 T76 eb-wmles gather-contract",
        "ReflectedPopulationGpu": f"bodies {REFLECTION} 74 T76 eb-wmles gradient-contract backend-parity",
        "ReflectedTransportCorrection": f"bodies {REFLECTION} 74 T76 eb-wmles",
        "CompositeFluidVolumeCorrection": "27 31 33 34 71 81 82",
        "SurfelGpuSampler": "34 67 71 78 80 81",
    },
    "CaseIO": {
        "SurfaceSupportArchive": "67 70 78 80 fwh-p4@native",
        "RecordView": f"15 33 34 61-mixed-sponge 67 70 78 80 fwh-p4@native {RESTART}",
        "FieldArchive": f"15 19 23 24 {REFINEMENT} 62 67 70 83 75 80",
        "ArchiveSync": f"{CHECKPOINT_IO} 15 62 70 83",
        "CaseInput": f"{CHECKPOINT_IO} 15 70 83 user@boundary 81 T84 fwh-p5",
        "CasePackage CasePackagePrivate PackageManifest": PACKAGE_IO,
        "CasePackageWriter": f"{PACKAGE_IO} consumer",
        "SpongePackage SpongePackageWriter": "15 24 62 61-sparse-sponge 61-mixed-sponge 83",
        "GeneratedPackage": "preprocess-capacity regions bodies 23 33 34 58 67 69 70 71 78 80 83@manifest T76 fwh-p4@native",
        "OwnedRecordIndex": "33 34 58 67 70 71 78 80 83@manifest T76 fwh-p4@native",
        "EbPackage EbPackageWriter": "33 34 58 70 71 83@manifest T76",
        "EbBlockCodec SurfelBoxWriter SurfelPackage SurfelPackagePrivate": "33 34 58 70 71 83@manifest",
        "MemoryInputBuffer": "15 33 34 67 70 83 fwh-p4@native",
        "ArchiveDriver ArchiveIO BlockArchive Hdf5Archive Mpio": BLOCK_ARCHIVE,
        "ParallelSeries SeriesScalar": PARALLEL_SERIES,
        "Hdf5Storage": f"{BLOCK_ARCHIVE} {PARALLEL_SERIES}",
    },
    "Case": {
        # SurfaceSupport also builds geometry for the CPU package writer.
        "ArchiveCollectives": (
            f"{CHECKPOINT_IO} {FIELDS} {SURFACE_EXCHANGE} 15 33 34 62 70 83 consumer "
            "82@probes user@fields fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-p5"
        ),
        "PeerExchange": f"{REFLECTED_EXCHANGE} {SURFACE_EXCHANGE}",
        "PeerLayout": (
            f"{REFLECTED_EXCHANGE} {SURFACE_EXCHANGE} {FIELDS} layout-limits "
            "fwh-p5 17@probes 22 82@segments user@probes user@fields field-io grid-formats "
            "stl-contract 33 34 58 69 70 71 72"
        ),
        "PeerCounts": RECORD_EXCHANGE,
        "PeerPayload": f"{RECORD_EXCHANGE} {REFLECTED_EXCHANGE}",
        "GridQuery": (
            "bodies regions 15 17@probes 22 27 31 58 67 70 72 73 74 78 80 81 82@probes,segments "
            f"83 user@probes {REFLECTION} {SPHERE} {FIELDS} field-io T76 T16 fwh-p5 fwh-p3 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4"
        ),
        "SurfaceStencil": "67 70 73 78 80 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4",
        "BodyRegion": "bodies 70 71",
        "BlockCellLookup": f"bodies {REFLECTION} {SPHERE} 27 31 58 67 69 70 72 82 83@manifest T76 fwh-p4-r3",
        "OwnedBoxes": "regions 15 27 31 bodies 33 34 58 67 69 70 71 72 73 78 80 T76 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4 fwh-p5",
        "BodyLookup": "bodies 33 34 71 fwh-p4 fwh-p4-r3 fwh-p5",
        "CaseData": "15 19 23 24 27 33 34 83 user@boundary",
        "EbTransportData ReflectedTransportData SurfelData": f"58 69 70 67 {REFLECTION}",
    },
    "Preprocess": {
        "EbSubdivisions": "preprocess-capacity regions bodies 23 58 69 70 83@input",
        "CapacityLimits PreprocessCapacity": "preprocess-capacity regions bodies 23 58 70 83@input",
        "PreprocessGrid SolidCoarsening TaggedGrid": "preprocess-capacity regions 15 27 31 33 34 58 70 T76",
        "GridOwners": "bodies 33 34 58 67 69 70 71 73 72 83@manifest T76 fwh-p4-r3",
        "EbSamplePlan": "33 34 83@manifest T76 fwh-p4-r3",
        "EbGuards": "regions 15 27 31 bodies 33 34 58 67 69 70 71 73 72 T76",
        "PopulationGradientPlan": "gradient-contract bodies 33 34 58 67 69 70 71 73 72",
        "EbAudit EbGeometry EbSurface EbTransport SurfelTypes": "bodies 33 34 58 67 69 70 71 73 72",
        "DistributedRecords": "stl-contract 33 34 58 69 70 71 72",
        "DistributedSurfaceIntersection DistributedSurfaceValidation StlSurface SurfaceIntersection": "stl-contract 33 34 58 70 71 72",
        "ParallelGeometry": "33 34 58 70 71 72",
        "InitialMacroWriter PreprocessCase UniformCase preprocess": "bodies user regions 08 15 23 27 33 34 83 installed layout-limits",
        "CaseRegistry PreprocessInput": "bodies build user regions 23 83 installed",
    },
    "Model": {
        "CaseRegion": "consumer regions fwh-p5",
        "BodyForce": "08 14 sponge_force_exclusion-1",
        "BoundaryConditions BoundaryGridValidation": f"13 19 21 23 24 83@input,inlet user@boundary {SPHERE} {FAR_FIELD}",
        "LatticeShift": f"{REFLECTION} {SPHERE} 83@manifest T76",
        "D3Q19 NumericalModel": f"{CORE} {REFINEMENT} {REFLECTION} 69 70",
        "FixedLevelGeometry RefinedLevelInput": f"regions {REFINEMENT} 33 34 83",
        "RefinementBoxLimits": f"regions {COARSE_FINE} 33 83 70 fwh-p4 fwh-p5 layout-limits",
        "SpongeData SpongeLayout": SPONGE,
    },
}


# Explicit paths for scripts and shared fixtures.
SCRIPTS = {
    # Only archived study inputs bypass production jobs. Keep new drivers
    # and patches subject to the usual review of unmapped paths.
    **{
        f"Benchmarks/CurvedWMLES/{folder}/{name}": jobs
        for folder, jobs, files in (
            (
                "Collision",
                "collision-study hydro-study pressure-study",
                "c2.patch replay.py",
            ),
            (
                "Collision",
                "collision-study",
                "spectrum.py entropy.patch ports.patch paired.patch",
            ),
            (
                "Collision/Hydro",
                "hydro-study",
                "check.py waves.py boost.py boost.patch fixture.patch eq2.patch q2.patch h6e.patch",
            ),
            (
                "Pressure",
                "pressure-study",
                "bulk.py channel.py check.py holdout.py linear.py measure.py parity.py "
                "re300.py reference.py stress.py "
                "extra.patch fd.patch fixture.patch guard.patch mixed.patch mixed-storage.patch "
                "outward.patch pal.patch relative.patch spin.patch storage.patch unit.patch "
                "unit-storage.patch zou.patch "
                "gates.csv modes.csv spectrum.csv sphere.csv windows.csv "
                "selection_gates.csv selection_sphere.csv selection_spectrum.csv "
                "selection_modes.csv selection_start.csv selection_re300.csv selection_tail.csv "
                "selection_re300.png selection_layers.png",
            ),
        )
        for name in files.split()
    },
    "Tools/AcousticTunnel/test_plan.py": "p0-unit",
    "Tools/AcousticTunnel/trial.py": "p0-unit p0-run p0-report",
    "Tools/AcousticTunnel/plan.py": "p0-unit p0-run p0-report",
    "Tools/AcousticTunnel/trial.json": "p0-unit p0-run",
    "Tools/AcousticTunnel/workflow.py": "p0-unit p0-run",
    "Tools/AcousticTunnel/report.py": "p0-report",
    "Tools/AcousticTunnel/view.py": "p0-unit p0-report",
    "Tools/AcousticTunnel/verify_substeps.py": "p0-substeps",
    "Tests/Reviews/tunnel_p07_20261219/p07-replay.zip": "p0-evidence p0-run",
    **{
        f"Tests/Reviews/{folder}/{name}": "p0-evidence"
        for folder, files in (
            (
                "tunnel_p0_20261219",
                "analytic.log b.json binaries.sha256 cpu.log d.json",
            ),
            ("tunnel_p07_20261219", "b.json checks.txt d.json"),
            ("v24_4329fc5f", "b.json d.json checks.txt check_p07.py"),
        )
        for name in files.split()
    },
    "Tests/FWH/check_p4_r0.py": "fwh-p4-r0",
    "Tests/FWH/p4_r0_fixture.py": "fwh-p4-r0 fwh-p4-r4",
    "Tests/FWH/P4_R1.md": "fwh-p4 fwh-p4-r0",
    "Tests/FWH/P4_R0.md": "fwh-p4-r0",
    "Tests/FWH/P4_review.md": "fwh-p4-r0",
    "Tests/FWH/check_p4_r2.py": "fwh-p4",
    "Tests/FWH/check_p4_r4.py": "fwh-p4-r4",
    "Tests/FWH/P4_R4.md": "fwh-p4-r4",
    "Tests/FWH/P4_R4.json": "fwh-p4-r4",
    "Tests/Core/centroid_samples.sha256": "67 80",
    "Tests/IBM/centroid_reference.sha256": "67 78 80",
    "Tests/FWH/P4_R3.md": "fwh-p4-r3",
    "Tests/FWH/check_p4_r3.py": "fwh-p4-r3",
    "Tests/FWH/P4_R3.json": "fwh-p4-r3",
    "Tests/FWH/P4_R2.md": "fwh-p4",
    "Tests/FWH/check_p4_mixed.py": "fwh-p4",
    "Tests/FWH/P4.md": "fwh-p4",
    "Tests/FWH/check_p4.py": "fwh-p4 fwh-p4-r4",
    "Tests/FWH/check_p4_affine.sh": "fwh-p4",
    "Tests/FWH/P4Affine.cu": "fwh-p4",
    "Tests/FWH/P4_R5.md": "fwh-p4",
    "Tests/FWH/P4_candidate.txt": "fwh-p4",
    "Tests/FWH/check_p4_delivery.py": "fwh-p4",
    "Tools/package_fwh_p4.py": "fwh-p4",
    "Docs/FWH-P4.md": "fwh-p4",
    "Examples/FWH/Single.inputs": "fwh-p4",
    "Examples/FWH/Dual.inputs": "fwh-p4",
    "Examples/FWH/Mixed.inputs": "fwh-p4",
    "Tests/FWH/check_planar_les.py": "fwh-planar",
    "Tests/Core/T75_checkpoint.py": "75 fwh-p3@les fwh-planar",
    "Tests/FWH/check_p3.py": "fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-planar",
    "Tests/FWH/check_p3_archive.py": "fwh-p3@archive fwh-p4",
    "Tests/FWH/check_p3_r0.py": "fwh-p3@r0,r1,history",
    "Tests/FWH/check_p3_r1.py": "fwh-p3@r1",
    "Tools/incremental_build.py": "fwh-p3@geometry,r2,history",
    "Tests/FWH/check_p3_r2.py": "fwh-p3@r2",
    "Tests/FWH/P3Archive.cpp": "fwh-p3@r2",
    "Tests/FWH/P3Fault.cpp": "fwh-p3@r2",
    "Tests/FWH/P3Traffic.cpp": "fwh-p3@history",
    "Tests/FWH/check_p3_history.py": "fwh-p3@history",
    "Tests/FWH/check_p3_r3.py": "fwh-p3@r2,history",
    "Postprocess/FWH/repair.py": "fwh-p3 fwh-p4",
    "Tests/FWH/read_p3_paraview.py": "fwh-p3@archive fwh-p4",
    "Tests/FWH/P3Geometry.cpp": "fwh-p3@geometry",
    "Postprocess/FWH/motion.py": "fwh-p2d",
    "Tests/FWH/check_p2d.py": "fwh-p2d",
    "Postprocess/FWH/replay.py": "fwh-p2c fwh-p2d fwh-p3 fwh-p4 fwh-p4-r4",
    "Tests/FWH/check_p2c.py": "fwh-p2c fwh-p2d",
    "Tests/FWH/write_p2b.py": "fwh-p2b fwh-p2d",
    "Tests/FWH/check_p2b.py": "fwh-p2b",
    "Tests/FWH/read_p2b_paraview.py": "fwh-p2b fwh-p3 fwh-p4",
    "Tests/FWH/sample/fwh.h5": "fwh-p2b fwh-p2c fwh-p2d",
    "Tests/FWH/sample/fwh.xdmf": "fwh-p2b fwh-p2c fwh-p2d",
    "Tests/FWH/p2a_fixture.py": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d",
    "Tests/FWH/p2a_reference.py": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d",
    "Tests/FWH/reference/dual_rotor.json": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d",
    "Tests/FWH/reference/analytic.jsonl": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d",
    "Tests/FWH/check_p2a.py": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d",
    "Source/SurfaceSampling.md": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d fwh-p3 fwh-p4 fwh-p4-r4",
    "Docs/fwh-task.md": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d fwh-p3 fwh-p4 fwh-p4-r4",
    "Docs/fwh-acceptance.csv": "fwh-p2a fwh-p2b fwh-p2c fwh-p2d fwh-p3 fwh-p4 fwh-p4-r4",
    "Tests/Core/inputs_contract_16": "10 17 75@single correction",
    "Benchmarks/Refinement/T27_fixed_refinement.py": (
        "27 28 31 density sphere-layout-unit 61-sparse-sponge 71 fwh-p3@les "
        "fwh-planar 75 bodies fwh-p4-r4"
    ),
    "Benchmarks/Refinement/T28_four_level.py": "28 thin 29 30 bits density",
    "Benchmarks/Refinement/T29_four_level_resolution.py": "29 30 bits",
    "Benchmarks/Refinement/T30_four_level_physics.py": "30 bits long",
    "Benchmarks/Refinement/refinement_macro_compare.cpp": "30",
    "Tests/Preprocess/plane_reference.cpp": "plane-reference",
    "Benchmarks/RotatingSphere/conditions.py": "rotating-unit",
    "Benchmarks/RotatingSphere/test_conditions.py": "rotating-unit",
    "Benchmarks/TGV3D/plot_dns_re1600.py": "offline-plot",
    "Benchmarks/RefinedSphere3D/T37_re250_load_plot.py": "offline-plot",
    "Benchmarks/RefinedSphere3D/grid_preview.py": "offline-plot",
    "Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py": "T60",
    "Benchmarks/Sphere3D/T63_sponge_reflection_spectrum.py": "T64",
    "Benchmarks/Sphere3D/T64_sponge_wave_sensitivity.py": "T64",
    "Benchmarks/Sphere3D/T66_oblique_sponge_spectrum.py": "T66",
    "Benchmarks/Refinement/chen_density.py": "density",
    "Benchmarks/Refinement/chen_stress.py": "shear",
    "Benchmarks/Refinement/CF01_05_interface.py": "diag shear",
    "Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py": f"34 {SPHERE}",
    "Benchmarks/RefinedSphere3D/T35_re250_sparse.py": "33 34 61-base 61-side-symmetry sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/re250_d48_sub5_geometry_20261203.json": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T36_near_wall.py": "sphere-layout-unit eb-analysis eb-long75",
    "Benchmarks/RefinedSphere3D/side_far_field_small_layout.txt": SPHERE,
    "Benchmarks/RefinedSphere3D/sphere_shell_r5_8_layout.txt": "33 34",
    "Benchmarks/RefinedSphere3D/sphere_shell_wake_l1_l2_layout.txt": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/sphere_surface_l4_thin_layout.txt": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T38_l4_surface_shell.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T39_l4_package_support.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T42_l5_surface_shell.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T47_re100_regime.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T48_re300_periodic.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T49_re250_cross_case.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T50_near_wall_patches.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T51_reynolds_case.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/generate_domain_sensitivity_cases.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/generate_grid_sensitivity_cases.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/l0_probe_headers/D96-V25.Header": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/l0_probe_headers/D96.Header": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T56_rectangular_sphere_grid.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T52_layout_field_compare.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/sphere_layout_reference.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T41_l5_package_support.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T44_compact_support_shell.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T45_three_grid_static.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/generate_l5_sensitivity_cases.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T58_fluid_routing.py": "58 T59 71 73 75@refined fwh-p3@les fwh-planar",
    "Benchmarks/RefinedSphere3D/T61_side_far_field_sphere.py": SPHERE,
    "Benchmarks/RefinedSphere3D/block_archive.py": "78 80 81 field-replay channel 33 34 58 T59 67 70 72 75 T77 installed verify-state fwh-p4 sphere-layout-unit fwh-p3@les fwh-planar",
    "Benchmarks/RefinedSphere3D/generate_d96_box_wake.py": "72 T76",
    "Benchmarks/RefinedSphere3D/sphere_d96_box_layout.txt": "72 T76 plane-reference",
    "Benchmarks/RefinedSphere3D/sphere_rectangular_l3_layout.txt": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/sphere_rectangular_l4_layout.txt": "layout-replay",
    "Benchmarks/RefinedSphere3D/sphere_shell_wake_l1_layout.txt": "layout-replay",
    "Benchmarks/RefinedSphere3D/sphere_shell_wake_l1_l2_l3_layout.txt": "layout-replay",
    "Benchmarks/RefinedSphere3D/sphere_shell_wake_l1_l2_l3_front_layout.txt": "layout-replay",
    "Benchmarks/RefinedSphere3D/sphere_test_common.py": "33 34 58 61-base 71 sphere-layout-unit fwh-p3@les fwh-planar 75 bodies fwh-p4-r4",
    "Benchmarks/SquareDuctScaling/compare_scaling.py": "",
    "Benchmarks/SquareDuctScaling/cell_collision_20261212_n128.json": "",
    "Benchmarks/TGV3D/mpi_log.py": "T16 T76 eb-wmles field-io 34 61-sparse-sponge trace",
    "Benchmarks/SquareDuctScaling/grids.json": "T16",
    "Benchmarks/SquareDuctScaling/workstation.json": "T16 field-io",
    "Benchmarks/ChannelWMLES/A5_20261218.sha256": "smagsamples channel",
    "Benchmarks/ChannelWMLES/ChannelCase.H": "channel installed@ChannelWMLES fwh-planar",
    "Benchmarks/ChannelWMLES/ChannelInput.H": "channel installed@ChannelWMLES fwh-planar",
    "Benchmarks/ChannelWMLES/ChannelCheckpoint.H": "channel 75",
    "Benchmarks/ChannelWMLES/ChannelProfile.H": "channel",
    "Benchmarks/ChannelWMLES/ChannelFlux.H": "channel",
    "Benchmarks/TGV3D/TaylorGreenVortex.H": "08 15 27 installed@TGV3D,RefinedTGV",
    "Tests/Core/composite_force_contract.cpp": "composite-force",
    "Tests/Core/multiface_sponge_response.cpp": "build 65 multiface-response",
    "Tests/Core/inputs_edge_sponge_response": "multiface-response",
    "Tests/Core/inputs_corner_sponge_response": "multiface-response",
    "Tests/Core/inputs_six_face_sponge_response": "multiface-response",
    "Tests/Core/oblique_sponge_response.cpp": "build 65 T66",
    "Tests/IBM/population_gradient_plan.cpp": "gradient-contract",
    "Tests/IBM/reflected_population_gather.cpp": "gather-contract 33 73",
    "Tests/IBM/reflected_population_gpu.cpp": "build 33 73 gradient-contract",
    "Tests/IBM/ReflectedPopulationReference.H": "gradient-contract",
    "Tests/IBM/ReflectedPopulationReference.cpp": "gradient-contract",
    "Tests/IBM/inputs_reflected_16": "gradient-contract gather-contract",
    "Benchmarks/RefinedSphere3D/T40_re250_fixed_gates.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T53_re100_re300_fixed_gates.py": "sphere-layout-unit",
    "Benchmarks/RefinedSphere3D/T54_re100_re300_grid.py": "sphere-layout-unit",
    "Tests/Core/inputs_wall_box_16": "13",
    "Tests/Core/inputs_wall_channel_16": "13",
    "Tests/Core/inputs_wall_slab_16": "13",
    "Tests/Core/inputs_equilibrium_sponge_response": f"{EQUILIBRIUM} T64",
    "Tests/Core/inputs_far_field_response": FAR_FIELD,
    "Tests/Core/inputs_oblique_sponge_response": "65 T66",
    "Tests/Core/full_fine_reference_contract.cpp": "density",
    "Benchmarks/ChannelWMLES/PreprocessCase.cpp": "channel installed@ChannelWMLES",
    "Benchmarks/TGV3D/rank_gpu.py": (
        "08 10 11 13 14 15 17 18 19 21 22 23 24 T16 tgv-unit capacity-unit backend-smoke trace "
        "diag shear density 27 thin 28 29 30 bits long 31 33 34 sphere-layout-unit "
        f"{SPHERE} 62 67 71 T71-les 72 73 75 T76 T77 78 80 81 82 83 T84 "
        "regions installed install verify field-replay field-io bodies channel smaginput user "
        "fwh-p3 fwh-p4 fwh-p4-r0 fwh-p4-r3 fwh-p4-r4 fwh-p5 fwh-planar"
    ),
    "Benchmarks/TGV3D/T07_dns_re1600.py": "wmles tgv-unit",
    "Benchmarks/TGV3D/T08_gpu_smoke_unit.py": "tgv-unit",
    "Benchmarks/TGV3D/PreprocessCase.cpp": "08 15 27",
    # Capacity sweeps require an explicit request. T11 reads the DNS fixture.
    "Benchmarks/TGV3D/T02_capacity_gate.py": "capacity-unit",
    "Benchmarks/TGV3D/T02_capacity_unit.py": "capacity-unit",
    "Benchmarks/TGV3D/make_inputs.py": "capacity-unit",
    "Benchmarks/TGV3D/inputs_physics_64": "capacity-unit",
    "Benchmarks/TGV3D/inputs_dns_re1600_128": "11 15",
    "Benchmarks/SquareDuct/inputs_duct_32": "installed@SquareDuct",
    "Benchmarks/TGV3D/T03_single_gpu_limit.py": "capacity-unit",
    "Benchmarks/TGV3D/T09_128_bitwise.py": "11",
    "Benchmarks/TGV3D/TGVCase.H": "08 15 27 installed@TGV3D,RefinedTGV",
    "Benchmarks/TGV3D/TGVInput.H": "installed@TGV3D,RefinedTGV",
    "Benchmarks/TGV3D/compare_field_summary.py": "diag shear 21 trace T76 tgv-unit capacity-unit 08 backend-smoke 10 11 15 17 18 19 23 24 62 verify@tgv",
    "Benchmarks/TGV3D/T08_gpu_smoke.py": "tgv-unit 08 backend-smoke verify@tgv",
    "Benchmarks/TGV3D/inputs_smoke_64": "15 installed@TGV3D",
    "Benchmarks/SquareDuct/T14_square_duct.py": "14 verify@duct",
    "Benchmarks/TGV3D/T11_mpi_bitwise.py": "tgv-unit 11 13 15 19 23 24 62",
    "Benchmarks/SquareDuct/PreprocessCase.cpp": "14 74 T16",
    "Benchmarks/SquareDuct/SquareDuctCase.H": "14 74 T16 installed@SquareDuct",
    "Benchmarks/SquareDuct/SquareDuctInput.H": "14 74 T16 installed@SquareDuct",
    "Benchmarks/Sphere3D/T62_sparse_sponge.py": "62",
    "Benchmarks/Sphere3D/PreprocessCase.cpp": "24 33 34 70 83",
    "Benchmarks/Sphere3D/SphereCase.H": "33 34 83 installed@RefinedSphere3D",
    "Benchmarks/Sphere3D/SphereInput.H": "83@inlet installed@RefinedSphere3D",
    "Tests/Core/aa_double_buffer_contract.cpp": "aa",
    "Tests/Preprocess/TestCheck.H": "stl-contract 69 70",
    # Both RunDiagnostics (FIFO) and the wall contract use this fixture.
    "Tests/Core/StateStream.cpp": "11 13 15 19 23 24 27 31 34 62",
    "Tests/Core/ArchiveDigest.H": "72 verify@sphere verify-state backend-parity",
    "Tests/Core/checkpoint_rss.cpp": "T77",
    "Tests/Core/ContractInput.cpp": "build installed install 08 11 15 70 75",
    "Benchmarks/TGV3D/plane_hdf5.py": "14 17@plane 24 verify@duct",
    "Tests/Core/read_grid_formats.cpp": "grid-formats",
    "Tests/Core/read_grid_paraview.py": "grid-formats",
    "Tests/Core/grid_publish_failure.py": "grid-formats",
    "Tests/Core/grid_formats.py": "grid-formats",
    "Tests/Core/check_grid_formats.py": "grid-formats 80",
    "Tests/Core/field_io_trace.cpp": "field-io",
    "Tests/Core/field_io_benchmark.py": "field-io",
    "Tests/Core/mesh_field_contract.cpp": "mesh-contract",
    "Tests/Core/check_mesh_field.py": "mesh-contract",
    "Tests/Core/installed_fields.py": "field-replay",
    "Tests/Core/installed_cases.py": "installed",
    "Tests/PackageConsumer/VelocityObserver.H": "consumer T84",
    "Tests/PackageConsumer/VelocityObserver.cpp": "consumer T84",
    "Tests/PackageConsumer/TestObservers.H": "T84",
    "Tests/PackageConsumer/observer.cpp": "consumer",
    "Tests/Core/T13_wall_boundary.py": "tgv-unit 13",
    "Tests/Core/T19_mixed_boundary_package.py": "19 23",
    "Tests/Core/installed_delivery.sh": "installed install",
    "Tests/Core/verify_state_contract.py": "verify-state",
    "Tests/Core/user_config.py": "user",
    "Tests/Core/trace_mpi_exit.py": "34 61-sparse-sponge trace",
    "Tests/Core/mpi_exit_trace.cpp": "34 61-sparse-sponge trace",
    "Tests/Core/backend_probe.cpp": "backend-probe",
    "Tests/Core/backend_parity.py": "backend-parity",
    "Tests/Core/check_backend_probe.py": "backend-probe",
    "Tests/Core/MpiProfile.cpp": "74 T76",
    "Tests/Core/T74_mpi_profile.py": "74 T76 T77",
    "Tests/Core/T77_checkpoint_io.py": "T77 installed@RefinedTGV",
    "Tests/IBM/T67_surfel_centroid_density.py": "67 73",
    "Tests/Core/T78_xdmf.py": "78 80",
    "Tests/Core/read_xdmf_paraview.py": "78 79 80",
    "Tests/Core/read_volume_paraview.py": "79",
    "Tests/Core/read_series_paraview.py": "80",
    "Tests/Core/halo_exchange_contract.cpp": "18",
    "Tests/Core/layout_limits.cpp": "layout-limits",
    "Tests/Core/layout_limits.sh": "layout-limits",
    "Tests/Core/collective_callback_contract.cpp": "callback-mpi",
    "Tests/Core/collective_callback_contract.sh": "callback-mpi",
    "Tests/Core/lifecycle_contract.cpp": "10",
    "Tests/Core/step_correction_contract.cpp": "correction",
    "Tests/Core/final_state_contract.cpp": "17",
    "Tests/Core/wall_boundary_contract.cpp": "13",
    "Tests/Core/symmetry_mirror_contract.cpp": "21",
    "Tests/Core/refinement_sparse_gap_contract.cpp": "31",
    "Tests/Core/refinement_level_contract.cpp": "27",
    "Tests/Core/refinement_hierarchy_contract.cpp": "28 thin",
    "Tests/Core/refinement_package_contract.cpp": "33 34",
    "Tests/Core/volumetric_transfer_contract.cpp": "vol",
    "Tests/Core/interface_diagnostics.cpp": "diag sponge-guard",
    "Tests/Core/interface_stress.cpp": "shear",
    "Tests/Core/spalding_contract.cpp": "spalding",
    "Tests/Core/far_field_response.cpp": FAR_FIELD,
    "Tests/Core/sponge_force_exclusion.cpp": "sponge_force_exclusion-1",
    "Tests/Core/sparse_sponge_contract.cpp": "sparse_sponge_contract-1 sparse_sponge_contract-2 sparse_sponge_contract-4",
    "Tests/Core/equilibrium_sponge_response.cpp": f"{EQUILIBRIUM} T64",
    "Tests/Core/T84_step_observer.py": "T84 fwh-p3 fwh-p4 fwh-p4-r3 fwh-p4-r4 fwh-planar",
    "Tests/Core/smagorinsky_inputs.py": "smaginput",
    "Tests/Core/smagorinsky_contract.cpp": "smagsamples",
    "Tests/PackageConsumer/rotors.inputs": "consumer fwh-p5",
    "Tests/PackageConsumer/regions.cpp": "consumer fwh-p5",
    "Tests/PackageConsumer/kernel.cpp": "consumer",
    "Tests/PackageConsumer/fwh.cpp": "consumer",
    "Tests/Core/smagorinsky_samples.py": "smagsamples",
    "Tests/Core/channel_wmles.py": "channel",
    "Tests/Preprocess/capacity.cpp": "preprocess-capacity",
    "Tests/Preprocess/distributed_records.cpp": "stl-contract",
    "Tests/Preprocess/distributed_surface_validation.cpp": "stl-contract",
    "Tests/Preprocess/stl_shard.cpp": "stl-contract",
    "Tests/Preprocess/surface_intersection.cpp": "stl-contract",
    "Tests/Preprocess/T70_eb_package.py": "70 bodies",
    "Tests/Preprocess/archive_contract.cpp": "70",
    "Tests/Preprocess/compare_native_fields.py": "62 67 70 75 83",
    "Tests/Preprocess/compare_spatial.py": "33 34 67 70 stl-contract",
    "Tests/Preprocess/T71_eb_gpu.py": "71 T71-les",
    "Tests/Preprocess/T73_eb_reversal.py": "73",
    "Tests/Preprocess/named_bodies.py": "bodies",
    "Tests/Preprocess/refinement_regions.py": "regions",
    "Tests/Preprocess/eb_rank_profile.cpp": "72",
    "Tests/Preprocess/EbTestRuntime.H": "69 70 72",
    "Tests/Preprocess/EbCodecCheck.H": "70",
    "Tests/Preprocess/eb_package.cpp": "70 71 T71-les 72 bodies",
    "Tests/Preprocess/eb_transport.cpp": "69",
    "Tests/IBM/reflected_target_routes.cpp": ROUTES,
    "Tests/IBM/refined_surfel_contract.cpp": "34 61-sparse-sponge eb-wmles",
    "Tests/IBM/IncidentContract.H": "eb-wmles 34",
    "Tests/IBM/PlateProbe.H": "eb-wmles 34",
    "Tests/IBM/RingImpulseProbe.H": "eb-wmles 34",
    "Tests/IBM/WallStateProbe.H": "eb-wmles 34",
    "Tests/IBM/wall_channel_contract.cpp": "eb-wmles",
    "Tests/IBM/reflected_transport_distributed.cpp": "33",
    "Tools/runtime_candidate.py": "consumer installed install verify verify-state fwh-p3@r2",
    "Tools/package_runtime.sh": "installed install verify verify-state",
    "Tools/verification/CMakeLists.txt": "build installed install verify verify-state",
    "Tools/verification/compare_state.cpp": "build verify@sphere verify-state backend-parity",
    "Tools/verification/exaflow_verify.py": "install installed verify backend-parity",
    "Tools/amrex_layout.cpp": "regions sphere-layout-unit",
    "CMakeLists.txt": "build consumer checkdeps installed install verify verify-state 08 backend-probe backend-smoke backend-parity grid-formats",
    "cmake/LBM3DBackend.cmake": "build consumer checkdeps installed backend-probe backend-smoke backend-parity",
}
SCRIPTS["Tests/Core/StateStream.H"] = SCRIPTS["Tests/Core/StateStream.cpp"]

# Shared fixtures inherit the union of their direct consumers, in dependency order.
for fixture, users in {
    "Core/TestMesh.H": (
        "Core/lifecycle_contract.cpp",
        "Core/wall_boundary_contract.cpp",
        "Core/final_state_contract.cpp",
        "Core/step_correction_contract.cpp",
        "Core/equilibrium_sponge_response.cpp",
        "Core/far_field_response.cpp",
        "Core/multiface_sponge_response.cpp",
        "Core/oblique_sponge_response.cpp",
        "IBM/reflected_population_gather.cpp",
        "IBM/reflected_population_gpu.cpp",
        "IBM/reflected_target_routes.cpp",
    ),
    "Preprocess/make_l_shape_stl.py": (
        "Preprocess/T70_eb_package.py",
        "Preprocess/T71_eb_gpu.py",
        "Preprocess/T73_eb_reversal.py",
        "Preprocess/refinement_regions.py",
    ),
    "Core/RefinementPerturbation.H": (
        "Core/full_fine_reference_contract.cpp",
        "Core/refinement_hierarchy_contract.cpp",
        "Core/refinement_level_contract.cpp",
    ),
    "Core/RefinementFieldStream.H": (
        "Core/full_fine_reference_contract.cpp",
        "Core/refinement_hierarchy_contract.cpp",
        "Core/refinement_level_contract.cpp",
        "Core/refinement_sparse_gap_contract.cpp",
        "Core/interface_diagnostics.cpp",
        "IBM/refined_surfel_contract.cpp",
    ),
    "Core/ValidBoxPack.H": (
        "Core/RefinementFieldStream.H",
        "Core/StateStream.cpp",
        "IBM/reflected_target_routes.cpp",
    ),
}.items():
    SCRIPTS[f"Tests/{fixture}"] = " ".join(SCRIPTS[f"Tests/{user}"] for user in users)

PHASE_LEDGER = "Docs/Archive/DevelopmentPlans/phase-acceptance.csv"
FWH_MANIFEST = "Tests/FWH/exaflow-fwh.sha256"
INPUT_READER_FILES = {
    "Source/Input/UserInput.H",
    "Source/Input/UserInput.cpp",
    "Source/Input/FilePlan.H",
    "Source/Input/FilePlan.cpp",
    "Source/Preprocess/CaseRegistry.H",
    "Source/Preprocess/CaseRegistry.cpp",
    "Source/Preprocess/PreprocessInput.cpp",
}
ASSET_TEST = "Tests.Reviews.test_regression_assets"
ASSET_CHECKS = {
    "Benchmarks/TGV3D/T07_dns_re1600.py": "test_dns_inputs",
    "Benchmarks/TGV3D/T09_128_bitwise.py": "test_dns_inputs",
    "Benchmarks/TGV3D/reference_tgv128_bits_20261130.json": "test_dns_inputs",
    "Tests/FWH/v1/expected.json": "test_fwh_v1_reference",
    **{
        f"Benchmarks/TGV3D/inputs_dns_re1600_{grid}": "test_dns_inputs"
        for grid in (128, 256, 512)
    },
    "Docs/phase-acceptance.csv": "test_phase_ledger",
    PHASE_LEDGER: "test_phase_ledger",
    "Benchmarks/RefinedSphere3D/ACCEPTANCE.md": "test_re250_protocol",
    "Benchmarks/RefinedSphere3D/RE100_RE300_ACCEPTANCE.md": "test_re100_re300_protocol",
}

SCALING_REPORTS = {
    f"Tests/Reviews/{folder}/{grid}.json"
    for folder in ("t16_ucx_20261215", "exaflow_core_20261215", "v24_4329fc5f")
    for grid in (128, 256, 512)
}

LOCAL = {
    "Examples/ChannelWMLES/Statistics.html",
    "Tests/Core/resource_summary.py",
    "Docs/fwh-handoff.csv",
    "Tests/FWH/P2F_ranks.csv",
    "Tests/Reviews/test_plan_regression.py",
    "Benchmarks/SlidingInterface/cylinder.py",
    "Benchmarks/SlidingInterface/frame.py",
    "Benchmarks/SlidingInterface/periodic.py",
    ".clang-format",
    ".codex/agents/exaflow-architect.toml",
    ".codex/agents/exaflow-engineering.toml",
    ".codex/agents/exaflow-hpc.toml",
    ".codex/agents/exaflow-numerics.toml",
    ".codex/agents/lbm3d-stabilization.toml",
    ".codex/config.toml",
    ".editorconfig",
    ".gitattributes",
    ".gitignore",
    ".github/workflows/style.yml",
    ".pre-commit-config.yaml",
    "ruff.toml",
    "Tools/check_module_boundaries.py",
    "Tests/Reviews/test_module_boundaries.py",
    "Tools/check_style.py",
    "Tools/time_regression.py",
    "Tools/plan_regression.py",
    "Tests/Reviews/test_incremental_build.py",
    "Tools/review_case_versions.py",
    "Tools/style-requirements.txt",
    *SCALING_REPORTS,
}


# P4 ships independently. A partial acoustic checkout must fail inventory.
ACOUSTIC_RULES = {
    "Tests/FWH/check_p6_stability.py": "fwh-p6",
    "Tests/FWH/check_p6_shared.py": "fwh-p6",
    "Tests/FWH/check_p4_p6.py": "fwh-p4-p6",
    "Tests/FWH/check_p6_delivery.py": "fwh-p6-delivery",
    "Tools/package_fwh.py": "fwh-p6-delivery",
    "Tools/fwh_install.py": "fwh-p6-delivery",
    "Docs/FWH-install.md": "fwh-p6-delivery",
    "Docs/FWH.html": "fwh-p6-delivery",
    "Docs/Manual/index.html": "fwh-p6-delivery",
    FWH_MANIFEST: "fwh-p6-delivery",
    "Tests/FWH/P6_reference.zip": "fwh-p6-reference",
    "Tests/FWH/P6.md": "fwh-p6-reference",
    "Tests/FWH/check_axial.py": "fwh-p6-reference",
    "Tests/FWH/check_hanson.py": "fwh-p6-reference fwh-p6-delivery",
    "Tests/FWH/check_dual.py": "fwh-p6-reference fwh-p6-delivery",
    "Tests/FWH/check_p6.py": "fwh-p6-reference fwh-p6-delivery fwh-p6",
    "Postprocess/FWH/CMakeLists.txt": "fwh-native",
    "Postprocess/FWH/Kernels.cpp": "fwh-native",
    "Postprocess/FWH/native.py": "fwh-native fwh-p6-delivery",
    "Tests/FWH/check_native.py": "fwh-native",
    "Postprocess/FWH/rotating.py": "fwh-native fwh-p6 fwh-p6-reference fwh-p6-delivery",
    "Postprocess/FWH/job.py": "fwh-native fwh-p6 fwh-p4-p6 fwh-p6-delivery",
    "Postprocess/FWH/acoustic.py": "fwh-native fwh-p6 fwh-p4-p6 fwh-p6-reference fwh-p6-delivery",
}
ACOUSTIC_JOBS = {}
if any((ROOT / path).exists() for path in ACOUSTIC_RULES):
    ACOUSTIC_JOBS = {
        "fwh-native": (
            "按 Docs/FWH-install.md 分别构建可选 CPU 和 CUDA 程序，"
            "分别运行 python3 -B Tests/FWH/check_native.py <absolute-executable>"
        ),
        "fwh-p6": "python3 -B Tests/FWH/check_p6_stability.py && python3 -B Tests/FWH/check_p6_shared.py",
        "fwh-p6-reference": "python3 -B Tests/FWH/check_p6.py && python3 -B Tests/FWH/check_hanson.py && python3 -B Tests/FWH/check_axial.py && python3 -B Tests/FWH/check_dual.py",
        "fwh-p6-delivery": "python3 -B Tests/FWH/check_p6_delivery.py --python <isolated-python>",
        "fwh-p4-p6": "python3 -B Tests/FWH/check_p4_p6.py --preprocess <preprocess> --solver <exaflow>",
    }
    SCRIPTS.update(ACOUSTIC_RULES)
    for path in ("Postprocess/FWH/motion.py", "Tests/FWH/write_p2b.py"):
        SCRIPTS[path] += " fwh-p6 fwh-p6-reference fwh-p6-delivery fwh-native"
    SCRIPTS["Postprocess/FWH/replay.py"] += " " + " ".join(ACOUSTIC_JOBS)
    EXTRA.update(ACOUSTIC_JOBS)
    for path in (
        "Tests/FWH/check_p6_shared.py",
        "Tests/FWH/check_p6.py",
        "Tests/FWH/check_dual.py",
    ):
        SCRIPTS[path] += " fwh-native"
    SCRIPTS["Postprocess/FWH/repair.py"] += " fwh-p6-delivery"
    SCRIPTS["Postprocess/FWH/mpio.py"] = (
        " ".join(
            SCRIPTS[path]
            for path in (
                "Postprocess/FWH/replay.py",
                "Tests/FWH/check_p3.py",
                "Benchmarks/RefinedSphere3D/block_archive.py",
                "Benchmarks/TGV3D/plane_hdf5.py",
                "Tests/Preprocess/refinement_regions.py",
            )
        )
        + " 15 82 fwh-p5 p0-unit p0-report field-io mesh-contract"
    )
    for path in (
        "Source/SurfaceSampling.md",
        "Docs/fwh-task.md",
        "Docs/fwh-acceptance.csv",
    ):
        SCRIPTS[path] += " fwh-p6"
    for path in (
        "Tests/FWH/check_p4.py",
        "Tests/FWH/check_p3.py",
        "Tests/Core/T84_step_observer.py",
        "Benchmarks/TGV3D/rank_gpu.py",
    ):
        SCRIPTS[path] += " fwh-p4-p6"


# verify_state_contract.py also creates its fixtures with exaflow_fwh_pack.
SCRIPTS["Postprocess/FWH/Pack.cpp"] = (
    SCRIPTS["Postprocess/FWH/repair.py"]
    + " build verify-state"
    + (" fwh-p4-p6" if ACOUSTIC_JOBS else "")
)
SOURCE["CaseIO"]["RepairImage"] = SCRIPTS["Postprocess/FWH/Pack.cpp"]


# The full inventory and the core-only exclusions must stay in lockstep.
MODULE_JOBS = (
    "backend-parity",
    "eb-wmles",
    "T71-les",
    "fwh-p2a",
    "fwh-p2b",
    "fwh-p2c",
    "fwh-p2d",
    "fwh-planar",
    "fwh-p3",
    "fwh-p4",
    "fwh-p4-r0",
    "fwh-p4-r3",
    "fwh-p4-r4",
    "fwh-p5",
    *ACOUSTIC_JOBS,
    "p0-unit",
    "p0-report",
    "p0-run",
    "p0-substeps",
    "p0-evidence",
)


CURVED_READERS = {
    **{
        f"Benchmarks/CurvedWMLES/{name}.py": "eb-analysis"
        for name in ("near_wall", "pressure_modes", "profiles", "report", "ring_flux")
    },
    **{
        f"Benchmarks/CurvedWMLES/long75/{name}.py": "eb-long75-analysis"
        for name in ("late", "plot_results", "reduce", "summarize")
    },
}


def example_jobs(template: str, name: str) -> str | None:
    """Include scripts that read shipped inputs directly or build shared fixtures."""
    if template == "Assembly":
        jobs = "install bodies"
        if name in {"preprocess.inputs", "run.inputs", "lower.stl", "upper.stl"}:
            jobs += " fwh-p4@assembly fwh-p5@delivery"
            if name != "run.inputs":
                jobs += " fwh-p4@r2 fwh-p4-r3"
            if name == "preprocess.inputs":
                jobs += " fwh-p4-r0"
        return jobs
    if template == "UniformFlow":
        if name == "restart.inputs":
            return "install user@continuation"
        if name == "preprocess.inputs":
            return "install user@input,boundary,control,probes,probe-fault,fields,restart 81 83@single"
        return "install user@input,control,probes,probe-fault,fields,restart"
    if template == "WallComparison":
        return "install user@walls"
    if template == "SquareDuctScaling":
        return "install 74" if name == "preprocess.inputs" else "install"
    if template not in TEMPLATES:
        return None

    jobs = f"installed@{template} install"
    if (template, name) in {
        ("FixedSTL", "external.inputs"),
        ("NonconvexSTL", "body.stl"),
    }:
        jobs += " p0-unit p0-run"
    geometry = name in {"preprocess.inputs", "body.stl"}
    if template == "ChannelWMLES":
        if name in {"perturbed.inputs", "statistics.inputs", "restart.inputs"}:
            # These are read by the full installed_delivery.sh replay only.
            return "install"
        if name in {"preprocess.inputs", "run.inputs"}:
            jobs += " channel@input,restart"
        else:
            return None
    if template == "TGV3D":
        jobs += " smaginput@models,invalid,eb"
    if template == "RefinedSphere3D":
        jobs += " smaginput@sponge"
    if template == "TGV3D" and geometry:
        jobs += " 08 backend-smoke verify@tgv"
    if template == "RefinedTGV" and geometry:
        jobs += " regions 81"
    if template == "RefinedSphere3D":
        jobs += " verify@sphere"
        if geometry or name == "run.inputs":
            jobs += " fwh-p3@box"
        if geometry:
            jobs += " 81 83@input,inlet,manifest,control 78 80 fault T77 backend-parity"
    if template == "FixedSTL" and (geometry or name == "layout.txt"):
        jobs += " fwh-p4-r4"
    if template == "FixedSTL" and (geometry or name in {"layout.txt", "run.inputs"}):
        jobs += " fwh-p4@native"
        if ACOUSTIC_JOBS:
            jobs += " fwh-p4-p6"
        if name in {"preprocess.inputs", "layout.txt"}:
            jobs += " fwh-p4-r0"
    if template in {"FixedSTL", "NonconvexSTL"} and (geometry or name == "layout.txt"):
        jobs += " 70 71 73"
        if template == "FixedSTL":
            jobs += " 82"
        if template == "NonconvexSTL" and geometry:
            jobs += " regions"
    return jobs


# Only the deletion side of these exact paths is historical. A restored
# driver or fixture must go through selection again.
RETIRED_TESTS = {
    "Benchmarks/SurfaceVisibility/generate.py",
    "Benchmarks/SurfaceVisibility/bitmap_vs.py",
    "Benchmarks/SurfaceVisibility/profile_vs.py",
    "Benchmarks/SurfaceVisibility/summary_vs.py",
    "Benchmarks/TGV3D/T00_case_suite.py",
    "Benchmarks/RefinedSphere3D/l0_probe_headers/D144.Header",
    "Benchmarks/RefinedSphere3D/l0_probe_headers/D192.Header",
    "Tests/FWH/p5/check_candidate.py",
    "Tests/PackageConsumer/preprocess_cpu_package_20261206.json",
}

# Includes of Tests/Core/backend_probe.cpp on either backend, including
# transitive inline implementations. The probe does not link the solver.
PROBE_HEADERS = {
    "Source/Input/DeviceTelemetry.H",
    "Source/Model/D3Q19.H",
    *(
        f"Source/LBM3D/{name}.H"
        for name in (
            "AAWorkPlan",
            "CellOffset",
            "Collision",
            "Distribution",
            "Equilibrium",
            "EquilibriumSponge",
            "Forcing",
            "Moments",
            "SpongeForceMask",
        )
    ),
}

# --no-renames also reports the deleted side of storage moves.
RETIRED_ARCHIVES = {
    "Source/Output/ParallelSeries.H": "Source/CaseIO/ParallelSeries.H",
    "Source/CaseIO/Subfiles.H": "Source/CaseIO/Mpio.H",
    "Source/CaseIO/Subfiling.H": "Source/CaseIO/Mpio.H",
    "Postprocess/FWH/subfiles.py": "Postprocess/FWH/mpio.py",
}


def affected(path: str) -> str | None:
    """An empty selection means local checks. None means manual review."""
    if path in RETIRED_TESTS and not os.path.lexists(ROOT / path):
        return ""
    path = RETIRED_ARCHIVES.get(path, path)
    file = PurePosixPath(path)
    if (
        path.startswith("Benchmarks/ChannelWMLES/high_re_20261216/")
        and file.suffix == ".inputs"
    ):
        return "channel-re5200"
    if (
        file.parent.as_posix() == "Examples/ChannelWMLES/W22"
        and file.suffix == ".inputs"
    ):
        # Only the two Re5200 aliases are also read by installed_cases.py.
        if file.name in {"h35.inputs", "reverse.inputs"}:
            return "install installed@ChannelWMLES"
        if file.name in {"h48.inputs", "h48-run.inputs", "h35-run.inputs"}:
            return "install"
        return None
    if path.startswith("Tests/FWH/p5/") or path in (
        "Tests/FWH/P5_C1.md",
        "Tests/FWH/P5_C2.md",
        "Tests/FWH/P5_C3.md",
        "Tests/FWH/P5_C31.md",
        "Tests/FWH/P5_C4_C5.md",
        "Tests/FWH/P5_C6.md",
        "Tests/FWH/P5_candidate.sha256",
        "Docs/FWH-P5-independent.md",
        "Docs/FWH-P5-release-review.md",
        "Tests/FWH/P5_F4.md",
    ):
        return "fwh-p5"
    if file.parent.as_posix() == "Source/SlidingInterface" and file.suffix == ".H":
        transport = "pgram-flow pgram-eb-flow pgram-parallel pgram-stator"
        if file.name == "PgramGeometry.H":
            return (
                f"aa pgram-geometry pgram-eb pgram-revolution pgram-aligned {transport}"
            )
        if file.name in {
            "PgramRevolution.H",
            "PgramTransit.H",
            "PgramLayout.H",
            "PgramMotion.H",
        }:
            return f"aa pgram-revolution {transport}"
        if file.name == "PgramCollision.H":
            return f"aa pgram-aligned pgram-revolution {transport}"
        if file.name in {"PgramFlow.H", "PgramStress.H"}:
            return f"aa pgram-revolution {transport}"
        # Shared ring, axis and stress operators feed the Pgram layout.
        return f"aa si-operators pgram-revolution {transport}"
    if file.parent.as_posix() == "Tests/SlidingInterface":
        if file.name == "PgramGeometry.cpp":
            return "pgram-geometry"
        if file.name == "PgramEbReference.cpp":
            return "pgram-eb"
        if file.name in {"PgramRevolution.cpp", "PgramAllCheck.H"}:
            return "pgram-revolution"
        if file.name in {"PgramStator.cpp", "PgramStatorSlots.H"}:
            return "pgram-stator"
        if file.name == "PgramAligned.cpp":
            return "pgram-aligned"
        if file.name == "PgramPeer.H":
            return "pgram-parallel pgram-stator"
        if file.name in {"PgramParallel.cpp", "PgramCheckpoint.H"}:
            return "pgram-parallel"
        if file.name in {"PgramEbFlow.cpp", "PgramOpen.H"}:
            return "pgram-eb-flow"
        if file.name in {"PgramSweep.H", "PgramAll.H", "Pgram3D.H"}:
            return "pgram-revolution pgram-flow pgram-eb-flow"
        if file.name == "PgramPorts.H":
            return "pgram-flow pgram-eb-flow"
        if file.name == "PgramFlow.cpp":
            return "pgram-flow"
    if file.parent.as_posix() == "Benchmarks/SlidingInterface":
        if file.name == "pgram_remap.py":
            return "pgram-flow pgram-eb-flow"
        if file.name == "pgram_parallel.py":
            return "pgram-parallel"
        if file.name == "pgram_stator.py":
            return "pgram-stator"
        if file.name in {
            "pgram_eb.py",
            "pgram_open.py",
            "pgram_attribution.py",
            "pgram_consistency.py",
        }:
            return "pgram-eb-flow"
        if file.name in {
            "test_pgram.py",
            "test_pgram_acoustics.py",
            "test_pgram_parallel.py",
        }:
            return "si-operators"
        if file.name in {"pgram.py", "pgram_acoustics.py"}:
            return "pgram-flow"
        if file.name == "run.py":
            return "si-operators pgram-flow pgram-eb-flow pgram-parallel pgram-stator"
        if file.name == "sphere_fixture.py":
            return "pgram-eb-flow"
        if file.name in {"sphere_pressure.py", "qualification.py"}:
            return "si-operators pgram-flow pgram-eb-flow"
        if file.name in {
            "shear.py",
            "acoustics.py",
            "tail.py",
            "axial.py",
            "stability.py",
        }:
            return "si-operators pgram-flow"
        if file.name == "parallel.py":
            return "si-operators pgram-parallel pgram-stator"
        if (
            file.stem.removeprefix("test_")
            in {
                "acoustics",
                "pulse_reference",
                "flow_metrics",
                "ledger",
                "revolution",
                "stability",
                "refinement",
                "tail",
                "axial",
                "shear",
                "restart",
                "qualification",
                "sphere_pressure",
            }
            and file.suffix == ".py"
        ):
            return "si-operators"
    # Only known offline readers bypass production jobs. New drivers keep
    # the conservative directory defaults below.
    if path in CURVED_READERS:
        return CURVED_READERS[path]
    if file.parent.as_posix() == "Benchmarks/CurvedWMLES/long75" and file.suffix in {
        ".sh",
        ".py",
    }:
        return "eb-long75"
    if file.parent.as_posix() == "Benchmarks/CurvedWMLES" and file.suffix == ".py":
        return "eb-wmles backend-parity" if file.name == "production_check.py" else "eb-wmles"
    if path in SCRIPTS:
        jobs = SCRIPTS[path]
        if path in (
            "Benchmarks/RefinedSphere3D/block_archive.py",
            "Benchmarks/TGV3D/mpi_log.py",
            "Benchmarks/TGV3D/rank_gpu.py",
            "Tests/Core/T84_step_observer.py",
            "Tests/FWH/check_p3.py",
            "Postprocess/FWH/mpio.py",
            "Postprocess/FWH/replay.py",
        ):
            jobs += " backend-parity"
        if path in (
            "Postprocess/FWH/replay.py",
            "Postprocess/FWH/motion.py",
            "Postprocess/FWH/repair.py",
            "Tests/FWH/read_p2b_paraview.py",
            "Docs/fwh-task.md",
            "Docs/fwh-acceptance.csv",
            "Source/SurfaceSampling.md",
        ):
            jobs += " fwh-p5"
        return jobs
    if path.startswith("Benchmarks/CurvedWMLES/") and (
        file.suffix in {".json", ".png", ".csv", ".md"} or file.name == "matched48.txt"
    ):
        return ""
    if (
        path in LOCAL
        or path in ASSET_CHECKS
        or path in wmles_regression.REPORTS
        or file.suffix in {".md", ".rst"}
    ):
        return ""
    if path in wmles_regression.SCRIPTS:
        return "wmles"
    if (
        path.startswith("Source/")
        and len(file.parts) == 3
        and file.suffix in {".cpp", ".H"}
    ):
        for names, jobs in SOURCE.get(file.parts[1], {}).items():
            if file.stem in names.split():
                if path in {
                    "Source/CaseIO/Mpio.H",
                    "Source/CaseIO/ArchiveIO.H",
                    "Source/CaseIO/ArchiveDriver.H",
                    "Source/CaseIO/BlockArchive.cpp",
                }:
                    for consumer in (
                        "Tools/verification/compare_state.cpp",
                        "Postprocess/FWH/Pack.cpp",
                        "Source/CaseIO/ParallelSeries.H",
                    ):
                        selected = affected(consumer)
                        if selected is None:
                            return None
                        jobs += " " + selected
                if file.stem in {
                    "SurfaceData",
                    "SurfacePlan",
                    "CasePackage",
                    "RunDiagnostics",
                    "StepObserver",
                    "MultiRegionDriver",
                    "SurfaceSeries",
                    "StagedTextFile",
                    "OutputMask",
                    "SurfelSampler",
                    "SurfaceSupport",
                    "SurfaceStencil",
                    "CentroidFit",
                    "CentroidBudget",
                    "SolidSurface",
                    "SurfaceExchange",
                    "PeerExchange",
                }:
                    jobs += " fwh-p5"
                return jobs
    if path.startswith(("Benchmarks/", "Tests/")):
        if file.match("Benchmarks/RefinedSphere3D/test_*.py"):
            return "sphere-layout-unit"
        if file.match("test_*.py") or file.match("T*_unit.py"):
            return ""
        match = re.fullmatch(r"T(\d\d)_.+\.py", file.name)
        if match:
            number = match[1]
            if number in JOBS:
                return number
            if "T" + number in EXTRA:
                return "T" + number
    if path.startswith(("cmake/", "Tests/PackageConsumer/")):
        return "build consumer checkdeps installed"
    if path.startswith("Tools/verification/"):
        return "install installed verify"
    if path in {"Examples/Units.html", "Examples/RunReport.html"}:
        return "install"
    if path.startswith("Examples/") and len(file.parts) == 3:
        return example_jobs(file.parts[1], file.name)
    return None


def file_digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def check_jobs(group: str, entries: dict) -> None:
    if not isinstance(entries, dict):
        raise ValueError(f"{group} 需要测试编号和依据")
    for job, reason in entries.items():
        if job not in JOBS and job not in EXTRA:
            raise ValueError(f"未登记的测试 {job}")
        if group == "reuse":
            if not isinstance(reason, dict) or set(reason) != {
                "log",
                "sha256",
                "basis",
            }:
                raise ValueError(f"复用 {job} 须给出 log、sha256、basis")
            if not all(isinstance(v, str) and v.strip() for v in reason.values()):
                raise ValueError(f"复用 {job} 缺少证据或依据")
        elif not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{group} 缺少 {job} 的依据")


def batch_plan(changes: list[str], review: dict) -> dict:
    """Annotate the entire diff. Item membership never filters the test plan."""
    batch = review["batch"]
    fields = {"items", "independent", "recheck", "confirmed"}
    if not isinstance(batch, dict) or batch.keys() - fields:
        raise ValueError("batch 只接受 items、independent、recheck 和 confirmed")
    items = batch.get("items")
    if not isinstance(items, dict) or not items:
        raise ValueError("batch.items 需要分项编号及改动路径")
    covered = set()
    for name, paths in items.items():
        if not name.strip() or not isinstance(paths, list) or not paths:
            raise ValueError("每项需要编号和非空路径列表")
        for path in paths:
            if not isinstance(path, str) or relative_path(path) != path:
                raise ValueError(f"分项 {name} 需要规范的仓库相对路径")
            covered.add(path)
    if mismatch := covered.symmetric_difference(changes):
        raise ValueError("批次与完整差异不符，核对 " + "、".join(sorted(mismatch)))

    independent = batch.get("independent", {})
    if not isinstance(independent, dict) or independent.keys() - items.keys():
        raise ValueError("independent 须按已有分项列出独立检查")
    for name, jobs in independent.items():
        check_jobs("独立检查", jobs)
        if not jobs:
            raise ValueError(f"分项 {name} 缺少独立检查")
    recheck = batch.get("recheck", {})
    confirmed = batch.get("confirmed", {})
    check_jobs("recheck", recheck)
    check_jobs("confirmed", confirmed)
    isolate = sorted(confirmed.keys() | review.get("failed", {}).keys())
    if set(isolate).intersection(recheck):
        raise ValueError("同一任务不能同时要求交错复测和立即拆查")

    # Keep dependent changes in one item. Split only after a failure or
    # confirmed regression, without assuming either half must reproduce it.
    split = []
    if isolate and len(items) > 1:
        names = list(items)
        middle = len(names) // 2
        split = [names[:middle], names[middle:]]
    return {
        "items": items,
        "independent": independent,
        "recheck": recheck,
        "confirmed": confirmed,
        "isolate": isolate,
        "split": split,
    }


def read_review(path: Path, manifest: Path | None) -> dict:
    """Read the architect's decisions. No instruction can subtract a mapped job."""

    def unique(pairs):
        fields = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"选测记录重复 {key}")
            fields[key] = value
        return fields

    review = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    groups = {"require", "failed", "pending", "reuse"}
    allowed = groups | {"manifest_sha256", "batch"}
    if not isinstance(review, dict) or review.keys() - allowed:
        raise ValueError("选测记录只接受 " + "、".join(sorted(allowed)))
    for group in groups:
        check_jobs(group, review.get(group, {}))
    if review.get("reuse") or "manifest_sha256" in review:
        if manifest is None or review.get("manifest_sha256") != file_digest(manifest):
            raise ValueError("复用记录须绑定本次 --manifest 的 SHA-256")
    for job, proof in list(review.get("reuse", {}).items()):
        log = path.parent / relative_path(proof["log"])
        if (
            not log.is_file()
            or not log.stat().st_size
            or file_digest(log) != proof["sha256"]
        ):
            del review["reuse"][job]
            review.setdefault("require", {}).setdefault(job, "复用日志缺失或摘要不符")
    return review


def select_assets(
    result: dict, changes: list[str], required: dict, pending: dict
) -> None:
    """Combine cheap input checks with any independent producer or delivery jobs."""
    tests = {}
    for path in changes:
        if method := ASSET_CHECKS.get(path):
            tests.setdefault(method, []).append(path)
    release = result["profile"] == "release" and not result["core_only"]
    if ACOUSTIC_JOBS and (release or changes):
        try:
            members = read_checksums(ROOT / FWH_MANIFEST)
        except (OSError, ValueError) as exc:
            pending[f"path:{FWH_MANIFEST}"] = str(exc)
        else:
            touched = sorted(set(changes).intersection({FWH_MANIFEST, *members}))
            if touched or release:
                tests["test_fwh_manifest"] = touched or [FWH_MANIFEST]
    command = f"local:python3 -B -m unittest {ASSET_TEST}"
    source = "Tests/Reviews/test_regression_assets.py"
    if (tests or source in changes) and not (ROOT / source).is_file():
        pending[f"path:{source}"] = "核对已删除单测的替代覆盖"
        return
    if source in changes:
        required[command] = sorted({source}.union(*tests.values()))
    else:
        for method, paths in tests.items():
            required[f"{command}.RegressionAssets.{method}"] = paths


def selection(result: dict, review: dict, changes: list[str]) -> dict:
    """Classify obligations, never execution outcomes."""
    scheduled = result["jobs"] | result["additional"]
    pending = review.get("pending", {}).copy()
    # unittest discovery alone succeeds with zero tests when its pattern misses.
    for job, driver in SINGLE_FILE_UNITS.items():
        if job in scheduled and not (ROOT / driver).is_file():
            pending.setdefault(job, f"缺少 {driver}，核对替代覆盖")
    for path in result["unmapped"]:
        pending[f"path:{path}"] = "影响范围未知，补查调用方和依赖"
    for job in result["excluded"]:
        pending[job] = "核心专项范围以外，另验"
    # A native channel task can already have build targets before model expansion.
    if "wmles" in pending:
        for path in result["additional"].get("wmles", []):
            for job in wmles_regression.jobs_for(path):
                if job in scheduled:
                    pending.setdefault(job, pending["wmles"])
    # Prerequisites are inserted before consumers by plan.add.
    for job in scheduled:
        blocked = [p for p in NEEDS.get(job, "").split() if p in pending]
        if job == "pv":
            blocked.extend(p for p in ("67", "78", "79", "80") if p in pending)
        if blocked:
            pending.setdefault(job, "等待前置任务 " + " ".join(blocked))
    required = {job: why for job, why in scheduled.items() if job not in pending}
    select_assets(result, changes, required, pending)
    rank_gpu = "Benchmarks/TGV3D/rank_gpu.py"
    mpi_log = "Benchmarks/TGV3D/mpi_log.py"
    unit_sources = {
        "checkpoint_io": (
            "Tests/Core/T77_checkpoint_io.py",
            "Tests/Core/resource_summary.py",
        ),
        "compare_scaling": (
            rank_gpu,
            mpi_log,
            "Benchmarks/SquareDuctScaling/compare_scaling.py",
            "Benchmarks/SquareDuctScaling/cell_collision_20261212_n128.json",
            "Benchmarks/SquareDuctScaling/T16_square_duct_scaling.py",
            "Benchmarks/SquareDuctScaling/workstation.json",
            "Benchmarks/SquareDuctScaling/grids.json",
            *SCALING_REPORTS,
        ),
        "d96_mapping": ("Tests/Core/T76_d96_mapping.py", mpi_log),
        "duct_log": ("Benchmarks/SquareDuct/T14_square_duct.py", rank_gpu),
        "eb_scale": (
            "Tests/Preprocess/T72_eb_scale.py",
            "Tests/Core/T76_d96_mapping.py",
        ),
        "field_io": ("Tests/Core/field_io_benchmark.py", mpi_log),
        "incremental_build": ("Tools/incremental_build.py",),
        "installed_verify": ("Tools/verification/exaflow_verify.py",),
        "module_boundaries": ("Tools/check_module_boundaries.py",),
        "mpi_exit": ("Tests/Core/trace_mpi_exit.py", mpi_log),
        "mpi_profile": ("Tests/Core/T74_mpi_profile.py",),
        "package_targets": ("Tests/Core/T83_package_contract.py",),
        "plan_regression": ("Tools/plan_regression.py", *RETIRED_TESTS),
        "population_budget": ("Tests/Core/T81_population_budget.py",),
        "review_case_versions": ("Tools/review_case_versions.py",),
        "runtime_candidate": ("Tools/runtime_candidate.py",),
        "staged_text_file": ("Source/Input/StagedTextFile.H",),
        "time_regression": ("Tools/time_regression.py",),
        "targeted_cases": (
            "Tests/Core/T10_lifecycle_contract.py",
            "Tests/Core/T82_probe_checkpoint.py",
            "Tests/Core/T75_checkpoint.py",
            "Benchmarks/Refinement/T28_four_level.py",
        ),
        "user_config": ("Tests/Core/user_config.py",),
        "user_input": INPUT_READER_FILES,
        "wmles_targets": (mpi_log,),
    }
    unit_paths = set()
    refinement = [
        path
        for path in changes
        if path == rank_gpu or Path(path).match("Benchmarks/Refinement/*.py")
    ]
    if refinement:
        check = (
            "python3 -B -m unittest discover -s Benchmarks/Refinement -p 'test_*.py'"
        )
        required[f"local:{check}"] = refinement
        unit_paths.update(refinement)
    units = {
        f"Tests/Reviews/test_{name}.py": paths for name, paths in unit_sources.items()
    }
    units["Tests/Preprocess/test_compare_spatial.py"] = (
        "Tests/Preprocess/compare_spatial.py",
    )
    for path in result["local_only"]:
        if (
            re.fullmatch(r"Tests/(IBM|Preprocess|Reviews)/test_\w+\.py", path, re.ASCII)
            and path != "Tests/Reviews/test_regression_assets.py"
        ):
            units.setdefault(path, ())
    for test, paths in units.items():
        sources = {test, *paths}.intersection(changes)
        if sources:
            unit_paths.update(sources)
            if not (ROOT / test).is_file():
                pending[f"path:{test}"] = "核对已删除单测的替代覆盖"
                continue
            module = test[:-3].replace("/", ".")
            required[f"local:python3 -B -m unittest {module}"] = sorted(sources)
    for path in result["local_only"]:
        if (
            path in unit_paths
            or path in ASSET_CHECKS
            or path == "Tests/Reviews/test_regression_assets.py"
        ):
            continue
        if path == "Tools/check_style.py":
            check = "python3 -B Tools/check_style.py"
        elif path == "Examples/ChannelWMLES/Statistics.html":
            check = "核对安装路径和 RunReport 链接，用已有通道日志离线复核窗口、合并及 JSON 导出"
        elif path.startswith(".codex/"):
            check = "核对 TOML、角色授权与交接"
        elif path.endswith((".md", ".rst")):
            check = DOC_CHECK
        else:
            check = "本地检查"
        required.setdefault(f"local:{check}", []).append(path)
    omitted = {}
    for job, provider in result["covered"].items():
        if provider in pending:
            pending[job] = f"等待覆盖该项的 {provider}"
        else:
            omitted[job] = f"由 {provider} 同一矩阵覆盖"
    for job in result["deferred"]:
        omitted[job] = "阶段验收或长程风险时另验"
    reuse = {
        job: evidence
        for job, evidence in review.get("reuse", {}).items()
        if job not in scheduled and job not in omitted and job not in pending
    }
    if result["profile"] == "quick" and not result["unmapped"]:
        for job in [*JOBS, *EXTRA]:
            if job not in scheduled and job not in pending and job not in reuse:
                omitted.setdefault(job, "未命中变更、依赖或补测要求")
    return dict(required=required, reuse=reuse, omitted=omitted, pending=pending)


def plan(
    paths: list[str],
    full: bool = False,
    *,
    tier: str | None = None,
    core_only: bool = False,
    review: dict | None = None,
) -> dict:
    if tier is None:
        tier = "T4" if full else "T1"
    if tier not in TIERS or (full and tier != "T4"):
        raise ValueError("定版清单仅适用 T4，差异选测使用 T0 至 T3")
    full = tier == "T4"
    extended = tier in {"T3", "T4"}
    if review is not None and (full or core_only):
        raise ValueError("选测记录仅适用于不限制模块的快速回归")
    review = review or {}
    reasons: dict[str, list[str]] = {}
    targets: dict[str, set[str]] = {}
    local, unknown = [], []

    def add(request: str, reason: str) -> None:
        job, _, subset = request.partition("@")
        if job not in JOBS and job not in EXTRA:
            raise ValueError(f"未登记的测试 {job}")
        if not subset:
            targets.pop(job, None)
        elif job not in reasons or job in targets:
            targets.setdefault(job, set()).update(subset.split(","))
        if job not in reasons:
            for prerequisite in NEEDS.get(job, "").split():
                add(prerequisite, f"{job} 的前置任务")
            reasons[job] = []
        if reason not in reasons[job]:
            reasons[job].append(reason)

    if full:
        for job in JOBS + [
            "T16",
            "T59",
            "T76",
            "T77",
            "T84",
            "correction",
            "install",
            "verify",
            "verify-state",
            "build",
            "probe-fault",
            "sponge-guard",
            "composite-force",
            "gradient-contract",
            "gather-contract",
            "stl-contract",
            "preprocess-capacity",
            "mesh-contract",
            "field-io",
            "grid-formats",
            "field-replay",
            "sphere-layout-unit",
            "tgv-unit",
            "capacity-unit",
            "plane-reference",
            "backend-probe",
            "backend-smoke",
            "bodies",
            "layout-limits",
            "callback-mpi",
            *MODULE_JOBS,
        ]:
            add(job, "完整清单")
    changes = sorted(set(paths))
    headers = [
        name
        for name in changes
        if name.startswith("Source/") and PurePosixPath(name).suffix in HEADER_SUFFIXES
    ]
    if headers:
        # A header can be public on just one backend. Reuse the installation
        # manifests without masking a missing feature-specific selection.
        backends, findings = installed_header_sets(ROOT)
        if findings:
            raise ValueError("; ".join(findings))
        for header in headers:
            if header in PROBE_HEADERS:
                add("backend-probe", header)
            if any(ROOT / header in files for files in backends):
                add("consumer", header)
    for path in changes:
        if path in wmles_regression.EXTRA:
            add("wmles", path)
        # A shared executable may also be requested by a narrower template.
        # Merge model coverage before selecting its arguments and build targets.
        for job in wmles_regression.jobs_for(path):
            if job in JOBS:
                add(job, path)
        selected = affected(path)
        if selected is None:
            unknown.append(path)
        elif not selected:
            local.append(path)
        else:
            for job in selected.split():
                add(job, path)
    # Force complete jobs even when paths only requested a subset or disappeared.
    forced = set()

    def require(jobs: dict, label: str) -> None:
        for job, reason in jobs.items():
            forced.add(job)
            add(job, f"{label} · {reason}")

    require(review.get("failed", {}), "未结失败")
    require(review.get("require", {}), "影响补测")
    require(review.get("pending", {}), "待验证")
    batch = batch_plan(changes, review) if "batch" in review else None
    if batch:
        for name, jobs in batch["independent"].items():
            require(jobs, f"分项独立验证 {name}")
        require(batch["recheck"], "交错复测")
        require(batch["confirmed"], "确认退化，拆查")
    if unknown:
        for job in review.get("reuse", {}):
            forced.add(job)
            add(job, "存在未映射变更，不能复用")

    # A changed producer invalidates old evidence for its downstream readers.
    def affected_input(job):
        return any(
            p in reasons or affected_input(p) for p in NEEDS.get(job, "").split()
        )

    for job in review.get("reuse", {}):
        if job not in reasons and affected_input(job):
            forced.add(job)
            add(job, "前置任务需重验，不能复用")
    # The legacy restart target already covers both halves and their fixture.
    if "restart" in targets.get("82", ()):
        targets["82"].difference_update({"probes", "segments", "restart-paths"})
    elif "segments" in targets.get("82", ()):
        targets["82"].discard("probes")
    if "restart" in targets.get("user", ()):
        targets["user"].difference_update({"restart-time", "continuation"})
    covered = {}
    if "structure" in reasons and "28" in reasons and "structure" not in forced:
        covered["structure"] = "28"
        for cause in reasons.pop("structure"):
            add("28", f"含结构检查，{cause}")
    for job in ("67", "78", "79", "80"):
        if job in reasons:
            add("pv", f"{job} 的输出实读")
    excluded = []
    if core_only:
        # Keep module-specific tests visible without scheduling them on the core branch.
        for job in FAMILIES["湍流与壁面模型"].split() + [
            "wmles",
            "eb-long75",
            "eb-analysis",
            "eb-long75-analysis",
            "channel-re5200",
            *MODULE_JOBS,
        ]:
            if job in reasons:
                excluded.append(job)
                del reasons[job]
        if "install" in reasons and all(
            path.startswith("Examples/ChannelWMLES/") for path in reasons["install"]
        ):
            excluded.append("install")
            del reasons["install"]
        if "installed" in reasons:
            templates = targets.get("installed", TEMPLATES)
            if "ChannelWMLES" in templates:
                excluded.append("installed@ChannelWMLES")
                targets["installed"] = templates - {"ChannelWMLES"}
                if not targets["installed"]:
                    del reasons["installed"]
                    del targets["installed"]
    commands = {}
    if "backend-smoke" in reasons and (tier != "T1" or "backend-smoke" in forced):
        commands["backend-smoke"] = backend_smoke_command(quick=False)
        if "backend-smoke" in review.get("failed", {}):
            # Steps 10/11 do not reproduce a failure at 2/3.
            commands["backend-smoke"] = (
                backend_smoke_command(quick=True, suffix="-quick")
                + " && "
                + commands["backend-smoke"]
            )
    # A rounding mismatch can reach the wall well after the handover check.
    if "backend-parity" in reasons and (
        extended
        or "backend-parity" in forced
        or set(changes).intersection(
            {
                "Source/LBM3D/AdvanceAA.cpp",
                "Source/LBM3D/Collision.H",
                "Source/LBM3D/Equilibrium.H",
                "Source/LBM3D/Smagorinsky.H",
                "Source/IBM/PressurePlan.H",
                "Source/IBM/PressurePlan.cpp",
                "Source/IBM/ReflectedPopulationGpu.cpp",
                "Source/IBM/WallReturn.cpp",
                "Source/IBM/WallStressProjection.H",
                "Tests/Core/backend_parity.py",
            }
        )
    ):
        commands["backend-parity"] = (
            EXTRA["backend-parity"] + " && " + backend_parity_command(continuous=True)
        )
    p4 = targets.pop("fwh-p4", None)
    if p4 and "fwh-p4" in reasons and not (full or unknown):
        if not p4 <= {"native", "assembly", "r2"}:
            raise ValueError(f"未知 P4 子任务 {p4}")
        # The three-case STL run already includes the native FixedSTL check.
        steps = [P4_STL, P4_MIXED] if "assembly" in p4 else [P4_NATIVE]
        if "r2" in p4:
            steps.append(P4_R2)
        commands["fwh-p4"] = " && ".join(steps)
    p5 = targets.pop("fwh-p5", None)
    if p5 and "fwh-p5" in reasons and not (full or unknown):
        if p5 != {"delivery"}:
            raise ValueError(f"未知 P5 子任务 {p5}")
        commands["fwh-p5"] = P5_DELIVERY
    selected = targets.pop("fwh-p3", None)
    if "fwh-p3" in reasons:
        if full or unknown:
            commands["fwh-p3"] = EXTRA["fwh-p3"]
        else:
            selected = set(P3_COMMANDS) if selected is None else selected
            steps = []
            if "r0" in selected:
                # Both combined R0 commands run the full box, including LES.
                selected.difference_update(("les", "box"))
            elif "box" in selected:
                selected.difference_update(("les", "box", "geometry"))
                steps.append(P3_BOX)
            if "geometry" in selected:
                selected.remove("geometry")
                if "r0" not in selected:
                    steps.append(
                        "python3 Tools/incremental_build.py <cpu-build> lbm3d_p3_geometry"
                        " && <cpu-build>/lbm3d_p3_geometry"
                    )
            if not selected <= P3_COMMANDS.keys():
                raise ValueError(f"未知 P3 子任务 {selected}")
            if {"r0", "r1"} <= selected:
                steps.append(P3_COMMANDS["r1"] + " --with-p3-r0")
                selected.difference_update(("r0", "r1"))
            steps.extend(cmd for name, cmd in P3_COMMANDS.items() if name in selected)
            commands["fwh-p3"] = " && ".join(steps)
    for job in ("smaginput", "channel"):
        if full or unknown or job not in reasons:
            targets.pop(job, None)
    arguments = {
        job: [arg for target in sorted(names) for arg in ("--only", target)]
        for job, names in targets.items()
        if job != "verify"
    }
    # The installed CLI accepts one --case. Mixed changes use its default
    # standard set; template isolation alone never runs the verifier.
    if len(targets.get("verify", ())) == 1:
        arguments["verify"] = ["--case", next(iter(targets["verify"]))]
    if core_only and "aa" in reasons:
        arguments["aa"] = ["test.core_only=1"]
        excluded.append("aa@smagorinsky")
    if core_only and "75" in reasons:
        arguments.setdefault("75", []).append("--core-only")
        excluded.append("75@smagorinsky")
    if core_only and "install" in reasons:
        arguments["install"] = ["--core-only"]
        excluded.append("install@ChannelWMLES")
    deferred = {}
    if "24" in reasons and (extended or "24" in forced):
        arguments["24"] = ["--release"]
    # Longer runs have different terminal steps, restart points and cases.
    short_windows = {"08": ["--quick"], "T84": ["--quick"], "24": []}
    if tier == "T1":
        for job, flags in short_windows.items():
            if flags and job in reasons and job not in forced:
                arguments[job] = flags
    if not extended and "long" in reasons and "long" not in forced:
        deferred["long"] = reasons.pop("long")
    result = {
        "tier": tier,
        "profile": "release" if full else "quick",
        "deferred": deferred,
        "mode": "inventory" if full else "affected",
        "core_only": core_only,
        "excluded": excluded,
        "sphere_max_d": 96,
        "local_only": local,
        "unmapped": unknown,
        "covered": covered,
        "arguments": arguments,
        "additional_commands": commands,
        "jobs": {job: why for job, why in reasons.items() if job in JOBS},
        "additional": {job: why for job, why in reasons.items() if job in EXTRA},
    }
    if batch:
        result["batch"] = batch
    result["selection"] = selection(result, review, changes)
    if failed := review.get("failed"):
        result["replay_arguments"] = {
            job: flags
            for job, flags in short_windows.items()
            if job in failed and job in result["selection"]["required"]
        }
    if tier == "T0" and (
        review
        or deferred
        or result["selection"]["pending"]
        or result["selection"]["required"].keys() - {f"local:{DOC_CHECK}"}
    ):
        raise ValueError("T0 仅适用于无执行义务的说明变更，请按实际风险选 T1 或更高等级")
    return result


def git(root: Path, *args: str) -> list[str]:
    result = subprocess.run(
        ["git", *args], cwd=root, stdout=subprocess.PIPE, check=True
    ).stdout
    return [os.fsdecode(value) for value in result.split(b"\0") if value]


def changed_paths(root: Path, base: str) -> list[str]:
    revision = git(
        root, "rev-parse", "--verify", "--end-of-options", base + "^{commit}"
    )[0].strip()
    # Include both sides of renames and files changed after staging.
    paths = git(root, "diff", "--no-renames", "--name-only", "-z", revision, "--")
    return paths + git(root, "ls-files", "-z", "--others", "--exclude-standard")


def relative_path(value: str) -> str:
    path = PurePosixPath(value)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"需要仓库相对路径 {value!r}")
    return str(path)


def read_checksums(manifest: Path) -> dict[str, str]:
    previous = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-fA-F]{64})  (.+)", line)
        if not match:
            raise ValueError(f"无效 SHA-256 清单行 {line!r}")
        path = relative_path(match[2])
        if path in previous:
            raise ValueError(f"清单路径重复 {path}")
        previous[path] = match[1].lower()
    if not previous:
        raise ValueError("SHA-256 清单为空")
    return previous


def manifest_changes(root: Path, manifest: Path) -> list[str]:
    root = root.resolve()
    previous = read_checksums(manifest)
    changed = []
    for name in set(
        git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    ):
        file = root / name
        digest = previous.pop(name, None)
        if digest is None and not file.exists() and not file.is_symlink():
            continue
        if digest is None or file.resolve() != file or not file.is_file():
            changed.append(name)
            continue
        if file_digest(file) != digest:
            changed.append(name)
    return sorted(set(changed).union(previous))


# Build only the entry points for the requested quick-test batch. CMake owns
# transitive static libraries, object dependencies and device linking.
_RUNTIME = {"CPU": "exaflow_preprocess", "GPU": "exaflow"}
_FIELD_FIFO = {"CPU": "lbm3d_preprocess_contract", "TEST": "lbm3d_solver_contract"}
_CONTRACT = {"CPU": "lbm3d_preprocess_contract", "GPU": "lbm3d_solver_contract"}
_EB = {"CPU": "lbm3d_preprocess_contract lbm3d_eb_package_contract"}
_EB_GPU = {**_EB, "TEST": "lbm3d_refined_surfel_contract lbm3d_solver_contract"}
_EXTERNAL = {
    "pv": "pvpython",
    "79": "numpy h5py pvpython",
    "T77": "mpicxx",
    "backend-parity": "numpy h5py",
}
_BUILD_TARGETS = {
    "08": _RUNTIME,
    "11": {**_FIELD_FIFO, "CPU_TEST": "lbm3d_solver_contract"},
    "backend-probe": {"CPU": "lbm3d_backend_probe", "GPU": "lbm3d_backend_probe"},
    "backend-smoke": {**_RUNTIME, "CPU_SOLVER": "exaflow"},
    "backend-parity": {
        **_RUNTIME,
        "CPU_SOLVER": "exaflow",
        "TEST": "lbm3d_compare_state",
    },
    "aa": {"GPU": "lbm3d_aa_double_buffer_contract"},
    "10": {"GPU": "lbm3d_lifecycle_contract"},
    "13": {"GPU": "lbm3d_wall_boundary_contract"},
    "14": _RUNTIME,
    "15": _FIELD_FIFO,
    "17": {"GPU": "lbm3d_final_state_contract"},
    "18": {"GPU": "lbm3d_halo_exchange_contract"},
    "21": {"GPU": "lbm3d_symmetry_mirror_contract"},
    "22": _CONTRACT,
    "23": _FIELD_FIFO,
    "33": {
        **_CONTRACT,
        "GPU": "lbm3d_solver_contract lbm3d_refinement_package_contract lbm3d_reflected_transport_distributed_contract",
    },
    "34": {"TEST": "lbm3d_refined_surfel_contract"},
    "67": _CONTRACT,
    "69": {"CPU": "lbm3d_eb_transport_contract"},
    "70": _EB,
    "71": _EB_GPU,
    "T71-les": _EB_GPU,
    "73": _CONTRACT,
    "bodies": {**_RUNTIME, "CPU": "exaflow_preprocess lbm3d_eb_package_contract"},
    "gather-contract": {"GPU": "lbm3d_reflected_population_gather_contract"},
    **{
        key: {"GPU": "lbm3d_reflected_target_routes_contract"} for key in ROUTES.split()
    },
    "75": _CONTRACT,
    "sponge-guard": {"TEST": "lbm3d_interface_diagnostics"},
    "composite-force": {"GPU": "lbm3d_composite_force_contract"},
    "T77": {"GPU": "lbm3d_solver_contract"},
    "78write": _CONTRACT,
    "78": {"GPU": "exaflow"},
    "79": {},
    "80": {"GPU": "exaflow"},
    "pv": {},
    "62": _FIELD_FIFO,
    "channel": _RUNTIME,
    "82": _RUNTIME,
    "83": _RUNTIME,
    "smaginput": {"CPU": "exaflow_preprocess", "GPU": "lbm3d_solver_contract"},
    "user": _RUNTIME,
    "probe-fault": _RUNTIME,
    "T84": {**_RUNTIME, "TEST": "exaflow"},
    "correction": {"GPU": "lbm3d_step_correction_contract"},
    "grid-formats": {"CPU": "read_grid_formats", "GPU": "exaflow"},
    "mesh-contract": {"CPU": "lbm3d_mesh_field_contract"},
    "tgv-unit": {},
    "capacity-unit": {},
    "rotating-unit": {},
    "plane-reference": {"CPU": "lbm3d_plane_reference"},
    "pgram-geometry": {"CPU": "lbm3d_pgram_geometry"},
    "pgram-eb": {"CPU": "lbm3d_pgram_eb_reference"},
    "pgram-revolution": {"CPU": "lbm3d_pgram_revolution"},
    "pgram-stator": {"GPU": "lbm3d_pgram_stator"},
    "pgram-aligned": {"GPU": "lbm3d_pgram_aligned"},
    "pgram-eb-flow": {"GPU": "lbm3d_pgram_eb_flow"},
    "pgram-parallel": {"GPU": "lbm3d_pgram_parallel"},
    "pgram-flow": {"GPU": "lbm3d_pgram_flow"},
    "si-operators": {},
}


def build_batch(result: dict, requested: list[str]) -> dict:
    """Project a quick plan onto CMake targets, preserving all test obligations."""
    if result["profile"] != "quick" or result["unmapped"]:
        raise ValueError("仅为变更范围已明确的快速回归生成构建目标")
    jobs = set(result["jobs"]) | set(result["additional"])
    batch = set(requested) if requested else jobs.copy()
    if outside := batch - jobs:
        raise ValueError("当前计划未选中 " + " ".join(sorted(outside)))
    # Keep blocked obligations in remaining, never emit runnable fixtures for them.
    batch.difference_update(result["selection"]["pending"])
    pending = list(batch)
    while pending:
        for prerequisite in NEEDS.get(pending.pop(), "").split():
            if prerequisite not in batch:
                batch.add(prerequisite)
                pending.append(prerequisite)
    # Only the standalone FW-H checks need just the production pair.
    # Composite groups can require additional fixtures or external tools.
    runs = {}
    for job, command in result["additional_commands"].items():
        if job in batch and command in (P3_COMMANDS["les"], P4_NATIVE):
            runs[job] = command.replace(
                "<preprocess>", '"$CPU/exaflow_preprocess"'
            ).replace("<exaflow>", '"$GPU/exaflow"')
    # Preserve strict explicit batches. For the full quick plan, separate
    # known manual work without treating unknown build entries as covered.
    manual = batch - _BUILD_TARGETS.keys() - runs.keys()
    if manual and (requested or "build" in manual or manual - set(JOBS) - EXTRA.keys()):
        raise ValueError("以下任务须单独核对构建入口 " + " ".join(sorted(manual)))
    batch -= manual
    targets: dict[str, set[str]] = {}
    for job in batch:
        entries = _RUNTIME if job in runs else _BUILD_TARGETS[job]
        for backend, target in entries.items():
            targets.setdefault(backend, set()).update(target.split())
    if "10" in batch:
        args = result["arguments"].get("10", [])
        folder = "$T10_RUN" if not args else "$T10_RUN-" + args[-1]
        command = f'python3 -B Tests/Core/T10_lifecycle_contract.py "$GPU/lbm3d_lifecycle_contract" "{folder}"'
        if not args or "mpi" in args:
            command += ' --gpu "$FIRST_GPU" --second-gpu "$SECOND_GPU"'
        runs["10"] = " ".join([command, *args])
    if "aa" in batch:
        target = _BUILD_TARGETS["aa"]["GPU"]
        runs["aa"] = " ".join([f'"$GPU/{target}"', *result["arguments"].get("aa", [])])
    if "11" in batch:
        runs["11"] = (
            gpu_preflight(4)
            + 'python3 -B Benchmarks/TGV3D/T11_mpi_bitwise.py "$CPU_TEST/lbm3d_solver_contract" '
            '"${BACKEND_RUN:?}/fifo-cpu" --cpu --preprocess "$CPU/lbm3d_preprocess_contract" && '
            'python3 -B Benchmarks/TGV3D/T11_mpi_bitwise.py "$TEST/lbm3d_solver_contract" '
            '"$BACKEND_RUN/fifo-cuda" --preprocess "$CPU/lbm3d_preprocess_contract"'
        )
    for job in ("bodies", "backend-smoke", "backend-parity", "capacity-unit"):
        if job in batch:
            runs[job] = result["additional_commands"].get(job, EXTRA[job])
    # Each driver owns its temporary directory. Keep all of its selected
    # checks in a single invocation, even when several changes requested them.
    for job, script in (
        ("channel", "channel_wmles"),
        ("user", "user_config"),
        ("75", "T75_checkpoint"),
        ("82", "T82_probe_checkpoint"),
        ("83", "T83_package_contract"),
        ("smaginput", "smagorinsky_inputs"),
    ):
        if job not in batch:
            continue
        args = result["arguments"].get(job, [])
        solver = _BUILD_TARGETS[job]["GPU"]
        preprocess = _BUILD_TARGETS[job]["CPU"]
        command = (
            f'python3 -B Tests/Core/{script}.py "$CPU/{preprocess}" "$GPU/{solver}"'
        )
        if job in {"75", "83"}:
            command += " --default-mapping-only"
        if job == "82" and (
            not args or {"restart", "restart-paths"}.intersection(args)
        ):
            targets["GPU"].add("lbm3d_solver_contract")
            command += ' --contract-solver "$GPU/lbm3d_solver_contract"'
        if job == "channel":
            if not args or {"impulse", "budget"}.intersection(args):
                targets["GPU"].add("lbm3d_channel_wmles")
            command += ' "$GPU/lbm3d_channel_wmles"'
        runs[job] = " ".join([command, *args])
    return {
        "fixture_commands": runs,
        "jobs": sorted(batch),
        "targets": {k: sorted(v) for k, v in sorted(targets.items())},
        "remaining": sorted(jobs - batch),
        "manual": sorted(manual),
        "external": {
            job: _EXTERNAL[job].split() for job in sorted(batch & _EXTERNAL.keys())
        },
    }


# A focus is an execution order hint. It never reduces the acceptance matrix.
FOCUS = {
    "control": ("10", "82", "83", "user"),
    "init": ("10",),
    "callback": ("10",),
    "mpi": ("10",),
    "restart": ("75",),
    "restart-time": ("user",),
    "model": ("75",),
    "integrity": ("75",),
    "segments": ("82",),
    "restart-paths": ("82",),
}


def first_pass(result: dict, focus: str) -> dict:
    """Use only eligible, selected drivers and keep all main jobs outstanding."""
    args = {}
    for job in FOCUS[focus]:
        if job not in result["selection"]["required"]:
            continue
        original = result["arguments"].get(job, [])
        if job == "75":
            if focus == "model" and result["core_only"]:
                continue
            args[job] = [*original, "--section", focus]
        elif (
            not original
            or focus in original
            or (job == "user" and focus == "restart-time" and "restart" in original)
            or (
                job == "82"
                and focus in {"segments", "restart-paths"}
                and "restart" in original
            )
        ):
            args[job] = ["--only", focus]
    if not args:
        raise ValueError(f"当前计划没有可执行的 {focus} 子项")
    batch = build_batch({**result, "arguments": args}, list(args))
    batch["remaining"] = sorted(set(result["jobs"]) | set(result["additional"]))
    batch["focus"] = focus
    return batch


def show(result: dict, explain: bool) -> None:
    jobs = result["jobs"]
    tier = result["tier"]
    print(f"{tier} {TIERS[tier]} · 计划不代表验收通过。")
    if result["profile"] == "release":
        print("定版审查 · 核对全部适用证据，补验缺口和最终交付链路。")
    elif tier == "T1":
        print("支线快回归 · 按变更、依赖和风险选测。")
    for job in result["deferred"]:
        print(f"  阶段验收或长程风险时另验  {job}")
    print(f"仅列计划，未执行。球体上限 D96。选中 {len(jobs)}/{len(JOBS)} 个调度任务。")
    decisions = result["selection"]
    labels = {
        "required": "必测",
        "reuse": "复用",
        "omitted": "省略",
        "pending": "待验证",
    }
    print(
        "  " + "  ".join(f"{label} {len(decisions[k])}" for k, label in labels.items())
    )
    for name, proof in decisions["reuse"].items():
        print(f"  复用 {name}  {proof['log']} · {proof['basis']}")
    for name, reason in decisions["pending"].items():
        print(f"  待验证 {name}  {reason}")
    for job, flags in result.get("replay_arguments", {}).items():
        window = " ".join(flags) or "默认 960 步"
        print(f"  失败复验 {job}  先核对原场景，短窗失败或窗口不明时另用 {window}，再验完整窗口")
    if "batch" in result:
        group = result["batch"]
        print("  整批验证  " + "、".join(group["items"]))
        for name, jobs_for_item in group["independent"].items():
            print(f"  另行独立验证 {name}  " + " ".join(jobs_for_item))
        if group["recheck"]:
            print("  先交错复测  " + " ".join(group["recheck"]))
        if group["isolate"]:
            print("  按原场景定位  " + " ".join(group["isolate"]))
            if group["split"]:
                halves = ["、".join(names) for names in group["split"]]
                print("  建议拆查  " + " / ".join(halves) + "，两侧均正常时检查组合")
            print("  修复或撤回后按最终完整差异重新选测")
    if "build_batch" in result or "first_pass" in result:
        if "first_pass" in result:
            batch = result["first_pass"]
            print(f"  前置快测 {batch['focus']}，原计划仍须核对")
        else:
            batch = result["build_batch"]
        print("  本批构建对应任务  " + (" ".join(batch["jobs"]) or "无"))
        for backend, targets in batch["targets"].items():
            print(
                f'  python3 Tools/incremental_build.py "${backend}" {" ".join(targets)}'
            )
        if not batch["targets"]:
            print("  本批无自动构建目标")
        for job, tools in batch["external"].items():
            print(f"  外部工具 {job}  " + " ".join(tools))
        for job, command in batch["fixture_commands"].items():
            print(f"  执行命令 {job}  {command}")
        if batch["remaining"]:
            print("  其余待核对任务  " + " ".join(batch["remaining"]))
    if result["core_only"]:
        print("核心专项仅用静态网格、laminar 和 resolved，安装验证同样限制范围。")
        if result["excluded"]:
            print("  模块专项另验  " + " ".join(result["excluded"]))
    for family, members in FAMILIES.items():
        selected = [name for name in members.split() if name in jobs]
        if selected:
            print(f"  {family}  {' '.join(selected)}")
    for name in result["additional"]:
        if name in decisions["pending"] or name in result.get("build_batch", {}).get(
            "fixture_commands", {}
        ):
            continue
        command = result["additional_commands"].get(name, EXTRA[name])
        print(f"  {name}  {command}")
    for name, args in result["arguments"].items():
        if name not in decisions["pending"]:
            print(f"  {name}  {' '.join(args)}")
    for name, provider in result["covered"].items():
        if name not in decisions["pending"]:
            print(f"  {name}  由 {provider} 同一矩阵覆盖，不重复启动")
    if explain:
        for name, causes in (jobs | result["additional"]).items():
            print(f"  {name} ← {', '.join(causes)}")
        for name, paths in decisions["required"].items():
            if name.startswith("local:"):
                print(f"  本地检查 {name[6:]} ← {', '.join(paths)}")
        skipped = (
            decisions["omitted"].keys()
            - result["covered"].keys()
            - result["deferred"].keys()
        )
        if skipped:
            print(
                f"  未命中变更、依赖或补测要求，省略 {len(skipped)} 项，明细见 --json"
            )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="按变更列出 LBM3D 回归范围，不执行测试。"
    )
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--base", help="比较提交与当前工作树，默认 HEAD")
    scope.add_argument("--manifest", type=Path, help="与上次候选的 SHA-256 清单比较")
    scope.add_argument("--paths", nargs="+", help="模拟指定的仓库相对路径")
    scope.add_argument(
        "--release", "--full", dest="full", action="store_true", help="列出完整定版清单"
    )
    parser.add_argument(
        "--tier",
        choices=TIERS,
        type=str.upper,
        help="H11 验收等级，差异选测默认 T1。T4 等同 --release",
    )
    parser.add_argument(
        "--core-only", action="store_true", help="静态网格、层流和无壁面函数的核心专项"
    )
    parser.add_argument(
        "--review",
        type=Path,
        help="快速回归选测记录 JSON，含补测、失败、待验证、复用及可选的批量验证与拆查",
    )
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--focus", choices=FOCUS, help="先复验指定行为，保留原计划全部义务"
    )
    execution.add_argument(
        "--build-for",
        nargs="*",
        metavar="JOB",
        help="为本批快速回归列出构建目标，省略编号时覆盖全部选中任务",
    )
    parser.add_argument("--json", action="store_true", help="输出包含触发原因的 JSON")
    parser.add_argument("--explain", action="store_true", help="列出触发文件和依赖")
    args = parser.parse_args()
    try:
        if args.tier == "T4":
            if args.paths or args.manifest or args.base:
                raise ValueError("T4 使用完整清单，不能限制差异范围")
            args.full = True
        if args.paths:
            paths = [relative_path(name) for name in args.paths]
        elif args.manifest:
            paths = manifest_changes(ROOT, args.manifest)
        elif args.full:
            paths = []
        else:
            paths = changed_paths(ROOT, args.base or "HEAD")
        review = read_review(args.review, args.manifest) if args.review else None
        result = plan(
            paths,
            args.full,
            tier=args.tier,
            core_only=args.core_only,
            review=review,
        )
        if args.focus:
            result["first_pass"] = first_pass(result, args.focus)
        if args.build_for is not None:
            result["build_batch"] = build_batch(result, args.build_for)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        show(result, args.explain)
    return wmles_regression.exit_status(result)


if __name__ == "__main__":
    raise SystemExit(main())
