# STL 几何输入稳定化审查（2026-12-11）

> 历史审查记录。后续生产入口已改为分片读取与分布式凸性校验；本文提及的 `ConvexSurface` 和 `lbm3d_stl_surface_contract` 已随旧串行路径删除。当前测试入口见 [前处理说明](../../Source/Preprocess/README.md)。

## 对象与基线

- 目标：`sphere_static` 从 ASCII／二进制 STL 读取无量纲坐标的三角面，当前只接受闭合、外向、单个凸体；球体回归由脚本生成 STL 测试夹具。
- 审查时 `HEAD=72672081cd49`。工作树有其他任务的大量未提交改动，不能把全部 `HEAD` 差异归于 STL。审查范围限于 `StlSurface.*`、`SurfelGeneration.*`、球体案例入口、前处理装配、直接调用这些接口的静态几何文件和脚本、构建清单及说明；无暂存改动。本次不是候选版本定版。

## 发现与修复

1. 最初只在 `sphere_static` 回调校验凸性，其他未来案例可绕过并进入凸体积算法。现由 `ConvexSurface` 构造统一检查闭合、外向、单连通和局部凸性；域内包围盒检查放在构造后，空曲面先报输入错误，不再访问空数组首项。相关内部类型从 `ClosedSurface` 改名，明确下游的凸体前提。
2. ASCII STL 首行有前导空格时原读取器拒绝。现在按首行首个标记识别 `solid`，对应契约测试已覆盖。二进制 STL 即使头部以 `solid` 开始，也先按文件长度与面数识别。
3. 每个 MPI rank 独立读取 STL，原逻辑没有跨节点文件内容一致性检查。写包前按解析后的三角面 ID 与 FP64 顶点位型计算指纹，仅用两次 64 位标量 `Allreduce` 比较最小和最大值；不传整网格。故障注入用同一输入文件、各 rank 不同工作目录的同名 STL，得到明确错误且未发布 `Complete`。AMReX 会广播输入参数，所以“每 rank 传不同输入文件”的初次注入不能检验此风险，未计为通过。
4. 读取 STL 与凸性校验只在 CPU 前处理执行；求解器的 D3Q19、BGK、AA、FP32 偏差编码、Halo 和 GPU 内核未改。静态 Surfel／反射记录仍按拥有网格块的 rank 分布式写入，所有文件完成后才发布 `Complete`。输入 STL 在当前实现中由每个 rank 完整读取和保存，主机内存与文件系统读量随 rank 数增长；本轮没有大型 STL 性能结论。

## 验证证据

- 本地：`python3 Tools/check_module_boundaries.py`、相关 Python 的 Ruff lint／格式检查、相关 C++ 的 clang-format 检查、`git diff --check` 均通过。`python3 -m unittest discover -s Benchmarks/RefinedSphere3D -p 'test_*.py'`：共 82 项，80 项通过、2 项跳过。独立 C++ STL 契约覆盖 ASCII、二进制且二进制头部以 `solid` 开始、前导空格、凹陷四面体拒绝。
- GPU 工作站 `hanbo@10.32.2.11`：CPU 前处理构建 `/home/hanbo/workspace/LBM/deps/lbm3d-architecture-pre-build-20261211`，AMReX 26.11 CPU/OpenMP，`LBM_PREPROCESS_ONLY=ON`、`LBM_ENABLE_TEST_HOOKS=OFF`；GPU 验证构建 `/home/hanbo/workspace/LBM/deps/lbm3d-architecture-build-20261211`，AMReX 26.11 CUDA/MPI、`LBM_DISTRIBUTION_FP32=ON`、`LBM_ENABLE_TEST_HOOKS=ON`。两构建的 `CMAKE_BUILD_TYPE` 均为空；结果只作功能证据，不作性能基准。工作站当前前处理源码与本地选定文件 SHA-256 一致；其源目录为 `/home/hanbo/workspace/LBM/deps/lbm3d-architecture-source-20261211`。
- `lbm3d_stl_surface_contract`、`lbm3d_surfel_generation_contract`：均通过。立方体 STL 在四层 V13 网格生成完整案例包；求解器 0 粗步读取后报告流体体积 `32764.625 = 32³ − 1.5³`，符合解析值，日志位于 `/home/hanbo/workspace/LBM/deps/lbm3d-stl-cube-review-20261211`。
- 立方体最初直接调用 `lbm3d_refined_surfel_contract` 时因未提供该测试程序要求的 `LBM_REFINEMENT_FIELD_FIFO` 而退出；随后改用生产入口 `lbm3d max_step=0` 完成上述体积检查。这是测试命令缺少环境变量，不是 STL 或数值路径失败。
- 凹陷四面体实际前处理非零退出，错误含“requires a convex STL solid”，未发布 `Complete`。两 rank 读取不同 STL 的注入也非零退出，错误含“MPI ranks read different STL triangle geometry”，未发布 `Complete`，且未达到 30 秒超时。
- `T58_fluid_routing.py` 用最终的 MPI 指纹检查构建完成 1／2／4 rank 静态记录对照，通过。`T61_side_far_field_sphere.py --side-symmetry` 的 0／1／2／10 粗步 × 1／2／4 rank 共 12 组整场逐位检查通过，结果在 `/home/hanbo/workspace/LBM/deps/lbm3d-stl-review-t61-final-20261211/bitwise/result.json`。随后仅增加几何指纹检查；最终前处理构建重新生成的小球包，其 6 个 Surfel／反射静态文件与旧程序生成的同案例文件 SHA-256 全部相同。
- 8,192 面 D48 测试 STL 的三角面总体积为 `903.44705858080977`，冻结几何参考为 `903.44705858082239`，差约 `1.26e-11`，低于 T33 的 `1e-8` 体积阈值；这项离线积分不替代完整 T33。
- 主要工作站命令（下列路径均在工作站）：

  ```sh
  /home/hanbo/workspace/LBM/deps/lbm3d-architecture-pre-build-20261211/lbm3d_stl_surface_contract
  /home/hanbo/workspace/LBM/deps/lbm3d-architecture-pre-build-20261211/lbm3d_surfel_generation_contract
  python3 /home/hanbo/workspace/LBM/deps/lbm3d-architecture-source-20261211/Benchmarks/RefinedSphere3D/T58_fluid_routing.py /home/hanbo/workspace/LBM/deps/lbm3d-architecture-pre-build-20261211/lbm3d_preprocess
  python3 /home/hanbo/workspace/LBM/deps/lbm3d-architecture-source-20261211/Benchmarks/RefinedSphere3D/T61_side_far_field_sphere.py /home/hanbo/workspace/LBM/deps/lbm3d-architecture-pre-build-20261211/lbm3d_preprocess /home/hanbo/workspace/LBM/deps/lbm3d-architecture-build-20261211/lbm3d_refined_surfel_contract /home/hanbo/workspace/LBM/deps/lbm3d-stl-review-t61-final-20261211 --side-symmetry --solver /home/hanbo/workspace/LBM/deps/lbm3d-architecture-build-20261211/lbm3d
  CUDA_VISIBLE_DEVICES=0 /home/hanbo/workspace/LBM/deps/lbm3d-architecture-build-20261211/lbm3d package.path=/home/hanbo/workspace/LBM/deps/lbm3d-stl-cube-review-20261211/package max_step=0 physics.nu=0.1 amrex.the_arena_init_size=0
  OMP_NUM_THREADS=1 timeout 30 mpirun -np 2 python3 /home/hanbo/workspace/LBM/deps/lbm3d-stl-cube-review-20261211/mismatch_wrapper2.py
  ```

- **未运行**：D48 的 T33 全流程及更大 STL 的内存／文件系统吞吐测试，遵循此前暂缓大规模测试的要求；`Tests/PackageConsumer`（无安装公共头或导出目标变动）、SquareDuctScaling（推进路径未改）、球体长程物理验收（输入格式检查不能替代物理验证）。

## 结论

代码审查发现的隐式凸性依赖、空曲面越界风险和跨 rank STL 不一致风险均已修复，小规模凸体功能证据通过。完整 D48 前处理门槛尚未运行，本次总状态为**待验证**；不宣称非凸几何、大型 STL 性能或球体物理精度已通过。
