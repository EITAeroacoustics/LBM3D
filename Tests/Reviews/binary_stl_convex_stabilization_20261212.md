# 二进制 STL 与凸体前处理稳定性审查（2026-12-12）

## 对象与基线

- 基线提交：`8489f3d5fb994428c3f60fc421054e4f1722fb16`。审查对象是本次工作树中“停止非凸开发、生产只接受凸体二进制 STL”的未提交变更及直接相关的球体测试脚本；无暂存改动。本次不是候选版本定版。
- 生产调用链：`preprocess.cpp` → `PrepareRoutedSurface` → `ReadBinaryStlShard` → `BuildRoutedConvexSurface` → `ValidateDistributedConvexSurface`。求解器的 D3Q19／BGK／AA、FP32 偏差存储、Halo 和 GPU 内核没有修改。

## 发现与修复

1. STL 头部按 rank 独立判断文件长度与面片数是否匹配，若 rank 看到不同头信息，可能有人抛异常而其他 rank 继续进入集体读取。现对格式有效性做 `MPI_Allreduce(MIN)`，所有 rank 一起关闭文件并拒绝。文件长度的最小／最大值检查仍在读取头之前执行。
2. 改用二进制 STL 后，FP32 顶点量化改变球面体积。D48 五次细分的输入二进制 STL 独立积分为 `903.4470933289838`，旧 ASCII 冻结参考为 `903.4470585808224`；旧 T33 确实以“Final fluid volume differs”失败。T33/T34 现对实际二进制 STL 的有向三角面作独立体积积分，继续保持原 `1e-8`／`1e-6` 等检查容差。默认 D48 与小球测试另固定 STL SHA256，防止生成几何悄然变化。旧 ASCII 参考保留作历史几何测试，不冒充新输入的逐位基准。
3. 测试脚本的独立体积积分改为每批约 4 MiB 的分块读取；常驻内存不随 STL 文件长度线性增加。生产 STL 读取原本已按 50 字节记录分片，面片 ID 与 rank 数无关；本次不改动路由或求解器通信。前处理要求所有 rank 读取内容一致的共享文件；不同节点上的同名不同内容文件不在支持范围。

## 验证

- 本地：`python3 Tools/check_module_boundaries.py` 通过；`PATH=/Users/hanbo/Library/Python/3.9/bin:$PATH python3 Tools/check_style.py --base HEAD` 通过；`python3 -m unittest discover -s Benchmarks/RefinedSphere3D -p 'test_*.py'` 为 85 项、83 通过、2 跳过；`git diff --check` 通过。T56 默认网格脚本生成 8192 面、409684 字节的二进制 STL，文件长度等于 `84 + 50 × 面数`。
- GPU 工作站：`hanbo@10.32.2.11`，源码 `/tmp/lbm3d-binary-stl-source-20261212`；本地与工作站的 `StlSurface.cpp` SHA256 均为 `f8f97eb4fa2ef7cf8334a8159d2c181905fee10d652ca488f341ad02cbb7e7b9`。CPU 构建 `/tmp/lbm3d-binary-stl-build-20261212` 使用 AMReX 26.11 MPI/OpenMP、`LBM_PREPROCESS_ONLY=ON`、测试钩子关闭；GPU 构建 `/tmp/lbm3d-binary-stl-gpu-build-20261212` 使用 AMReX 26.11 CUDA/MPI、FP32 偏差存储、测试钩子开启。两者均为 Release。
- CPU：`lbm3d_preprocess`、`lbm3d_stl_shard_contract`、`lbm3d_distributed_surface_validation_contract` 与 `lbm3d_distributed_point_location_contract` 编译通过。STL 分片与凸体校验在 1／2／4 rank 通过；ASCII、截断和不可读文件在所有 rank 一致拒绝。二进制 L 形凹体由凸体校验明确拒绝。`T58_fluid_routing.py` 的多块布局通过 1／2／4 rank、单基础块布局通过 1／4 rank 静态记录对照。
- GPU：旧 T33 脚本按旧 ASCII 参考失败，日志在 `/tmp/lbm3d-binary-stl-t33-baseline-20261212`；修正后 T33 的 1 rank、1 粗步结果为 `complete`，末态固体体积 `903.447093328461`，与输入 STL 独立积分相差约 `5.2e-10`，结果在 `/tmp/lbm3d-binary-stl-t33-reviewed-20261212/result.json`。T34 的 0／1／2／10 粗步 × 1／2／4 rank 共 12 组整场位级检查均通过，结果在 `/tmp/lbm3d-binary-stl-t34-reviewed-20261212/result.json`。T61 侧面对称小球的同 12 组检查通过，结果在 `/tmp/lbm3d-binary-stl-t61-symmetry-reviewed-20261212/bitwise/result.json`。
- 流式体积积分改动后，以最终脚本重跑 D48 与小球包的 T34 0 步 × 1／2／4 rank，六组均通过；结果分别在 `/tmp/lbm3d-binary-stl-t34-streamed-d48-20261212/result.json` 和 `/tmp/lbm3d-binary-stl-t34-streamed-small-20261212/result.json`。

## 边界与结论

- `StlSurface.H` 是前处理内部头，未列入安装公共头或导出目标；`Tests/PackageConsumer` 不适用。求解器推进路径未变，SquareDuctScaling 不适用。未测试跨节点共享文件系统吞吐、大型 STL 的逐 rank 峰值内存或球体长期物理验收，不据此宣称超大规模性能或 Re 物理精度。
- 本次二进制 STL 与凸体前处理变更的代码稳定性状态为**已收敛**；跨节点 I/O 吞吐和球体长期物理验收仍属独立待验证事项。

后续复审发现上述三个 C++ 测试在 Release 构建中使用会被 `-DNDEBUG` 关闭的 `assert`，因此本记录所称的测试“通过”不能证明其断言曾执行。现已改为始终生效的检查并重跑；修复证据与修订后的结论见 [复审记录](binary_stl_worktree_review_20261212.md)。
