# 2026-12-18 冻结核验

本次定版对象为 LES 和限定平壁 WMLES 可执行发行包。核心父版仅用于划分变更边界。物理依据为 [W2.2 C 版记录](../../Benchmarks/ChannelWMLES/w22_20261217/README.md)。本次审查沿用全部模型设置和原验收门槛。未启动曲面试验。

|检查面|处理和证据|
|---|---|
|代码与接口|源自 C 版归档，按 [C.sha256](C.sha256) 审核增量。IBM、案例包读写与核心父版逐文件相同。平壁插值、旧态采样、参数、反射身份、断点读写保持 C 版的平壁语义。模块边界、安装头闭包、55 个 C++ 与 94 个 Python 文件的风格检查通过。|
|独立构建|本地工作站双构建并安装。另从离线包在新目录解出依赖，清除开发用动态库与 Python 搜索路径，重新配置并完整构建 68 个 GPU 和 45 个 CPU 构建步骤。两份 Ninja 构建清单均未引用原依赖根目录。|
|实际交付|[发行摘要](runtime.sha256)覆盖 79 个文件。压缩包在空目录解压，校验摘要、动态链接和运行，不需要原开发目录。解压版与[离线重建版](rebuild.sha256)中程序包含不同的 AMReX 头文件绝对路径。文件哈希分列。[离线重建复测](rebuild-AA.txt)的八项 AA 摘要也与原 C 版一致。|
|数值及数据流|[AA 对照](AA.txt)覆盖 H48、H35 原组和反号、两档 TGV 的 laminar 与 Smagorinsky。奇步覆盖附加链接。检查正性、有限值、Ma、实际剪切和剖面输出。[T17](T17.txt) 的十项状态测试均通过。|
|并行与 HDF5|两进程 CPU 并行写包，GPU MPIO 写读断点，H35 采用 1→2→1 卡跨版本续算。平壁边带与采样没有新增全局同步。通信、寄存器、峰值显存和每步成本参考 [C 版专项](../../Benchmarks/ChannelWMLES/parallel_20261217/README.md)的原测记录。未对本版重新计时或声称扩展效率。|
|签收与误差|[复核输出](review.txt)来自 C 版实际记录。签收统计重算与归档逐字节一致。保留 TGV 64³ 和 128³ 限制、H25 超差及通道长窗与参考不确定度说明。当前版短验仅用于判定签收证据的适用性。|
|范围外|不外推至曲面反馈、复杂外流、动态几何、任意网格和 Re。三卡以上、多节点并行效率、集群存储及全项目测试未开展。墙面局部速度超限和压力一致性问题维持挂起。|

## 源码复核命令

在源码根目录，使用与 [Tools/style-requirements.txt](../../Tools/style-requirements.txt) 匹配的工具。只有 Git 恢复方式支持以父提交检查差异。T17 使用构建目录，测试工作目录必须尚不存在。

```bash
python3 -B Tools/check_module_boundaries.py
python3 -B Tools/check_style.py --base 7805de27
cmake --build ../build/gpu --target lbm3d_final_state_contract -j 4
CUDA_VISIBLE_DEVICES=0,1 python3 -B Tests/Core/T17_final_state.py \
  ../build/gpu/lbm3d_final_state_contract ../state-test --only state
bash Release/LES/review.sh
```
