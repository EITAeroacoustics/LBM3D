# CUDA 增量依赖丢失复核

快速 T0/T1，GPU 工作站，CMake 3.30.9、Ninja 1.10.1、NVCC 12.2。风险是沿用旧对象并成功链接。未改求解器、设备链接、编译定义或原生构建图。

## 根因与对照

上轮编译未结束即对同一目录发起裸预演。该行为违反已有串行要求。隔离单对象使用项目同类的 NVCC -MD -MT -MF、Ninja deps=gcc。编译后延迟三秒返回，确认非空 .d 已生成，在正式 Ninja 收集前启动第二进程。

| 操作 | 预演后 .d | 正式构建依赖数 | 更新 test.h |
|---|---|---:|---|
| ninja -n | 消失 | 0，VALID | 无工作 |
| ninja -n -d keepdepfile | 保留 | 182，VALID | 选中 test.o |

该竞态足以复现漏编。历史 10 个对象没有逐文件删除追踪，不能逐一证明删除来源。保护选项只作第二层防护，正常作业禁止重叠。已配置目录的入口、边界和恢复见[回归说明](../../Tools/regression_selection.md#增量构建与选测)。

## 验证

- 临时 CUDA 静态库夹具注入两个 .d 缺失，构建返回失败，预演拒绝。移除故障后两对象各恢复 182 项依赖。单实现修改重编 1 个，共享头修改重编 2 个并更新库，无关对象时间戳不动。重复构建无工作。
- 实际 exaflow 目标更新 InitialStateWriter.H 时间戳。预演与执行清单排序后一致，包含 InitializeState、JointSurfacePlan、Checkpoint、PackageInitialState 四个 CUDA 对象和六项归档、生成或链接动作，含设备链接。并发预演被拒绝，后续空构建无工作。检查 68 条记录，零依赖 0 条。恢复头文件原时间。放回原程序后因时间戳早于新库触发一次终端链接，随后两次构建均无工作。最终工作站构建目录程序为 207a2ac90f6f，与旧制品 36942256d701 哈希不同。
- Ruff 0.17.6 检查与格式通过。工作站运行 python3 -B -m unittest Tests.Reviews.test_incremental_build Tests.Reviews.test_plan_regression，65 项通过，无跳过。最终制品额外通过 64³ TGV、16³ 分块单卡与双卡第 1、2 步 T75 原始 AA 记录比对，结果见 depverify/aa.log。工作站 m03/depstudy-evidence.tgz 留存复现夹具与验证日志。
