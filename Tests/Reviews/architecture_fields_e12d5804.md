# 运行会话与科学场输出第二轮复核

基于 e12d5804 和 A0～A6，工作站同目录受保护增量构建。前后生产程序 SHA256 前缀 5f2a8c9b9b77、c51d4e3be928。FP32 存储、FP64 计算，单机最多两卡。用户输入、XDMF 和 Subfiling 布局、AA 与 MPI 顺序保持原契约。

## 风险和判据

层级列表必须先于诊断对象构造并晚于它销毁，单层和多层均在观察者初始化前填充。配置及遮罩须覆盖场计划生命周期。写入与发布使用同一份有效切面清单，终态与序列共用工作区。仅曲面密度的序列不分配网格场计划，但仍由同一帧时钟驱动。检查方法见[设计说明](../../Source/ScientificOutputDesign.md)。

## 快速验证

- T0/T1 通过模块边界、增量无变化预演、选测规则 test_diagnostic_options_and_file_plan 与 test_observer_and_external_consumer，以及 lbm3d_final_state_contract 使用 inputs_contract_16、test.mode=valid。
- 受影响 T2。Examples/RefinedSphere3D 共用前处理包，单卡 5 步，T80 双切面、体场和曲面组合，间隔 2，帧号 0、2、4、5。两版的四份 XDMF 完全一致，按 Subfiling 逻辑读取，15、15、104、6 个数据集的名称、类型、形状和载荷字节一致。未比较物理文件 inode 或文件字节。末态设备快照同为 450363392 B，FAB 峰值均为 28948832 B。短窗单次对照不做加速声明。
- T80_scientific_series.py --two-gpu 通过，含零步、快照、双卡至单卡续算、非法间隔、无输出序列拒绝。T82_probe_checkpoint.py --only segments --two-gpu 通过。补测 check_p3.les_restart 单卡到双卡奇步续算，AA 与 208 行记录一致。额外对照单层切面终态及四层仅曲面序列，新旧版逻辑数组和 XDMF 一致。
- 工作站 e03/b-evidence.tgz 保留对照脚本、输入、日志与相对上轮的补丁。回退先在独立目录检查 git apply -R --check b.patch，再成组逆向恢复应用、输出和终态契约夹具，重建相关目标。未执行完整安装包、可视化客户端或多节点验收。
