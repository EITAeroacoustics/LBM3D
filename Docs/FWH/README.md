# FW-H 文档导航

运行算例从[离线用户手册](../../Examples/FWH/index.html)和[标准输入](../../Examples/FWH/README.md)开始。维护人员可查阅[定版清单与复现方法](../../Tests/FWH/FINAL.md)和[专项审查](../../Tests/FWH/Release_review.md)。

## 维护与扩展

- [跨层采样](FW-H跨层采样V2.md)解释面元组合、交界重构和采样时钟。[模块设计](FW-H用户与模块设计V2.md)记录职责划分。当前参数和默认值以定版手册和标准输入为准。
- [V1 数据格式](FW-H输入与H5输出方案.md)与[并行写入](FW-H并行H5写入方案.md)用于追溯原始格式。涉及跨层和续算时，同时核对[跨层更新](FW-H跨层采样V2.md)与[父段授权](../../Tests/FWH/U3_restart.md)。
- [中长期路线](FW-H工业化路线图.md)包含尚未交付的方向。当前适用范围见定版审查。

## 历史记录

以下文件保留当时的输入、备选方案和阶段结论，供复现实验与追溯决策。新算例请使用手册中的配置。

- [最初目标](history/FW-H采样目标.md)、[接口冻结](history/FW-H接口冻结记录.md)、[阶段实施记录](history/FW-H实施计划.md)、[声学后处理与四级验证指标](history/EITFWH独立声学后处理规划.md#六联合收敛四级指标)
- [采集位置](history/FW-H采集位置对照.md)、[取值成本](history/FW-H面元取值分析.md)、[质心插值](history/FW-H质心插值.md)
- [曲面几何](history/FW-H曲面几何一致性.md)、[同格合并](history/FW-H同格面元合并.md)
