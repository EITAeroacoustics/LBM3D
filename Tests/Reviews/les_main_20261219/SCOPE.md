# M0 集成范围与回退依据

2026-12-19。在本地 GPU 工作站基于以下主线快照建立独立分支 `codex/les-main-integration`。主线已包含科学输出和 FW-H 的后续增量。集成采用按模块移植，保留主线父提交。冻结标签仅作输入，原发行包和验收记录不随分支改写。

| 对照 | 提交 |
|---|---|
| 共同祖先 | `7805de2794ec652fb6a0f3ff13cf0cb3178e8259` |
| main，集成前回退点 | `80a1fa042d6916433619aebc88c550b7b77a3ae6` |
| exaflow-les-baseline-20261219，功能与短程验收基准 | `844bb093035e981995b0c0bc05bcea924fa5a1de` |
| exaflow-les-baseline-20261218，保留原版 | `8b6b3e706ac8cd337e91e5405713249a412998fb` |

共同祖先以后，主线 12 个独有提交，LES 一侧 4 个。双方均修改 24 个路径，7 个文件出现文本冲突。CMake 并列编入 SurfacePlan 和 PlanarProfile。Checkpoint、RunPlan、SurfelRunAdapter 保留扩展验证、表面发布和采样遮罩，叠加模型身份与平壁观察器。科学输出设计和 T73 采用主线质心定义及无扩展名前缀。选测工具同时覆盖平壁和 FW-H。

## 接口决定

- 默认 laminar、resolved。旧平壁输入不指定反射时仍为 same_cell。签收配置显式使用 shifted_centered。沿用冻结范围、参数、限幅和物理门槛。
- 固定 STL 保留普通 EB2 反射、力和力矩、面元质心、固壁 FW-H 和区域绑定。移除曲面 WMLES 建表、反馈、力偶、保护、通信和专用测试。拒绝研究输入与 02、05 研究块，不自动降级。普通 V23 沿用 01 块。旧研究包应保留原件，在新目录按普通反射重新前处理。
- 保留 SDK 的 ReadSurfelFluidCells 和 ReadRefinedSurfelFluidCells 单块读取语义，避免让局部调用隐式进入 MPI 集合操作。保留主线的面片及支撑标识。外部 C++ 用户直接构造 LBM3D 时，需在 nu 后传入 PhysicsParameters，并重新编译。移除的曲面研究头不再安装，使用空安装目录避免旧头残留。
- FW-H 断点扩展要求相容的主线程序。普通平壁与带扩展断点分开存放。禁止手改断点身份。科学场使用 plane.output、volume.output、surface.output。旧 LES 示例的文件名键不作为本分支输入。

## 回退

集成工作树和安装前缀独立。回退主线时使用上表主线提交及其匹配安装、输入和断点。独立 LES 任务可切回任一冻结标签的匹配发行包。含 FW-H 扩展的断点不交给独立 LES 版。主线发生变化时复核新增差异及重叠文件，再决定合入。
