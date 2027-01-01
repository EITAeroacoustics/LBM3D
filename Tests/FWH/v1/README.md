# FW-H 文件协议移交包 1.0.0

**历史复现限定。** 下文的样例、读取器与 `expected.json` 使用[同一份 V1 快照](https://github.com/EITAeroacoustics/LBM3D/tree/5a525558)或当时的完整移交包。当前源码树的 `Tests/FWH/sample` 使用 V2，逻辑摘要包含格式标识。现行验收按[采样与回放说明](../README.md)执行，不用 V2 输出刷新 V1 摘要。

格式标识为 `EXAFLOW_FWH_V1`。以下命令从解压根目录执行。包内是无量纲人工双桨数据，供格式联调和运动学验证。不能据此评价转子声学精度。

## 先看样例

将 `Tests/FWH/sample` 内的 `fwh.xdmf` 和 `fwh.h5` 一起复制到空目录，保持两个文件名不变。在 ParaView 中打开前者，选择时间序列读取器，应用后在 Cell Data 中查看 density、velocity 或 pressure_fluctuation。先看四面，再逐面选择。依次切换时刻 2、0.5、1.5、1、2。显示的叶片保持零相位，瞬时运动由离线回放还原。

| 面名 | 区域 | 面元 | 拓扑 |
|---|---|---:|---|
| envelope | fixed | 6 | 四边形 |
| wall | fixed | 6 | 四边形 |
| front_blades | front | 4 | 三角形 |
| rear_blades | rear | 8 | 三角形 |

## 仅运行独立 CPU 读取

需要 Python 3.10 以上、NumPy 和 h5py。可以只复制 `Postprocess/FWH/replay.py` 与文件对，命令中的输入改用搬迁后的入口路径。无需 MPI、GPU、ParaView、观测点或原案例包。

```bash
python3 -B Postprocess/FWH/replay.py Tests/FWH/sample/fwh.xdmf
```

成功时输出 JSON。预期有 4 帧，绝对步 2、4、6、8，共 96 个面元时刻，首末时间 0.5 和 2。与 `expected.json` 比较，逻辑内容 SHA-256 应为 `757957d68753d243a7de0df23e12fbaba3ca447f0b9d998a9a1a6c2b7e850078`。此值含段首信息，续写结果的逻辑摘要应随段界改变。失败时退出码非零。文件级校验可在 Linux 上运行 `sha256sum -c SHA256SUMS`。

## 读取瞬时运动

从解压根目录运行下列 Python 代码，输出前桨第 2 号顶点在步 4 的位置及壁速。预期为 (2,3,5) 和 (0,−π/2,0)，允许浮点舍入。面积与流速按面元编号取值。

```python
from Postprocess.FWH.replay import read_frames
from Postprocess.FWH.motion import moving_surfaces

for frame in read_frames("Tests/FWH/sample/fwh.xdmf"):
    for name, face in moving_surfaces(frame):
        if frame.step == 4 and name == "front_blades":
            print(face.coordinates[2], face.vertex_velocity[2])
```

## 完整复验

另需带 NumPy 和两种 XDMF 读取器的 pvpython，以及同一套 Open MPI 的 mpiexec、mpicxx、C++17 和 Parallel HDF5。下方替换为实际可执行文件和含 include、lib 的安装前缀。h5py 可以是串行构建。验证环境为 Linux、Python 3.10.12、NumPy 1.26.4、h5py 3.12.1、ParaView 5.10.0-RC1、GCC 11.4、Open MPI 4.1.2 和 Parallel HDF5 1.14.6。未验证其他版本组合。

```bash
python3 -B Tests/FWH/check_p2g.py --verify --pvpython /path/to/pvpython --hdf5 /path/to/parallel-hdf5
```

完整检查先核对清单，再检验运动学、搬迁、两种读取器、2→4 个 CPU 进程的人工断点续写与旧尾段排除。脚本只在临时目录生成试验数据，结束后自动清除。必须同时看到 `PASS P2-G EXAFLOW_FWH_V1-1.0.0` 和零退出码。缺少依赖时请保留待验状态。

`PROTOCOL.md` 为接口说明。独立读取和运动还原模块位于 `Postprocess/FWH`，`Tests/FWH` 下的生成、数值对照及 MPI 代码专用于小型验收。重建生产案例或执行真实 GPU 断点恢复需要另行集成。
