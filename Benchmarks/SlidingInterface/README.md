# 滑移界面研究

生产程序仍使用固定网格。这里的三个参考问题可以独立检查，均无需重新编译求解器。多域接入、LES 与固壁反馈的研究顺序见[接口设计与迁移方案](../../Source/LESAndSlidingInterface.md)。每区独立运动和逐体载荷见[装配提案](../../Source/RegionAssembly.md)。

| 文件 | 检查范围 |
|---|---|
| [frame.py](frame.py) | 绕 x 轴的绝对与相对速度变换、局部碰撞及 Guo 半步修正。只计算单点量。 |
| [cylinder.py](cylinder.py) | 圆柱侧面及两端面分区，给定转角下的重叠面积、双向传递和伴随关系。 |
| [periodic.py](periodic.py) | 单域均匀流、六面周期、固定网格。写出两个用户输入文件及探针坐标，读取逐步探针和全域归约。 |

在仓库根目录执行离线测试，只需 Python 标准库。

```sh
python3 -B -m unittest Benchmarks.SlidingInterface.test_operators Benchmarks.SlidingInterface.test_periodic
```

要用已安装的生产程序复核周期参考，先让 `periodic.write_inputs` 在空目录生成输入。用该目录作工作目录，依次运行 `exaflow_preprocess --config preprocess.inputs` 和 `exaflow --config run.inputs`，将求解日志保存为 `solver.log`。将目录、相同的初始速度和步数传给 `periodic.read_metrics`。跨分区复跑时每组使用独立目录。

此对照没有旋转区域或跨界面输运。探针一致性只覆盖固定单域路径，滑移界面耦合仍需独立实现和验证。
