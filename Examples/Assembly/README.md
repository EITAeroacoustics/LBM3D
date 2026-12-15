# 同一静止流场中的两个独立 STL

在本目录的可写副本中执行以下命令。两个命令使用安装好的程序。

```sh
exaflow_preprocess --check-config preprocess.inputs
exaflow_preprocess --config preprocess.inputs
exaflow --config run.inputs
```

两份二进制 STL 各定义一个闭合球体。下球按输入平移，最终球心为 (16, 14.5, 16)。上球采用文件坐标，球心为 (16.25, 17.5, 16)。下球半径为 0.75，上球半径为 0.625。网格、初态、边界和黏度共用。此例只跑两个粗步，用来检查输入和载荷输出。

- 用 `body.<名称>.stl_file` 指定各自的文件，`body.<名称>.region` 固定填 `stationary`。名称以小写字母开头，后续可用小写字母、数字及下划线。
- 可选 `body.<名称>.translation` 是与计算域同单位的三分量平移，默认全零。几何或位置变化后重新写包。求解阶段只读包。
- 各体的最细层格点包围盒向外扩两格后必须互不相交。此限制可能排除包围盒交叠但表面分离的几何。增大间距或调整加密布局后重新预检。
- `loads.interval_steps` 启用逐体 `LBM_IBM_BODY_LOAD` 和合计 `LBM_IBM_LOAD`。力矩都相对日志中的公共 `LBM_IBM_MOMENT_CENTER` 计算。复核时按同一步号汇总各体的力和力矩。
