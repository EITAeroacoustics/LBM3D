# FW-H 前后处理模块定版 · 2026-12-17

标签 `lbm3d-fwh-20261217` 限定于固定可渗透面的采集和独立三维声学后处理。使用请从[离线手册](../../Examples/FWH/index.html)、[标准算例](../../Examples/FWH/README.md)开始。[文档目录](../../Docs/FWH/README.md)区分维护依据、未来规划和已完成阶段的记录。

## 交付边界

分支父提交 `b89c993b` 早于本次验证所用的共享求解器。为隔离其他模块，标签只增加 [201 个模块文件](Module.files)。34 个共享文件的接入差异以 [Git 补丁](Integration.patch)交付，包含构建、运行、安装、验收及说明入口。该补丁仅用于下述指定基底。直接检出标签不能构建本候选。已有接入改动的开发目录禁止重复应用补丁。

优先使用配套的 `lbm3d-fwh-20261217-source.tar.gz`，解压后在根目录执行下方最后一条校验命令。也可在仓库根目录用 Bash 和配套基底按下列步骤恢复。基底为独立分发的 373 个共享输入，未并入模块提交。完整项目的其他专题报告不随模块包分发。

```bash
set -euo pipefail
tag=lbm3d-fwh-20261217
base="$PWD/runs/fwh-release-20261217/$tag-base.tar.gz"
echo "d12b09c0ad157b27704282eb9e98a69a496d11288c916d2b7922c8ed029d7894  $base" | shasum -a 256 -c -
out=$(mktemp -d)
tar xzf "$base" -C "$out"
git show "$tag:Tests/FWH/Module.files" | xargs git archive "$tag" -- | tar xf - -C "$out"
cd "$out"
shasum -a 256 -c Tests/FWH/Integration.base.sha256
git apply --unidiff-zero --whitespace=error-all Tests/FWH/Integration.patch
shasum -a 256 -c Tests/FWH/Final_candidate.sha256
```

## 本次复核

[最终清单](Final_candidate.sha256)覆盖组装后的 573 项输入和记录，仅排除清单自身。原 [490 项审查清单](Release_candidate.sha256)及其[结果](Release_results.json)保留为历史证据，按当时的路径和内容识别。此次变更涉及手册、文档归档、安装检查和交付清单，采样及积分实现未变。

- 本地工作站重新构建 CPU 前处理、生产 CUDA 求解器、测试钩子构建和独立后处理。生产关闭测试钩子，保持 FP32 分布存储。核对两套生产构建的依赖、[45 项安装文件](Final_runtime.sha256)与[51 项交付文件](Final_bundle.sha256)。手册与源码逐字节相同。
- 解包后在独立目录运行标准案例至第 27 步。[交付复测](Final_delivery.json)覆盖异常输入、归档恢复、旧版迁移、时域与频域结果。使用物理卡 2、3，最多两卡。模块边界、43 项单元测试和基底至集成候选的代码风格检查通过。
- [定版审查](Release_review.md)中的限制继续有效。本次未重跑数值收敛矩阵。多节点并行效率、共享文件系统、工程物理验收和整个求解器的版本发布均不在此标签范围内。
