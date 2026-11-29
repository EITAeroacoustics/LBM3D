# LBM3D 离线传输包

本包包含固定提交的 LBM3D 项目、原始 iLBMReX 源码、AMReX 26.11 源码，以及 CMake 3.30.9 Linux x86-64 工具。打包前项目工作树须已提交，避免归档源码与构建脚本来自不同版本。`manifest.json` 记录版本、大小和每个文件的 SHA-256。

在 Linux 工作站上解包后进入 `LBM3D-offline`，先执行：

```sh
sha256sum -c SHA256SUMS
```

然后运行 `bash offline_build.sh`。脚本只使用本包内源码和 CMake，以及工作站现有的 CUDA、MPI、C++ 编译器和 Python；只构建 3D AMReX/LBM3D，并运行 3D TGV 两步短程检查。构建路径和原始日志都保留在 `work/`。后续 TGV 验证命令见项目内 `Benchmarks/TGV3D/README.md`。

该包仅用于工作站导入与编译检查；P1 验收记录保存在项目 `Reports/P1/`，后续测试使用紧凑字段摘要、标量、计时和日志。
