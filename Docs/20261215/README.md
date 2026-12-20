# exaflow 冻结版文档集 R2

适用标签 `exaflow-core-baseline-20261215`，提交 `7805de2794ec652fb6a0f3ff13cf0cb3178e8259`。本次仅编制文档，性能与回归数据引自冻结日记录。

| 文件 | 阅读目的 |
| --- | --- |
| [核心报告](core.pdf) | 评估适用范围、验收证据与开发边界 |
| [理论手册](theory.pdf) | 复核数值公式、存储、界面与几何处理 |
| [用户使用手册](user.pdf) | 从安装包运行、改工况、查看结果和续算 |

PDF 均有章节书签。修改同名 TeX 源稿和共用 style.tex 后，在本目录用带 ctex 和 Fandol 的 XeLaTeX 编译两轮。

```sh
for name in core theory user; do
  xelatex -halt-on-error "$name.tex" && xelatex -halt-on-error "$name.tex"
done
```

文档 ZIP 的 Examples 目录附带冻结运行包的生产模板。解压后先复制对应算例目录到可写位置。运行程序及依赖另行安装。公开文献见理论手册第 7 页。验证版 T16 预热 10 步、计时 20 步。
