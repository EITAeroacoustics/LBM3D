"""Plot the audited CSV tables in this directory. Use a CJK font for the labels."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

chinese = next(
    (
        name
        for name in (
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "PingFang SC",
        )
        if name in {f.name for f in fm.fontManager.ttflist}
    ),
    None,
)
if not chinese:
    raise RuntimeError("Install a CJK font to plot the Chinese captions.")

NAVY = "#182E47"
MUTED = "#52687F"
RED = "#B23C27"
INK = {"spalding": "#126389", "pge": "#C55126"}
LABEL = {"spalding": "Spalding", "pge": "PGE-WM"}
GRIDS = {48: "#BD7722", 72: "#5B63A4", 96: "#007E79"}
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", chinese],
        "text.color": NAVY,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": NAVY,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#BBC8D5",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#DDE6EC",
        "grid.linewidth": 0.7,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 7,
        "ytick.major.pad": 6,
        "font.size": 11,
        "legend.frameon": False,
        "axes.titlepad": 14,
    }
)
audit = json.loads(Path("audit.json").read_text())
blocks = pd.read_csv("blocks.csv")
rings = pd.read_csv("rings.csv")
late = rings[rings.begin == 50]


def base(title, sub):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6))
    fig.subplots_adjust(
        left=0.078, bottom=0.114, right=0.966, top=0.801, wspace=0.235, hspace=0.54
    )
    fig.text(0.038, 0.936, title, fontsize=21, fontweight="bold")
    fig.text(0.039, 0.89, sub, color=MUTED, fontsize=12)
    fig.add_artist(
        Line2D(
            [0.04, 0.964],
            [0.858, 0.858],
            transform=fig.transFigure,
            color="#C9D6E1",
            lw=1,
        )
    )
    return fig, axes.ravel()


def panel(ax, title):
    ax.set_title(title, loc="left", fontsize=13.5, fontweight="bold")


def finish(fig, name, note):
    fig.text(0.04, 0.027, note, fontsize=10.5, color=MUTED)
    fig.savefig(name + ".png", dpi=170, facecolor="white")
    plt.close(fig)


def compare():
    fig, axes = base(
        "球体绕流   /   速度、径向动量与阻力",
        "固定 EB2 几何  ·  J 高阶矩再入射  ·  Re = 100,000  ·  U = 0.1  ·  D = 12",
    )
    ds = list(GRIDS)
    for ax, (title, field, lim) in zip(
        axes[:3],
        [
            ("A    全时程最大 Ma    /    同步粗步", "peak", (0.265, 0.304)),
            (
                "B    切格径向动量 RMS    /    25 < Ut/D ≤ 75",
                "jr_25_75",
                (0.021, 0.034),
            ),
            ("C    平均阻力系数    /    25 < Ut/D ≤ 75", "cd_25_75", (0.068, 0.128)),
        ],
    ):
        panel(ax, title)
        ax.set(xticks=ds, xticklabels=[f"D{d}" for d in ds], xlim=(40, 104), ylim=lim)
        ax.grid(axis="x", visible=False)
        for law, col in INK.items():
            vals = [audit[f"{law}-{d}"][field] for d in ds]
            ax.plot(
                ds,
                vals,
                marker="o" if law == "spalding" else "D",
                color=col,
                lw=2.1,
                ms=6,
            )
            dy = 10 if (law == "spalding") == (field != "cd_25_75") else -18
            for x, y in zip(ds, vals):
                ax.annotate(
                    f"{y:.5f}",
                    (x, y),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10.5,
                    color=col,
                )
    axes[0].axhline(0.3, color=RED, ls=(0, (4, 3)), lw=1.2)
    axes[0].text(41, 0.301, "Ma = 0.30", color=RED, fontsize=10)
    ax = axes[3]
    panel(ax, "D    阻力系数时程    /    每 5 个对流时间平均")
    for law, col in INK.items():
        for d, style in zip(ds, (":", "--", "-")):
            s = blocks[(blocks.grid == d) & (blocks.law == law) & (blocks.begin >= 5)]
            ax.plot(s.begin + 2.5, s.cd, color=col, ls=style, lw=2.1)
    ax.set(xlabel="Ut/D", xlim=(5, 75), xticks=[5, 15, 25, 35, 45, 55, 65, 75])
    ax.legend(
        handles=[
            Line2D([0], [0], color=MUTED, label=f"D{d}", ls=st, lw=2)
            for d, st in zip(ds, (":", "--", "-"))
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.215),
        fontsize=10,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=col, lw=2.1, marker=m, label=LABEL[law])
            for (law, col), m in zip(INK.items(), ("o", "D"))
        ],
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.975, 0.971),
    )
    finish(
        fig,
        "grid",
        "B 按切格流体体积加权，两个等长时窗各占一半。C、D 使用逐粗步总反力。D 省略含初始冲击的首段。",
    )


def profiles():
    fig, axes = base(
        "壁面载荷   /   静压与法向冲量的分布",
        "50 < Ut/D ≤ 75  ·  以迎风驻点为 0°  ·  每 10° 一环  ·  按 EB2 面积加权",
    )
    for j, law in enumerate(INK):
        for i, key in enumerate(("wallcp", "wallcn")):
            ax = axes[2 * i + j]
            panel(
                ax,
                LABEL[law]
                + ("    /    密度静压系数" if not i else "    /    法向动量交换力系数"),
            )
            for d, col in GRIDS.items():
                t = late[(late.grid == d) & (late.law == law)]
                ax.plot(
                    t.angle,
                    t[key],
                    color=col,
                    lw=2.15,
                    marker={48: "o", 72: "s", 96: "D"}[d],
                    ms=4,
                )
            ax.set(
                xlim=(0, 180),
                xticks=np.arange(0, 181, 30),
                ylim=(-1.86, 1.19),
                yticks=np.arange(-1.5, 1.1, 0.5),
                xlabel="极角 θ  (°)",
            )
            ax.axhline(0, color=MUTED, lw=0.8)
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=col,
                lw=2,
                label=f"D{d}",
                marker={48: "o", 72: "s", 96: "D"}[d],
            )
            for d, col in GRIDS.items()
        ],
        loc="upper right",
        bbox_to_anchor=(0.978, 0.965),
        ncol=3,
    )
    finish(
        fig,
        "pressure",
        "两行取自相同的 150 帧面元数据，分母均采用来流动压。两种载荷估计分别计算，尚无外部真值。",
    )


def trace():
    fig, axes = base(
        "后段波动   /   均值之外的变化",
        "50 < Ut/D ≤ 75  ·  A、B、C 为 D96 逐粗步同步记录  ·  D 比较三档网格",
    )
    p = pd.read_csv("late.csv")
    p = p[p.grid == 96]
    for ax, name, key in zip(
        axes[:3],
        ["A    轴向阻力系数", "B    同步粗步的最大 Ma", "C    同步粗步的最小密度"],
        ["cd", "ma", "rho"],
    ):
        panel(ax, name)
        for law, k in zip(INK, ["sp", "pg"]):
            ax.plot(
                p.time,
                p[key + "_" + k],
                color=INK[law],
                lw=1.05,
                alpha=0.94 if law == "spalding" else 0.8,
            )
        ax.set(xlim=(50, 75), xlabel="Ut/D")
    ax = axes[3]
    panel(ax, "D    阻力系数标准差    /    每 5 个对流时间一段")
    for d, c in GRIDS.items():
        for law, ls in zip(INK, ["-", "--"]):
            f = blocks[(blocks.grid == d) & (blocks.begin >= 50) & (blocks.law == law)]
            ax.plot(
                f.begin + 2.5,
                f.cd_std,
                color=c,
                ls=ls,
                lw=2.2,
                label=f"D{d}" if law == "spalding" else None,
                marker="o" if law == "spalding" else None,
                ms=4,
            )
    ax.set(ylim=(0, 0.33), xlim=(50, 75), xlabel="Ut/D")
    ax.legend(loc="upper left", ncol=3, handlelength=1.3, columnspacing=1)
    fig.legend(
        handles=[
            Line2D([0], [0], color=col, lw=2, label=LABEL[law])
            for law, col in INK.items()
        ],
        ncol=2,
        loc="upper right",
        bbox_to_anchor=(0.97, 0.97),
    )
    finish(
        fig,
        "fluctuation",
        "A 中两律的波动高度同步。D 中实线为 Spalding，虚线为 PGE-WM，同档曲线几乎重合。",
    )


if __name__ == "__main__":
    compare()
    profiles()
    trace()
