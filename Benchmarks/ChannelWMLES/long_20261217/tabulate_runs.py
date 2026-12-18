"""Generate fixed-window and side-specific summary tables."""

import json
import sys
from pathlib import Path


def load(name):
    return json.loads(Path(name + ".json").read_text())


def table(name):
    r = load(name)
    heading = [
        "|时间|流量|Cf|低壁 Cf|高壁 Cf|低壁速度|高壁速度|低壁剪切|高壁剪切|x 闭合|z 闭合|",
        "|---|" + "---:|" * 10,
    ]

    def line(label, d):
        return (
            "|"
            + label
            + "|"
            + "".join(
                f"{d[k] * 100:.4f}|"
                for k in (
                    "bulk_error",
                    "cf_error",
                    "low_cf",
                    "high_cf",
                    "low_u",
                    "high_u",
                    "low_shear",
                    "high_shear",
                )
            )
            + f"{abs(d['balance']):.3e}|{abs(d['balance_z']):.3e}|"
        )

    text = [
        "# 分窗结果",
        "",
        "流量、实际摩阻及剖面误差用百分数，最后两列为归一化残差绝对值。",
        "",
        "## 全窗及分段",
        "",
        *heading,
    ]
    for key, width in (("windows", 10), ("blocks", 2)):
        for i, row in enumerate(r[key]):
            t = r["begin"] + width * i
            text.append(line(f"{t}～{t + width}", row))
    text.extend(["", "## 统计起点敏感性", "", *heading])
    for t, s in r["starts"].items():
        text.append(line(f"{t}～{r['end']}", s["metrics"]))
    text.extend(
        [
            "",
            "## 两壁分量",
            "",
            "|壁面|层|U⁺|ΔU⁺|分子|已解析|SGS|总剪切|",
            "|---|" + "---:|" * 7,
        ]
    )
    for side in ("low", "high"):
        for j, d in enumerate(r["profile"][side]["rows"], 1):
            text.append(
                f"|{side}|{j}|"
                + "".join(
                    f"{v:.5f}|"
                    for v in (
                        d["u_plus"],
                        d["delta_u_plus"],
                        d["molecular_plus"],
                        -d["uv_plus"],
                        d["sgs_plus"],
                        d["total_plus"],
                    )
                )
            )
    if Path(name + "_confidence.json").exists():
        c = load(name + "_confidence")["0.2"]["rows"]
        jk = load(name + "_jackknife")
        text.extend(
            [
                "",
                "## 相关和分块不确定度",
                "",
                "基于 0.2 单位序列估计相关时间与有效样本。半宽取不同分块删除法估计的最大值，单位为百分点，未计 DNS 参考不确定度。",
                "",
                "|量|误差 %|相关时间|有效样本|条件 95% 半宽|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for k, v in c.items():
            half = max(jk[j]["half95"][k] for j in jk if j != "full")
            text.append(
                f"|{k}|{100 * jk['full'][k]:.4f}|{v['tau']:.3f}|{v['ess']:.2f}|{100 * half:.4f}|"
            )
    Path(name + ".md").write_text("\n".join(text) + "\n")


for name in sys.argv[1:]:
    table(name)
