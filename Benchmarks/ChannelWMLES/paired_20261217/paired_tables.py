"""Publish the complete stopping history for each trajectory in fixed order."""

import sys
import json
from pathlib import Path


def read(name):
    return json.loads(Path(name + ".json").read_text())


end = int(sys.argv[1])
lines = [
    "# H35/L4 长期考核明细",
    "",
    "下表误差和半宽使用百分点。对照 Lee & Moser，剖面取两壁较差侧。每组单独归约。",
]
for case, label in (("long", "原组"), ("reverse", "反号组")):
    detail = read(f"{case}/through{end}")
    current = read(f"summary{end}")[case]
    lines.extend(
        [
            "",
            f"## {label}",
            "",
            f"[全部子窗、起点敏感性及逐层分量]({case}/through{end}.md)",
            "",
            "|窗口|流量|实际 Cf|速度 RMS|剪切 RMS|三窗全距|末次变化|五子窗全距|调查|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for i, row in enumerate(detail["windows"]):
        t = 180 + i * 10
        a = [
            row["bulk_error"],
            row["cf_error"],
            max(row["low_u"], row["high_u"]),
            max(row["low_shear"], row["high_shear"]),
        ]
        text = f"|{t}～{t + 10}|" + "".join(f"{100 * x:.4f}|" for x in a)
        if i >= 2:
            r = detail["drift"][i - 2]
            text += "".join(f"{r[k]:.4f}|" for k in ("span", "change", "scatter")) + (
                "是|" if r["investigate"] else "否|"
            )
        else:
            text += "—|—|—|不足三窗|"
        lines.append(text)
    lines.extend(
        [
            "",
            "### 从 180 累计至各终点",
            "",
            "初始正单调序列估计使用 0.2 单位数据。另列更长分块下最少有效块数和对应指标。空白表示不能整分或少于五块。",
            "",
            "|终点|流量有效样本|Cf 有效样本|0.2 单位最少|4 单位最少|5 单位最少|6 单位最少|10 单位最少|",
            "|---|---:|---:|---|---|---|---|---|",
        ]
    )
    for t in range(200, end + 1, 10):
        c = read(f"{case}/through{t}_confidence")
        a = c["0.2"]["rows"]
        text = f"|{t}|{a['bulk']['ess']:.2f}|{a['cf']['ess']:.2f}|"
        for k in ("0.2", "4.0", "5.0", "6.0", "10.0"):
            if k not in c:
                text += "—|"
                continue
            r = c[k]["rows"]
            v = min(r, key=lambda x: r[x]["ess"])
            text += f"{v} {r[v]['ess']:.2f}|"
        lines.append(text)
    lines.extend(
        [
            "",
            "### 合并平均量",
            "",
            "条件半宽取不同连续分块删除法的最大值。余量为原建议上限扣除绝对误差与半宽，未计参考系统误差。",
            "",
            "|指标|误差|条件 95% 半宽|余量|",
            "|---|---:|---:|---:|",
        ]
    )
    for k, x in current["bounds"].items():
        lines.append("|" + k + "|" + "".join(f"{100 * v:.4f}|" for v in x.values()))
    lines.extend(
        [
            "",
            "### 相邻十单位窗流量变化分解",
            "",
            "两壁按距近壁层号归并，末列为窗内 0.2 单位动量变化与驱动减实际阻力的最大绝对差。",
            "",
            "|终点|总变化|1～3 层|4～18 层|19～35 层|动量差|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for rec in current["diagnostics"][1:]:
        lines.append(
            f"|{rec['end']}|"
            + "".join(f"{v:.4f}|" for v in rec["change"].values())
            + f"{rec['max_gap']:.3e}|"
        )
Path("tables35.md").write_text("\n".join(lines) + "\n")
