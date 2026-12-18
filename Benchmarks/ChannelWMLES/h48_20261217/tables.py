"""Regenerate per-wall and per-window tables from compact evidence."""

import json
from pathlib import Path


def row(title, values):
    return "|" + title + "|" + "|".join(f"{v:.4f}" for v in values) + "|"


lines = [
    "# H48/L7 分窗核验",
    "",
    "误差列均为百分数。速度、剪切列为 MKM 规定区间的 RMS。最后两列是两个切向动量残差除以流向驱动冲量的绝对值，无百分数换算。",
    "",
    "|摩擦时间|流量|Cf|下壁 Cf|上壁 Cf|下壁速度|上壁速度|下壁剪切|上壁剪切|x 闭合|z 闭合|",
    "|---|" + "---:|" * 10,
]
near = [
    "",
    "## 近壁量",
    "",
    "以驱动摩擦速度归一化。总剪切由分子、已解析和 SGS 三项相加。第一、二格在验收区间以下。",
    "",
    "|摩擦时间|壁面|层|U⁺|MKM|ΔU⁺|分子|已解析|SGS|总计|",
    "|---|---|---|" + "---:|" * 7,
]
for name in ("transition", "formal"):
    entries = json.loads(Path(name + "_profiles.json").read_text())
    for key, entry in entries.items():
        v = entry["metrics"]
        metrics = [
            v[k] * 100
            for k in (
                "bulk_error",
                "cf_error",
                "low_cf_error",
                "high_cf_error",
                "low_velocity_rms",
                "high_velocity_rms",
                "low_mkm_stress_rms",
                "high_mkm_stress_rms",
            )
        ]
        lines.append(
            row(key, metrics) + f"{abs(v['balance']):.3e}|{abs(v['balance_z']):.3e}|"
        )
        if int(key.split("-")[1]) - int(key.split("-")[0]) == 10:
            for side in ("low", "high"):
                for j, r in zip((1, 2, 7), entry[side]["near"], strict=True):
                    near.append(
                        row(
                            f"{key}|{side}|{j}",
                            [
                                r["u_plus"],
                                r["mkm_u_plus"],
                                r["delta_u_plus"],
                                r["molecular_plus"],
                                -r["uv_plus"],
                                r["sgs_plus"],
                                r["total_plus"],
                            ],
                        )
                    )
Path("tables.md").write_text("\n".join(lines + near) + "\n")
