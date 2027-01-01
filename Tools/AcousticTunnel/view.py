"""Generate a portable, static trial summary with no network dependencies."""

import csv
import json
from pathlib import Path
import sys


def chart(series, unit):
    pts = [p for _, xy in series for p in xy]
    xs, ys = zip(*pts)
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(0, min(ys)), max(0, max(ys))

    def x(v):
        return 79 + 530 * (v - x0) / (x1 - x0 or 1)

    def y(v):
        return 161 - 129 * (v - y0) / (y1 - y0 or 1)

    out = ['<svg viewBox="0 0 640 214">']
    colors = ("#047c78", "#2255a1", "#bc6418")
    for v in [y0, (y0 + y1) / 2, y1]:
        out.append(
            f'<path d="M78 {y(v)}H610" stroke="#d0d9dc"/><text x="70" y="{y(v) + 4}" text-anchor="end">{v:.3g}</text>'
        )
    for i, (label, xy) in enumerate(series):
        path = " ".join(f"{x(a):.2f},{y(b):.2f}" for a, b in xy)
        out.append(
            f'<polyline points="{path}" fill="none" stroke="{colors[i]}" stroke-width="2"/><text x="{232 + 125 * i}" y="17" fill="{colors[i]}">━ {label}</text>'
        )
    for v in [x0, (x0 + x1) / 2, x1]:
        out.append(f'<text x="{x(v)}" y="182" text-anchor="middle">{v:.2f}</text>')
    return (
        "".join(out)
        + f'<text x="16" y="17">{unit}</text><text x="344" y="205" text-anchor="middle">时间 (μs)</text></svg>'
    )


def layout(root, s, wake_x_m):
    import struct

    # Both views use the same box relative to the reference point.
    cx, cy, _ = s["origin"]
    lo, hi = s["box"]
    dx, dy = lo[0] - cx, cy - hi[1]
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    wake_x = 275 + 100 * (wake_x_m / s["inputs"]["length_unit_m"] - cx)
    data = (root / "body.stl").read_bytes()
    faces = []
    for k in range(96, len(data), 50):
        points = " ".join(
            f"{275 + 100 * (x - cx):.2f},{225 + 100 * (cy - y):.2f}"
            for x, y, _ in struct.iter_unpack("<fff", data[k : k + 36])
        )
        faces.append(
            f'<polygon points="{points}" stroke="#047c78" stroke-width=".5" fill="#047c78"/>'
        )
    r = s["receiver_radius"]
    scale = 155 / max(r, 16)
    size = 32 * scale
    radius = r * scale
    return f"""<article style="grid-column:1/-1"><h2>试验布置 · 沿 z 轴俯视</h2>
    <svg viewBox="0 0 1060 450" style="font-size:17px">
    <rect x="75" y="25" width="400" height="400" fill="#f1f6f7"/>
    <rect x="{275 + 100 * dx}" y="{225 + 100 * dy}" width="{100 * width}" height="{100 * height}" fill="none" stroke="#2255a1" stroke-width="2" stroke-dasharray="5 4"/>
    {"".join(faces)}
    <path d="M{wake_x:g} 40V390" stroke="#bc6418" stroke-width="2"/>
    <path d="M90 225H150l-10 -6m10 6l-10 6" fill="none" stroke="#133544" stroke-width="2"/>
    <text x="94" y="208">+x</text><text x="178" y="111">固定包络盒</text><text x="325" y="373">尾迹截面</text>
    <text x="90" y="52">最细层　4 × 4</text>
    <g transform="translate(770,220)"><rect x="{-size / 2}" y="{-size / 2}" width="{size}" height="{size}" stroke="#92a7b0" fill="#f7f9fa"/>
    <path d="M{-radius} 0H{radius}M0 0V{-radius}" stroke="#56727c" stroke-dasharray="4 3"/>
    <rect x="{scale * dx}" y="{scale * dy}" width="{scale * width}" height="{scale * height}" fill="#047c78"/>
    <text x="0" y="32" text-anchor="middle">参考原点</text>
    <circle cx="{-radius}" cy="0" r="6" fill="#bc6418"/><text text-anchor="end" x="{-radius - 12}" y="6">逆流</text>
    <circle cx="{radius}" cy="0" r="6" fill="#047c78"/><text x="{radius + 12}" y="6">顺流</text>
    <circle cx="0" cy="{-radius}" r="6" fill="#2255a1"/><text x="0" y="{-radius - 12}" text-anchor="middle">横向</text></g>
    <text x="645" y="395">全域与测点　·　+ y 向上</text></svg>
    <p>左图来自本次 STL，长度按无量纲格距表示。右图测点以 {tuple(s["origin"])} 为中心，源区方框表示包络。</p></article>"""


def render(root):
    data = json.loads((root / "review.json").read_text())
    s = data["plan"]
    p = s["inputs"]

    def read(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    labels = {"downstream": "顺流", "side": "横向", "upstream": "逆流"}
    sound = {(surface, name): [] for surface in ("solid", "box") for name in labels}
    for row in read("listen/pressure_si.csv"):
        if row["domain"] == "time":
            sound[row["surface"], row["id"]].append(
                (float(row["seconds_or_Hz"]) * 1e6, float(row["real_Pa"]))
            )

    def traces(surface):
        return chart(
            [(label, sound[surface, name]) for name, label in labels.items()], "Pa"
        )

    force = chart(
        [
            (
                "物体受力",
                [
                    (float(r["time_s"]) * 1e6, float(r["Fx_N"]) * 1000)
                    for r in read("loads.csv")
                ],
            )
        ],
        "mN",
    )
    wall = chart(
        [
            (
                "迎风面元",
                [
                    (float(r["time_s"]) * 1e6, float(r["wall_fluctuation_Pa"]))
                    for r in read("wall.csv")
                ],
            )
        ],
        "Pa",
    )
    flow = data["flow"]
    scores = [(k, v) for k, v in flow.items() if isinstance(v, dict)]
    table = "".join(
        f"<tr><td>{name}</td><td>{v['samples']}</td><td>{v['max_ma']:.6f}</td><td>{v['peak_step']}</td><td>{v['min_f']:.6f}</td></tr>"
        for name, v in scores
    )
    resource = data["resources"]
    cpu = resource.get("solver_backend", "cuda") == "cpu"
    memory = (
        f"CPU 主进程峰值 RSS {resource['rss_peak'] / 2**20:.1f} MiB"
        if cpu
        else f"单卡日志最大显存 {resource['device_max_logged'] / 2**20:.1f} MiB"
    )
    route = "跨秩" if cpu else "跨卡"
    restored = (
        f"已逐位核对{route} AA，并比对声压 CSV"
        if "restored" in data
        else f"未核对{route}恢复"
    )
    coverage = (
        "已覆盖三个细层的全部细步"
        if flow["fine_coverage"]
        else "仅有粗步同步极值，未核对细步峰值"
    )
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>exaflow · 风洞 P0</title>
<style>body{margin:0 auto;padding:32px 4%;max-width:1200px;background:#f2f6f6;color:#133544;font:16px/1.65 system-ui,sans-serif}h1,h2,h3,p{margin:6px 0 14px}h1{font-size:clamp(24px,4vw,36px)}h2{font-size:21px}b{color:#057671}aside{padding:14px 20px;background:#fff1d7;border-left:4px solid #bf6d23;margin:16px 0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,455px),1fr));gap:15px}article{padding:18px 22px;background:white;border:1px solid #dce6e7;border-radius:10px}svg{width:100%;font:14px system-ui}table{width:100%;font-size:14px;text-align:left;border-collapse:collapse}th,td{border-bottom:1px solid #d5e3e3;padding:7px 2px}p{font-size:15px}small{color:#56727c} </style>
<b>EXAFLOW　/　数值声学风洞　 ·　 P0</b><h1>静止非凸单体 · 启动段流程复核</h1>"""
    html += f"""<p>来流 {p["velocity_m_s"]:.4f} m/s　·　Re {s["re"]:.2f}　·　入口 Ma {s["ma"]:.5f}　·　Smagorinsky LES　·　四层固定网格</p>
    <aside><strong>仅验证流程。</strong> {s["steps"]} 粗步只覆盖 {data["convective_times"]:.3f} D/U，包含启动瞬态。以下时程用于核对单位、方向和数据衔接，不能判定工程声压级、稳态阻力或方案优劣。</aside>
    <main>{layout(root, s, data["wake"]["actual_x_m"])}<article><h2>流场与归档</h2><p>{coverage}。{restored}。</p>
    <table><tr><th>范围</th><th>步数</th><th>最大 Ma</th><th>峰值步</th><th>最小 f</th></tr>{table}</table>
    <p>最大相对质量残差 {flow["max_abs_relative_residual"]:.3g}。尾迹截面实际位置 x = {data["wake"]["actual_x_m"] * 1000:.4g} mm。</p></article>
    <article><h2>采集与回放</h2><p>固壁 {data["surfaces"]["solid"]["rows"]:,} 面元，闭合盒 {s["box_panels"]:,} 面元。三点距参考原点 {1000 * p["receiver_radius_m"]:.3g} mm，分别位于 +x、+y、−x。</p>
    <p>采样率 {s["sample_hz"] / 1000:.3f} kHz　·　源频点间隔 {s["df_hz"] / 1000:.3f} kHz。两种积分面各自取三点共同窗，时轴及纵轴分别标定，禁止直接相加。</p>
    <p>运行段 {resource["run_s"]:.3f} s，含诊断与 I/O。{memory}。</p></article>
    <article><h2>流向力</h2>{force}</article><article><h2>壁面压力扰动</h2>{wall}</article>
    <article><h2>固壁 FW-H · 测点声压</h2>{traces("solid")}</article><article><h2>包络盒 FW-H · 测点声压</h2>{traces("box")}</article></main>
    <p><small>物理换算按试验单给定尺度。静止自由场模型采用均匀背景流，忽略黏性牵引及体四极子积分。测点间不做插值。精确数值与适用范围见 review.json 和 CSV 文件。</small></p></html>"""
    (root / "report.html").write_text(html)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
