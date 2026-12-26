"""CPU design sheet for a fixed, four-level P0 wind-tunnel demonstrator."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
import struct
from functools import lru_cache

HERE = Path(__file__).resolve().parent
BOX = ((15, 15, 15), (17.25, 17, 17))
CENTER = (16, 16, 16)
SIDES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
BOUNDARIES = dict(zip(SIDES, ("velocity_inlet", "density_outlet", *["far_field"] * 4)))
VELOCITIES = {
    "initial.velocity",
    *(f"boundary.{k}.velocity" for k, v in BOUNDARIES.items() if v != "density_outlet"),
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@lru_cache(maxsize=1)
def archive_tools():
    return runpy.run_path(str(HERE.parents[1] / "Postprocess/FWH/subfiles.py"))


def sha(path):
    digest = hashlib.sha256()
    paths = [path]
    if path.suffix == ".h5" and archive_tools()["storage_driver"](path) == "subfiling":
        with archive_tools()["Stripes"](path) as stripes:
            paths.extend([stripes.config, *stripes.paths])
    for part in paths:
        with part.open("rb") as file:
            for block in iter(lambda: file.read(1048576), b""):
                digest.update(block)
    return digest.hexdigest()


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def near(a, b):
    return (
        math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-12 * max(1, abs(b))
    )


def design(p):
    require(isinstance(p, dict), "trial must be a JSON object")
    fields = json.loads((HERE / "trial.json").read_text())
    require(
        p.keys() == fields.keys(),
        f"missing or extra inputs: {p.keys() ^ fields.keys()}",
    )
    require(p["stl_unit"] in ("m", "mm"), "stl_unit must be m or mm")

    def positive(v):
        return type(v) in (int, float) and math.isfinite(v) and v > 0

    for key, v in p.items():
        if key not in ("band_hz", "stl_unit"):
            require(positive(v), f"positive finite {key} required")
    length = p["length_unit_m"]
    speed = p["sound_m_s"] * math.sqrt(3)
    require(positive(speed) and positive(length * speed), "invalid unit scales")
    time = length / speed
    require(positive(time), "invalid time unit")
    nu = p["viscosity_m2_s"] / (length * speed)
    require(positive(nu), "invalid molecular viscosity")
    u = p["velocity_m_s"] / speed
    ma = u * math.sqrt(3)
    re = u * p["diameter_m"] / length / nu
    require(ma < 0.3, "inlet Ma >= 0.3")
    require(
        near(re, p["velocity_m_s"] * p["diameter_m"] / p["viscosity_m2_s"])
        and near(ma, p["velocity_m_s"] / p["sound_m_s"]),
        "Re/Ma mismatch",
    )
    require(positive(speed * speed), "invalid velocity scale")
    pressure = p["density_kg_m3"] * speed**2
    require(positive(pressure), "invalid pressure unit")
    tau = [0.5 + 3 * nu * 2**i for i in range(4)]
    require(all(math.isfinite(v) and v > 0.5 for v in tau), "invalid molecular tau")
    n, s = p["steps"], p["stride"]
    require(
        type(n) is int and type(s) is int and 16 <= n <= 512 and n % s == 0,
        "P0 needs 16..512 steps ending on sample clock",
    )
    band = p["band_hz"]
    require(
        isinstance(band, list)
        and len(band) == 2
        and all(map(positive, band))
        and band[0] < band[1],
        "invalid band_hz",
    )
    fs = 1 / (s * time)
    frames = n // s
    df = fs / frames
    require(band[1] < fs / 2, "band reaches Nyquist")
    require(df <= p["max_spacing_hz"], "insufficient frequency resolution")
    bins = [k for k in range(1, (frames + 1) // 2) if band[0] <= k * df <= band[1]]
    require(bins, "no direct bin in band")
    r = p["receiver_radius_m"] / length
    extent = math.dist(CENTER, BOX[1])
    require(positive(r) and r > extent, "observer inside enclosure bound")
    # All panels are within extent of the reference center. Bound arrival
    # time spread across all directions of uniform mean flow.
    spread = (r + extent) / (1 / math.sqrt(3) - u) - (r - extent) / (
        1 / math.sqrt(3) + u
    )
    usable = frames - math.ceil(spread / s) - 4
    require(usable >= 2, "insufficient common reception window")
    panels = 2 * sum(
        round((BOX[1][i] - BOX[0][i]) * 8) * round((BOX[1][i - 1] - BOX[0][i - 1]) * 8)
        for i in range(3)
    )
    return dict(
        inputs=p,
        velocity_unit_m_s=speed,
        time_unit_s=time,
        pressure_unit_pa=pressure,
        nu=nu,
        u=u,
        ma=ma,
        re=re,
        tau=tau,
        steps=n,
        stride=s,
        frames=frames,
        sample_hz=fs,
        df_hz=df,
        bins=bins,
        frequencies_hz=[k * df for k in bins],
        period_samples_min=fs / band[1],
        box_panels=panels,
        receiver_radius=r,
        conservative_samples=usable,
        minimum_frames=math.ceil(fs / p["max_spacing_hz"]),
        box=list(map(list, BOX)),
        origin=list(CENTER),
        scope="workflow_only",
    )


def geometry(stl, p):
    # Check the declared facet count and budget before allocating the buffer.
    with stl.open("rb") as source:
        header = source.read(84)
        require(len(header) == 84, "binary STL size")
        count = struct.unpack_from("<I", header, 80)[0]
        size = 84 + 50 * count
        require(count and size == stl.stat().st_size, "binary STL size")
        require(size < p["ram_limit_mib"] * 1024**2, "STL exceeds host budget")
        data = bytearray(size)
        source.seek(0)
        require(source.readinto(data) == size and not source.read(1), "binary STL size")
    scale = {"m": 1.0, "mm": 1.0e-3}[p["stl_unit"]] / p["length_unit_m"]
    lo, hi = [math.inf] * 3, [-math.inf] * 3
    for k in range(96, len(data), 50):
        for j in (0, 12, 24):
            xyz = [v * scale for v in struct.unpack_from("<fff", data, k + j)]
            require(
                all(
                    BOX[0][i] + 0.25 <= v <= BOX[1][i] - 0.25 for i, v in enumerate(xyz)
                ),
                "STL units, location or box clearance",
            )
            struct.pack_into("<fff", data, k + j, *xyz)
            for axis, value in enumerate(xyz):
                lo[axis] = min(lo[axis], value)
                hi[axis] = max(hi[axis], value)
    require(
        math.isclose(
            (hi[1] - lo[1]) * p["length_unit_m"], p["diameter_m"], rel_tol=1.0e-5
        ),
        "transverse D mismatch",
    )
    return data, [lo, hi]


def receiver_points(radius):
    require(radius > math.dist(CENTER, BOX[1]), "observer inside enclosure bound")
    x, y, z = CENTER
    return {
        "downstream": (x + radius, y, z),
        "side": (x, y + radius, z),
        "upstream": (x - radius, y, z),
    }


def receivers(radius):
    return "id,x,y,z\n" + "".join(
        f"{name},{x},{y},{z}\n" for name, (x, y, z) in receiver_points(radius).items()
    )


def flow_keys(text, speed, *, generate=False):
    """Check the prescribed P0 inlet, initial state and far fields by key."""
    required = {
        "case.type": "fixed_stl",
        "grid.cell_counts": "32 32 32",
        **{f"boundary.{k}.type": v for k, v in BOUNDARIES.items()},
        **dict.fromkeys(VELOCITIES, None),
        "initial.density": 1,
        **{
            f"boundary.{side}.density": 1
            for side, kind in BOUNDARIES.items()
            if kind != "velocity_inlet"
        },
    }
    lines = text.splitlines()
    seen = set()
    for i, line in enumerate(lines):
        content, comment, tail = line.partition("#")
        key, sep, value = content.partition("=")
        key = key.strip()
        if key not in required:
            continue
        require(sep and key not in seen, f"bad or repeated {key}")
        seen.add(key)
        if key.endswith(".density"):
            # The SI pressure conversion assumes a unit lattice reference density.
            require(near(float(value), required[key]), f"inconsistent {key}")
        elif key in VELOCITIES:
            if generate:
                lines[i] = f"{key} = {speed} 0 0" + (" #" + tail if comment else "")
            else:
                require(
                    len(value.split()) == 3
                    and all(
                        near(float(a), b) for a, b in zip(value.split(), (speed, 0, 0))
                    ),
                    f"inconsistent {key}",
                )
        else:
            require(" ".join(value.split()) == required[key], f"unexpected {key}")
    require(
        seen == required.keys(), f"missing P0 keys: {sorted(required.keys() - seen)}"
    )
    return "\n".join(lines) + "\n"


def run_config(sheet, stop=None, *, sample=True):
    n = sheet["steps"]
    cfg = f"""package.directory = package
fluid.kinematic_viscosity = {sheet["nu"]}
turbulence.model = smagorinsky
turbulence.cs = 0.1
turbulence.filter_width_ratio = 1
wall.model = resolved
run.max_steps = {stop if stop is not None else n}
log.metrics_interval_steps = 1
log.resource_usage = 1
log.open_mass_balance = 1
loads.interval_steps = 1
checkpoint.hdf5_driver = auto
checkpoint.prefix = state
checkpoint.interval = {n - 3}
surface.output = surface
plane.axis = x
plane.position = 17.5
plane.output = wake
"""
    if not sample:
        return cfg
    return (
        cfg
        + f"""surface_sampling.output = fwh
surface_sampling.bodies = solid
surface_sampling.interval_steps = {sheet["stride"]}
surface_sampling.box.shape = box
surface_sampling.box.lower_corner = {" ".join(map(str, BOX[0]))}
surface_sampling.box.upper_corner = {" ".join(map(str, BOX[1]))}
"""
    )


def job_config(sheet, archive="fwh.xdmf"):
    return f"""input.file = {archive}
observer.file = observers.csv
estimate.surfaces = solid box
reference.velocity = {sheet["u"]} 0 0
frequency.bins = {" ".join(map(str, sheet["bins"]))}
"""


def prepare(config, examples, out, stl=None):
    p = json.loads(config.read_text())
    sheet = design(p)
    source = stl or examples / "NonconvexSTL/body.stl"
    data, sheet["bbox"] = geometry(source, p)
    u = sheet["u"]
    t = examples / "FixedSTL/external.inputs"
    pre = flow_keys(t.read_text(), u, generate=True)
    out.mkdir(parents=True, exist_ok=False)
    (out / "body.stl").write_bytes(data)
    for key, text in [
        ("preprocess.inputs", pre),
        ("run.inputs", run_config(sheet)),
        ("job.inputs", job_config(sheet)),
        ("observers.csv", receivers(sheet["receiver_radius"])),
    ]:
        (out / key).write_text(text)
    sheet["inputs_sha256"] = {q.name: sha(q) for q in sorted(out.iterdir())}
    sheet["original_stl_sha256"] = sha(source)
    sheet["template_sha256"] = sha(t)
    save(out / "plan.json", sheet)
    return sheet


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("examples", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stl", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.config, args.examples, args.out, args.stl), indent=2))
