"""F3 level clocks, remapped source routing and AA state invariance."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from check_geometry import BASE, check, matrix, surface

WRAPPER = Path(__file__).resolve().parents[2] / "Benchmarks/TGV3D/rank_gpu.py"


def group(name, surfaces, interval, **window):
    fields = dict(
        surfaces=surfaces,
        interval=interval,
        start_l0_step=window.pop("start_step", interval),
        batch_frames=8,
        frames_per_file=64,
    )
    if "end_step" in window:
        fields["end_l0_step"] = window.pop("end_step")
    fields.update(window)
    return "".join(f"fwh.group.{name}.{k} = {v}\n" for k, v in fields.items())


def nested(levels):
    config = (
        BASE.replace("32 32 32", "16 16 16")
        + "grid.max_block_size_cells = 8\ngrid.blocking_factors = 2 2 2\nrefinement.mode = regions\n"
    )
    groups = ""
    frames = []
    for level in range(levels):

        def corner(x):
            return " ".join([str(x)] * 3)

        if level:
            for key, value in dict(
                level=level,
                lower_corner=corner(2 * level),
                upper_corner=corner(16 - 2 * level),
            ).items():
                config += f"refinement.r{level}.{key} = {value}\n"
        config += surface(
            f"b{level}",
            "box",
            lower_corner=corner(2 * level + 1),
            upper_corner=corner(15 - 2 * level),
        )
        interval = [1, 2, 3, 5][level]
        groups += group(f"g{level}", f"b{level}", interval, start_step=0)
        frames.extend(
            (f"g{level}", level, i) for i in range(0, 2 * (2**level) + 1, interval)
        )
    return config, groups, frames


def events(levels, steps):
    def advance(level, step):
        if level + 1 < levels:
            yield from advance(level + 1, 2 * step - 1)
            yield from advance(level + 1, 2 * step)
        yield (level, step)

    for step in range(1, steps + 1):
        yield from advance(0, step)


def exercise(args, folder):
    sizes = (1, 2) if args.max_ranks == 2 else (1, 2, 4)

    def invoke(ranks, *command, error=None):
        launcher = [args.mpiexec, "-n", str(ranks)]
        if args.gpus:
            launcher += ["--bind-to", "none"]
            if command[0] == args.sampler:
                launcher += ["python3", WRAPPER]
        result = subprocess.run(
            [*launcher, *map(str, command)],
            cwd=folder,
            env={**os.environ, "LBM_GPU_MAP": args.gpus},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=180,
        )
        check(
            (
                result.returncode == 0
                if error is None
                else result.returncode != 0 and error in result.stdout
            ),
            (command, error, result.stdout[-3000:]),
        )
        return result.stdout

    def prepare(name, config, groups):
        (folder / "pre").write_text(config.replace("unused", name))
        invoke(2, args.preprocess, "--config", "pre")
        (folder / "groups").write_text(groups)

    def compare(name, levels, steps, expected):
        reference = None
        for ranks in sizes:
            log = invoke(
                ranks,
                args.sampler,
                name,
                "groups",
                steps,
                1,
                int(ranks == args.max_ranks),
            )
            lines = [line.split() for line in log.splitlines()]
            frames = [row[1:6] for row in lines if row[:1] == ["FRAME"]]
            state = [row[1:] for row in lines if row[:1] == ["STATE"]]
            actual = [tuple(map(int, row[1:])) for row in lines if row[:1] == ["EVENT"]]
            check(actual == list(events(levels, steps)), (name, actual))
            check(
                sorted(
                    (name, int(level), int(step)) for name, level, step, _, _ in frames
                )
                == sorted(expected),
                frames,
            )
            check(
                all(
                    float(time) == int(step) / 2 ** int(level)
                    for _, level, step, time, _ in frames
                ),
                frames,
            )
            check(
                [(int(level), int(step)) for level, step, _ in state]
                == [(level, steps * 2**level) for level in range(levels)],
                state,
            )
            if reference is None:
                reference = (frames, state)
                errors = [
                    (float(row[6]), float(row[7]))
                    for row in lines
                    if row[:1] == ["FRAME"]
                ]
                print(
                    name,
                    "max interpolation error",
                    max(e[0] for e in errors),
                    "max initial error",
                    max(e[1] for e in errors),
                    flush=True,
                )
            check((frames, state) == reference, (name, ranks, frames, state))
            for row in lines:
                if row[:1] == ["FWH_PLAN"]:
                    print(name, ranks, *row, flush=True)
            if ranks == args.max_ranks:
                if name == "sparse":
                    check(
                        any(
                            row[:1] == ["RANK"] and int(row[3]) == 0 and int(row[6]) > 0
                            for row in lines
                        ),
                        log,
                    )
                baseline = invoke(ranks, args.sampler, name, "groups", steps, 0, 1)
                check(
                    [
                        line.split()[1:]
                        for line in baseline.splitlines()
                        if line.startswith("STATE ")
                    ]
                    == state,
                    name,
                )
        print("PASS", name, steps, len(expected), "frames", flush=True)
        return reference[0]

    base = BASE + "grid.max_block_size_cells = 16\ngrid.blocking_factors = 8 8 8\n"
    prepare(
        "mixed",
        base + matrix(),
        group("a", "box tube sphere oval", 1, start_step=0)
        + group("b", "box_half tube_half", 2, end_step=4294967296)
        + group("c", "sphere_half oval_half", 3, start_step=1, end_step=4),
    )
    mixed = compare(
        "mixed",
        1,
        5,
        [("a", 0, i) for i in range(6)]
        + [("b", 0, i) for i in (2, 4)]
        + [("c", 0, i) for i in (1, 4)],
    )
    # Add a finite upper bound while retaining the same phase, including exact
    # endpoints and an explicit upper bound above the 32-bit step limit.
    (folder / "groups").write_text(
        group("a", "box tube sphere oval", 1, start_step=0, end_step=5)
        + group("b", "box_half tube_half", 2, end_step=4294967296)
        + group("c", "sphere_half oval_half", 3, start_step=1, end_step=4)
    )
    by_time = invoke(2, args.sampler, "mixed", "groups", 5, 1, 1)
    check(
        [
            line.split()[1:6]
            for line in by_time.splitlines()
            if line.startswith("FRAME ")
        ]
        == mixed,
        by_time,
    )
    print("PASS equivalent windows", flush=True)
    prepare(
        "sparse",
        base + surface("patch", "sphere", center="12.3 8.1 8.3", radius=3.6),
        group("a", "patch", 1, start_step=0),
    )
    for steps in (0, 1, 2):
        compare("sparse", 1, steps, [("a", 0, i) for i in range(steps + 1)])
    (folder / "groups").write_text(group("late", "patch", 4294967296))
    late = invoke(2, args.sampler, "sparse", "groups", 2, 1, 0)
    check("FRAME " not in late and "STATE 0 2 " in late, late)
    print("PASS zero frames", flush=True)
    for levels in range(2, 5):
        config, groups, expected = nested(levels)
        name = f"nested{levels}"
        prepare(name, config, groups)
        compare(name, levels, 2, expected)
    for settings, error in [
        (group("a", "b0", 0), "integer >= 1"),
        (group("a", "b0", 9223372036854775808), "correct type"),
        (group("a", "b0 b0", 1), "duplicate FW-H surface"),
        (group("a", "unknown", 1), "missing"),
        (group("a", "b0", 1, expected_level=2), "retired FW-H key"),
        (group("a", "b0", 1, start_step=0, end_time=1), "retired FW-H key"),
        (group("a", "b0", 1, start_time=0.3, end_time=0.4), "retired FW-H key"),
    ]:
        (folder / "groups").write_text(settings)
        invoke(1, args.sampler, "nested4", "groups", 1, 1, 0, error=error)
    print("PASS invalid groups", flush=True)

    # Use the application's automatic mapping and package initial state.
    from check_package import fixed

    def application(name, config, settings, level):
        prepare(name, config, settings)
        reference = None
        for ranks in sizes:
            log = invoke(ranks, args.sampler, name, "groups", 2, "package", 0)
            frames = [
                line.split()[1:6]
                for line in log.splitlines()
                if line.startswith("FRAME ")
            ]
            check(
                [(g, int(lvl), int(step)) for g, lvl, step, _, _ in frames]
                == [("a", level, i) for i in range(2 * 2**level + 1)],
                log,
            )
            if reference is None:
                reference = frames
            check(frames == reference, (name, ranks, frames))
        print("PASS application", name, flush=True)

    patch = surface("patch", "sphere", center="12.3 8.1 8.3", radius=3.6)
    application(
        "forced",
        base
        + "force.density_x = 0.00001\n"
        + patch
        + patch.replace(".patch.", ".second."),
        group("a", "patch second", 1, start_step=0),
        0,
    )
    solid = fixed(folder).replace(
        "package.directory = package", "package.directory = unused"
    )
    solid = solid.replace(
        "x_min.type = periodic", "x_min.type = velocity_inlet"
    ).replace("x_max.type = periodic", "x_max.type = density_outlet")
    solid += "boundary.reference_density = 1\nsponge.x_min.thickness_cells = 1\n"
    application(
        "wall",
        solid + surface("ball", "sphere", center="8 8 8", radius=4.9),
        group("a", "ball", 1, start_step=0),
        1,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("preprocess", type=Path)
    parser.add_argument("sampler", type=Path)
    parser.add_argument("--mpiexec", default="mpiexec")
    parser.add_argument(
        "--gpus", default="", help="CUDA IDs in rank order, e.g. 0,1,2,3"
    )
    parser.add_argument("--max-ranks", choices=(2, 4), type=int, default=4)
    options = parser.parse_args()
    options.preprocess = options.preprocess.resolve()
    options.sampler = options.sampler.resolve()
    with tempfile.TemporaryDirectory() as directory:
        exercise(options, Path(directory))
