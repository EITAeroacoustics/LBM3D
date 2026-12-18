"""Check the common statistical interval and compare the two trajectories separately."""

import json
from pathlib import Path


def read(path):
    return json.loads(Path(path + ".json").read_text())


def inspect(name):
    data = read(name + "/t190")
    if (data["begin"], data["end"]) != (180, 190):
        raise ValueError("window")
    result = {k: data[k] for k in ("full", "health", "flags", "starts")}
    result["worst"] = {k: max(abs(x[k]) for x in data["blocks"]) for k in data["full"]}
    result["shortwave"] = {}
    for label in ("rho", "u", "w"):
        peaks = []
        for end in range(150, 191, 10):
            r = read("pair" + str(end))[name]["modes"]
            peaks.append(
                max(v["fraction"][1] for k, v in r.items() if "_" + label + "_" in k)
            )
        result["shortwave"][label] = peaks
    delta = {}
    for end in range(150, 191, 10):
        delta[end] = read("seam" + str(end))[name]
    result["restart_max"] = max(delta.values())
    return result


if __name__ == "__main__":
    report = {case: inspect(case) for case in ("long", "reverse")}
    report["difference_long_minus_reverse"] = {
        key: value - report["reverse"]["full"][key]
        for key, value in report["long"]["full"].items()
    }
    for name in ("long", "reverse"):
        r = report[name]
        print(name, r["flags"], r["health"])
        print(r["worst"])
        print(r["shortwave"])
        print(
            {
                k: round(v["effective"], 2)
                for k, v in r["starts"]["180"]["correlation"].items()
            }
        )
    Path("paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
