"""Write a small named receiver array for MPI postprocessing tests."""


def write_observers(folder, coordinates):
    tokens = coordinates.split()
    assert len(tokens) % 3 == 0
    lines = ["id,x,y,z"]
    for i in range(0, len(tokens), 3):
        lines.append(f"mic_{i // 3}," + ",".join(tokens[i : i + 3]))
    (folder / "observers.csv").write_text("\n".join(lines) + "\n")
