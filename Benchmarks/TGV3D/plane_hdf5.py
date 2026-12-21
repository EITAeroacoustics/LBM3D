"""Read uniform, zero-origin Cartesian sections for regression checks."""


def plane_rows(path):
    from pathlib import Path
    import runpy
    import numpy as np

    if not path.is_file():
        raise FileNotFoundError(path)
    module = Path(__file__).with_name("subfiles.py")
    if not module.exists():
        module = module.resolve().parents[2] / "Postprocess/FWH/subfiles.py"
    reader = runpy.run_path(str(module))["archive"]
    with reader(path.with_suffix(".h5")) as field:
        faces = field["connectivity"][:].reshape(-1, 6)
        if not np.all(faces[:, :2] == [3, 4]):
            raise ValueError(f"Expected quadrilateral plane cells in {path}")
        centers = field["points"][:][faces[:, 2:]].mean(axis=1)
        indices = np.floor(centers / field["cell_width"][:].reshape(-1, 1)).astype(int)
        values = np.column_stack((indices, field["rho"][:], field["velocity"][:]))
    return [
        dict(zip(("i", "j", "k", "rho", "ux", "uy", "uz"), row, strict=True))
        for row in values
    ]
