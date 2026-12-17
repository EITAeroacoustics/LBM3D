"""Read uniform, zero-origin Cartesian sections for regression checks."""


def plane_rows(path):
    import h5py
    import numpy as np

    assert path.is_file()
    with h5py.File(path.with_suffix(".h5")) as field:
        faces = field["connectivity"][:].reshape(-1, 6)
        assert np.all(faces[:, :2] == [3, 4])
        centers = field["points"][:][faces[:, 2:]].mean(axis=1)
        indices = np.floor(centers / field["cell_width"][:].reshape(-1, 1)).astype(int)
        values = np.column_stack((indices, field["rho"][:], field["velocity"][:]))
    return [
        dict(zip(("i", "j", "k", "rho", "ux", "uy", "uz"), row, strict=True))
        for row in values
    ]
