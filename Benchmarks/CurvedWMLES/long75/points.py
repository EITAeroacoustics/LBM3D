import os
from pathlib import Path

import numpy as np
from T36_near_wall import read_fluid_cells

for d, n in [(48, 10736), (72, 24296), (96, 43256)]:
    package = Path(os.environ["ROOT"]) / f"d{d}/package"
    lev, c = read_fluid_cells(package)
    h = 12 / d
    cuts = np.array([(*k, *v) for k, v in sorted(c.items()) if v[0] > 0])
    print(d, lev, len(cuts), cuts[:, 3].min(), cuts[:, 3].max(), h**3, flush=True)
    assert lev == 3 and len(cuts) == n
    np.savetxt(
        f"d{d}.csv", (cuts[:, :3] + 0.5) * h, delimiter=",", header="x,y,z", comments=""
    )
    np.save(f"d{d}.npy", cuts)
