"""Select one allocated GPU per local Open MPI rank before MPI_Init."""

import os
import sys


def assigned_device(env):
    rank = int(env["OMPI_COMM_WORLD_LOCAL_RANK"])
    count = int(env.get("OMPI_COMM_WORLD_LOCAL_SIZE", rank + 1))
    mask = env.get("CUDA_VISIBLE_DEVICES")
    mapping = env.get("LBM_GPU_MAP", mask or "")
    devices = [item.strip() for item in mapping.split(",")[:count]]
    if not 0 <= rank < count or not all(devices) or len(set(devices)) != count:
        sys.exit("LBM_GPU_MAP needs one distinct GPU per active local rank")
    if mask is not None and not set(devices).issubset(map(str.strip, mask.split(","))):
        sys.exit("LBM_GPU_MAP requests a GPU outside CUDA_VISIBLE_DEVICES")
    return devices[rank]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--require-unbound"]:
        # The launcher can set a per-task mask after the parent starts.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            sys.exit("remove gpu_maps to respect launcher CUDA_VISIBLE_DEVICES")
        del sys.argv[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_device(os.environ)
    os.execv(sys.argv[1], sys.argv[1:])
