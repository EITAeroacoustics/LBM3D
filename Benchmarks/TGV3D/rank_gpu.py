"""Select one allocated GPU per local Open MPI rank before MPI_Init."""

import os
import sys


def selected_devices(env, count, default=""):
    """Choose one device per local rank without widening a scheduler mask."""
    mask = env.get("CUDA_VISIBLE_DEVICES")
    mapping = env.get("LBM_GPU_MAP", default if mask is None else mask)
    devices = [item.strip() for item in mapping.split(",")[:count]]
    if count < 1 or not all(devices) or len(set(devices)) != count:
        sys.exit("LBM_GPU_MAP needs one distinct GPU per active local rank")
    if mask is not None and not set(devices).issubset(map(str.strip, mask.split(","))):
        sys.exit("LBM_GPU_MAP requests a GPU outside CUDA_VISIBLE_DEVICES")
    return devices


def single_gpu_env(env, device=None):
    """Pin a serial solver to an allocated device, honoring explicit CLI choices."""
    if device is None:
        device = selected_devices(env, 1, "0")[0]
    else:
        device = str(device)
        if "LBM_GPU_MAP" in env and device not in map(
            str.strip, env["LBM_GPU_MAP"].split(",")
        ):
            raise ValueError("requested GPU is outside LBM_GPU_MAP")
        selected_devices(dict(env, LBM_GPU_MAP=device), 1)
    return dict(env, LBM_GPU_MAP=device, CUDA_VISIBLE_DEVICES=device)


def launch_prefix(env, ranks, *, gpu, unbound=False):
    """Return the command prefix and private environment for a local test."""
    if gpu and ranks == 1:
        return [], single_gpu_env(env)
    child = dict(env)
    prefix = []
    if ranks > 1:
        prefix = ["mpirun"]
        if unbound:
            prefix.extend(["--bind-to", "none"])
        prefix.extend(["-np", str(ranks)])
    if gpu:
        devices = selected_devices(env, ranks, "0,1,2,3")
        child["LBM_GPU_MAP"] = ",".join(devices)
        prefix.extend([sys.executable, os.path.abspath(__file__)])
    elif ranks < 1:
        raise ValueError("positive rank count required")
    return prefix, child


def assigned_device(env):
    rank = int(env["OMPI_COMM_WORLD_LOCAL_RANK"])
    count = int(env.get("OMPI_COMM_WORLD_LOCAL_SIZE", rank + 1))
    if not 0 <= rank < count:
        sys.exit("Invalid Open MPI local rank")
    return selected_devices(env, count)[rank]


if __name__ == "__main__":
    if sys.argv[1:2] == ["--require-unbound"]:
        # The launcher can set a per-task mask after the parent starts.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            sys.exit("remove gpu_maps to respect launcher CUDA_VISIBLE_DEVICES")
        del sys.argv[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_device(os.environ)
    os.execv(sys.argv[1], sys.argv[1:])
