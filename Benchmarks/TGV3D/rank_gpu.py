"""Select one allocated GPU per local Open MPI rank before MPI_Init."""

import os
import re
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


def local_core(rank, allowed, local_cpus, topology):
    """Select a physical core within both the task and device CPU masks."""
    nearby = set()
    for item in local_cpus.split(","):
        ends = [int(value) for value in item.split("-")]
        nearby.update(range(ends[0], ends[-1] + 1))
    cores = {}
    for cpu in sorted(nearby & allowed):
        siblings = topology / f"cpu{cpu}/topology/thread_siblings_list"
        cores.setdefault(siblings.read_text().strip(), cpu)
    if not cores:
        raise ValueError("GPU has no local CPU in this task's affinity mask")
    return list(cores.values())[rank % len(cores)]


def bind_local_core(env):
    """Resolve CUDA ordinal zero *after* rank masking, before exec/MPI_Init."""
    import ctypes
    import socket
    from pathlib import Path

    driver = ctypes.CDLL("libcuda.so.1")
    pci = ctypes.create_string_buffer(32)
    if driver.cuInit(0) or driver.cuDeviceGetPCIBusId(pci, len(pci), 0):
        raise RuntimeError("CUDA could not resolve the assigned GPU PCI address")
    bus = pci.value.decode().lower()
    local = Path("/sys/bus/pci/devices") / bus / "local_cpulist"
    rank = int(env["OMPI_COMM_WORLD_LOCAL_RANK"])
    cpu = local_core(
        rank,
        os.sched_getaffinity(0),
        local.read_text(),
        Path("/sys/devices/system/cpu"),
    )
    os.sched_setaffinity(0, {cpu})
    siblings = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    print(
        f"LBM_AFFINITY rank={env['OMPI_COMM_WORLD_RANK']} host={socket.gethostname()} "
        f"pci={bus} cpu={cpu} siblings={siblings.read_text().strip()}",
        flush=True,
    )


def checked_affinity(text, ranks):
    """Do not attribute a run with oversubscribed cores to local binding."""
    records = re.findall(
        r"LBM_AFFINITY rank=(\d+) host=(\S+) pci=(\S+) cpu=(\d+) siblings=(\S+)",
        text,
    )
    if sorted(int(row[0]) for row in records) != list(range(ranks)):
        raise ValueError("expected one CPU affinity record per rank")
    for index in (2, 4):
        if len({(row[1], row[index]) for row in records}) != ranks:
            raise ValueError("shared GPU or physical core in local CPU binding")
    return sorted(records)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--require-unbound"]:
        # The launcher can set a per-task mask after the parent starts.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            sys.exit("remove gpu_maps to respect launcher CUDA_VISIBLE_DEVICES")
        del sys.argv[1]
    os.environ["CUDA_VISIBLE_DEVICES"] = assigned_device(os.environ)
    if sys.argv[1:2] == ["--bind-local-core"]:
        del sys.argv[1]
        bind_local_core(os.environ)
    os.execv(sys.argv[1], sys.argv[1:])
