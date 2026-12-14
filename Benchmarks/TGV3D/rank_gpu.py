"""Select one GPU per local MPI rank before the solver calls MPI_Init."""

import os
import sys


if sys.argv[1] == "--require-unbound":
    # The launcher can also set a per-task mask after the parent starts.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        sys.exit("remove gpu_maps to respect launcher CUDA_VISIBLE_DEVICES")
    del sys.argv[1]

devices = os.environ["LBM_GPU_MAP"].split(",")
rank = int(os.environ["OMPI_COMM_WORLD_LOCAL_RANK"])
os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
os.execv(sys.argv[1], sys.argv[1:])
