"""Private synchronous protocol for one optional AMReX integration worker."""

import os
import struct
import subprocess

import numpy as np

KERNEL_LIMIT = 2**31 - 1
# CUDA staging uses one pinned MiB. Include it and the larger runtime allowance
# in the host forecast even when the as-yet-unstarted worker will run on CPU.
STAGING_BYTES = 1 << 20
WORKER_OVERHEAD = (640 << 20) + STAGING_BYTES


def fixed_buffers(panels, observers, end):
    """Match Fixed::Prepare before allocating any propagation vectors."""
    if min(panels, observers, end) <= 0 or max(panels, end) * observers > KERNEL_LIMIT:
        raise ValueError(
            f"FW-H native fixed window exceeds kernel limits: panels={panels}, "
            f"observers={observers}, end={end}, max(panels,end)*observers "
            f"must be in 1..{KERNEL_LIMIT}"
        )
    return 8 * 9 * panels * observers, 8 * end * observers, 8 * 8 * panels


def rotor_buffers(panels):
    """Rotor::Evaluate reuses one input/output pair across observers."""
    if not 0 < panels <= KERNEL_LIMIT:
        raise ValueError(f"FW-H native rotor exceeds kernel limits: panels={panels}")
    return 8 * 10 * panels, 8 * 4 * panels


def fixed_bytes(panels, observers, end):
    return sum(fixed_buffers(panels, observers, end))


def rotor_bytes(panels):
    return sum(rotor_buffers(panels))


def reserve_window(hello, env, devices, required):
    # CPU, managed memory and older workers don't advertise a device limit.
    if hello in (b"FWH1 cpu\n", b"FWH1 cuda\n"):
        return hello.split()[1].decode()
    fields = hello.split()
    if (
        len(fields) not in (4, 5)
        or fields[:2] != [b"FWH1", b"cuda"]
        or not hello.endswith(b"\n")
    ):
        raise ValueError("FW-H native worker initialization failed")
    ordinal, capacity = map(int, fields[2:4])
    if ordinal < 0 or capacity <= 0:
        raise ValueError("invalid FW-H worker device information")
    if len(fields) == 5:
        alignment = int(fields[4])
        if alignment <= 0 or not isinstance(required, tuple):
            raise ValueError("invalid FW-H worker allocation alignment")
        # Exact growth still rounds each independent allocation. Use this
        # worker's alignment, never a compile-time assumption in Python.
        required = sum(
            (size + alignment - 1) // alignment * alignment for size in required
        )
    elif isinstance(required, tuple):
        required = sum(required)  # older worker only reports physical capacity
    # Ordinals are local to the inherited CUDA mapping in this job.
    key = env.get("CUDA_VISIBLE_DEVICES"), env.get("CUDA_DEVICE_ORDER"), ordinal
    total = devices.get(key, 0) + required
    if total > capacity:
        raise MemoryError(
            f"FW-H native windows on device {ordinal} require {total} bytes, "
            f"device capacity {capacity}"
        )
    devices[key] = total
    return "cuda"


class Worker:
    """No MPI state in Python. Each child owns one estimation window."""

    def __init__(self, executable, devices, required):
        self.executable = executable
        self.devices = devices
        self.required = required
        self._rotor = None

    def __enter__(self):
        # Older workers only check presence. New workers also check the
        # window against this budget before allocating their AMReX buffers.
        request = "1"
        if isinstance(self.required, tuple):
            request = "window=" + ",".join(map(str, self.required))
        env = dict(os.environ, EXAFLOW_FWH_DEVICE_INFO=request)
        self.child = subprocess.Popen(
            [self.executable, "amrex.the_arena_init_size=0", "amrex.verbose=0"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        try:
            self.backend = reserve_window(
                self.child.stdout.readline(96), env, self.devices, self.required
            )
            return self
        except BaseException:
            self.child.kill()
            self.child.__exit__(None, None, None)
            raise

    def __exit__(self, kind, value, traceback):
        self._rotor = None
        with self.child:
            if kind is None:
                self.child.stdin.write(b"Q")
            else:
                self.child.kill()
        if kind is None and self.child.returncode:
            raise ValueError(f"FW-H native worker exited {self.child.returncode}")

    def _send(self, data, *shape):
        field = np.ascontiguousarray(data, dtype=np.float64)
        if field.shape != shape:
            raise ValueError("unexpected FW-H kernel input shape")
        self.child.stdin.write(memoryview(field).cast("B"))

    def _ack(self):
        self.child.stdin.flush()
        if self.child.stdout.readline(16) != b"OK\n":
            raise ValueError("FW-H native worker failed")

    def _receive(self, result):
        self.child.stdin.flush()
        if self.child.stdout.readinto(result) != result.nbytes:
            raise ValueError("short FW-H native worker response")
        if not np.isfinite(result).all():
            raise ValueError("nonfinite FW-H native result")
        return result

    def _check_window(self, buffers):
        # Check the actual input on the Python side even with an older worker.
        required = buffers if isinstance(self.required, tuple) else sum(buffers)
        if self.required != required:
            raise ValueError(
                f"FW-H native window requires {required} bytes, planned {self.required}"
            )

    def fixed(self, rays, c, m, start, dt, end):
        self.n = n = len(rays[0][0])
        self.shape = len(rays), end
        self._check_window(fixed_buffers(n, *self.shape))
        self.child.stdin.write(
            struct.pack("=c3q6d", b"F", n, *self.shape, c, *m, start, dt)
        )
        for tau, h, a, k in rays:
            self._send(tau, n)
            self._send(h, n, 3)
            self._send(a, n)
            self._send(k, n)
        self._ack()

    def add(self, row, dq, df, qc, fc):
        self.child.stdin.write(struct.pack("=cq", b"A", row))
        self._send(dq, self.n)
        self._send(df, self.n, 3)
        self._send(qc, self.n)
        self._send(fc, self.n, 3)
        self._ack()

    def trace(self):
        self.child.stdin.write(b"T")
        return self._receive(np.empty(self.shape, dtype=np.float64))

    def rotor(self, y_minus_x, mach, v, q, effective, c):
        n = len(q)
        self._check_window(rotor_buffers(n))
        self.child.stdin.write(struct.pack("=cq4d", b"R", n, *mach, c))
        self._send(y_minus_x, n, 3)
        self._send(v, n, 3)
        self._send(q, n)
        self._send(effective, n, 3)
        # Borrowed until this window's next observer. The four-frame history
        # stores derived arrival times and pressures, never these views.
        if self._rotor is None or self._rotor.shape != (4, n):
            self._rotor = np.empty((4, n), dtype=np.float64)
        length, d, a, b = self._receive(self._rotor)
        if not np.all(length > 0):
            raise ValueError("observer on rotor")
        if not np.all(d > 0):
            raise ValueError("nonmonotone rotor arrival time")
        return length, d, a, b
