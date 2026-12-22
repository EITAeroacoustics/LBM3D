"""Private synchronous protocol for one optional AMReX integration worker."""

import struct
import subprocess

import numpy as np


class Worker:
    """No MPI state in Python. Each child owns one estimation window."""

    def __init__(self, executable):
        self.executable = executable

    def __enter__(self):
        self.child = subprocess.Popen(
            [self.executable, "amrex.the_arena_init_size=0", "amrex.verbose=0"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            hello = self.child.stdout.readline(32)
            if hello not in (b"FWH1 cpu\n", b"FWH1 cuda\n"):
                raise ValueError("FW-H native worker initialization failed")
            self.backend = hello.split()[1].decode()
            return self
        except BaseException:
            self.child.kill()
            self.child.__exit__(None, None, None)
            raise

    def __exit__(self, kind, value, traceback):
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

    def _receive(self, *shape):
        self.child.stdin.flush()
        result = np.empty(shape, dtype=np.float64)
        if self.child.stdout.readinto(result) != result.nbytes:
            raise ValueError("short FW-H native worker response")
        if not np.isfinite(result).all():
            raise ValueError("nonfinite FW-H native result")
        return result

    def fixed(self, rays, c, m, start, dt, end):
        self.n = n = len(rays[0][0])
        self.shape = len(rays), end
        if min(n, end) <= 0 or max(n, end) * len(rays) > 2**31 - 1:
            raise ValueError("FW-H native fixed window exceeds kernel limits")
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
        return self._receive(*self.shape)

    def rotor(self, y_minus_x, mach, v, q, effective, c):
        n = len(q)
        if not 0 < n <= 2**31 - 1:
            raise ValueError("FW-H native rotor exceeds kernel limits")
        self.child.stdin.write(struct.pack("=cq4d", b"R", n, *mach, c))
        self._send(y_minus_x, n, 3)
        self._send(v, n, 3)
        self._send(q, n)
        self._send(effective, n, 3)
        length, d, a, b = self._receive(4, n)
        if not np.all(length > 0):
            raise ValueError("observer on rotor")
        if not np.all(d > 0):
            raise ValueError("nonmonotone rotor arrival time")
        return length, d, a, b
