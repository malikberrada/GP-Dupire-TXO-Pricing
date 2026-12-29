"""Contiguous FP64 arrays only at the C and CUDA boundaries."""

import ctypes as c
import os
from pathlib import Path
import numpy as np


def _vector(x):
    y = np.ascontiguousarray(x, dtype=np.float64).ravel()
    if y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Empty or nonfinite vector")
    return y


class Engine:
    def __init__(self, device="cpu", gpu_id=0):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        self.device = device
        self.gpu = None
        self.lib = c.CDLL(
            str(
                Path(__file__).with_name(
                    "libdupire.dll" if os.name == "nt" else "libdupire.so"
                )
            )
        )
        f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        for k, params in {
            "basis": [c.c_int, c.c_int, c.c_double, f, f, f],
            "implied": [c.c_int, f, f, f],
            "field": [c.c_int, c.c_int, c.c_double, f, f, f, f, f],
            "propagate": [c.c_int, c.c_int, f, f],
        }.items():
            fun = getattr(self.lib, k)
            fun.argtypes = params
            fun.restype = c.c_int if k == "propagate" else None
        if device == "cuda":
            from .gpu import Driver

            self.gpu = Driver(gpu_id)

    def _go(self, name, counts, arrays, shape):
        if np.prod(shape) >= 2**31:
            raise ValueError("Batch too large")
        out = np.empty(shape)
        if self.gpu:
            self.gpu.run(name, counts, arrays, out)
        else:
            getattr(self.lib, name)(*counts, *arrays, out)
        if not np.isfinite(out).all():
            raise ArithmeticError("Non-finite output of " + name)
        return out

    def basis(self, x, a, h):
        x, a = _vector(x), _vector(a)
        if not np.isfinite(h) or h < 0 or min(x.min(), a.min()) <= 0:
            raise ValueError("Invalid scale or strike")
        return self._go("basis", [x.size, a.size, float(h)], [x, a], (x.size, a.size))

    def iv(self, x, y):
        x, y = _vector(x), _vector(y)
        if x.size != y.size or x.min() <= 0:
            raise ValueError("Invalid normalized IV inputs")
        v = self._go("implied", [x.size], [x, y], x.size)
        v[v < 0] = np.nan
        return v

    def field(self, x, u, a, p, h):
        x, u, a, p = map(_vector, (x, u, a, p))
        if (
            x.size != u.size
            or a.size != p.size
            or not 0 < h
            or not np.isfinite(h)
            or min(x.min(), u.min(), a.min()) <= 0
            or u.max() > 1
            or p.min() < 0
        ):
            raise ValueError("Invalid distribution or evaluation grid")
        return self._go(
            "field", [x.size, a.size, float(h)], [x, u, a, p], (x.size, 3)
        ).T

    def propagate(self, r, value):
        y = _vector(value).copy()
        r = np.ascontiguousarray(r, dtype=float)
        if (
            r.ndim != 2
            or r.shape[1] != y.size - 2
            or y.size < 3
            or not np.isfinite(r).all()
            or r.min() < 0
        ):
            raise ValueError("Invalid PDE grid")
        if self.lib.propagate(y.size, len(r), r, y):
            raise MemoryError("PDE workspace")
        return y

    def verify(self):
        import scipy.special as sp

        rng = np.random.default_rng(4142)
        x = np.exp(rng.uniform(-0.09, 0.09, 503))
        a = np.exp(np.linspace(-0.15, 0.12, 153))
        h = 0.056
        d = np.log(a / x[:, None]) / h + h / 2
        cp = np.where(x[:, None] < 1, -1, 1)
        expected = cp * (a * sp.ndtr(cp * d) - x[:, None] * sp.ndtr(cp * (d - h)))
        b = self.basis(x, a, h)
        np.testing.assert_allclose(b, expected, atol=2e-14, rtol=1e-11)
        v = self.iv(x, self.basis(x, [1.0], 0.09).ravel())
        np.testing.assert_allclose(v, 0.09, rtol=1e-10)
        u = rng.uniform(0.02, 1, x.size)
        p = np.ones_like(a) / len(a)
        z = self.field(x, u, a, p, h)
        z0 = Engine().field(x, u, a, p, h)
        np.testing.assert_allclose(z, z0, rtol=1e-10, atol=5e-13)
        return dict(
            device=self.gpu.name if self.gpu else "cpu",
            basis_max=float(abs(b - expected).max()),
            total_std_max=float(abs(v - 0.09).max()),
            field_max=float(abs(z - z0).max()),
        )
