"""Gradient boosting and random forests on inputs in 256 quantile bins, implemented in tree_models.c."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    """Compile the C source once and load it."""
    c, so = os.path.join(HERE, "tree_models.c"), os.path.join(HERE, "libtree_models.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", c, "-o", so + ".tmp", "-lm"], check=True)
        os.replace(so + ".tmp", so)
    lib = ctypes.CDLL(so)
    u8 = np.ctypeslib.ndpointer(np.uint8, flags="C")
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C")
    i = ctypes.c_int
    lib.ens.argtypes = [u8, i, i, f32, i, i, ctypes.c_float, i, i, i, i, i, ctypes.c_uint64, u8, i, f32]
    return lib


_lib = _load()


class Bins:
    """Quantile bins of the inputs."""

    def __init__(self, X):
        q = np.linspace(0, 1, 257)[1:-1]
        self.e = [np.unique(np.quantile(X[:, j], q)) for j in range(X.shape[1])]

    def __call__(self, X):
        return np.ascontiguousarray(np.stack([np.searchsorted(e, X[:, j], "left") for j, e in enumerate(self.e)], 1).astype(np.uint8))


def _run(B, y, E, gb, T, lr, mxl, ml, mt, bt, seed):
    out = np.zeros(len(E), np.float32)
    _lib.ens(B, len(B), B.shape[1], np.ascontiguousarray(y, np.float32), gb, T, lr, mxl, ml, mt, 0, bt, int(seed) + 1, E, len(E), out)
    return out.astype(float)


def gbdt(B, y, E, seed=0, T=150, lr=0.06, leaves=15, ml=8):
    """Predictions of gradient boosting for the binned rows of E."""
    return _run(B, y, E, 1, T, lr, leaves, ml, B.shape[1], 0, seed)


def forest(B, y, E, seed=0, T=300, ml=1, frac=0.5):
    """Predictions of a random forest for the binned rows of E."""
    return _run(B, y, E, 0, T, 1.0, len(B), ml, max(1, int(frac * B.shape[1])), 1, seed)
