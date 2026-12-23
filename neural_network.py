"""Neural network for regression with two hidden layers, implemented in neural_network.c."""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _load():
    """Compile the C source once and load it."""
    c, so = os.path.join(HERE, "neural_network.c"), os.path.join(HERE, "libneural_network.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(c):
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", c, "-o", so + ".tmp", "-lm"], check=True)
        os.replace(so + ".tmp", so)
    lib = ctypes.CDLL(so)
    f32, i = np.ctypeslib.ndpointer(np.float32, flags="C"), ctypes.c_int
    lib.mlp.argtypes = [f32, i, i, f32, i, i, i, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, f32, i, f32]
    return lib


_lib = _load()


def mlp(X, y, E, seed=0, H=32, epochs=60, bs=32, lr=4e-3, wd=0.02, nets=2):
    """Mean prediction of several networks for the rows of E."""
    X, E = np.ascontiguousarray(X, np.float32), np.ascontiguousarray(E, np.float32)
    m, s = y.mean(), y.std() + 1e-12
    t = np.ascontiguousarray((y - m) / s, np.float32)
    o = np.zeros(len(E))
    for k in range(nets):
        out = np.zeros(len(E), np.float32)
        _lib.mlp(X, len(X), X.shape[1], t, H, epochs, bs, lr, wd, int(seed) * 97 + k + 1, E, len(E), out)
        o += out / nets
    return o * s + m
