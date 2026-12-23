"""Partly simulated cases: the inputs of public data sets combined with explicit laws whose effect curves are known (Supplementary Note 4)."""
import numpy as np

from datasets import load

SHAPES = {
    "linear": lambda u: 1.7 * u, "quadratic": lambda u: 1.2 * (u ** 2 - 1), "sine": lambda u: 1.4 * np.sin(1.8 * u), "saturating": lambda u: 1.6 * np.tanh(2 * u),
    "hinge": lambda u: 1.8 * np.maximum(u, 0), "bump": lambda u: 2.5 * np.exp(-2 * u ** 2),
}
JOINT = [lambda a, b: 1.2 * np.tanh(a) * np.tanh(b), lambda a, b: np.maximum(a, b), lambda a, b: np.sin(1.3 * a + 1.3 * b), lambda a, b: np.sqrt(1 + a ** 2 + b ** 2), lambda a, b: a / (1 + np.exp(-2 * b))]
LAW_TYPES = ("smooth", "threshold", "entangled", "diffuse")


def covariates(did, s, n=700, dmax=16):
    """Standardized inputs of a random sample of rows, with a random subset of the inputs when there are more than dmax."""
    X, y, names, name = load(did, max_rows=6000, seed=s)
    keep = [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 15]
    X, names = X[:, keep], [names[j] for j in keep]
    if X.shape[1] < 3:
        return None
    rng = np.random.default_rng(1000 * s + did % 1000)
    i = rng.choice(len(X), min(n, len(X)), False)
    X, y = X[i], y[i]
    if X.shape[1] > dmax:
        c = np.sort(rng.choice(X.shape[1], dmax, False))
        X, names = X[:, c], [names[j] for j in c]
    lo, hi = np.quantile(X, [0.01, 0.99], 0)
    X = np.clip(X, lo, hi)
    k = X.std(0) > 0
    X, names = X[:, k], [a for a, b in zip(names, k) if b]
    X = (X - X.mean(0)) / X.std(0)
    return X, names, name, rng


def law(X, kind, rng):
    """A law f(Z) of the given type and the inputs with a main effect."""
    n, d = X.shape
    act = rng.permutation(d)[: min(5, d - 1)]
    amp = rng.uniform(0.3, 1.0, len(act)) * rng.choice([-1, 1], len(act))
    if kind == "smooth":
        sh = [list(SHAPES)[i] for i in rng.integers(0, len(SHAPES), len(act))]
        inter, pairs = rng.uniform(0.2, 1.0), [tuple(rng.choice(d, 2, False)) for _ in range(3)]

        def f(Z):
            o = sum(a * SHAPES[k](Z[:, j]) for a, k, j in zip(amp, sh, act))
            return o + sum(inter * np.tanh(Z[:, a]) * np.tanh(Z[:, b]) for a, b in pairs)
    elif kind == "threshold":
        cut = [np.quantile(X[:, j], np.sort(rng.uniform(0.12, 0.88, rng.integers(1, 4)))) for j in act]
        sg = [np.where(np.arange(len(c)) % 2, -1, 1) * rng.uniform(0.6, 1.4, len(c)) for c in cut]
        inter, rules = rng.uniform(0.3, 1.5), []
        for _ in range(3):
            a, b = rng.choice(d, 2, False)
            rules.append((a, b, np.quantile(X[:, a], rng.uniform(0.3, 0.7)), np.quantile(X[:, b], rng.uniform(0.3, 0.7))))

        def f(Z):
            o = sum(2 * a * sum(g * (Z[:, j] > t) for g, t in zip(s, c)) for a, s, c, j in zip(amp, sg, cut, act))
            return o + sum(inter * ((Z[:, a] > t) & (Z[:, b] > u)) for a, b, t, u in rules)
    elif kind == "entangled":
        sh = [list(SHAPES)[i] for i in rng.integers(0, len(SHAPES), len(act))]
        terms = [(rng.integers(len(JOINT)), *rng.choice(d, 2, False), rng.uniform(0.6, 1.4) * rng.choice([-1, 1])) for _ in range(6)]

        def f(Z):
            o = 0.5 * sum(a * SHAPES[k](Z[:, j]) for a, k, j in zip(amp, sh, act))
            return o + sum(w * JOINT[k](Z[:, a], Z[:, b]) for k, a, b, w in terms)
    else:
        w = rng.normal(size=d) * 0.5
        curv, sat = rng.uniform(-0.3, 0.3, d), rng.random(d) < 0.4
        a, b = rng.choice(d, 2, False)

        def f(Z):
            o = np.where(sat, 1.4 * np.tanh(1.2 * Z), Z) @ w + (Z ** 2 - 1) @ (curv * 0.5)
            return o + 0.4 * np.tanh(Z[:, a]) * np.tanh(Z[:, b])
    return f, act


def make(did, s, kind, n=700, noise=None, dmax=16):
    """One case: inputs, noisy outcome, and law."""
    q = covariates(did, s, n, dmax)
    if q is None:
        return None
    X, names, name, rng = q
    f, act = law(X, kind, np.random.default_rng([s, did, LAW_TYPES.index(kind)]))
    rng = np.random.default_rng([s, did, LAW_TYPES.index(kind), 7])
    y = f(X)
    if y.std() < 1e-9:
        return None
    r = float(np.exp(rng.uniform(np.log(0.4), np.log(1.4)))) if noise is None else noise      # standard deviation of the noise relative to the signal
    y = y + rng.normal(size=len(y)) * r * y.std()
    return dict(X=X, y=y, f=f, name=name, names=names, noise=r, active=act)
