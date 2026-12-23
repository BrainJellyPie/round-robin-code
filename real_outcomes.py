"""Real outcomes: the curves are estimated from a training sample and evaluated by their predictions for the new samples."""
import numpy as np

from datasets import load


def split(did, s, n=700, dmax=16, big=20000):
    """Training sample (X, y) and new samples (Xb, yb), both preprocessed with the parameters of the training sample."""
    X, y, names, name = load(did, max_rows=60000, seed=0)
    keep = [j for j in range(X.shape[1]) if len(np.unique(X[:, j])) > 15]
    X, names = X[:, keep], [names[j] for j in keep]
    rng = np.random.default_rng([s, did, 5])
    if X.shape[1] > dmax:
        c = np.sort(rng.choice(X.shape[1], dmax, False))
        X, names = X[:, c], [names[j] for j in c]
    p = rng.permutation(len(X))
    t = p[:n]
    lo, hi = np.quantile(X[t], [0.01, 0.99], 0)
    X = np.clip(X, lo, hi)
    y = np.clip(y, *np.quantile(y[t], [0.01, 0.99]))
    if y[t].min() > 0 and np.mean(y[t]) > 1.5 * np.median(y[t]):     # positive outcomes with a strongly skewed distribution
        y = np.log(y)
    k = X[p[:n]].std(0) > 1e-9
    X, names = X[:, k], [a for a, b in zip(names, k) if b]
    m, sd = X[p[:n]].mean(0), X[p[:n]].std(0)
    X = (X - m) / sd
    return dict(X=X[p[:n]], y=y[p[:n]], Xb=X[p[n:n + big]], yb=y[p[n:n + big]], name=name, names=names)


def unseen(did, s, grid, curves):
    """Coefficient of determination on the new samples for the prediction from the mean outcome and the sum of the curves.
    curves: {name: d x G}, in standard deviations of the outcome."""
    q = split(did, s, big=10 ** 9)
    X, y, m, sd = q["Xb"], q["yb"], q["y"].mean(), q["y"].std()
    out = {}
    for k, c in curves.items():
        p = m + sd * sum(np.interp(X[:, j], grid[j], c[j] - np.interp(q["X"][:, j], grid[j], c[j]).mean()) for j in range(X.shape[1]))
        out[k] = float(1 - ((y - p) ** 2).mean() / y.var())
    return out, len(y)
