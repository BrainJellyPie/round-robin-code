"""Reference materials: data sets with the original inputs, simulated outcomes, and known effect curves.

  producers   six families of models are fitted to the data, and each fitted model serves as a law
  number      the number of materials from a producer increases with its evidence, the weight in a combined cross-validated prediction
  roles       in one half of the materials of a producer, the roles of the inputs are exchanged at random
  resampling  one half of the laws are the fitted producer, the other half are a posterior sample or a bootstrap version
  removal     an input with a small estimated effect is held constant in some materials, and its true curve is then zero
  noise       residuals of the combined prediction, resampled with replacement
"""
import numpy as np
from scipy.optimize import nnls

from laboratories import G, NET, rbf
from neural_network import mlp
from tree_models import forest, gbdt

PRODUCERS = ("additive", "boosting", "stumps", "kernel", "forest", "network")
CANDIDATES = {                                                                   # candidate models of each producer
    "boosting": [dict(T=150, lr=0.06, leaves=l, ml=8) for l in (4, 12, 31)],
    "stumps": [dict(T=300, lr=0.05, leaves=2, ml=8)],
    "kernel": [dict(gam=g, lam=l) for g, l in ((0.1, 0.1), (0.25, 0.3), (1.0, 0.5))],
    "forest": [dict(T=80, ml=3, frac=f) for f in (0.4, 0.8)],
    "network": [{**NET, "epochs": e, "wd": w} for e, w in ((20, 0.5), (40, 0.5), (80, 0.1))],
}


def predict(k, kw, b, y, train, rows, seed=0):
    """Predictions of model k with tuning parameters kw, trained on the given samples, for new values of the inputs."""
    if k in ("boosting", "stumps", "forest"):
        return (forest if k == "forest" else gbdt)(np.ascontiguousarray(b.B[train]), y[train], b.bins(rows), seed, **kw)
    if k == "network":
        return mlp(b.X[train], y[train], rows, seed, **kw)
    i, c = np.unique(train, return_counts=True)                                  # repeated rows count with their multiplicity
    m, g = y[train].mean(), kw["gam"] / b.d
    K = rbf(b.X[i], b.X[i], g) + np.diag(kw["lam"] / c)
    return m + rbf(rows, b.X[i], g) @ np.linalg.solve(K, y[i] - m)


def rms(c):
    return np.sqrt((c ** 2).mean(-1))


class MaterialGenerator:
    size = 0.6                                                                   # relative size of an effect that is removed with probability one half

    def __init__(self, b, y, C, seed=0):
        """b: Laboratories, y: standardized outcome, C: laboratories x d x G curves for the data."""
        self.b, self.y, self.C = b, y, C
        self.rng = np.random.default_rng([seed, 11])
        n, d = b.n, b.d
        _, _, loo, self.joint, self.m, self.chol = b.additive_gp(y, full=True)
        self.pool = {("additive", 0): loo}
        for k, V in CANDIDATES.items():
            for v, kw in enumerate(V):
                p = np.zeros(n)
                for a, t in b.folds:
                    p[t] = predict(k, kw, b, y, np.where(a)[0], b.X[t])
                self.pool[k, v] = p
        mse = {k: float(((y - p) ** 2).mean()) for k, p in self.pool.items()}
        self.tuned = {k: min((v for f, v in mse if f == k), key=lambda v: mse[k, v]) for k in PRODUCERS}
        Z = np.stack([self.pool[k, self.tuned[k]] for k in PRODUCERS], 1)
        w = nnls(np.r_[Z, 1e3 * np.ones((1, len(PRODUCERS)))], np.r_[y, 1e3])[0]
        self.w = w / w.sum()
        e = y - Z @ self.w
        self.noise = e - e.mean()
        self.signal = max(1 - self.noise.var(), 0.02)
        med = np.median(C, 0)
        sp = rms(C - med).mean(0)
        self.removal = 1 / (1 + (rms(med) / np.maximum(self.size * sp, 1e-9)) ** 4)     # probability that a role is removed
        self.q = np.quantile(b.X, np.linspace(0, 1, 101), 0)
        self.order = [np.argsort(b.X[:, j], kind="stable") for j in range(d)]

    def _law(self, k, rows, r=None):
        """Law of producer k at the given values of the inputs. With a random generator r, the law is a resampled version:
        a posterior sample of the main effects for the Gaussian process and a bootstrap sample of the data for the other producers."""
        b, y = self.b, self.y
        i = np.arange(b.n) if r is None else r.integers(0, b.n, b.n)
        if k != "additive":
            return predict(k, CANDIDATES[k][self.tuned[k]], b, y, i, rows, 5 if r is None else int(r.integers(1 << 20)))
        m = self.m if r is None else self.m + self.chol @ r.normal(size=len(self.m))
        comp = np.stack([P @ m[a:c] for (P, _), a, c in zip(b.gp, b.gpb[:-1], b.gpb[1:])], 1)
        out = np.zeros(len(rows))
        for j in range(b.d):
            o = self.order[j]
            out += np.interp(rows[:, j], b.X[o, j], comp[o, j])
        if self.joint:                                                           # kernel model of the residuals for the pairwise interactions
            out += predict("kernel", CANDIDATES["kernel"][1], b, y - y.mean() - comp.sum(1), i, rows)
        return out

    def allocate(self, W):
        """Producer of each of the W materials: one half by evidence, one half in equal shares, at least two each."""
        m = len(PRODUCERS)
        p = self.share * self.w + (1 - self.share) / m
        c = np.maximum(np.floor(p * W).astype(int), min(2, W // m))
        while c.sum() < W:
            c[np.argmax(p * W - c)] += 1
        while c.sum() > W:
            c[np.argmax(c)] -= 1
        return np.repeat(np.arange(m), c)

    share = 0.5

    def generate(self, W):
        """W materials: outcomes (W x n), true curves (W x d x G), and a description."""
        b, r = self.b, self.rng
        d = b.d
        kinds = self.allocate(W)
        L, T, info = np.zeros((W, b.n)), np.zeros((W, d, G)), []
        jobs = {}
        for q in range(W):
            c = (kinds[:q] == kinds[q]).sum()                                      # two-by-two design within each producer
            exchange, resample = c % 2 == 1, (c // 2) % 2 == 1
            role = r.permutation(d) if exchange else np.arange(d)
            flip = (r.random(d) < 0.5) & exchange
            off = r.random(d) < self.removal[role] if d > 1 else np.zeros(d, bool)
            if off.all():
                off[r.integers(d)] = False
            info.append(dict(producer=PRODUCERS[kinds[q]], exchanged=bool(exchange), resampled=bool(resample), role=role, flip=flip, removed=off))
            jobs.setdefault(PRODUCERS[kinds[q]], []).append(q)
        base = np.r_[b.X, b.E]
        u = np.linspace(0, 1, 101)
        for k, Q in jobs.items():
            R = []
            for q in Q:
                m = info[q]
                Z = np.empty_like(base)
                for j in range(d):
                    c, x = m["role"][j], base[:, j]
                    if m["removed"][j]:
                        Z[:, c] = self.q[50, c]
                    elif m["exchanged"]:
                        v = np.interp(x, *_mono(self.q[:, j], u))
                        Z[:, c] = np.interp(1 - v if m["flip"][j] else v, u, self.q[:, c])
                    else:
                        Z[:, c] = x
                R.append(Z)
            v = np.stack([self._law(k, Z, r if info[q]["resampled"] else None) for q, Z in zip(Q, R)])
            for q, f in zip(Q, v):
                fx = f[: b.n]
                s = np.sqrt(self.signal / max(fx.var(), 1e-12))
                L[q] = s * (fx - fx.mean()) + r.choice(self.noise, b.n)
                T[q] = s * b.pdp(f[b.n:])
                T[q][info[q]["removed"]] = 0.0
        return L, T, info


def _mono(q, u):
    """Percentile points with ties merged to their middle rank."""
    a, i = np.unique(q, return_inverse=True)
    return a, np.bincount(i, u) / np.bincount(i)
