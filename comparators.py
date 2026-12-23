"""Comparators: further explanation methods, combinations of the laboratories, and eight uncertainty bands (Supplementary Note 6)."""
import numpy as np
from scipy.optimize import nnls
from scipy.stats import norm, t as student

from laboratories import rbf
from reference_materials import CANDIDATES, predict
from tree_models import gbdt

BOOST = dict(T=150, lr=0.06, leaves=12, ml=8)


def pool(b, y, maker):
    """Cross-validated predictions and partial dependence curves of the 13 candidate models of the producers."""
    out = {}
    o, _, _, _, m, ch = b.additive_gp(y, full=True)
    for (k, v), cv in maker.pool.items():
        out[f"{k} {v}"] = (cv, o if k == "additive" else b.pdp(predict(k, CANDIDATES[k][v], b, y, np.arange(b.n), b.E)))
    # posterior standard deviation of the additive effect curves
    sd = []
    for (_, Q), a, c in zip(b.gp, b.gpb[:-1], b.gpb[1:]):
        q = Q - Q.mean(0)
        sd.append(np.sqrt(((q @ ch[a:c]) ** 2).sum(1)))
    return out, (o, np.stack(sd))


def robust_mean(C, it=60):
    """Robust mean of proficiency testing (Algorithm A of ISO 13528)."""
    m = np.median(C, 0)
    s = 1.483 * np.median(np.abs(C - m), 0) + 1e-9
    for _ in range(it):
        x = np.clip(C, m - 1.5 * s, m + 1.5 * s)
        m, s = x.mean(0), 1.134 * x.std(0, ddof=1) + 1e-9
    return m


def compare(b, y, C, names, error, maker, seed=0):
    """Curves of the 12 other methods, and the eight other bands as (center, half width as a function of the level)."""
    X, n, d = b.X, b.n, b.d
    rng = np.random.default_rng([seed, 23])
    cur, band = {}, {}
    z = lambda l: norm.ppf(0.5 + l / 2)
    center = lambda c: c - c.mean(-1, keepdims=True)
    lab = dict(zip(names, C))
    w = np.linalg.lstsq(np.c_[X, np.ones(n)], y, rcond=None)[0][:-1]
    cur["Linear regression"] = center(w[:, None] * b.grid)
    cur["Marginal plot"] = b.smooth(np.repeat(y[:, None], d, 1))
    from interpret.glassbox import ExplainableBoostingRegressor
    m = ExplainableBoostingRegressor(interactions=5, outer_bags=4, n_jobs=1, random_state=0).fit(X, y)
    cur["EBM"] = b.pdp(m.predict(b.E))
    # robust and heterogeneity-aware accumulated local effects of the kernel model
    import effector
    al, g = b.Ki @ (y - y.mean()), 0.25 / d
    f = lambda Z: rbf(np.asarray(Z, float), X, g) @ al

    def jac(Z):
        Z = np.asarray(Z, float)
        K = rbf(Z, X, g) * al
        return -2 * g * (Z * K.sum(1, keepdims=True) - K @ X)

    r = effector.RHALE(X, f, jac)
    cur["RHALE"] = center(np.stack([np.ravel(r.eval(j, b.grid[j], centering=True)) for j in range(d)]))
    P, (gpc, gps) = pool(b, y, maker)
    loss = {k: float(np.sqrt(((y - v[0]) ** 2).mean())) for k, v in P.items()}
    k = min(loss, key=loss.get)
    cur["Best model by CV"] = P[k][1]
    S = [i for i in P if loss[i] <= 1.05 * loss[k]]                               # Rashomon set
    R = np.stack([P[i][1] for i in S])
    cur["Rashomon PD"] = R.mean(0)
    boot = np.stack([R[rng.integers(0, len(R), len(R))].mean(0) for _ in range(200)])
    band["Rashomon PD"] = (R.mean(0), lambda l: (np.quantile(boot, 0.5 + l / 2, 0) - np.quantile(boot, 0.5 - l / 2, 0)) / 2)
    Z = np.stack([v[0] for v in P.values()], 1)
    w = nnls(np.r_[Z, 1e3 * np.ones((1, Z.shape[1]))], np.r_[y, 1e3])[0]
    cur["Stacked ensemble"] = np.tensordot(w / w.sum(), np.stack([v[1] for v in P.values()]), 1)
    # learner partial dependence: subsamples and corrected variance
    m, n1 = 15, int(0.632 * n)
    F = []
    for q in range(m):
        i = rng.permutation(n)[:n1]
        F.append(b.pdp(gbdt(np.ascontiguousarray(b.B[i]), y[i], b.Eb, q, **BOOST)))
    F = np.stack(F)
    cur["Learner PD"] = F.mean(0)
    v = np.sqrt((1 / m + (n - n1) / n1) * F.var(0, ddof=1))
    band["Learner PD"] = (F.mean(0), lambda l: student.ppf(0.5 + l / 2, m - 1) * v)
    # bootstrap bands
    A, D = [], []
    for q in range(25):
        i = rng.integers(0, n, n)
        A.append(b.pdp(gbdt(np.ascontiguousarray(b.B[i]), y[i], b.Eb, q, **BOOST)))
        p = b.P[i]
        c = np.linalg.solve(p.T @ p + 5 * np.eye(p.shape[1]), p.T @ (y[i] - y[i].mean()))
        D.append(center(np.stack([Q @ c[b.blk[j]:b.blk[j + 1]] for j, (_, Q) in enumerate(b.PQ)])))
    sa, sd_ = np.std(A, 0, ddof=1), np.std(D, 0, ddof=1)
    band["Bootstrap, boosting"] = (lab["PD, boosting"], lambda l: z(l) * sa)
    band["Bootstrap, splines"] = (lab["Additive splines"], lambda l: z(l) * sd_)
    band["Additive GP"] = (gpc, lambda l: z(l) * gps)
    from pygam import LinearGAM, s as sp
    t = sp(0, n_splines=10)
    for j in range(1, d):
        t = t + sp(j, n_splines=10)
    gm = LinearGAM(t, lam=getattr(b, "lam", 10.0)).fit(X, y)
    c, h = [], []
    for j in range(d):
        p, ci = gm.partial_dependence(term=j, X=np.where(np.arange(d)[None] == j, b.grid[j][:, None], 0.0), width=0.95)
        c.append(p - p.mean())
        h.append((ci[:, 1] - ci[:, 0]) / 2 / norm.ppf(0.975))
    c, h = np.array(c), np.array(h)
    band["GAM"] = (c, lambda l: z(l) * h)
    # combinations of the laboratories
    cur["Mean of 17 methods"], cur["Median of 17 methods"], cur["Robust mean"] = C.mean(0), np.median(C, 0), robust_mean(C)
    cur["Best method on materials"] = C[int(np.argmin(error))]
    s = C.std(0, ddof=1)
    band["Spread of methods"] = (C.mean(0), lambda l: z(l) * s)
    band["Standard error"] = (C.mean(0), lambda l: student.ppf(0.5 + l / 2, len(C) - 1) * s / np.sqrt(len(C)))
    return cur, band, dict(loss=loss, rashomon=len(S), best=k)
