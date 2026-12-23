"""Whole-curve bands and two further evaluations, computed from the cases in results/raw.
  whole-curve band   calibrated on the largest scaled error of each curve (Supplementary Table 14)
  full_truth         true partial dependence curves from all samples of a case (Supplementary Table 8)
  same_models        the round robin with the 13 models of the stacked ensemble as laboratories (Supplementary Table 4)
Usage: python run_additional.py [PROCESSES]. Results are stored in results/additional/."""
import glob
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import round_robin as R
from laboratories import G, Laboratories
from reference_materials import PRODUCERS, CANDIDATES, MaterialGenerator, predict, rms

RAW = os.environ.get("ROUND_ROBIN_RAW", os.path.join(HERE, "results", "raw"))
OUT = os.path.join(HERE, "results", "additional")
LEVELS = R.LEVELS


def parts(C, M, T, producer, evidence, tau=1.0, share=0.9):
    """The steps of round_robin.certify: curve, scale for the data, errors on the materials (W x d x G), and scale for the materials."""
    W, L, d, g = M.shape
    producer = np.asarray(producer)
    u = R.similarity_weights(C, M, tau)
    n = {f: (producer == f).sum() for f in set(producer)}
    e = np.array([((1 - share) / len(PRODUCERS) + share * evidence[PRODUCERS.index(f)]) / n[f] for f in producer])
    u = u * e
    u = u / u.mean()
    H, h = R.gram(M, T, u)

    def pred(lam, family):
        P = np.empty_like(T)
        for q in range(W):
            k = producer != producer[q] if family else np.arange(W) != q
            P[q] = np.tensordot(R.solve(H[k].sum(0), h[k].sum(0), lam), M[q], 1)
        return P

    def factor(P):
        x, xx, xt, tt = rms(P), (P * P).mean(-1), (P * T).mean(-1), (T ** 2).mean(-1)
        cand = [(0.0, 1.0)] + [(a, p) for a in np.geomspace(0.003, 0.3, 25) for p in (1.0, 2.0, 4.0)]
        return min(cand, key=lambda a: (u[:, None] * (R.shrink(x, a) ** 2 * xx - 2 * R.shrink(x, a) * xt + tt)).mean())

    best = lambda fam: min(((pred(l, fam), l) for l in R.LAM), key=lambda p: (u[:, None, None] * (p[0] - T) ** 2).mean())
    P, lam = best(False)
    w = R.solve(H.sum(0), h.sum(0), lam)
    raw = np.tensordot(w, C, 1)
    c = raw * R.shrink(rms(raw), factor(P))[:, None]
    P, _ = best(True)
    P = P * R.shrink(rms(P), factor(P))[..., None]
    A = np.abs(P - T)
    dm, dr = M.var(1, ddof=1), C.var(0, ddof=1)
    edge, one = np.linspace(-1, 1, g) ** 4, np.ones(g)
    f = lambda v, z: np.stack([np.ones(v.shape), v, np.broadcast_to(edge, v.shape), (z ** 2).mean(-1, keepdims=True) * one, v.mean(-1, keepdims=True) * one])
    Fm, Fr, av = f(dm, P).reshape(5, -1), f(dr, c), A.ravel()

    def loss(th):
        s_ = np.sqrt(np.exp(np.clip(th, -14, 6)) @ Fm)
        return (2 * s_ + 40 * np.maximum(av - s_, 0)).mean()

    th = min((minimize(loss, np.r_[np.log(0.01) + t, np.full(4, t)], method="Nelder-Mead", options=dict(maxiter=500, fatol=1e-6)) for t in (0.0, -2.0)), key=lambda r: r.fun).x
    v = np.exp(np.clip(th, -14, 6))
    return c, np.sqrt(np.tensordot(v, Fr, 1)), A, np.sqrt(v @ Fm).reshape(A.shape), raw, w


def bands(c, sr, A, sm, W):
    """Half widths at all levels for single points and for whole curves."""
    r = A / sm
    q = lambda x, l: R.quantile(x.ravel(), np.ones(x.size), min(l * (1 + 1 / W), 1.0))
    return np.stack([q(r, l) * sr for l in LEVELS]), np.stack([q(r.max(-1), l) * sr for l in LEVELS])


def pool_curves(b, y):
    """Partial dependence curves of the 13 models of the stacked ensemble for one vector of outcomes."""
    o = [b.additive_gp(y)]
    for k, V in CANDIDATES.items():
        o += [b.pdp(predict(k, kw, b, y, np.arange(b.n), b.E)) for kw in V]
    return np.stack(o)


def full_pdp(f, X, grid):
    """Centered partial dependence curves over all samples."""
    o = np.zeros(grid.shape)
    for j in range(len(grid)):
        for i, x in enumerate(grid[j]):
            Z = X.copy()
            Z[:, j] = x
            o[j, i] = f(Z).mean()
    return o - o.mean(1, keepdims=True)


def one(a):
    part, fn = a
    tag = os.path.basename(fn)[:-4]
    out = f"{OUT}/{part}_{tag}.npz"
    if os.path.exists(out):
        return out
    z = np.load(fn, allow_pickle=True)
    C, M, T, W = z["C"].astype(float), z["M"].astype(float), z["T"].astype(float), len(z["M"])
    p = parts(C, M, T, z["producer"], z["evidence"])
    pt, wh = bands(*p[:4], W)
    r = dict(point=pt, whole=wh, curve=p[0])
    if part != "real_outcomes":
        if part == "known_laws":
            from known_laws import LAWS, make_law
            key, s = tag.rsplit("_", 1)
            key = next(k for k in LAWS if k.replace(" ", "-") == key)
            q = make_law(key, int(s))
        else:
            from partly_simulated import make
            d, k, s = tag.split("_")
            q = make(int(d), int(s), k)
        X, y, sd = q["X"], q["y"], q["y"].std()
        r["full_truth"] = full_pdp(q["f"], X, z["grid"]) / sd
        if part == "partly_simulated" and int(s) == 100:                                   # one sample of every data set and type of law
            b = Laboratories(X, int(s))
            y = (y - y.mean()) / sd
            maker = MaterialGenerator(b, y, C, int(s))
            L, T2, info = maker.generate(W)
            assert np.abs(T2 - T).max() < 1e-4, np.abs(T2 - T).max()                      # the same materials as in run_evaluation.py
            C2, M2 = pool_curves(b, y), np.stack([pool_curves(b, L[i]) for i in range(W)])
            p = parts(C2, M2, T, z["producer"], z["evidence"])
            r.update(same_curve=p[0], same_raw=p[4], same_half=bands(*p[:4], W)[0], same_weights=p[5])
    np.savez_compressed(out, **r)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    J = [(p, f) for p in ("known_laws", "real_outcomes", "partly_simulated") for f in sorted(glob.glob(f"{RAW}/{p}/*.npz"), key=lambda f: (f[-7:], f))]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pl:
        for i, o in enumerate(pl.imap_unordered(one, J)):
            print(f"{i + 1}/{len(J)} {os.path.basename(o)}", flush=True)
