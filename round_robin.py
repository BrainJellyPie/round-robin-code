"""The round robin for explanation methods.

  1. every laboratory (explanation method) analyzes the data
  2. reference materials with known effect curves are generated from the data (reference_materials.py)
  3. every laboratory analyzes every material
  4. the laboratory weights are fitted to the true curves of the materials, which are weighted by similarity and evidence,
     and small curves are shrunk toward zero
  5. the errors on the materials, with weights learned from the other producers, are calibrated to an uncertainty band
"""
import numpy as np
from scipy.optimize import minimize, nnls

from laboratories import Laboratories
from reference_materials import PRODUCERS, MaterialGenerator, rms

LAM = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def gram(M, T, u):
    W, L = M.shape[:2]
    A, t = M.reshape(W, L, -1), T.reshape(W, -1)
    return np.einsum("q,qik,qjk->qij", u, A, A), np.einsum("q,qik,qk->qi", u, A, t)


def solve(H, h, lam):
    """Non-negative laboratory weights with a penalty toward equal weights."""
    L = len(h)
    r = lam * np.trace(H) / L
    K, k = H + r * np.eye(L), h + r / L
    c = np.linalg.cholesky(K + 1e-10 * np.trace(K) * np.eye(L))
    return nnls(c.T, np.linalg.solve(c, k))[0]


def pattern(C):
    """Pattern of disagreement: logarithmic distances between the curves of all pairs of laboratories."""
    D = np.sqrt(((C[:, None] - C[None]) ** 2).mean((-1, -2)))
    return np.log(D[np.triu_indices(len(C), 1)] + 1e-3)


def similarity_weights(C, M, tau=1.0):
    """Weights of the materials by the similarity between their pattern of disagreement and the pattern of the data."""
    p, P = pattern(C), np.stack([pattern(m) for m in M])
    d = ((P - p) ** 2).mean(1)
    u = np.exp(-(d - d.min()) / (tau * np.median(d - d.min()) + 1e-9))
    return u / u.mean()


def shrink(x, a):
    """Shrinkage factor for a curve of root-mean-square size x."""
    return 1 / (1 + (a[0] / np.maximum(x, 1e-9)) ** a[1])


def quantile(v, w, q):
    i = np.argsort(v)
    c = np.cumsum(w[i])
    return v[i][min(np.searchsorted(c, q * c[-1]), len(v) - 1)]


def certify(C, M, T, producer, evidence, tau=1.0, share=0.9, shrinkage=True, learn=True, cross=True, correction=True, levels=LEVELS):
    """C: laboratories x d x G curves for the data; M: materials x laboratories x d x G; T: materials x d x G true curves.
    producer: producer of each material; evidence: weight of each producer. The other arguments define the variants in Supplementary Table 21."""
    W, L, d, G = M.shape
    producer = np.asarray(producer)
    u = similarity_weights(C, M, tau) if np.isfinite(tau) else np.ones(W)
    n = {f: (producer == f).sum() for f in set(producer)}
    e = np.array([((1 - share) / len(PRODUCERS) + share * evidence[PRODUCERS.index(f)]) / n[f] for f in producer])
    u = u * e
    u = u / u.mean()
    H, h = gram(M, T, u)
    eq = np.full(L, 1 / L)

    def predict(lam, family):
        P = np.empty_like(T)
        for q in range(W):
            k = producer != producer[q] if family else np.arange(W) != q
            if k.sum() < 4:
                k = np.arange(W) != q
            P[q] = np.tensordot(solve(H[k].sum(0), h[k].sum(0), lam) if learn else eq, M[q], 1)
        return P

    def factor(P):
        if not shrinkage:
            return (0.0, 1.0)
        x, xx, xt, tt = rms(P), (P * P).mean(-1), (P * T).mean(-1), (T ** 2).mean(-1)
        cand = [(0.0, 1.0)] + [(a, p) for a in np.geomspace(0.003, 0.3, 25) for p in (1.0, 2.0, 4.0)]
        return min(cand, key=lambda a: (u[:, None] * (shrink(x, a) ** 2 * xx - 2 * shrink(x, a) * xt + tt)).mean())

    def best(family):
        c = [(predict(l, family), l) for l in (LAM if learn else LAM[:1])]
        return min(c, key=lambda p: (u[:, None, None] * (p[0] - T) ** 2).mean())

    # the certified curve
    P, lam = best(False)
    w = solve(H.sum(0), h.sum(0), lam) if learn else eq
    raw = np.tensordot(w, C, 1)
    a = factor(P)
    s = shrink(rms(raw), a)
    c = raw * s[:, None]
    # its uncertainty
    if cross:
        P, _ = best(True)
        P = P * shrink(rms(P), factor(P))[..., None]
    else:
        P = P * shrink(rms(P), a)[..., None]
    A = np.abs(P - T)
    dm, dr = M.var(1, ddof=1), C.var(0, ddof=1)
    edge, one = np.linspace(-1, 1, G) ** 4, np.ones(G)
    f = lambda v, z: np.stack([np.ones(v.shape), v, np.broadcast_to(edge, v.shape), (z ** 2).mean(-1, keepdims=True) * one, v.mean(-1, keepdims=True) * one])
    Fm, Fr, av = f(dm, P).reshape(5, -1), f(dr, c), A.ravel()

    def loss(th):
        s_ = np.sqrt(np.exp(np.clip(th, -14, 6)) @ Fm)
        return (2 * s_ + 40 * np.maximum(av - s_, 0)).mean()

    th = min((minimize(loss, np.r_[np.log(0.01) + t, np.full(4, t)], method="Nelder-Mead", options=dict(maxiter=500, fatol=1e-6)) for t in (0.0, -2.0)), key=lambda r: r.fun).x
    v = np.exp(np.clip(th, -14, 6))
    sm, sr = np.sqrt(v @ Fm), np.sqrt(np.tensordot(v, Fr, 1))
    q = {l: quantile(av / sm, np.ones(len(av)), min(l * (1 + 1 / W), 1.0) if correction else l) for l in levels}
    prof = np.sqrt((u[:, None] * ((M - T[:, None]) ** 2).mean(-1).mean(-1)).mean(0))       # errors of the laboratories on the materials
    return dict(curve=c, half={l: q[l] * sr for l in levels}, weights=w, lam=lam, shrink=s, material_weights=u, material_error=prof, scale=v)


class RoundRobin:
    """Certified effect curves for the inputs X (n x d) and the outcome y."""

    def __init__(self, X, y, W=40, seed=0, bench=None):
        self.b = bench or Laboratories(X, seed)
        self.sd, self.y = y.std(), (y - y.mean()) / y.std()
        self.W, self.seed = W, seed

    def run(self, **kw):
        b, y = self.b, self.y
        r = b.measure(y)
        self.names = list(r)
        self.C = np.stack([r[k] for k in self.names])
        self.maker = MaterialGenerator(b, y, self.C, self.seed)
        L, self.T, self.info = self.maker.generate(self.W)
        self.M = np.stack([np.stack([m[k] for k in self.names]) for m in (b.measure(L[q], seed=q + 1) for q in range(self.W))])
        self.producer = [i["producer"] for i in self.info]
        return certify(self.C, self.M, self.T, self.producer, self.maker.w, **kw)
