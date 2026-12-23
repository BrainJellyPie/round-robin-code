"""The laboratories: 17 explanation methods, each of which returns the effect curves of all inputs (Supplementary Note 1)."""
import os
import sys
import warnings

import numpy as np
import scipy.sparse as _sp

np.int = int                                                                      # compatibility of pyGAM with current versions of NumPy and SciPy
for _c in ("csr_matrix", "csc_matrix", "coo_matrix", "dia_matrix", "lil_matrix", "bsr_matrix", "dok_matrix"):
    if not hasattr(getattr(_sp, _c), "A"):
        setattr(getattr(_sp, _c), "A", property(lambda s: s.toarray()))
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from neural_network import mlp
from tree_models import Bins, forest, gbdt

G = 15
NET = dict(H=32, epochs=40, wd=0.5, nets=2)
KERNELS = {"kernel": (0.25, 0.3), "wide kernel": (0.1, 0.1), "narrow kernel": (1.0, 0.5)}      # width and ridge penalty


def basis(x, grid, K=6):
    """Basis of one linear and four hinge functions of an input, orthonormal on the sample."""
    c, s = np.median(x), np.subtract(*np.quantile(x, [0.9, 0.1])) + 1e-9
    kn = np.unique(np.quantile(x, np.linspace(0, 1, K)[1:-1]))
    lo, hi = np.quantile(x, [0.01, 0.99])

    def f(v):
        v = np.clip(v, lo, hi)
        return np.stack([(v - c) / s] + [np.maximum(v - k, 0) / s for k in kn], 1)

    P, Q = f(x), f(grid)
    m = P.mean(0)
    _, S, V = np.linalg.svd(P - m, full_matrices=False)
    k = S > 1e-3 * S[0]
    T = V[k].T / S[k] * np.sqrt(len(x))
    return (P - m) @ T, (Q - m) @ T


def rbf(A, B, g):
    return np.exp(-g * np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0))


class Laboratories:
    """Quantities that depend on the inputs are computed once and used for the data and for all materials."""

    def __init__(self, X, seed=0, bg=60):
        rng = np.random.default_rng(seed)
        self.X, self.seed = X, seed
        n, d = self.n, self.d = X.shape
        self.grid = np.stack([np.quantile(X[:, j], np.linspace(0.05, 0.95, G)) for j in range(d)])
        b = X[rng.choice(n, min(bg, n), False)]
        self.nb = len(b)
        E = np.repeat(np.repeat(b, G, 0)[None], d, 0)
        for j in range(d):
            E[j][:, j] = np.tile(self.grid[j], self.nb)
        self.E = E.reshape(-1, d)
        # accumulated local effects: every sample at both limits of its quantile bin
        self.edges, A = [], []
        self.cell = []
        for j in range(d):
            e = np.unique(np.quantile(X[:, j], np.linspace(0, 1, 21)))
            c = np.clip(np.searchsorted(e, X[:, j], "left"), 1, len(e) - 1)
            lo, hi = X.copy(), X.copy()
            lo[:, j], hi[:, j] = e[c - 1], e[c]
            A += [lo, hi]
            self.edges.append(e); self.cell.append(c)
        self.A = np.concatenate(A)
        self.bins = Bins(X)
        self.B, self.Eb, self.Ab = self.bins(X), self.bins(self.E), self.bins(self.A)
        self.PQ = [basis(X[:, j], self.grid[j]) for j in range(d)]
        self.P = np.concatenate([p for p, _ in self.PQ], 1)
        self.blk = np.cumsum([0] + [p.shape[1] for p, _ in self.PQ])
        # the curves of a kernel model are linear in the outcomes and are stored as an operator (d x G x n)
        self.kernel = {}
        for k, (gam, lam) in KERNELS.items():
            I = np.linalg.inv(rbf(X, X, gam / d) + lam * np.eye(n))
            KE = rbf(self.E, X, gam / d) @ I
            P = KE.reshape(d, self.nb, G, n).mean(1)
            self.kernel[k] = P - P.mean(1, keepdims=True)
            if k == "kernel":
                self.Ki = I
                KA = rbf(self.A, X, gam / d) @ I
                self.kernel_ale = np.stack([self.ale(KA[:, i]) for i in range(n)], -1)
        del KE, KA
        f = np.random.default_rng(seed).permutation(n) % 4
        self.folds = [(f != k, f == k) for k in range(4)]
        self.dml = None
        self._additive_gp_setup()

    # ---- effect curves from predictions
    def pdp(self, p):
        c = p.reshape(self.d, self.nb, G).mean(1)
        return c - c.mean(1, keepdims=True)

    def ale(self, p):
        p = p.reshape(self.d, 2, self.n)
        o = np.zeros((self.d, G))
        for j in range(self.d):
            dl = p[j, 1] - p[j, 0]
            e, c = self.edges[j], self.cell[j]
            s, k = np.bincount(c, dl, len(e)), np.bincount(c, minlength=len(e))
            v = np.interp(self.grid[j], e, np.cumsum(np.where(k > 0, s / np.maximum(k, 1), 0)))
            o[j] = v - v.mean()
        return o

    def smooth(self, V):
        o = np.zeros((self.d, G))
        for j, (P, Q) in enumerate(self.PQ):
            c = np.linalg.lstsq(np.c_[P, np.ones(self.n)], V[:, j], rcond=None)[0]
            v = Q @ c[:-1]
            o[j] = v - v.mean()
        return o

    # ---- additive splines and double machine learning
    def splines(self, y):
        P = self.P
        if not hasattr(self, "eig"):
            self.eig = np.linalg.eigh(P.T @ P)
        w, U = np.maximum(self.eig[0], 0), self.eig[1]
        r = y - y.mean()
        b = U.T @ (P.T @ r)
        yy = r @ r
        l = min(((yy - 2 * (b ** 2 / (w + l)).sum() + (b ** 2 * w / (w + l) ** 2).sum()) / (self.n - (w / (w + l)).sum()) ** 2, l) for l in np.logspace(-1, 3, 13))[1]
        c = U @ (b / (w + l))
        o = np.stack([Q @ c[self.blk[j]:self.blk[j + 1]] for j, (_, Q) in enumerate(self.PQ)])
        return o - o.mean(1, keepdims=True)

    def double_ml(self, y):
        """Double machine learning with cross-fitted kernel models, stored as a linear operator on the outcomes."""
        if self.dml is None:
            self.dml = []
            for j, (P, Q) in enumerate(self.PQ):
                O = np.delete(np.arange(self.d), j)
                Z = self.X[:, O]
                H = np.zeros((self.n, self.n))
                for a, b in self.folds:
                    g = 0.25 / max(len(O), 1)
                    H[np.ix_(b, a)] = rbf(Z[b], Z[a], g) @ np.linalg.inv(rbf(Z[a], Z[a], g) + 0.3 * np.eye(a.sum()))
                R = np.eye(self.n) - H
                S = R @ P
                C = np.linalg.solve(S.T @ S + 0.02 * self.n * np.eye(P.shape[1]) * (S ** 2).mean(), S.T @ R)
                self.dml.append((Q - Q.mean(0)) @ C)
        r = y - y.mean()
        return np.stack([M @ r for M in self.dml])

    # ---- additive Gaussian process with one orthogonal component for each input and one for all pairwise interactions,
    #      with variances that maximize the marginal likelihood
    def _additive_gp_setup(self, K=8):
        n = self.n
        self.gp, KK = [], []
        for j in range(self.d):
            x = self.X[:, j]
            u = np.unique(np.quantile(x, np.linspace(0, 1, 60)))
            k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None]) ** 2 / 0.9 ** 2)
            U, S, _ = np.linalg.svd(k(u, u) + 1e-8 * np.eye(len(u)))
            R = U[:, :K + 1] / np.sqrt(S[:K + 1])                    # Nystrom features of the kernel
            P, Q = k(x, u) @ R, k(self.grid[j], u) @ R
            m = P.mean(0)                                            # orthogonal to the constant under the sample
            P, Q = P - m, Q - m
            _, s, V = np.linalg.svd(P / np.sqrt(n), full_matrices=False)
            keep = s > 1e-3 * s[0]
            P, Q = P @ V[keep].T, Q @ V[keep].T
            c = np.sqrt((P ** 2).sum(1).mean())
            self.gp.append((P / c, Q / c))
            KK.append((P / c) @ (P / c).T)
        S1, S2 = sum(KK), sum(k ** 2 for k in KK)
        K2 = (S1 ** 2 - S2) / 2
        C = np.eye(n) - 1 / n
        K2 = C @ K2 @ C
        K2 /= max(np.trace(K2) / n, 1e-12)
        F = np.concatenate([p for p, _ in self.gp], 1)
        self.gpb = np.cumsum([0] + [p.shape[1] for p, _ in self.gp])
        w, U = np.linalg.eigh(K2)
        w = np.maximum(w, 0)
        self.gpv = []
        for r in (0.0, 0.3, 1.0, 3.0):
            Vi = (U / (1 + r * w)) @ U.T
            B = F.T @ Vi
            self.gpv.append((Vi, B, B @ F, np.log1p(r * w).sum()))

    def additive_gp(self, y, it=25, full=False):
        r = y - y.mean()
        n, p, b = self.n, self.gpb[-1], self.gpb
        k = np.diff(b)
        best = None
        for Vi, B, A, ld in self.gpv:
            By, yy = B @ r, r @ (Vi @ r)
            t, s2 = np.full(self.d, r.var() / self.d), 0.5 * r.var()
            for _ in range(it):                                      # fixed-point updates of the marginal likelihood
                D = np.repeat(1 / t, k)
                S = np.linalg.inv(A / s2 + np.diag(D))
                m = S @ By / s2
                g = k - np.add.reduceat(np.diag(S), b[:-1]) / t
                t = np.clip(np.add.reduceat(m ** 2, b[:-1]) / np.maximum(g, 1e-3), 1e-7, 1e3)
                s2 = max((yy - 2 * m @ By + m @ A @ m) / max(n - g.sum(), 1), 1e-6)
            D = np.repeat(1 / t, k)
            H = A / s2 + np.diag(D)
            m = np.linalg.solve(H, By / s2)
            ml = -0.5 * (n * np.log(s2) + ld + (np.log(np.repeat(t, k))).sum() + np.linalg.slogdet(H)[1] + yy / s2 - By @ m / s2)
            if best is None or ml > best[0]:
                best = (ml, m, s2, Vi, B, H, Vi is not self.gpv[0][0])
        m = best[1]
        o = np.stack([Q @ m[b[j]:b[j + 1]] for j, (_, Q) in enumerate(self.gp)])
        o = o - o.mean(1, keepdims=True)
        if not full:
            return o
        _, _, s2, Vi, B, H, joint = best
        Ci = Vi / s2 - B.T @ np.linalg.solve(H, B) / s2 ** 2                     # inverse covariance of the outcome
        loo = y - (Ci @ r) / np.diag(Ci)                                          # leave-one-out predictions
        comp = np.stack([P @ m[b[j]:b[j + 1]] for j, (P, _) in enumerate(self.gp)], 1)
        k_ = 1e-9 * np.trace(H) / p
        chol = np.linalg.cholesky(np.linalg.inv(H + k_ * np.eye(p)) + 1e-12 * np.eye(p))
        return o, comp, loo, joint, m, chol

    def measure(self, y, seed=None):
        """Curves of all laboratories for one vector of outcomes: {name: d x G}."""
        s = self.seed if seed is None else seed
        out = {}
        EA = np.r_[self.Eb, self.Ab]
        k = len(self.Eb)
        p = gbdt(self.B, y, EA, s, T=150, lr=0.06, leaves=12, ml=8)
        out["PD, boosting"], out["ALE, boosting"] = self.pdp(p[:k]), self.ale(p[k:])
        out["PD, shallow boosting"] = self.pdp(gbdt(self.B, y, self.Eb, s, T=150, lr=0.06, leaves=4, ml=8))
        p = forest(self.B, y, EA, s, T=80, ml=3, frac=0.4)
        out["PD, forest"], out["ALE, forest"] = self.pdp(p[:k]), self.ale(p[k:])
        r = y - y.mean()
        out["PD, kernel"], out["ALE, kernel"] = self.kernel["kernel"] @ r, self.kernel_ale @ r
        out["PD, wide kernel"], out["PD, narrow kernel"] = self.kernel["wide kernel"] @ r, self.kernel["narrow kernel"] @ r
        p = mlp(self.X, y, np.r_[self.E, self.A], s, **NET)
        out["PD, network"], out["ALE, network"] = self.pdp(p[:k]), self.ale(p[k:])
        out["Additive GP"] = self.additive_gp(y)
        out["Boosted stumps"] = self.pdp(gbdt(self.B, y, self.Eb, s, T=300, lr=0.05, leaves=2, ml=8))
        out["Additive splines"] = self.splines(y)
        out["Double ML"] = self.double_ml(y)
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.06, num_leaves=12, min_child_samples=8, verbose=-1, n_jobs=1).fit(self.X, y)
        out["TreeSHAP"] = self.smooth(m.booster_.predict(self.X, pred_contrib=True)[:, :-1])
        from pygam import LinearGAM, s as sp
        t = sp(0, n_splines=10)
        for j in range(1, self.d):
            t = t + sp(j, n_splines=10)
        if not hasattr(self, "lam"):
            g = LinearGAM(t).gridsearch(self.X, y, lam=np.logspace(-1, 3, 5), progress=False)
            self.lam = float(np.ravel(g.lam)[0])
        else:
            g = LinearGAM(t, lam=self.lam).fit(self.X, y)
        c = np.stack([g.partial_dependence(term=j, X=np.where(np.arange(self.d)[None] == j, self.grid[j][:, None], 0.0)) for j in range(self.d)])
        out["GAM"] = c - c.mean(1, keepdims=True)
        return out
