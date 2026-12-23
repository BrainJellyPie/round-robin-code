"""Evaluation measures and statistical tests."""
import glob
import os

import numpy as np
from scipy.stats import wilcoxon

from round_robin import LEVELS, certify

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("ROUND_ROBIN_RAW", os.path.join(HERE, "results", "raw"))
OURS = "Round robin"
rms = lambda c: np.sqrt((c ** 2).mean(-1))


def load(part, raw=None):
    """All cases of one evaluation."""
    out = []
    for f in sorted(glob.glob(f"{raw or RAW}/{part}/*.npz")):
        z = {k: v for k, v in np.load(f, allow_pickle=True).items()}
        k = os.path.basename(f)[:-4].split("_")
        z["seed"], z["key"] = int(k[-1]), k[:-1]
        z["data_set"] = str(z["data_set"])
        if len(k) > 2:
            z["law_type"] = k[1]
        if len(k) > 3:
            z["level"] = float(k[2])
        z["labs"], z["others"], z["bands"] = [str(v) for v in z["labs"]], [str(v) for v in z["others"]], [str(v) for v in z["bands"]]
        out.append(z)
    return out


def curves(z):
    return {OURS: z["curve"], **dict(zip(z["labs"], z["C"])), **dict(zip(z["others"], z["other_curves"]))}


def errors(z, truth="truth"):
    """RMSE of the effect curves, in standard deviations of the outcome, averaged over the inputs."""
    return {k: float(rms(c - z[truth]).mean()) for k, c in curves(z).items()}


def band_scores(z, level=0.95):
    """Coverage, mean width, and mean interval score of every band."""
    i = LEVELS.index(level)
    a = 1 - level
    B = {OURS: (z["curve"], z["half"][i]), **{k: (z["band_center"][j], z["band_half"][j, i]) for j, k in enumerate(z["bands"])}}
    o = {}
    for k, (c, h) in B.items():
        d = np.abs(c - z["truth"])
        o[k] = (float((d <= h).mean()), float(2 * h.mean()), float((2 * h + 2 / a * np.maximum(d - h, 0)).mean()))
    return o


def by_unit(units, values):
    """Means over the cases of each unit (a data set or a law): units x methods."""
    U, M = sorted(set(units)), list(values[0])
    return U, M, np.array([[np.nanmean([v[m] for u, v in zip(units, values) if u == x]) for m in M] for x in U])


def test(units, values, ours=OURS, higher=False):
    """Paired two-sided Wilcoxon tests over units, Holm-corrected over the comparators."""
    U, M, T = by_unit(units, values)
    S = -T if higher else T
    i = M.index(ours)
    r = {}
    for j, m in enumerate(M):
        if j != i:
            d = S[:, j] - S[:, i]
            r[m] = dict(mean=float(T[:, j].mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=float(wilcoxon(d).pvalue))
    run = 0.0
    q = sorted(r, key=lambda m: r[m]["p"])
    for k, m in enumerate(q):
        run = max(run, min(1.0, r[m]["p"] * (len(q) - k)))
        r[m]["holm"] = run
    rank = S.argsort(1).argsort(1) + 1
    for j, m in enumerate(M):
        r.setdefault(m, dict(mean=float(T[:, j].mean())))["rank"] = float(rank[:, j].mean())
    return r, U, M, T


VARIANTS = {
    "Full method": {}, "No similarity weights": dict(tau=np.inf), "No evidence weights": dict(share=0.0), "No shrinkage": dict(shrinkage=False),
    "Equal laboratory weights": dict(learn=False), "Same producer included": dict(cross=False), "No level correction": dict(correction=False),
}


def recertify(z, idx=None, labs=None, **kw):
    """Error, coverage, width, and interval score of a variant, or of subsets of the materials (idx) or laboratories (labs)."""
    C, M, T, p = z["C"].astype(float), z["M"].astype(float), z["T"].astype(float), z["producer"]
    if idx is not None:
        M, T, p = M[idx], T[idx], p[idx]
    if labs is not None:
        C, M = C[labs], M[:, labs]
    r = certify(C, M, T, p, z["evidence"], **kw)
    i = LEVELS.index(0.95)
    d, h = np.abs(r["curve"] - z["truth"]), r["half"][0.95]
    return dict(err=float(rms(r["curve"] - z["truth"]).mean()), cover=float((d <= h).mean()), width=float(2 * h.mean()), score=float((2 * h + 40 * np.maximum(d - h, 0)).mean()))
