"""Weights of the materials and of the laboratories, correlated errors, shrinkage, and width of the band (Supplementary Note 5).
  models    prediction error and curve error of the 13 models of the stacked ensemble, stored in results/components/
  summary   values of Supplementary Tables 2, 12, and 22, stored in results/components.json
Usage: python component_analysis.py models [PROCESSES], then python component_analysis.py summary"""
import glob
import json
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "results", "components")
WN = ("smooth", "threshold", "entangled", "diffuse")
TREE_PRODUCERS = ("boosting", "stumps", "forest")
TREE_LABS = ("PD, boosting", "ALE, boosting", "PD, shallow boosting", "PD, forest", "ALE, forest", "Boosted stumps", "TreeSHAP")
TYPE = {**{k: "tree boosting" for k in ("PD, boosting", "ALE, boosting", "PD, shallow boosting", "Boosted stumps", "TreeSHAP")}, "PD, forest": "forest", "ALE, forest": "forest", "PD, kernel": "kernel", "ALE, kernel": "kernel",
        "PD, wide kernel": "kernel", "PD, narrow kernel": "kernel", "PD, network": "network", "ALE, network": "network"}


def models(fn):
    """Errors of the 13 models in one case."""
    from run_additional import pool_curves
    from laboratories import Laboratories
    from reference_materials import CANDIDATES, MaterialGenerator, rms
    from partly_simulated import make
    tag = os.path.basename(fn)[:-4]
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return tag
    z = np.load(fn, allow_pickle=True)
    d, k, s = tag.split("_")
    q = make(int(d), int(s), k)
    X, y = q["X"], q["y"]
    y = (y - y.mean()) / y.std()
    b = Laboratories(X, int(s))
    maker = MaterialGenerator(b, y, z["C"].astype(float), int(s))
    L, T, _ = maker.generate(40)                                                     # the same materials as in run_evaluation.py
    keys = [("additive", 0)] + [(a, i) for a, V in CANDIDATES.items() for i in range(len(V))]
    loss = np.array([np.sqrt(((y - maker.pool[a]) ** 2).mean()) for a in keys])
    E = np.stack([((pool_curves(b, L[i]) - T[i]) ** 2).mean((-1, -2)) for i in range(40)])
    np.savez(out, names=[f"{a} {i}" for a, i in keys], loss=loss, material=np.sqrt((z["material_weights"][:, None] * E).mean(0)), error=rms(pool_curves(b, y) - z["truth"]).mean(1), check=np.abs(T - z["T"]).max())
    return tag


def summary():
    """Values of the tables."""
    from analysis import LEVELS, load, rms
    from reference_materials import PRODUCERS
    pl = load("partly_simulated")
    i95 = LEVELS.index(0.95)
    r = {k: [] for k in ("law_type", "tree_materials", "tree_labs", "rho", "rho_equal", "same", "other", "noise", "noise_est", "case_width", "case_error")}
    H, A, B = [], [], []
    for z in pl:
        C, M, T, t = z["C"].astype(float), z["M"].astype(float), z["T"].astype(float), z["truth"]
        p, u, labs = np.array([str(v) for v in z["producer"]]), z["material_weights"], z["labs"]
        e = ((M - T[:, None]) ** 2).mean((-1, -2))                                # materials x laboratories
        L = rms(C - t).mean(1)
        r["law_type"].append(z["law_type"])
        r["tree_materials"].append(u[np.isin(p, TREE_PRODUCERS)].sum() / u.sum())
        r["tree_labs"].append(z["weights"][np.isin(labs, TREE_LABS)].sum() / z["weights"].sum())
        r["rho"].append(spearmanr(np.sqrt((u[:, None] * e).mean(0)), L)[0])
        r["rho_equal"].append(spearmanr(np.sqrt(e.mean(0)), L)[0])
        c = np.corrcoef((C - t).reshape(len(C), -1))
        g = np.array([TYPE.get(l, l) for l in labs])
        s = g[:, None] == g[None]
        r["same"].append(c[s & ~np.eye(len(g), dtype=bool)].mean())
        r["other"].append(c[~s].mean())
        r["noise"].append(float(z["noise"]) ** 2 / (1 + float(z["noise"]) ** 2))
        r["noise_est"].append(1 - float(z["signal"]))
        d, h = np.abs(z["curve"] - t), z["half"][i95]
        H.append(h.ravel()); A.append(d.ravel())
        r["case_width"].append(2 * h.mean()); r["case_error"].append(d.mean())
        raw, med = np.tensordot(z["weights"], C, 1), np.median(C, 0)
        B += [dict(size=a, before=b, after=c_, median=m, e_before=x, e_after=y_) for a, b, c_, m, x, y_ in zip(rms(t), rms(raw), rms(z["curve"]), rms(med), rms(raw - t), rms(z["curve"] - t))]
    w = np.array(r.pop("law_type"))
    r = {k: np.array(v, float) for k, v in r.items()}
    by = lambda v: {**{k: float(v[w == k].mean()) for k in WN}, "all": float(v.mean())}
    o = {k: by(r[k]) for k in ("tree_materials", "tree_labs", "rho", "rho_equal")}
    o["share_positive"] = float((r["rho"] > 0).mean())
    o["error_correlation"] = dict(same_type=float(r["same"].mean()), other=float(r["other"].mean()))
    o["noise_correlation"] = float(np.corrcoef(r["noise"], r["noise_est"])[0, 1])
    o["width_error_between_cases"] = float(spearmanr(r["case_width"], r["case_error"])[0])
    h, a = np.concatenate(H), np.concatenate(A)
    q = np.argsort(np.argsort(h, kind="stable"), kind="stable") * 4 // len(h)     # four groups of equal size
    o["width_groups"] = [dict(n=int((q == k).sum()), width=float(2 * h[q == k].mean()), error=float(np.sqrt((a[q == k] ** 2).mean())), cover=float((a[q == k] <= h[q == k]).mean())) for k in range(4)]
    P2 = lambda f: np.array([f(z) for z in pl])
    o["position"] = dict(error=np.array([np.sqrt(((z["curve"] - z["truth"]) ** 2).mean(0)) for z in pl]).mean(0).tolist(), width=(2 * np.array([z["half"][i95].mean(0) for z in pl]).mean(0)).tolist())
    size = np.array([b["size"] for b in B])
    before = np.array([b["before"] for b in B])
    o["size_groups"] = [dict(group=n, n=int(m.sum()), **{k: float(np.mean([b[k] for b, x in zip(B, m) if x])) for k in ("size", "before", "after", "median", "e_before", "e_after")})
                        for n, m in (("0", size < 1e-6), ("<0.1", (size >= 1e-6) & (size < 0.1)), ("0.1-0.3", (size >= 0.1) & (size < 0.3)), (">=0.3", size >= 0.3))]
    o["no_effect_share"] = dict(small=float((size[before < 0.05] < 1e-6).mean()), large=float((size[before >= 0.05] < 1e-6).mean()))
    F = sorted(glob.glob(OUT + "/*.npz"))
    if F:
        Q = [np.load(f, allow_pickle=True) for f in F]
        w = np.array([os.path.basename(f).split("_")[1] for f in F])
        o["models"] = dict(cases=len(F), prediction=by(np.array([spearmanr(q["loss"], q["error"])[0] for q in Q])), material=by(np.array([spearmanr(q["material"], q["error"])[0] for q in Q])),
                           best_by_prediction=float(np.mean([q["error"][q["loss"].argmin()] for q in Q])), best_by_material=float(np.mean([q["error"][q["material"].argmin()] for q in Q])), best=float(np.mean([q["error"].min() for q in Q])),
                           check=float(max(q["check"] for q in Q)))
    json.dump(o, open(os.path.join(HERE, "results", "components.json"), "w"), indent=1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "summary":
        summary()
    else:
        F = sorted(glob.glob(os.path.join(os.environ.get("ROUND_ROBIN_RAW", os.path.join(HERE, "results", "raw")), "partly_simulated", "*_100.npz")))
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as p:
            for i, t in enumerate(p.imap_unordered(models, F)):
                print(i + 1, len(F), t, flush=True)
