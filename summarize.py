"""Results of all evaluations and of the variants from the cases in results/raw, stored in results/summary.json."""
import json
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analysis as A
from analysis import VARIANTS, LEVELS, OURS, band_scores, errors, load, recertify, rms

OUT = os.path.join(HERE, "results")


def case(z):
    """Errors, coverage, and weights of one case with known true curves."""
    B = {OURS: (z["curve"], z["half"]), **{k: (z["band_center"][j], z["band_half"][j]) for j, k in enumerate(z["bands"])}}
    return dict(
        data_set=z["data_set"], law_type=z.get("law_type"), level=z.get("level"), seed=z["seed"], n=int(z["n"]), d=int(z["curve"].shape[0]), noise=float(z["noise"]),
        err=errors(z), err_ale=errors(z, "truth_ale"), bands=band_scores(z), cover={k: [float((np.abs(c - z["truth"]) <= h[i]).mean()) for i in range(len(LEVELS))] for k, (c, h) in B.items()},
        material_error=z["material_error"].tolist(), data_error=rms(z["C"] - z["truth"]).mean(1).tolist(), weights=z["weights"].tolist(), evidence=z["evidence"].tolist(), best=str(z["best"]), rashomon=int(z["rashomon"]))


def change_components(z):
    """Results of all variants for one case."""
    o = {k: recertify(z, **kw) for k, kw in VARIANTS.items()}
    o["Original roles"] = recertify(z, idx=np.where(~z["exchanged"])[0])
    o["Exchanged roles"] = recertify(z, idx=np.where(z["exchanged"])[0])
    # random subsets of the materials with the same size as the two groups of roles (mean of three subsets)
    r = np.random.default_rng(z["seed"] * 11 + len(z["data_set"]))
    for k, n in (("Random subset, as many as original", (~z["exchanged"]).sum()), ("Random subset, as many as exchanged", z["exchanged"].sum())):
        v = [recertify(z, idx=np.sort(r.choice(len(z["exchanged"]), n, False))) for _ in range(3)]
        o[k] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
    return o


def subsets(z):
    """Random subsets of the materials and of the laboratories, and the round robin without each laboratory."""
    r = np.random.default_rng(z["seed"] * 7 + len(z["data_set"]))
    W, L = len(z["M"]), len(z["C"])
    m, l = {}, {}
    for w in (6, 10, 16, 24, 32, 40):
        v = [recertify(z, idx=np.sort(r.choice(W, w, False))) for _ in range(1 if w == W else 2)]
        m[w] = {k: float(np.mean([x[k] for x in v])) for k in v[0]}
    for w in (2, 3, 5, 8, 12, 17):
        e, md = [], []
        for _ in range(1 if w == L else 3):
            i = np.sort(r.choice(L, w, False))
            e.append(recertify(z, labs=i)["err"])
            md.append(float(rms(np.median(z["C"][i], 0) - z["truth"]).mean()))
        l[w] = dict(err=float(np.mean(e)), median=float(np.mean(md)))
    drop = {z["labs"][i]: recertify(z, labs=np.delete(np.arange(L), i))["err"] for i in range(L)}
    return m, l, drop


def unseen_r2(z):
    """Coefficient of determination of every method on the new samples."""
    from real_outcomes import unseen
    r, n = unseen(int(z["key"][0]), z["seed"], z["grid"], A.curves(z))
    return dict(data_set=z["data_set"], seed=z["seed"], r2=r, unseen=n)


def example(z, j):
    """Curves of one input."""
    k = LEVELS.index(0.95)
    f = lambda v: np.asarray(v, float).round(5).tolist()
    return dict(data_set=z["data_set"], law_type=z.get("law_type"), feature=str(z["features"][j]), grid=f(z["grid"][j]), truth=f(z["truth"][j]), curve=f(z["curve"][j]), half=f(z["half"][k][j]),
                labs={n: f(c[j]) for n, c in zip(z["labs"], z["C"])}, others={n: f(c[j]) for n, c in zip(z["others"], z["other_curves"])})


def law_curves(Z):
    """Curves of every input of the known laws."""
    from known_laws import make_law
    o = []
    for z in Z:
        m, s = make_law(z["data_set"], z["seed"])["scale"]                            # original units of the inputs
        o += [dict(example(z, j), seed=z["seed"], scale=[float(m[j]), float(s[j])]) for j in range(len(z["curve"]))]
    return o


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = {}
    P = {k: load(k) for k in ("partly_simulated", "known_laws", "real_outcomes", "noise", "sample_size")}
    S["labs"] = P["partly_simulated"][0]["labs"]
    for k in ("partly_simulated", "known_laws", "noise", "sample_size"):
        S[k] = [case(z) for z in P[k]]
    with Pool(2) as p:
        S["variants"] = [dict(data_set=z["data_set"], law_type=z["law_type"], r=r) for z, r in zip(P["partly_simulated"], p.map(change_components, P["partly_simulated"], chunksize=2))]
        sub = [z for z in P["partly_simulated"] if z["seed"] == min(q["seed"] for q in P["partly_simulated"])]
        S["subsets"] = [dict(data_set=z["data_set"], law_type=z["law_type"], materials=m, laboratories=l, without_laboratory=d) for z, (m, l, d) in zip(sub, p.map(subsets, sub, chunksize=1))]
        S["real_outcomes"] = p.map(unseen_r2, P["real_outcomes"], chunksize=1)
    # the input with the largest disagreement in each partly simulated case, and every input of the known laws
    ex = []
    for z in P["partly_simulated"]:
        s = rms(z["C"] - z["C"].mean(0)).mean(0) * (rms(z["truth"]) > 0.15)
        j = int(np.argmax(s))
        ex.append(example(z, j))
    S["examples"] = ex
    S["law_curves"] = law_curves(P["known_laws"])
    json.dump(S, open(OUT + "/summary.json", "w"))
