"""Coverage by type of law and by size of the effect, and the results of run_additional.py, stored in results/additional.json.
All means are computed over the data sets or over the known laws."""
import glob
import json
import os

import numpy as np
from scipy.optimize import linprog
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("ROUND_ROBIN_RAW", os.path.join(HERE, "results", "raw"))
ADD = os.path.join(HERE, "results", "additional")
I95 = 5
OURS = "Round robin"
e = lambda c, T: float(np.sqrt(((c - T) ** 2).mean(-1)).mean())


def fits(lo, up, x):
    """Whether a horizontal line, and whether a straight line, fits between lo and up."""
    A = np.c_[np.ones(len(x)), x]
    flat = bool(lo.max() <= up.min())
    return flat, flat or linprog([0, 0], A_ub=np.r_[A, -A], b_ub=np.r_[up, -lo], bounds=[(None, None)] * 2, method="highs").status == 0


def unit_mean(units, v):
    U = sorted(set(units))
    u, v = np.array(units), np.array(v, float)
    return np.array([np.nanmean(v[u == k]) for k in U])


def compare(units, a, b):
    d = unit_mean(units, b) - unit_mean(units, a)
    return dict(mean=float(unit_mean(units, b).mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=float(wilcoxon(d).pvalue))


out = {}
for part in ("partly_simulated", "known_laws"):
    rows, inp = [], []
    for f in sorted(glob.glob(f"{RAW}/{part}/*.npz")):
        tag = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        g = f"{ADD}/{part}_{tag}.npz"
        a = np.load(g) if os.path.exists(g) else None
        law_type = tag.split("_")[1] if part == "partly_simulated" else "law"
        unit = tag.split("_")[0] if part == "partly_simulated" else tag.rsplit("_", 1)[0]
        T, c, x = z["truth"], z["curve"], z["grid"]
        nm = [OURS] + [str(k) for k in z["bands"]]
        B = [(c, z["half"][I95])] + [(z["band_center"][i], z["band_half"][i][I95]) for i in range(len(z["bands"]))]
        for j in range(len(T)):
            q = dict(unit=unit, law_type=law_type, size=float(np.sqrt((T[j] ** 2).mean())), cover={k: float((np.abs(T[j] - m[j]) <= h[j]).mean()) for k, (m, h) in zip(nm, B)})
            A = np.c_[np.ones(len(x[j])), x[j]]
            q["bend"] = float(np.sqrt(((T[j] - A @ np.linalg.lstsq(A, T[j], rcond=None)[0]) ** 2).mean()))
            q["point"] = [*fits(c[j] - z["half"][I95][j], c[j] + z["half"][I95][j], x[j]), bool((np.abs(T[j] - c[j]) <= z["half"][I95][j]).all())]
            if a is not None:
                w = a["whole"][I95][j]
                q["whole"] = [*fits(c[j] - w, c[j] + w, x[j]), bool((np.abs(T[j] - c[j]) <= w).all())]
                q["width"] = [float(2 * z["half"][I95][j].mean()), float(2 * w.mean())]
            inp.append(q)
        r = dict(unit=unit, law_type=law_type, seed=int(tag.rsplit("_", 1)[1]))
        M = {OURS: c, **{str(k): v for k, v in zip(z["labs"], z["C"])}, **{str(k): v for k, v in zip(z["others"], z["other_curves"])}}
        r["err"] = {k: e(v, T) for k, v in M.items()}
        if a is not None:
            r["full"] = {k: e(v, a["full_truth"]) for k, v in M.items()}
            r["full_cover"] = float((np.abs(a["full_truth"] - c) <= z["half"][I95]).mean())
            if "same_curve" in a.files:
                d, h = np.abs(a["same_curve"] - T), a["same_half"][I95]
                r["same"] = dict(err=e(a["same_curve"], T), raw=e(a["same_raw"], T), cover=float((d <= h).mean()), score=float((2 * h + 40 * np.maximum(d - h, 0)).mean()))
        rows.append(r)
    o = out[part] = {}
    # coverage by type of law and by size of the effect
    sel = {"all inputs": lambda q: True, "no effect": lambda q: q["size"] < 1e-6, "below 0.1": lambda q: 1e-6 <= q["size"] < 0.1, "0.1 and above": lambda q: q["size"] >= 0.1}
    if part == "partly_simulated":
        sel.update({w: (lambda q, w=w: q["law_type"] == w) for w in ("smooth", "threshold", "entangled", "diffuse")})
    o["coverage"] = {s: dict(n=sum(map(f, inp)), **{k: float(unit_mean([q["unit"] for q in inp if f(q)], [q["cover"][k] for q in inp if f(q)]).mean()) for k in nm}) for s, f in sel.items() if any(map(f, inp))}
    o["coverage_by_unit"] = {u: float(np.mean([q["cover"][OURS] for q in inp if q["unit"] == u])) for u in sorted({q["unit"] for q in inp})}
    # horizontal and straight lines inside the bands
    done = [q for q in inp if "whole" in q]
    o["shapes"] = {}
    for b in ("point", "whole"):
        zero, line = [q for q in done if q["size"] < 1e-6], [q for q in done if q["size"] >= 1e-6 and q["bend"] < 0.02 * q["size"]]
        s = dict(inputs=len(done), whole_inside=float(unit_mean([q["unit"] for q in done], [q[b][2] for q in done]).mean()), width=float(unit_mean([q["unit"] for q in done], [q["width"][b == "whole"] for q in done]).mean()),
                 zero=len(zero), zero_flat_excluded=sum(not q[b][0] for q in zero), straight=len(line), straight_line_excluded=sum(not q[b][1] for q in line))
        for t in (0.1, 0.2, 0.3):
            v = [q for q in done if q["size"] >= t]
            s[f"size {t}"] = [len(v), sum(not q[b][0] for q in v)]
            v = [q for q in done if q["bend"] >= t]
            s[f"bend {t}"] = [len(v), sum(not q[b][1] for q in v)]
        o["shapes"][b] = s
    # true curves from all samples
    F = [r for r in rows if "full" in r]
    U = [r["unit"] for r in F]
    o["full_truth"] = dict(cases=len(F), cover=float(unit_mean(U, [r["full_cover"] for r in F]).mean()), ours=float(unit_mean(U, [r["full"][OURS] for r in F]).mean()),
                           **{"others": {k: compare(U, [r["full"][OURS] for r in F], [r["full"][k] for r in F]) for k in F[0]["full"] if k != OURS}})
    M_ = np.stack([unit_mean(U, [r["full"][k] for r in F]) for k in F[0]["full"]])
    o["full_truth"]["rank"] = dict(zip(F[0]["full"], (M_.argsort(0).argsort(0) + 1).mean(1).tolist()))
    # the round robin with the 13 models of the stacked ensemble
    Q = [r for r in rows if "same" in r]
    for name, q in (("same_models", [r for r in Q if r["seed"] == 100]),):
        if q:
            U = [r["unit"] for r in q]
            st = [r["err"]["Stacked ensemble"] for r in q]
            v = {"Stacked ensemble": st, "13 models, no shrinkage": [r["same"]["raw"] for r in q], "13 models": [r["same"]["err"] for r in q], "Round robin": [r["err"][OURS] for r in q]}
            o[name] = dict(cases=len(q), sets=len(set(U)), cover=float(unit_mean(U, [r["same"]["cover"] for r in q]).mean()), score=float(unit_mean(U, [r["same"]["score"] for r in q]).mean()), stacked=float(unit_mean(U, st).mean()),
                           **{k: compare(U, w, st) | dict(mean=float(unit_mean(U, w).mean())) for k, w in v.items() if k != "Stacked ensemble"},
                           full_against_same=compare(U, v["Round robin"], v["13 models"]))
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "additional.json"), "w"), indent=1)
