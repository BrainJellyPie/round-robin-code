"""The evaluations of the paper. Usage: python run_evaluation.py EVALUATION SAMPLES
EVALUATION is partly_simulated (2 samples), known_laws (6), real_outcomes (3), noise (1), or sample_size (1).
Each case is stored in results/raw/EVALUATION/."""
import os
import sys
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from comparators import compare
from laboratories import Laboratories
from round_robin import LEVELS, RoundRobin
from partly_simulated import LAW_TYPES, make

RAW = os.environ.get("ROUND_ROBIN_RAW", os.path.join(HERE, "results", "raw"))
SELECTION = [44959, 44977, 44964, 44971, 44978, 44983, 44973, 44956, 1494, 44989]          # data sets on which the tuning parameters were determined
EVALUATION = [44957, 44963, 44965, 44969, 44970, 44972, 44976, 44980, 44981, 45012, 44974, 45402, 44968, 41021, 218, 216, 503, 558, 505, 44063, 44064, 45032, 44979, 44990]
REAL_OUTCOMES = [44963, 44976, 44980, 44981, 45012, 44974, 218, 216, 503, 558, 44063, 44064, 44979, 44969, 45032, 45402]
NOISE_AND_SIZE = [44963, 44976, 44980, 45012, 216, 503]


def one(a):
    """One case: all curves and bands, the true curves, and the materials."""
    part, key, s, kw, W = a
    tag = "_".join(str(k) for k in (key if isinstance(key, tuple) else (key,))).replace(" ", "-")
    fn = f"{RAW}/{part}/{tag}_{s}.npz"
    if os.path.exists(fn):
        return fn
    if part == "real_outcomes":                                                  # evaluated by the predictions for new samples
        from real_outcomes import split
        q = split(key, s)
        X, y = q["X"], q["y"]
        b = Laboratories(X, s)
        sd = y.std()
        T = TA = np.full((b.d, b.grid.shape[1]), np.nan)
    else:
        if part == "known_laws":
            from known_laws import make_law
            q = make_law(key, s)
        else:
            q = make(key[0], s, key[1], **kw)
        if q is None:
            return fn
        X, y = q["X"], q["y"]
        b = Laboratories(X, s)
        sd = y.std()
        T, TA = b.pdp(q["f"](b.E)) / sd, b.ale(q["f"](b.A)) / sd
    rr = RoundRobin(X, y, W=W, seed=s, bench=b)
    r = rr.run()
    cur, band, info = compare(b, rr.y, rr.C, rr.names, r["material_error"], rr.maker, s)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    bn = list(band)
    np.savez_compressed(
        fn, data_set=q["name"], features=q["names"], noise=q.get("noise", np.nan), n=b.n, grid=b.grid, truth=T, truth_ale=TA, labs=rr.names, C=rr.C.astype("f4"),
        M=rr.M.astype("f4"), T=rr.T.astype("f4"), producer=rr.producer, exchanged=[i["exchanged"] for i in rr.info], resampled=[i["resampled"] for i in rr.info], evidence=rr.maker.w, signal=rr.maker.signal,
        curve=r["curve"], half=np.stack([r["half"][l] for l in LEVELS]), weights=r["weights"], shrink=r["shrink"], material_weights=r["material_weights"], material_error=r["material_error"],
        others=list(cur), other_curves=np.stack(list(cur.values())), bands=bn, band_center=np.stack([band[k][0] for k in bn]),
        band_half=np.stack([np.stack([band[k][1](l) for l in LEVELS]) for k in bn]), rashomon=info["rashomon"], best=info["best"])
    return fn


def jobs(part, S):
    if part == "partly_simulated":
        return [(part, (d, k), s, {}, 40) for s in S for d in EVALUATION for k in LAW_TYPES]
    if part == "selection":
        return [(part, (d, k), s, {}, 40) for s in S for d in SELECTION for k in LAW_TYPES]
    if part == "known_laws":
        from known_laws import LAWS
        return [(part, k, s, {}, 40) for s in S for k in LAWS]
    if part == "real_outcomes":
        return [(part, d, s, {}, 40) for s in S for d in REAL_OUTCOMES]
    if part == "noise":
        return [(part, (d, k, r), s, dict(noise=r), 24) for s in S for r in (0.25, 0.5, 1.0, 2.0) for d in NOISE_AND_SIZE for k in LAW_TYPES]
    if part == "sample_size":
        return [(part, (d, k, n), s, dict(n=n, noise=0.8), 24) for s in S for n in (200, 400, 800, 1600) for d in NOISE_AND_SIZE for k in LAW_TYPES]
    raise SystemExit(part)


if __name__ == "__main__":
    J = jobs(sys.argv[1], range(100, 100 + int(sys.argv[2])))
    with Pool(int(os.environ.get("ROUND_ROBIN_PROCESSES", "2"))) as p:
        for i, f in enumerate(p.imap_unordered(one, J)):
            print(f"{i + 1}/{len(J)} {os.path.basename(f)}", flush=True)
