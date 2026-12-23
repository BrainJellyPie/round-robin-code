"""Case study: temperature and the hourly use of shared bicycles (OpenML 44063). Usage: python case_study.py SAMPLE with SAMPLE 100, 101, or 102.
Inputs: temperature, hour of the day, humidity, and wind speed. The training sample contains 1,600 hours, and two models are fitted to the remaining hours."""
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_additional import bands, parts
from datasets import raw
from laboratories import Laboratories
from round_robin import RoundRobin
from tree_models import forest, gbdt

NAMES = ["temp", "hour", "humidity", "windspeed"]
s = int(sys.argv[1])
D, _ = raw(44063)
X, y = D[NAMES].to_numpy(float), D["count"].to_numpy(float)
p = np.random.default_rng([s, 44063, 9]).permutation(len(X))
a, u = p[:1600], p[1600:]
y = np.clip(y, *np.quantile(y[a], [0.01, 0.99]))
if np.mean(y[a]) > 1.5 * np.median(y[a]):
    y = np.log(y)
m, sd = X[a].mean(0), X[a].std(0)
Z = (X - m) / sd
b = Laboratories(Z[a], s)
rr = RoundRobin(Z[a], y[a], W=40, seed=s, bench=b)
r = rr.run()
c, sr, A, sm, _, _ = parts(rr.C, rr.M, rr.T, rr.producer, rr.maker.w)
pt, wh = bands(c, sr, A, sm, 40)
ym, ys = y[a].mean(), y[a].std()
B, E = np.ascontiguousarray(b.bins(Z[u])), b.Eb
t = (y[u] - ym) / ys
ref = {"boosting": b.pdp(gbdt(B, t, E, 0, T=600, lr=0.06, leaves=31, ml=20)), "forest": b.pdp(forest(B, t, E, 0, T=200, ml=5, frac=0.6))}
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
np.savez_compressed(os.path.join(HERE, "results", f"case_bicycles_{s}.npz"), names=NAMES, grid=b.grid * sd[:, None] + m[:, None], labs=rr.names, C=rr.C, curve=r["curve"], point=pt, whole=wh, weights=r["weights"],
                    ref=np.stack(list(ref.values())), refs=list(ref), mean=ym, sd=ys, unseen=len(u))
