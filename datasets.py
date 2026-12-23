"""Public data sets from OpenML, stored in a local folder after the first download."""
import json
import os
import urllib.request

import numpy as np
import pandas as pd

FOLDER = os.environ.get("ROUND_ROBIN_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))


def raw(did):
    """The original data set and its description."""
    os.makedirs(FOLDER, exist_ok=True)
    f, j = f"{FOLDER}/{did}.parquet", f"{FOLDER}/{did}.json"
    if not (os.path.exists(f) and os.path.exists(j)):
        d = json.load(urllib.request.urlopen(f"https://www.openml.org/api/v1/json/data/{did}", timeout=60))["data_set_description"]
        url = d.get("parquet_url") or f"https://data.openml.org/datasets/{int(did) // 10000:04d}/{int(did):04d}/dataset_{did}.pq"
        open(f, "wb").write(urllib.request.urlopen(url.replace("http://", "https://"), timeout=180).read())
        json.dump({"name": d["name"], "target": d.get("default_target_attribute"), "version": d.get("version")}, open(j, "w"))
    return pd.read_parquet(f), json.load(open(j))


def load(did, max_rows=None, seed=0, onehot_max=12, target=None):
    """Inputs X, outcome y, names of the inputs, and name of the data set. Categories are represented by indicators or, for more than onehot_max categories, by their frequency."""
    D, m = raw(did)
    t = target or m["target"]
    D = D.dropna(subset=[t])
    if max_rows and len(D) > max_rows:
        D = D.sample(max_rows, random_state=seed)
    y = D[t]
    X = D.drop(columns=[t])
    cols = []
    names = []
    for c in X.columns:
        s = X[c]
        if s.dtype.name in ("category", "object", "string", "bool", "str") or not pd.api.types.is_numeric_dtype(s):
            k = s.astype(str)
            num = pd.to_numeric(k, errors="coerce")
            if num.notna().mean() > 0.95 and num.nunique() > 2:
                cols.append(num.fillna(num.median()).to_numpy(float)); names.append(c); continue
            v = k.value_counts()
            if len(v) == 2:
                cols.append((k == v.index[0]).to_numpy(float)); names.append(c)
            elif len(v) <= onehot_max:
                for u in v.index:
                    cols.append((k == u).to_numpy(float)); names.append(f"{c}={u}")
            else:
                cols.append(k.map(v).to_numpy(float)); names.append(f"{c}#freq")
        else:
            a = s.to_numpy(float)
            cols.append(np.where(np.isfinite(a), a, np.nanmedian(a))); names.append(c)
    X = np.stack(cols, 1)
    keep = X.std(0) > 0
    X = X[:, keep]
    names = [a for a, b in zip(names, keep) if b]
    yn = pd.to_numeric(y.astype(str), errors="coerce")
    if y.nunique() == 2:
        lev = sorted(y.astype(str).unique())
        y = (y.astype(str) == lev[1]).to_numpy(float)
    elif yn.notna().all():
        y = yn.to_numpy(float)
    else:
        y = y.astype("category").cat.codes.to_numpy(float)
    return X, y, names, m["name"]
