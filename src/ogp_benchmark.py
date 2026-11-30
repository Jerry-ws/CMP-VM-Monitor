"""Sanity check for the OGP-style GP: the official PHM 2016 split (train -> test / val),
per-wafer features only, compared with LightGBM in results/benchmark.json (setting A).
If the GP is far worse here too, the gap comes from the GP / features, not from the
online setting. One GP per group, ARD kernel + White, inputs standardised."""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import GROUPS, TARGET, feature_columns  # noqa: E402
from ogp_exp import USAGE, N_TOP, _kernel  # noqa: E402


def cols_for(tr, feats, mode):
    if mode == "all":
        return [c for c in feats if tr[c].std() > 0]
    cand = [c for c in feats if c not in USAGE and tr[c].std() > 0]
    corr = tr[cand].corrwith(tr[TARGET]).abs().sort_values(ascending=False)
    return [c for c in USAGE if tr[c].std() > 0] + list(corr.index[:N_TOP])


def run():
    d = pd.read_parquet(PROCESSED / "wafers.parquet")
    feats = feature_columns(d)
    out = {}
    for mode in ["sel", "all"]:
        for kind in ["rbf", "matern"]:
            t0 = time.perf_counter()
            se = {"test": [], "val": []}
            for g in GROUPS:
                x = d[d.grp == g]
                tr = x[x.split == "train"]
                cols = cols_for(tr, feats, mode)
                mu, sd = tr[cols].mean(), tr[cols].std() + 1e-9
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gp = GaussianProcessRegressor(_kernel(len(cols), kind), normalize_y=True, random_state=0)
                    gp.fit(((tr[cols] - mu) / sd).to_numpy(), tr[TARGET].to_numpy())
                for sp in se:
                    te = x[x.split == sp]
                    se[sp] += list((te[TARGET].to_numpy() - gp.predict(((te[cols] - mu) / sd).to_numpy())) ** 2)
            key = f"GP_{kind}_{mode}"
            out[key] = {sp: {"MSE": float(np.mean(v))} for sp, v in se.items()}
            out[key]["seconds"] = time.perf_counter() - t0
            print(key, {sp: round(np.mean(v), 2) for sp, v in se.items()}, f"{out[key]['seconds']:.0f}s", flush=True)
    lgbm = json.loads((ROOT / "results" / "benchmark.json").read_text())["A_per_wafer"]
    out["LightGBM_reference"] = {sp: {"MSE": lgbm[sp]["MSE"]} for sp in ["test", "val"]}
    (ROOT / "results" / "ogp_benchmark.json").write_text(json.dumps(out, indent=2))
    print("LightGBM (results/benchmark.json):", {sp: round(lgbm[sp]["MSE"], 2) for sp in ["test", "val"]})


if __name__ == "__main__":
    run()
