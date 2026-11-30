"""Standard PHM 2016 benchmark check (official train -> test/val split).

Two settings:
  A. per-wafer features only (what a VM model sees in production)
  B. + "neighbour label" features: MRR of the nearest-in-time *training* wafers
     in the same group. Many published PHM 2016 results use features like this.
     It assumes the true MRR of nearby wafers is known, which is not the case
     when only a fraction of wafers is physically measured.
"""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from data import PROCESSED, ROOT
from features import TARGET, feature_columns

PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31,
              min_child_samples=10, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, verbose=-1)


def neighbour_features(d: pd.DataFrame, k: int = 5) -> pd.DataFrame:
    """Mean/last MRR of the k training wafers just before each wafer (same group)."""
    d = d.sort_values("t_start").copy()
    d["nb_mean"], d["nb_last"] = np.nan, np.nan
    for _, x in d.groupby("grp"):
        tr = x[x.split == "train"]
        t_tr, y_tr = tr.t_start.to_numpy(), tr[TARGET].to_numpy()
        for i, t in zip(x.index, x.t_start.to_numpy()):
            j = np.searchsorted(t_tr, t, side="left")  # strictly earlier wafers
            if j == 0:
                continue
            prev = y_tr[max(0, j - k):j]
            d.loc[i, "nb_mean"], d.loc[i, "nb_last"] = prev.mean(), prev[-1]
    return d


def run() -> dict:
    d = neighbour_features(pd.read_parquet(PROCESSED / "wafers.parquet"))
    base = feature_columns(d.drop(columns=["nb_mean", "nb_last"]))
    res = {}
    for name, cols in {"A_per_wafer": base, "B_with_neighbour_labels": base + ["nb_mean", "nb_last"]}.items():
        tr = d[d.split == "train"]
        m = lgb.LGBMRegressor(random_state=0, **PARAMS).fit(tr[cols], tr[TARGET])
        r = {}
        for sp in ["test", "val"]:
            te = d[d.split == sp]
            err = te[TARGET] - m.predict(te[cols])
            r[sp] = {"MSE": float((err ** 2).mean()),
                     "MSE_by_group": {g: float((e ** 2).mean()) for g, e in err.groupby(te.grp)}}
        res[name] = r
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
