"""Clean the per-wafer table and add process-group and maintenance features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data import PROCESSED, USAGE

TARGET = "AVG_REMOVAL_RATE"
# counters whose reset marks a maintenance action
EVENTS = {
    "pad": "USAGE_OF_POLISHING_TABLE",      # polishing pad change (frequent)
    "dresser": "USAGE_OF_DRESSER",          # dresser replacement (rare)
    "head": "USAGE_OF_MEMBRANE",            # membrane / backing film / sheet kit (rare)
}
GROUPS = ["G1_ch123_A", "G2_ch456_A", "G3_ch456_B"]


def add_group(d: pd.DataFrame) -> pd.DataFrame:
    d["grp"] = np.where(d.CHAMBER <= 3, GROUPS[0],
                        np.where(d.STAGE == "A", GROUPS[1], GROUPS[2]))
    d["grp_id"] = d["grp"].map({g: i for i, g in enumerate(GROUPS)})
    return d


def add_maintenance(d: pd.DataFrame) -> pd.DataFrame:
    """Within each group (in time order) flag counter resets and count wafers since."""
    d = d.sort_values("t_start").reset_index(drop=True)
    for name, col in EVENTS.items():
        reset = np.zeros(len(d), dtype=bool)
        since = np.zeros(len(d))
        for _, idx in d.groupby("grp").groups.items():
            idx = np.sort(np.asarray(idx))
            v = d.loc[idx, col].to_numpy()
            r = np.r_[False, np.diff(v) < -0.2 * np.nanmax(np.abs(v))]
            c, s = 0, np.zeros(len(idx))
            for i, flag in enumerate(r):
                c = 0 if flag else c + 1
                s[i] = c
            reset[idx], since[idx] = r, s
        d[f"evt_{name}"] = reset
        d[f"since_{name}"] = since
    d["evt_major"] = d["evt_dresser"] | d["evt_head"]
    return d


def clean(d: pd.DataFrame) -> pd.DataFrame:
    n0 = len(d)
    d = d[d[TARGET] < 1000].copy()           # 4 corrupt labels (>4000) in training
    d = d[d.duration < 3600].copy()           # runs with broken timestamps
    print(f"clean: dropped {n0 - len(d)} rows, kept {len(d)}")
    return d


def feature_columns(d: pd.DataFrame) -> list[str]:
    drop = {"WAFER_ID", "STAGE", "split", "t_start", "t_end", "grp", TARGET,
            "MACHINE_ID", "CHAMBER"}
    cols = [c for c in d.columns if c not in drop and not c.startswith("evt_")]
    # drop constant columns
    return [c for c in cols if d[c].nunique(dropna=True) > 1]


def build() -> pd.DataFrame:
    d = pd.read_parquet(PROCESSED / "wafers_raw.parquet")
    d = add_maintenance(add_group(clean(d)))
    d.to_parquet(PROCESSED / "wafers.parquet", index=False)
    return d


if __name__ == "__main__":
    d = build()
    print(d.groupby("grp").size())
    print("major maintenance events per group:\n", d.groupby("grp").evt_major.sum())
    print("n features:", len(feature_columns(d)))
