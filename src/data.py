"""Load the PHM 2016 CMP raw time series and build a per-wafer table.

One row per (WAFER_ID, STAGE) run. Usage counters keep their value at the
start of the run (they are cumulative wear counters); process signals are
summarised with simple statistics. Labels come from the training file and
the officially released validation/test answer files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

SPLIT_DIRS = {
    "train": RAW / "2016 PHM DATA CHALLENGE CMP DATA SET" / "CMP-data" / "training",
    "test": RAW / "2016 PHM DATA CHALLENGE CMP DATA SET" / "CMP-data" / "test",
    "val": RAW / "2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET" / "validation",
}
LABEL_FILES = {
    "train": RAW / "2016 PHM DATA CHALLENGE CMP DATA SET" / "CMP-training-removalrate.csv",
    "test": RAW / "PHM16TestValidationAnswers" / "orig_CMP-test-removalrate.csv",
    "val": RAW / "PHM16TestValidationAnswers" / "orig_CMP-validation-removalrate.csv",
}

KEY = ["WAFER_ID", "STAGE"]
CONTEXT = ["MACHINE_ID", "MACHINE_DATA", "CHAMBER"]
USAGE = [
    "USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE",
    "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET",
]
SIGNALS = [
    "PRESSURIZED_CHAMBER_PRESSURE", "MAIN_OUTER_AIR_BAG_PRESSURE",
    "CENTER_AIR_BAG_PRESSURE", "RETAINER_RING_PRESSURE", "RIPPLE_AIR_BAG_PRESSURE",
    "SLURRY_FLOW_LINE_A", "SLURRY_FLOW_LINE_B", "SLURRY_FLOW_LINE_C",
    "WAFER_ROTATION", "STAGE_ROTATION", "HEAD_ROTATION",
    "DRESSING_WATER_STATUS", "EDGE_AIR_BAG_PRESSURE",
]


def load_raw(split: str) -> pd.DataFrame:
    files = sorted(SPLIT_DIRS[split].glob("*.csv"))
    df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
    df["split"] = split
    return df


def wafer_table(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.sort_values("TIMESTAMP").groupby(KEY, sort=False)
    out = g[CONTEXT].first()
    out["split"] = g["split"].first()
    out["t_start"] = g["TIMESTAMP"].min()
    out["t_end"] = g["TIMESTAMP"].max()
    out["duration"] = out["t_end"] - out["t_start"]
    out["n_rows"] = g.size()
    for c in USAGE:
        out[c] = g[c].first()
        out[c + "_delta"] = g[c].max() - g[c].min()
    stats = g[SIGNALS].agg(["mean", "std", "min", "max"])
    stats.columns = [f"{a}__{b}" for a, b in stats.columns]
    out = out.join(stats)
    # fraction of the run where the signal is active (non-zero)
    active = raw[KEY + SIGNALS].copy()
    active[SIGNALS] = (active[SIGNALS].abs() > 1e-9).astype(float)
    act = active.groupby(KEY)[SIGNALS].mean().add_suffix("__active")
    out = out.join(act)
    return out.reset_index()


def load_labels(split: str) -> pd.DataFrame:
    lab = pd.read_csv(LABEL_FILES[split])
    lab["AVG_REMOVAL_RATE"] = pd.to_numeric(lab["AVG_REMOVAL_RATE"], errors="coerce")
    return lab


def build() -> pd.DataFrame:
    tables = []
    for split in SPLIT_DIRS:
        w = wafer_table(load_raw(split))
        w = w.merge(load_labels(split), on=KEY, how="left")
        tables.append(w)
    df = pd.concat(tables, ignore_index=True)
    df = df.sort_values("t_start").reset_index(drop=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / "wafers_raw.parquet", index=False)
    return df


if __name__ == "__main__":
    d = build()
    print(d.shape)
    print(d.groupby("split").size())
    print("missing labels:", d["AVG_REMOVAL_RATE"].isna().sum())
