"""Small REST service over the replayed VM monitor (for MES / agent integration).

Run:  uvicorn app.api:app --port 8000
Endpoints
  GET /health
  GET /groups                      status of every process group
  GET /groups/{group}              latest prediction, interval, alarm, wafers since last measurement
  GET /wafers/{wafer_id}           VM prediction and interval for one wafer
  GET /summary                     replay KPIs (RMSE, coverage, measurement rate, false alarms)
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import GROUPS, feature_columns  # noqa: E402
from stream import Config, run  # noqa: E402

app = FastAPI(title="CMP VM Monitor API", version="1.0")


@lru_cache(maxsize=1)
def _replay():
    cached = ROOT / "results" / "log_fixed_10.parquet"
    d = pd.read_parquet(ROOT / "data" / "processed" / "wafers.parquet")
    if cached.exists():
        L = pd.read_parquet(cached)
        s = None
    else:
        s, L = run(d, feature_columns(d), Config(policy="fixed", rate=0.10))
    if s is None:
        from stream import summarize
        s = summarize(L, Config(policy="fixed", rate=0.10))
    return s, L


def _group_status(L: pd.DataFrame, g: str) -> dict:
    x = L[L.grp == g]
    if x.empty:
        raise HTTPException(404, f"unknown group {g}")
    last = x.iloc[-1]
    since = int(last.gidx - x.gidx[x.measured].max()) if x.measured.any() else int(last.gidx)
    return {"group": g, "last_wafer": int(last.wafer), "vm_prediction": round(float(last.pred), 3),
            "interval_low": round(float(last.pred - last.half), 3),
            "interval_high": round(float(last.pred + last.half), 3),
            "spec_low": round(float(last.lo_spec), 3), "spec_high": round(float(last.hi_spec), 3),
            "alarm": bool(last.vm_alarm), "wafers_since_last_measurement": since}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/summary")
def summary():
    s, _ = _replay()
    keys = ["rate", "rmse_all", "coverage", "false_alarms", "episodes_detected", "n_wafers"]
    return {k: s[k] for k in keys}


@app.get("/groups")
def groups():
    _, L = _replay()
    return [_group_status(L, g) for g in GROUPS]


@app.get("/groups/{group}")
def group(group: str):
    _, L = _replay()
    return _group_status(L, group)


@app.get("/wafers/{wafer_id}")
def wafer(wafer_id: int):
    _, L = _replay()
    x = L[L.wafer == wafer_id]
    if x.empty:
        raise HTTPException(404, "wafer not in replay window")
    return [{"group": r.grp, "stage": r.stage, "vm_prediction": round(r.pred, 3),
             "interval_low": round(r.pred - r.half, 3), "interval_high": round(r.pred + r.half, 3),
             "measured": bool(r.measured), "alarm": bool(r.vm_alarm)} for r in x.itertuples()]
