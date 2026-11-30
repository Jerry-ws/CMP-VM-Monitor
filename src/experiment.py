"""Run the replay for many policies / budgets / seeds in parallel and save results.

Usage:
  python src/experiment.py main        # policies x budgets x seeds
  python src/experiment.py ablation    # component ablations at 10% budget
  python src/experiment.py delay       # sensitivity to metrology delay
"""
from __future__ import annotations

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import feature_columns  # noqa: E402
from stream import POLICIES, Config, run  # noqa: E402

RES = ROOT / "results"
SEEDS = range(5)
WARMUPS = [0.20, 0.225, 0.25, 0.275, 0.30]   # each seed starts the stream at a different point


def _job(kw: dict) -> dict:
    d = pd.read_parquet(PROCESSED / "wafers.parquet")
    s, _ = run(d, feature_columns(d), Config(**kw))
    s.update({k: v for k, v in kw.items() if k not in s})
    return s


def grid(name: str) -> list[dict]:
    jobs = []
    if name == "main":
        for p, r, sd in itertools.product(POLICIES, [0.05, 0.10, 0.15, 0.20], SEEDS):
            jobs.append(dict(policy=p, rate=r, seed=sd, warmup_frac=WARMUPS[sd]))
        for p, sd in itertools.product(["none", "all"], SEEDS):
            jobs.append(dict(policy=p, rate=0.10, seed=sd, warmup_frac=WARMUPS[sd]))
    elif name == "ablation":
        variants = {
            "A0 fixed + EWMA + adaptive interval (system)": dict(policy="fixed"),
            "A1 no bias update": dict(policy="fixed", ewma=0.0),
            "A2 EWMA weight 0.1": dict(policy="fixed", ewma=0.1),
            "A3 EWMA weight 0.5": dict(policy="fixed", ewma=0.5),
            "A4 Kalman bias instead of EWMA": dict(policy="fixed", bias="kalman"),
            "A5 drift-aware allocation (smart)": dict(policy="smart"),
            "B1 interval: static width": dict(policy="fixed", static_interval=True),
            "B2 interval: no adaptive conformal": dict(policy="fixed", aci_gamma=0.0),
            "B3 interval: no ensemble spread": dict(policy="fixed", use_ens_unc=False),
            "B4 interval: no maintenance jump": dict(policy="fixed", use_maint_jump=False),
            "C1 maintenance rule": dict(policy="rule"),
            "C2 maintenance rule, checks do not move bias": dict(policy="rule", rule_no_bias=True),
        }
        for (v, kw), sd in itertools.product(variants.items(), SEEDS):
            jobs.append(dict(variant=v, rate=0.10, seed=sd, warmup_frac=WARMUPS[sd], **kw))
    elif name == "delay":
        for p, dl, sd in itertools.product(["fixed", "rule", "smart"], [0, 10, 30], SEEDS):
            jobs.append(dict(policy=p, rate=0.10, delay=dl, seed=sd, warmup_frac=WARMUPS[sd]))
    return jobs


def _cfg_kw(j: dict) -> dict:
    return {k: v for k, v in j.items() if k != "variant"}


def _run(j: dict) -> dict:
    s = _job(_cfg_kw(j))
    if "variant" in j:
        s["variant"] = j["variant"]
    return s


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "main"
    jobs = grid(name)
    RES.mkdir(exist_ok=True)
    print(f"{name}: {len(jobs)} runs")
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_run, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(RES / f"{name}.csv", index=False)
    print(df.groupby([c for c in ["variant", "policy", "target_rate", "delay"] if c in df]).mean(numeric_only=True)
          [["rate", "rmse_all", "rmse_post_maint", "coverage", "episodes_detected", "detection_lag", "false_alarms"]].round(3))
