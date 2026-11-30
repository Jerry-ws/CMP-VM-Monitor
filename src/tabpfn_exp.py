"""TabPFN (tabular foundation model, v2 weights) as the VM base model, compared with
the LightGBM system (V1) on the same time-ordered replay.

Versions (all use the same replay, time split, fixed per-group sampling, delay 10,
5 seeds; EWMA bias correction + adaptive conformal interval are kept on top, and a
separate "no bias correction" run uses ewma=0):

  V1  LightGBM ensemble, retrained every 200 wafers on revealed labels (the system)
  V2  TabPFN, context = history + every label that has come back
  V3  TabPFN, context = the K_RECENT most recently returned labels, plus every
      returned label since the latest major maintenance of its group
  V4  TabPFN, context picked by tool state, separately for each chamber group:
      same group, nearest in consumable usage / wafers-since-maintenance to the
      wafers being predicted, and the M_FORCE latest returned labels of that group
      always included

TabPFN has no training step; "refit" means rebuilding its context. It is rebuilt
every REFIT wafers (default 20) from the labels returned by then, so it never
sees more than the LightGBM system could. stream.check_context asserts this.

Usage:
  python src/tabpfn_exp.py speed       # VRAM / time per context size
  python src/tabpfn_exp.py main        # budgets x versions x seeds
  python src/tabpfn_exp.py nobias      # same at 10 % without EWMA bias correction
  python src/tabpfn_exp.py recovery    # k labels right after maintenance, V1 vs V4
  python src/tabpfn_exp.py report      # paired tests, bootstrap, tables, figure
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import GROUPS, TARGET, feature_columns  # noqa: E402
from stream import Config, run  # noqa: E402

RES = ROOT / "results"
ERR = RES / "tabpfn_errors"
SEEDS = range(5)
WARMUPS = [0.20, 0.225, 0.25, 0.275, 0.30]
BUDGETS = [0.20, 0.10, 0.05, 0.03, 0.01]
REFIT = 20
K_RECENT = 300
K_STATE = 200
M_FORCE = 30
N_EST = int(os.environ.get("TABPFN_N_EST", 4))
GPU_WORKERS = int(os.environ.get("TABPFN_GPU_WORKERS", 2))
VRAM_FRACTION = float(os.environ.get("TABPFN_VRAM_FRACTION", 0.3))
STATE_COLS = ["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE",
              "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET",
              "since_pad", "since_dresser", "since_head"]
VERSIONS = {"V1": None, "V2": "all", "V3": "recent", "V4": "state"}


def _regressor(seed: int, device: str):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion
    return TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, device=device, n_estimators=N_EST, random_state=seed)


class TabPFNPredictor:
    def __init__(self, mode: str, feats: list[str], seed: int = 0, device: str = "cuda"):
        self.mode, self.feats, self.seed, self.device = mode, feats, seed, device
        self.reg = _regressor(seed, device)
        if device == "cuda":
            import torch
            # cap each worker's share of the 8 GB card; a full card + 100 % load caused a
            # display-driver watchdog crash (bugcheck 0x19C) in an earlier run
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION)
        self.seconds = 0.0
        self.calls = 0
        self.ctx_sizes: list[int] = []

    def _fit_predict(self, ctx: pd.DataFrame, q: pd.DataFrame) -> np.ndarray:
        t0 = time.perf_counter()
        self.reg.fit(ctx[self.feats].to_numpy(np.float32), ctx[TARGET].to_numpy(np.float32))
        p = self.reg.predict(q[self.feats].to_numpy(np.float32))
        if self.device == "cuda":
            import torch
            self.peak_mb = max(getattr(self, "peak_mb", 0.0), torch.cuda.max_memory_reserved() / 2 ** 20)
            torch.cuda.empty_cache()
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.ctx_sizes.append(len(ctx))
        return np.asarray(p, float)

    def oof(self, warm: pd.DataFrame, feats):
        """Contiguous 5-fold out-of-fold predictions on the fully measured history
        (used to fit the drift model and seed the conformal scores, as in V1)."""
        mu = np.zeros(len(warm))
        edges = np.linspace(0, len(warm), 6).astype(int)
        for a, b in zip(edges[:-1], edges[1:]):
            tr = np.r_[0:a, b:len(warm)]
            mu[a:b] = self._fit_predict(warm.iloc[tr], warm.iloc[a:b])
        return mu, np.zeros(len(warm))

    def _recent(self, ctx: pd.DataFrame, q: pd.DataFrame) -> pd.DataFrame:
        keep = np.zeros(len(ctx), bool)
        keep[-K_RECENT:] = True                       # ctx is in arrival order
        t_q = q.t_start.min()
        for g in GROUPS:
            m = (ctx.grp == g).to_numpy()
            # time of the latest major maintenance before the query (counter reset,
            # visible without any label)
            last_maint = self.maint_times[g][self.maint_times[g] <= t_q]
            if len(last_maint):
                keep |= m & (ctx.t_start >= last_maint.max()).to_numpy()
        return ctx[keep]

    def _state(self, ctx: pd.DataFrame, qg: pd.DataFrame, g: str) -> pd.DataFrame:
        pool = ctx[ctx.grp == g]
        if len(pool) <= K_STATE:
            return pool
        forced = np.zeros(len(pool), bool)
        forced[-M_FORCE:] = True
        S = pool[STATE_COLS].to_numpy(float)
        sd = S.std(0) + 1e-9
        dist = np.sqrt((((S - qg[STATE_COLS].to_numpy(float).mean(0)) / sd) ** 2).sum(1))
        dist[forced] = -1.0
        return pool.iloc[np.sort(np.argsort(dist)[:K_STATE])]

    def predict(self, ctx: pd.DataFrame, q: pd.DataFrame, t: int):
        assert TARGET not in q.columns
        mu = np.zeros(len(q))
        if self.mode == "all":
            mu[:] = self._fit_predict(ctx, q)
        elif self.mode == "recent":
            mu[:] = self._fit_predict(self._recent(ctx, q), q)
        elif self.mode == "state":
            for g in q.grp.unique():
                m = (q.grp == g).to_numpy()
                mu[m] = self._fit_predict(self._state(ctx, q[m], g), q[m])
        else:
            raise ValueError(self.mode)
        return mu, np.zeros(len(q))


def load():
    d = pd.read_parquet(PROCESSED / "wafers.parquet")
    return d, feature_columns(d)


def one_run(job: dict) -> dict:
    """job: version, rate, seed, ewma, policy, rule_k, tag."""
    d, feats = load()
    v = job["version"]
    print(f"start {job['tag']} {v} rate={job['rate']} k={job.get('rule_k', 5)} seed={job['seed']} "
          f"{time.strftime('%H:%M:%S')}", flush=True)
    cfg = Config(policy=job.get("policy", "fixed"), rate=job["rate"], seed=job["seed"],
                 warmup_frac=WARMUPS[job["seed"]], ewma=job.get("ewma", 0.3),
                 rule_k=job.get("rule_k", 5), delay=10,
                 retrain_every=200 if v == "V1" else REFIT)
    pred = None
    if VERSIONS[v] is not None:
        pred = TabPFNPredictor(VERSIONS[v], feats, seed=job["seed"])
        dd = d.sort_values("t_start")
        pred.maint_times = {g: dd.t_start[(dd.grp == g) & dd.evt_major].to_numpy() for g in GROUPS}
    t0 = time.perf_counter()
    s, L = run(d, feats, cfg, predictor=pred)
    wall = time.perf_counter() - t0
    s.update(version=v, tag=job["tag"], ewma=cfg.ewma, rule_k=cfg.rule_k,
             wall_s=wall, ms_per_wafer=1000 * wall / len(L),
             model_s=pred.seconds if pred else np.nan,
             model_calls=pred.calls if pred else np.nan,
             mean_ctx=float(np.mean(pred.ctx_sizes)) if pred else np.nan,
             peak_vram_reserved_mb=getattr(pred, "peak_mb", np.nan) if pred else np.nan)
    s["width_mean"] = float(2 * L.half.mean())
    post = L.since_major < 20
    um = ~L.measured
    s["rmse_post_maint_unmeasured"] = float(np.sqrt(((L.y - L.pred)[post & um] ** 2).mean()))
    ERR.mkdir(parents=True, exist_ok=True)
    name = f"{job['tag']}_{v}_r{job['rate']}_k{cfg.rule_k}_s{job['seed']}.parquet"
    pd.DataFrame({"t": L.t, "grp": L.grp, "err2": (L.y - L.pred) ** 2, "post": post,
                  "measured": L.measured}).to_parquet(ERR / name, index=False)
    print(f"{job['tag']} {v} rate={job['rate']} k={cfg.rule_k} seed={job['seed']} "
          f"rmse={s['rmse_all']:.3f} cov={s['coverage']:.3f} {wall:.0f}s "
          f"vram_peak={s['peak_vram_reserved_mb']:.0f}MB {time.strftime('%H:%M:%S')}", flush=True)
    return s


def jobs_for(tag: str) -> list[dict]:
    J = []
    if tag == "main":
        rates = [float(x) for x in os.environ["TABPFN_RATES"].split(",")] if os.environ.get("TABPFN_RATES") else BUDGETS
        for v, r, sd in itertools.product(VERSIONS, rates, SEEDS):
            J.append(dict(tag=tag, version=v, rate=r, seed=sd))
    elif tag == "nobias":
        for v, sd in itertools.product(VERSIONS, SEEDS):
            J.append(dict(tag=tag, version=v, rate=0.10, seed=sd, ewma=0.0))
    elif tag == "recovery":
        for v, k, sd in itertools.product(["V1", "V4"], [1, 3, 5, 10], SEEDS):
            J.append(dict(tag=tag, version=v, rate=0.10, seed=sd, policy="rule", rule_k=k))
    return J


def execute(tag: str):
    J = jobs_for(tag)
    out = RES / f"tabpfn_{tag}.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    key = lambda j: (j["version"], round(j["rate"], 4), j.get("rule_k", 5), j["seed"])  # noqa: E731
    have = set(zip(done.version, done.target_rate.round(4), done.rule_k, done.seed)) if len(done) else set()
    J = [j for j in J if key(j) not in have]
    cpu = [j for j in J if j["version"] == "V1"]
    gpu = [j for j in J if j["version"] != "V1"]
    rows = []
    if cpu:
        with ProcessPoolExecutor(max_workers=6) as ex:
            rows += list(ex.map(one_run, cpu))
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
        done.to_csv(out, index=False)
    # one GPU shared by GPU_WORKERS processes (VRAM use is < 1 GB each); save as we go
    with ProcessPoolExecutor(max_workers=GPU_WORKERS) as ex:
        for f in as_completed([ex.submit(one_run, j) for j in gpu]):
            done = pd.concat([done, pd.DataFrame([f.result()])], ignore_index=True)
            done.to_csv(out, index=False)
    print(f"{tag}: {len(done)} rows in {out}")


def speed():
    """VRAM and time for one TabPFN fit+predict at the context sizes the replay uses."""
    import torch
    d, feats = load()
    d = d.sort_values("t_start")
    rows = []
    for n_ctx in [200, 700, 1500, 2600]:
        for n_est in [4, 8]:
            global N_EST
            N_EST = n_est
            p = TabPFNPredictor("all", feats)
            torch.cuda.reset_peak_memory_stats()
            ctx, q = d.iloc[:n_ctx], d.iloc[n_ctx:n_ctx + REFIT]
            p._fit_predict(ctx, q)                    # warm-up (weights load)
            p.seconds = 0.0
            for _ in range(3):
                p._fit_predict(ctx, q)
            rows.append(dict(n_ctx=n_ctx, n_estimators=n_est, sec_per_call=p.seconds / 3,
                             peak_vram_mb=torch.cuda.max_memory_allocated() / 2 ** 20))
            print(rows[-1], flush=True)
    import tabpfn
    info = dict(tabpfn=tabpfn.__version__, torch=torch.__version__, weights="TabPFN v2 regressor (ungated)",
                gpu=torch.cuda.get_device_name(0), rows=rows)
    pd.DataFrame(rows).to_csv(RES / "tabpfn_speed.csv", index=False)
    (RES / "tabpfn_env.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "speed":
        speed()
    elif what == "report":
        from tabpfn_report import report
        report()
    else:
        execute(what)
