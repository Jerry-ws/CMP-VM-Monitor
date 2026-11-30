"""OGP-style external baseline: online Gaussian process VM + variance-based dynamic
sampling, after Han et al., "A Comparative Study of Semiconductor Virtual Metrology
Methods and Novel Algorithmic Framework for Dynamic Sampling", IEEE TSM 38(2), 2025
(NIST; doi 10.1109/TSM.2025.3531920). Not a full reproduction; see the README
for what the paper leaves open and how it is filled here.

What follows the paper:
  * one GP per data group, squared-exponential kernel;
  * inputs = process / consumable-usage features + a dynamic term: the most recent
    metrology value of the same group (time-adjacent reference metrology);
  * online update by kernel augmentation: every returned label is added to the GP
    straight away, hyperparameters fixed; hyperparameters re-optimised (max marginal
    likelihood) only every HYPER_EVERY wafers;
  * dynamic sampling: measure when the predictive variance exceeds a percentile of
    past predictive variances; the initial threshold comes from the history.

What is ours (not in the paper):
  * ARD length scales + White noise kernel, inputs standardised, constant mean
    (normalize_y); a feature set chosen on the history only (Table I of the paper
    lists the features but its contents could not be extracted);
  * metrology delay of 10 wafers (the paper uses labels immediately);
  * the percentile is set to (1 - budget) over the last 150 wafers so the measured
    fraction matches the budget, instead of the paper's fixed t = 0.8;
  * sliding window of the WINDOW most recent labels per group.

Versions:
  B1  OGP model + fixed per-group sampling (compare the model with V1 / V2)
  B2  OGP model + variance-based dynamic sampling, budget-matched percentile over all
      wafers (measure the top `budget` share of predictive variances)
  B3  OGP model + the paper's DS shape: fixed-rate candidates at budget / (1 - t),
      each measured only if its variance is above the t = 0.8 percentile of past
      variances (closest to the paper's scheme; measured fraction ~ budget)
  B1e B1 with our EWMA bias correction on top (10 % only, ablation)
Intervals: our adaptive conformal interval (from the replay) and the GP's own
90 % interval  raw_pred +/- 1.645 * predictive sd  (the paper's kind), both scored.

Usage:
  python src/ogp_exp.py run      # resumable grid on CPU (6 processes)
  python src/ogp_exp.py report
"""
from __future__ import annotations

import itertools
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import GROUPS, TARGET, feature_columns  # noqa: E402
from stream import Config, run  # noqa: E402

RES = ROOT / "results"
ERR = RES / "tabpfn_errors"          # same per-wafer error store as the TabPFN runs (paired tests)
SEEDS = range(5)
WARMUPS = [0.20, 0.225, 0.25, 0.275, 0.30]
BUDGETS = [0.20, 0.10, 0.05, 0.03, 0.01]
DELAY = 10
WINDOW = 1000
HYPER_EVERY = 200
N_TOP = 10
Z90 = 1.6449
USAGE = ["USAGE_OF_BACKING_FILM", "USAGE_OF_DRESSER", "USAGE_OF_POLISHING_TABLE",
         "USAGE_OF_DRESSER_TABLE", "USAGE_OF_MEMBRANE", "USAGE_OF_PRESSURIZED_SHEET",
         "since_pad", "since_dresser", "since_head"]


def _kernel(n_feat, kind="rbf"):
    base = (RBF(np.ones(n_feat), (1e-2, 1e3)) if kind == "rbf"
            else Matern(np.ones(n_feat), (1e-2, 1e3), nu=2.5))
    return ConstantKernel(1.0, (1e-3, 1e3)) * base + WhiteKernel(0.1, (1e-4, 10.0))


class OGPPredictor:
    """One online GP per group. predict() is called every wafer (REFIT = 1), so every
    label is added as soon as it has come back (kernel augmentation)."""

    def __init__(self, d_sorted: pd.DataFrame, feats: list[str], seed: int, delay: int,
                 kernel: str = "rbf", feat_mode: str = "sel", pooled: bool = False, window: int = WINDOW):
        """Ablation switches (defaults = B1/B2): kernel rbf|matern, feat_mode sel|all
        (selected ~19 inputs or all 75), pooled = one GP for all groups with one-hot group."""
        self.seed, self.delay = seed, delay
        self.kernel_kind, self.feat_mode, self.pooled, self.window = kernel, feat_mode, pooled, window
        self.pos = pd.Series(np.arange(len(d_sorted)), index=d_sorted.t_start.to_numpy())
        self.kernels: dict = {}
        self.last_opt: dict = {}
        self.seconds, self.calls = 0.0, 0
        self.feats_all = feats
        self.cols: dict = {}

    # ---- features -------------------------------------------------------------------
    def _choose(self, warm: pd.DataFrame, g: str):
        """Usage / maintenance features + the N_TOP features most correlated with MRR
        in this group's history (history only, no stream data)."""
        w = warm if g == "ALL" else warm[warm.grp == g]
        if self.feat_mode == "all":
            self.cols[g] = [c for c in self.feats_all if w[c].std() > 0]
        else:
            cand = [c for c in self.feats_all if c not in USAGE and w[c].std() > 0]
            corr = w[cand].corrwith(w[TARGET]).abs().sort_values(ascending=False)
            self.cols[g] = [c for c in USAGE if w[c].std() > 0] + list(corr.index[:N_TOP])
        if g == "ALL":
            self.cols[g] = [c for c in self.cols[g] if c != "grp_id"]

    def _dyn(self, ctx_g: pd.DataFrame, p_query: np.ndarray, fallback: float) -> np.ndarray:
        """Most recent label of the group whose wafer ran at least `delay` wafers before
        each query position (only labels present in the context)."""
        pc = self.pos.loc[ctx_g.t_start.to_numpy()].to_numpy()
        o = np.argsort(pc)
        pc, yc = pc[o], ctx_g[TARGET].to_numpy()[o]
        i = np.searchsorted(pc, p_query - self.delay, side="right") - 1
        return np.where(i >= 0, yc[np.maximum(i, 0)], fallback)

    def _X(self, rows: pd.DataFrame, g: str, dyn: np.ndarray) -> np.ndarray:
        X = rows[self.cols[g]].to_numpy(float)
        if g == "ALL":
            X = np.column_stack([X] + [(rows.grp == gg).to_numpy(float) for gg in GROUPS])
        return np.column_stack([X, dyn])

    def _dyn_rows(self, ctx_k: pd.DataFrame, rows: pd.DataFrame, fb: float) -> np.ndarray:
        """Dynamic term for each row, always from labels of the row's own group."""
        out = np.full(len(rows), fb)
        for gg in rows.grp.unique():
            m = (rows.grp == gg).to_numpy()
            cg = ctx_k[ctx_k.grp == gg]
            if len(cg):
                out[m] = self._dyn(cg, self.pos.loc[rows.t_start[m].to_numpy()].to_numpy(),
                                   float(cg[TARGET].iloc[:50].mean()))
        return out

    # ---- GP ---------------------------------------------------------------------------
    def _fit_predict(self, ctx_g: pd.DataFrame, q: pd.DataFrame, g: str, t: int, force_opt=False):
        t0 = time.perf_counter()
        ctx_g = ctx_g.iloc[-self.window:]
        fb = float(ctx_g[TARGET].iloc[:50].mean())
        Xc = self._X(ctx_g, g, self._dyn_rows(ctx_g, ctx_g, fb))
        Xq = self._X(q, g, self._dyn_rows(ctx_g, q, fb))
        mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
        Xc, Xq = (Xc - mu) / sd, (Xq - mu) / sd
        yc = ctx_g[TARGET].to_numpy(float)
        opt = force_opt or g not in self.kernels or t - self.last_opt.get(g, -10 ** 9) >= HYPER_EVERY
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if opt:
                gp = GaussianProcessRegressor(self.kernels.get(g, _kernel(Xc.shape[1], self.kernel_kind)),
                                              normalize_y=True,
                                              n_restarts_optimizer=0, random_state=self.seed)
                gp.fit(Xc, yc)
                self.kernels[g], self.last_opt[g] = gp.kernel_, t
            else:                                     # kernel augmentation, parameters fixed
                gp = GaussianProcessRegressor(self.kernels[g], normalize_y=True, optimizer=None)
                gp.fit(Xc, yc)
            m, s = gp.predict(Xq, return_std=True)     # s includes the White noise term
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return m, s

    def oof(self, warm: pd.DataFrame, feats):
        mu, sd = np.zeros(len(warm)), np.zeros(len(warm))
        for g in (["ALL"] if self.pooled else GROUPS):
            self._choose(warm, g)
            idx = np.arange(len(warm)) if g == "ALL" else np.where(warm.grp.to_numpy() == g)[0]
            edges = np.linspace(0, len(idx), 6).astype(int)
            for a, b in zip(edges[:-1], edges[1:]):
                tr = np.r_[idx[:a], idx[b:]]
                m, s = self._fit_predict(warm.iloc[tr], warm.iloc[idx[a:b]], g, -1, force_opt=True)
                mu[idx[a:b]], sd[idx[a:b]] = m, s
            self.kernels.pop(g, None)                 # stream starts with a fresh optimisation
        return mu, sd

    def predict(self, ctx: pd.DataFrame, q: pd.DataFrame, t: int):
        assert TARGET not in q.columns
        mu, sd = np.zeros(len(q)), np.zeros(len(q))
        if self.pooled:
            return self._fit_predict(ctx, q, "ALL", t)
        for g in q.grp.unique():
            m = (q.grp == g).to_numpy()
            mu[m], sd[m] = self._fit_predict(ctx[ctx.grp == g], q[m], g, t)
        return mu, sd


def one_run(job: dict) -> dict:
    d = pd.read_parquet(PROCESSED / "wafers.parquet")
    feats = feature_columns(d)
    v, sd_ = job["version"], job["seed"]
    print(f"start ogp {v} rate={job['rate']} seed={sd_} {time.strftime('%H:%M:%S')}", flush=True)
    tag = job.get("tag", "ogp")
    cfg = Config(policy={"B2": "gpvar", "B3": "gpvar_cand"}.get(v, "fixed"), rate=job["rate"], seed=sd_,
                 warmup_frac=WARMUPS[sd_], ewma=0.3 if v == "B1e" else 0.0,
                 delay=DELAY, retrain_every=1)
    pred = OGPPredictor(d.sort_values("t_start").reset_index(drop=True), feats, sd_, DELAY,
                        kernel=job.get("kernel", "rbf"), feat_mode=job.get("feat_mode", "sel"),
                        pooled=job.get("pooled", False))
    t0 = time.perf_counter()
    s, L = run(d, feats, cfg, predictor=pred)
    wall = time.perf_counter() - t0
    post = L.since_major < 20
    err = L.y - L.pred
    native = (L.y - L.raw_pred).abs() <= Z90 * L.sd_ens       # GP's own 90 % interval
    s.update(version=v, tag=tag, ewma=cfg.ewma, rule_k=cfg.rule_k, wall_s=wall,
             ms_per_wafer=1000 * wall / len(L), model_s=pred.seconds, model_calls=pred.calls,
             width_mean=float(2 * L.half.mean()),
             native_coverage=float(native.mean()), native_coverage_post_maint=float(native[post].mean()),
             native_width_mean=float(2 * Z90 * L.sd_ens.mean()),
             rmse_post_maint_unmeasured=float(np.sqrt((err[post & ~L.measured] ** 2).mean())),
             rate_G1=float(L.measured[L.grp == GROUPS[0]].mean()),
             rate_G2=float(L.measured[L.grp == GROUPS[1]].mean()),
             rate_G3=float(L.measured[L.grp == GROUPS[2]].mean()),
             measured_post_maint_share=float(L.measured[post].mean()))
    ERR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"t": L.t, "grp": L.grp, "err2": err ** 2, "post": post,
                  "measured": L.measured}).to_parquet(
        ERR / f"{tag}_{v}_r{job['rate']}_k{cfg.rule_k}_s{sd_}.parquet", index=False)
    print(f"ogp {v} rate={job['rate']} seed={sd_} used={s['rate']:.3f} rmse={s['rmse_all']:.3f} "
          f"cov={s['coverage']:.3f} native_cov={s['native_coverage']:.3f} {wall:.0f}s "
          f"{time.strftime('%H:%M:%S')}", flush=True)
    return s


# all 75 inputs (feat_mode="all") is not in the replay ablation: on the official split it is
# clearly worse (MSE 12.1-13.1 vs 8.8-10.1, results/ogp_benchmark.json) and one
# hyperparameter fit takes ~30 min, so re-fitting every 200 wafers is not affordable.
ABLATIONS = {"A-matern": dict(kernel="matern"), "A-pooled": dict(pooled=True)}


def jobs(tag="ogp"):
    if tag == "ogpabl":
        return [dict(tag=tag, version=v, rate=0.10, seed=sd, **kw) for v, kw in ABLATIONS.items() for sd in SEEDS]
    J = [dict(version=v, rate=r, seed=sd) for v, r, sd in itertools.product(["B1", "B2", "B3"], BUDGETS, SEEDS)]
    J += [dict(version="B1e", rate=0.10, seed=sd) for sd in SEEDS]
    return J


def execute(workers=6, tag="ogp"):
    out = RES / ("ogp_main.csv" if tag == "ogp" else f"{tag}.csv")
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    have = set(zip(done.version, done.target_rate.round(4), done.seed)) if len(done) else set()
    J = [j for j in jobs(tag) if (j["version"], round(j["rate"], 4), j["seed"]) not in have]
    print(f"{len(J)} runs to do", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(one_run, j) for j in J]):
            done = pd.concat([done, pd.DataFrame([f.result()])], ignore_index=True)
            done.to_csv(out, index=False)
    print(f"{tag}: {len(done)} rows in {out}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        execute(int(os.environ.get("OGP_WORKERS", 6)), sys.argv[2] if len(sys.argv) > 2 else "ogp")
    elif sys.argv[1] == "one":
        print(one_run(dict(version=sys.argv[2], rate=float(sys.argv[3]), seed=int(sys.argv[4]))))
    elif sys.argv[1] == "report":
        from ogp_report import report
        report()
