"""Headroom test: how much better than fixed sampling could ANY sampling policy be?

Setting (deliberately simple so the optimum can be computed exactly):
  * VM base model trained once on the fully measured history (first 25%).
  * Bias correction = residual of the most recent measured wafer in the group
    whose label has already arrived (metrology delay D_g wafers in that group).
  * Error of wafer t = (e_t - e_m)^2, e = true - VM base prediction, m = latest
    revealed measurement before t (bias 0 before the first one).

With every true MRR known in hindsight, the best set of K measurements per group
is found exactly by dynamic programming (O(n^2 K)). No causal policy can beat
it, so (fixed - optimum) / fixed is an upper bound on what smarter sampling,
including RL, could gain under this VM rule.

Budgets are split across groups optimally (exact search over K_1 + K_2 + K_3 = K).

Two oracles are reported:
  * full hindsight  - knows every true value, so it also picks wafers whose random
    noise happens to match the coming wafers. Loose: no real policy can do that.
  * timing oracle   - knows where the drift goes (centred moving average of the
    residuals, window w) but a measurement still carries unpredictable wafer
    noise: using measurement j for wafer t costs (e_t - b_j)^2 + sigma^2.
    This is the fair bound for "choosing *when* to measure".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import GROUPS, TARGET, feature_columns  # noqa: E402
from stream import ENS_PARAMS  # noqa: E402

import lightgbm as lgb  # noqa: E402

RES = ROOT / "results"


def residuals(warmup_frac=0.25, seed=0, delay=10):
    d = pd.read_parquet(PROCESSED / "wafers.parquet").sort_values("t_start").reset_index(drop=True)
    feats = feature_columns(d)
    n_warm = int(len(d) * warmup_frac)
    warm, stream = d.iloc[:n_warm], d.iloc[n_warm:]
    ms = [lgb.LGBMRegressor(random_state=seed * 100 + i, **ENS_PARAMS).fit(warm[feats], warm[TARGET])
          for i in range(3)]
    pred = np.mean([m.predict(stream[feats]) for m in ms], axis=0)
    e = stream[TARGET].to_numpy() - pred
    out = {}
    for g in GROUPS:
        m = stream.grp.to_numpy() == g
        share = m.mean()
        out[g] = (e[m], int(round(delay * share)))
    return out


class SegCost:
    """O(1) cost of predicting wafers [a, b) with constant bias c."""

    def __init__(self, e):
        self.e = e
        self.S1 = np.r_[0, np.cumsum(e)]
        self.S2 = np.r_[0, np.cumsum(e ** 2)]

    def __call__(self, a, b, c):
        a = np.clip(a, 0, len(self.e))
        b = np.clip(b, 0, len(self.e))
        cnt = np.maximum(b - a, 0)
        s1 = np.where(cnt > 0, self.S1[b] - self.S1[a], 0)
        s2 = np.where(cnt > 0, self.S2[b] - self.S2[a], 0)
        return s2 - 2 * c * s1 + c ** 2 * cnt


def cost_of_set(e, D, idx, corr=None, noise=0.0):
    """Total squared error for a sorted set of measured positions.
    corr[j]: bias value obtained from measuring wafer j (default: its residual).
    noise:   extra expected error per wafer that relies on a measurement."""
    corr = e if corr is None else corr
    sc = SegCost(e)
    n = len(e)
    if len(idx) == 0:
        return float(sc(0, n, 0.0))
    total = sc(0, idx[0] + D + 1, 0.0)
    for j, i in zip(idx[:-1], idx[1:]):
        a, b = j + D + 1, i + D + 1
        total += sc(a, b, corr[j]) + noise * max(min(b, n) - min(a, n), 0)
    a = idx[-1] + D + 1
    total += sc(a, n, corr[idx[-1]]) + noise * max(n - min(a, n), 0)
    return float(total)


def dp_optimal(e, D, K_max, corr=None, noise=0.0):
    """best[k] = minimum total squared error using at most k measurements (k = 0..K_max)."""
    corr = e if corr is None else corr
    n = len(e)
    sc = SegCost(e)
    idx = np.arange(n)
    cnt = lambda a, b: np.maximum(np.minimum(b, n) - np.minimum(a, n), 0)   # noqa: E731
    f = sc(0, idx + D + 1, 0.0).astype(float)          # k = 1: before first measurement bias 0
    tail = lambda last: sc(last + D + 1, n, corr[last]) + noise * cnt(last + D + 1, n)   # noqa: E731
    best = [float(sc(0, n, 0.0)), float(np.min(f + tail(idx)))]
    for _ in range(2, K_max + 1):
        g = np.full(n, np.inf)
        for i in range(1, n):
            j = idx[:i]
            c = f[:i] + sc(j + D + 1, i + D + 1, corr[:i]) + noise * cnt(j + D + 1, i + D + 1)
            g[i] = c.min()
        f = g
        best.append(float(np.min(f + tail(idx))))
    return np.minimum.accumulate(np.array(best))      # more measurements never hurt


def fixed_cost(e, D, T, offset=None):
    """Periodic sampling every T wafers (factory baseline)."""
    off = T - 1 if offset is None else offset
    return cost_of_set(e, D, np.arange(off, len(e), T)), len(range(off, len(e), T))


def smooth(e, w):
    return pd.Series(e).rolling(w, center=True, min_periods=1).mean().to_numpy()


def evaluate(R, budgets, mode, w=11):
    """Return per-budget RMSE for no metrology, fixed, best hindsight-tuned fixed, oracle."""
    prep = {}
    for g, (e, D) in R.items():
        if mode == "full":
            prep[g] = (e, D, e, 0.0)
        else:
            b = smooth(e, w)
            prep[g] = (e, D, b, float(np.mean((e - b) ** 2)))
    N = sum(len(e) for e, _ in R.values())
    K_cap = int(max(budgets) * N) + 5
    opt = {g: dp_optimal(e, D, min(K_cap, len(e)), c, nz) for g, (e, D, c, nz) in prep.items()}
    cands = {g: [(min(cost_of_set(e, D, np.arange(off, len(e), t), c, nz) for off in range(t)),
                  len(range(t - 1, len(e), t))) for t in range(2, 61)]
             for g, (e, D, c, nz) in prep.items()}
    no_meas = sum(cost_of_set(e, D, np.array([], int)) for e, D in R.values())
    out = []
    for bud in budgets:
        K = int(round(bud * N))
        o = [opt[g] for g in GROUPS]
        best = np.inf
        for k1 in range(min(K, len(o[0]) - 1) + 1):
            for k2 in range(min(K - k1, len(o[1]) - 1) + 1):
                k3 = min(K - k1 - k2, len(o[2]) - 1)
                best = min(best, o[0][k1] + o[1][k2] + o[2][k3])
        T = max(1, round(1 / bud))
        fixed_c = sum(cost_of_set(e, D, np.arange(T - 1, len(e), T), c, nz) for e, D, c, nz in prep.values())
        bf = np.inf
        for a in cands[GROUPS[0]]:
            for bb in cands[GROUPS[1]]:
                for c in cands[GROUPS[2]]:
                    if a[1] + bb[1] + c[1] <= K:
                        bf = min(bf, a[0] + bb[0] + c[0])
        out.append(dict(mode=mode, w=w if mode != "full" else 0, budget=bud, K=K, N=N,
                        rmse_none=np.sqrt(no_meas / N), rmse_fixed=np.sqrt(fixed_c / N),
                        rmse_best_fixed=np.sqrt(bf / N), rmse_oracle=np.sqrt(best / N)))
    return out


def run(budgets=(0.05, 0.10, 0.15, 0.20), seeds=range(5), warmups=(0.20, 0.225, 0.25, 0.275, 0.30)):
    rows = []
    for sd in seeds:
        R = residuals(warmups[sd], sd)
        for mode, w in [("full", 0), ("timing", 5), ("timing", 11), ("timing", 21)]:
            for r in evaluate(R, budgets, mode, w):
                r["seed"] = sd
                rows.append(r)
        print("seed", sd, "done")
    df = pd.DataFrame(rows)
    df["gap_vs_fixed_pct"] = 100 * (df.rmse_fixed - df.rmse_oracle) / df.rmse_fixed
    df["gap_vs_best_fixed_pct"] = 100 * (df.rmse_best_fixed - df.rmse_oracle) / df.rmse_best_fixed
    df["best_fixed_vs_fixed_pct"] = 100 * (df.rmse_fixed - df.rmse_best_fixed) / df.rmse_fixed
    df.to_csv(RES / "headroom.csv", index=False)
    summ = df.groupby(["mode", "w", "budget"])[["rmse_fixed", "rmse_best_fixed", "rmse_oracle",
                                                "gap_vs_fixed_pct", "gap_vs_best_fixed_pct",
                                                "best_fixed_vs_fixed_pct"]].mean().round(2)
    print(summ.to_string())
    return df


if __name__ == "__main__":
    run()
