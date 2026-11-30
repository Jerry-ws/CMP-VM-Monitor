"""Cheap look-ahead policy for the headroom setting: Lagrangian one-step greedy.

At each wafer the policy estimates, from information it actually has, how much
measuring now would lower the expected squared error of the next H wafers:

    benefit = sum_h [ 2*gamma(gap + D + h) - 2*gamma(D + h) ] + H * J * [maintenance since last measurement]

  gamma : residual variogram per group, estimated on the fully measured history only
  gap   : wafers since the last measurement in the group (sent, not necessarily returned)
  D     : metrology delay in group wafers
  J     : extra error variance right after a major maintenance (history estimate)

It measures when benefit > lambda. One lambda is shared by all groups (that is the
Lagrangian budget split) and is tuned by bisection to the target budget.
Scored with the same cost functions as the oracles in headroom.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import GROUPS, TARGET, feature_columns  # noqa: E402
from headroom import cost_of_set, smooth  # noqa: E402
from stream import variogram  # noqa: E402
from stream import ENS_PARAMS  # noqa: E402

RES = ROOT / "results"
H = 20


def prepare(warmup_frac, seed, delay=10):
    d = pd.read_parquet(PROCESSED / "wafers.parquet").sort_values("t_start").reset_index(drop=True)
    d["since_major"] = np.minimum(d.since_dresser, d.since_head)
    feats = feature_columns(d)
    n_warm = int(len(d) * warmup_frac)
    warm, stream = d.iloc[:n_warm], d.iloc[n_warm:]
    fit = lambda X, y: [lgb.LGBMRegressor(random_state=seed * 100 + i, **ENS_PARAMS).fit(X, y)  # noqa: E731
                        for i in range(3)]
    ms = fit(warm[feats], warm[TARGET])
    e_stream = stream[TARGET].to_numpy() - np.mean([m.predict(stream[feats]) for m in ms], axis=0)
    # history residuals (contiguous out-of-fold) -> causal variogram and maintenance jump
    oof = np.zeros(len(warm))
    for tr, te in KFold(5, shuffle=False).split(warm):
        mm = fit(warm.iloc[tr][feats], warm.iloc[tr][TARGET])
        oof[te] = np.mean([m.predict(warm.iloc[te][feats]) for m in mm], axis=0)
    e_warm = warm[TARGET].to_numpy() - oof
    out = {}
    for g in GROUPS:
        mw, ms_ = warm.grp.to_numpy() == g, stream.grp.to_numpy() == g
        ew = e_warm[mw]
        post = warm.since_major.to_numpy()[mw] <= 5
        J = max(np.mean(ew[post] ** 2) - np.mean(ew ** 2), 0.0) if post.sum() >= 5 else 0.0
        out[g] = dict(e=e_stream[ms_], D=int(round(delay * ms_.mean())),
                      gamma=variogram(ew, 400), J=J,
                      maint=(stream.since_major.to_numpy()[ms_] == 0))
    return out


def greedy_set(p, lam):
    e, D, gm, J, maint = p["e"], p["D"], p["gamma"], p["J"], p["maint"]
    hs = np.arange(1, H + 1)
    G = lambda k: gm[np.minimum(k, len(gm) - 1)]   # noqa: E731
    base = 2 * G(D + hs).sum()
    idx, last, maint_since = [], -10 ** 6, False
    for t in range(len(e)):
        maint_since = maint_since or bool(maint[t])
        gap = t - last if last >= 0 else 10 ** 4
        benefit = 2 * G(gap + D + hs).sum() - base + (H * J if maint_since else 0.0)
        if benefit > lam:
            idx.append(t)
            last, maint_since = t, False
    return np.array(idx, int)


def run_budget(P, budget):
    N = sum(len(p["e"]) for p in P.values())
    K = int(round(budget * N))
    lo, hi = 0.0, 1e5
    for _ in range(60):                               # bisection on the shared lambda
        lam = (lo + hi) / 2
        k = sum(len(greedy_set(p, lam)) for p in P.values())
        lo, hi = (lam, hi) if k > K else (lo, lam)
    sets = {g: greedy_set(p, hi) for g, p in P.items()}
    used = sum(len(s) for s in sets.values())
    res = {"budget": budget, "K": K, "used": used, "N": N}
    for mode, w in [("full", 0), ("timing", 5), ("timing", 11), ("timing", 21)]:
        c_g = c_f = 0.0
        T = max(1, round(1 / budget))
        for g, p in P.items():
            e, D = p["e"], p["D"]
            if mode == "full":
                corr, nz = e, 0.0
            else:
                b = smooth(e, w)
                corr, nz = b, float(np.mean((e - b) ** 2))
            c_g += cost_of_set(e, D, sets[g], corr, nz)
            c_f += cost_of_set(e, D, np.arange(T - 1, len(e), T), corr, nz)
        key = mode if mode == "full" else f"timing_w{w}"
        res[f"greedy_{key}"] = np.sqrt(c_g / N)
        res[f"fixed_{key}"] = np.sqrt(c_f / N)
    return res


if __name__ == "__main__":
    warmups = [0.20, 0.225, 0.25, 0.275, 0.30]
    rows = []
    for sd in range(5):
        P = prepare(warmups[sd], sd)
        for b in [0.05, 0.10, 0.15, 0.20]:
            r = run_budget(P, b)
            r["seed"] = sd
            rows.append(r)
        print("seed", sd, "done")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "lookahead.csv", index=False)
    hr = pd.read_csv(RES / "headroom.csv")
    lines = []
    for b, x in df.groupby("budget"):
        for key, mode, w in [("full", "full", 0), ("timing_w5", "timing", 5),
                             ("timing_w11", "timing", 11), ("timing_w21", "timing", 21)]:
            o = hr[(hr["mode"] == mode) & (hr.w == w) & (hr.budget == b)].rmse_oracle.mean()
            f, gr = x[f"fixed_{key}"].mean(), x[f"greedy_{key}"].mean()
            lines.append(dict(budget=b, scoring=key, used=x.used.mean() / x.N.mean(), fixed=f, greedy=gr,
                              oracle=o, greedy_gain_pct=100 * (f - gr) / f,
                              oracle_gain_pct=100 * (f - o) / f,
                              share_of_oracle_gap=(f - gr) / (f - o)))
    t = pd.DataFrame(lines).round(3)
    t.to_csv(RES / "lookahead_summary.csv", index=False)
    print(t.to_string(index=False))
