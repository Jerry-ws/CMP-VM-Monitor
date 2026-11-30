"""Tables, paired tests and figure for the TabPFN experiment.

Two tests against V1 for every cell:
  * paired t-test over the 5 seeds (seed-level RMSE), as in the rest of the project;
  * paired block bootstrap on per-wafer squared errors: the stream of each seed is
    cut into blocks of BLOCK consecutive wafers, the same blocks are resampled for
    both versions (keeps drift autocorrelation and the pairing), 2,000 resamples,
    statistic = mean over seeds of RMSE(Vx) - RMSE(V1). Two-sided p from the
    resampled sign. Seeds share most wafers (different warm-up start), so they are
    not independent; the bootstrap is the more trustworthy of the two.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from tabpfn_exp import ERR, RES, SEEDS

BLOCK = 50
NBOOT = 2000


def _err(tag, v, rate, k, sd):
    return pd.read_parquet(ERR / f"{tag}_{v}_r{rate}_k{k}_s{sd}.parquet")


def block_bootstrap(tag, v, rate, k, subset="all", base="V1", seed=0, base_cell=None):
    """base_cell = (tag, version, rate, k) to compare against a different cell."""
    return paired_bootstrap((tag, v, rate, k), base_cell or (tag, base, rate, k), subset, seed)


def paired_bootstrap(cell_b, cell_a, subset="all", seed=0):
    """Paired block bootstrap of RMSE(cell_b) - RMSE(cell_a) over the same wafers."""
    rng = np.random.default_rng(seed)
    pairs = []
    for sd in SEEDS:
        a, b = _err(*cell_a, sd), _err(*cell_b, sd)
        assert (a.t.to_numpy() == b.t.to_numpy()).all()
        m = np.ones(len(a), bool) if subset == "all" else a.post.to_numpy()
        blk = a.t.to_numpy() // BLOCK
        nb = blk.max() + 1
        ea = np.bincount(blk, a.err2.to_numpy() * m, nb)
        eb = np.bincount(blk, b.err2.to_numpy() * m, nb)
        n = np.bincount(blk, m.astype(float), nb)
        pairs.append((ea, eb, n))
    obs = np.mean([np.sqrt(eb.sum() / n.sum()) - np.sqrt(ea.sum() / n.sum()) for ea, eb, n in pairs])
    boot = np.zeros(NBOOT)
    for i in range(NBOOT):
        ds = []
        for ea, eb, n in pairs:
            idx = rng.integers(0, len(n), len(n))
            N = n[idx].sum()
            ds.append(np.sqrt(eb[idx].sum() / N) - np.sqrt(ea[idx].sum() / N))
        boot[i] = np.mean(ds)
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return obs, np.quantile(boot, 0.025), np.quantile(boot, 0.975), max(p, 1 / NBOOT)


METRICS = ["rate", "rmse_all", "rmse_post_maint", "coverage", "coverage_post_maint",
           "width_mean", "ms_per_wafer", "model_s", "mean_ctx"]


def compare(df, tag, by, subset_metric):
    rows = []
    for key, x in df.groupby(by):
        key = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        base = x[x.version == "V1"].set_index("seed")
        for v, y in x.groupby("version"):
            r = dict(tag=tag, **key, version=v)
            for c in METRICS:
                r[c] = y[c].mean()
            r["rmse_all_sd"] = y.rmse_all.std()
            if v != "V1":
                y = y.set_index("seed").loc[base.index]
                for met, sub in [("rmse_all", "all"), (subset_metric, "post")]:
                    r[f"d_{met}"] = (y[met] - base[met]).mean()
                    r[f"t_p_{met}"] = stats.ttest_rel(y[met], base[met]).pvalue
                    o, lo, hi, p = block_bootstrap(tag, v, key.get("target_rate", 0.1),
                                                   key.get("rule_k", 5), sub)
                    r[f"boot_d_{met}"], r[f"boot_lo_{met}"], r[f"boot_hi_{met}"], r[f"boot_p_{met}"] = o, lo, hi, p
                r["wins_of_5"] = int((y.rmse_all < base.rmse_all).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def verdict(d, lo, hi):
    if hi < 0:
        return "better than V1"
    if lo > 0:
        return "worse than V1"
    return "no significant difference"


def figure(S, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"V1": "#1f77b4", "V2": "#ff7f0e", "V3": "#2ca02c", "V4": "#d62728"}
    lab = {"V1": "V1 LightGBM (system)", "V2": "V2 TabPFN, all returned labels",
           "V3": "V3 TabPFN, recent labels", "V4": "V4 TabPFN, state-matched context"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    for v, x in S.groupby("version"):
        x = x.sort_values("target_rate")
        ax[0].errorbar(x.target_rate * 100, x.rmse_all, yerr=x.rmse_all_sd, marker="o", capsize=3,
                       c=col[v], label=lab[v])
        ax[1].plot(x.target_rate * 100, x.coverage, "o-", c=col[v])
    ax[0].set_xscale("log")
    ax[1].set_xscale("log")
    for a in ax[:2]:
        a.set_xticks([1, 3, 5, 10, 20])
        a.set_xticklabels(["1", "3", "5", "10", "20"])
        a.set_xlabel("Wafers sent to metrology (%)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("VM RMSE (mean ± sd, 5 seeds)")
    ax[0].legend(fontsize=8)
    ax[1].axhline(0.9, ls="--", c="k", lw=1)
    ax[1].set_ylabel("Interval coverage (target 0.90)")
    for v, x in R.groupby("version"):
        x = x.sort_values("rule_k")
        ax[2].plot(x.rule_k, x.rmse_post_maint, "o-", c=col[v], label=lab[v])
    ax[2].set_xlabel("New labels right after each maintenance (k)")
    ax[2].set_ylabel("RMSE, < 20 wafers after maintenance")
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=8)
    fig.suptitle("TabPFN v2 vs LightGBM system on the same replay (EWMA bias + conformal interval on both)")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "tabpfn.png", dpi=150)


def _row(name, xb, xa, cell_b, cell_a):
    xb, xa = xb.set_index("seed").sort_index(), xa.set_index("seed").sort_index()
    r = dict(comparison=name)
    for c in ["rmse_all", "rmse_post_maint", "coverage", "coverage_post_maint", "width_mean"]:
        r[f"{c}_B"], r[f"{c}_A"] = xb[c].mean(), xa[c].mean()
    for met, sub in [("rmse_all", "all"), ("rmse_post_maint", "post")]:
        o, lo, hi, p = paired_bootstrap(cell_b, cell_a, sub)
        r[f"d_{met}"], r[f"lo_{met}"], r[f"hi_{met}"], r[f"boot_p_{met}"] = o, lo, hi, p
        r[f"t_p_{met}"] = stats.ttest_rel(xb[met], xa[met]).pvalue
        r[f"verdict_{met}"] = verdict(o, lo, hi).replace("V1", "A")
    r["B_wins_of_5"] = int((xb.rmse_all < xa.rmse_all).sum())
    return r


def extra_comparisons():
    """B vs A: bias correction on/off for each TabPFN version, and cross-budget claims."""
    M = pd.read_csv(RES / "tabpfn_main.csv")
    N = pd.read_csv(RES / "tabpfn_nobias.csv")
    rows = []
    for v in ["V1", "V2", "V3", "V4"]:
        rows.append(_row(f"{v} at 10%: no bias correction (B) vs EWMA (A)",
                         N[N.version == v], M[(M.version == v) & (M.target_rate == 0.1)],
                         ("nobias", v, 0.1, 5), ("main", v, 0.1, 5)))
    for v in ["V3"]:
        rows.append(_row(f"{v} no bias correction (B) vs V1 EWMA (A), 10%",
                         N[N.version == v], M[(M.version == "V1") & (M.target_rate == 0.1)],
                         ("nobias", v, 0.1, 5), ("main", "V1", 0.1, 5)))
    for v, rb, ra in [("V2", 0.05, 0.10), ("V4", 0.05, 0.10), ("V2", 0.03, 0.05), ("V2", 0.10, 0.20)]:
        rows.append(_row(f"{v} at {rb:.0%} (B) vs V1 at {ra:.0%} (A)",
                         M[(M.version == v) & (M.target_rate == rb)],
                         M[(M.version == "V1") & (M.target_rate == ra)],
                         ("main", v, rb, 5), ("main", "V1", ra, 5)))
    X = pd.DataFrame(rows)
    X.round(4).to_csv(RES / "tabpfn_extra_tests.csv", index=False)
    print(X[["comparison", "rmse_all_B", "rmse_all_A", "d_rmse_all", "lo_rmse_all", "hi_rmse_all",
             "boot_p_rmse_all", "t_p_rmse_all", "verdict_rmse_all", "coverage_B", "coverage_A",
             "width_mean_B", "width_mean_A", "B_wins_of_5"]].round(3).to_string(index=False))
    return X


def report():
    pd.set_option("display.width", 250)
    out = []
    S = compare(pd.read_csv(RES / "tabpfn_main.csv"), "main", ["target_rate"], "rmse_post_maint")
    out.append(S)
    if (RES / "tabpfn_nobias.csv").exists():
        out.append(compare(pd.read_csv(RES / "tabpfn_nobias.csv"), "nobias", ["target_rate"], "rmse_post_maint"))
    R = None
    if (RES / "tabpfn_recovery.csv").exists():
        R = compare(pd.read_csv(RES / "tabpfn_recovery.csv"), "recovery", ["rule_k"], "rmse_post_maint")
        out.append(R)
    T = pd.concat(out, ignore_index=True)
    for m in ["rmse_all", "rmse_post_maint"]:
        if f"boot_d_{m}" in T:
            T[f"verdict_{m}"] = [verdict(d, lo, hi) if pd.notna(d) else "" for d, lo, hi in
                                 zip(T[f"boot_d_{m}"], T[f"boot_lo_{m}"], T[f"boot_hi_{m}"])]
    T.round(4).to_csv(RES / "tabpfn_summary.csv", index=False)
    show = ["tag", "target_rate", "rule_k", "version", "rmse_all", "rmse_post_maint", "coverage",
            "coverage_post_maint", "width_mean", "ms_per_wafer", "boot_d_rmse_all", "boot_p_rmse_all",
            "t_p_rmse_all", "verdict_rmse_all", "boot_d_rmse_post_maint", "boot_p_rmse_post_maint",
            "verdict_rmse_post_maint"]
    print(T[[c for c in show if c in T]].round(3).to_string(index=False))
    if R is not None:
        figure(S, R)
    if (RES / "tabpfn_nobias.csv").exists():
        extra_comparisons()
