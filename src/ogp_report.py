"""Tables, paired tests (same block bootstrap as the TabPFN experiment) and figure for the
OGP-style baseline, compared with V1 (LightGBM system) and V2 (TabPFN)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from tabpfn_report import paired_bootstrap, verdict
from ogp_exp import RES

COLS = ["rate", "rmse_all", "rmse_post_maint", "coverage", "coverage_post_maint", "width_mean",
        "native_coverage", "native_coverage_post_maint", "native_width_mean", "ms_per_wafer"]


def table():
    O = pd.read_csv(RES / "ogp_main.csv")
    T = pd.read_csv(RES / "tabpfn_main.csv")
    T = T[T.version.isin(["V1", "V2"])]
    rows = []
    for (v, r), x in O.groupby(["version", "target_rate"]):
        row = dict(version=v, target_rate=r, **{c: x[c].mean() for c in COLS})
        x = x.set_index("seed").sort_index()
        for base in ["V1", "V2"]:
            b = T[(T.version == base) & (T.target_rate == r)].set_index("seed").sort_index()
            for met, sub in [("rmse_all", "all"), ("rmse_post_maint", "post")]:
                o, lo, hi, p = paired_bootstrap(("ogp", v, r, 5), ("main", base, r, 5), sub)
                row[f"d_{met}_vs_{base}"], row[f"lo_{met}_vs_{base}"] = o, lo
                row[f"hi_{met}_vs_{base}"], row[f"boot_p_{met}_vs_{base}"] = hi, p
                row[f"t_p_{met}_vs_{base}"] = stats.ttest_rel(x[met], b[met]).pvalue
                row[f"verdict_{met}_vs_{base}"] = verdict(o, lo, hi).replace("V1", base)
            row[f"wins_vs_{base}_of_5"] = int((x.rmse_all < b.rmse_all).sum())
        rows.append(row)
    for r, x in T.groupby("target_rate"):
        for v, y in x.groupby("version"):
            rows.append(dict(version=v, target_rate=r, **{c: y[c].mean() for c in COLS if c in y}))
    S = pd.DataFrame(rows).sort_values(["target_rate", "version"], ascending=[False, True])
    S.round(4).to_csv(RES / "ogp_summary.csv", index=False)
    return S


def figure(S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"V1": "#1f77b4", "V2": "#ff7f0e", "B1": "#2ca02c", "B2": "#d62728", "B3": "#9467bd"}
    lab = {"V1": "V1 LightGBM + EWMA (system)", "V2": "V2 TabPFN + EWMA",
           "B1": "B1 OGP-style, fixed sampling", "B2": "B2 OGP-style, variance sampling (top share)",
           "B3": "B3 OGP-style, paper DS shape (t = 0.8 on fixed candidates)"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    for v in ["V1", "V2", "B1", "B2", "B3"]:
        x = S[S.version == v].sort_values("target_rate")
        ax[0].plot(x.target_rate * 100, x.rmse_all, "o-", c=col[v], label=lab[v])
        ax[1].plot(x.target_rate * 100, x.coverage, "o-", c=col[v])
        if v.startswith("B"):
            ax[1].plot(x.target_rate * 100, x.native_coverage, "s--", c=col[v], alpha=0.7)
    for a in ax:
        a.set_xscale("log")
        a.set_xticks([1, 3, 5, 10, 20])
        a.set_xticklabels(["1", "3", "5", "10", "20"])
        a.set_xlabel("Wafers sent to metrology (%)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("VM RMSE (mean of 5 seeds)")
    ax[0].legend(fontsize=7.5)
    ax[1].axhline(0.9, ls="--", c="k", lw=1)
    ax[1].set_ylabel("Coverage of the 90% interval")
    ax[1].set_title("solid: our adaptive conformal interval; dashed: GP's own interval", fontsize=9)
    fig.suptitle("External baseline: OGP-style online GP + dynamic sampling (after Han et al., IEEE TSM 2025)")
    fig.tight_layout()
    fig.savefig(RES / "figures" / "ogp.png", dpi=150)


def report():
    pd.set_option("display.width", 250)
    S = table()
    figure(S)
    show = ["target_rate", "version", "rate", "rmse_all", "rmse_post_maint", "coverage", "coverage_post_maint",
            "native_coverage", "native_coverage_post_maint", "width_mean", "native_width_mean", "ms_per_wafer",
            "d_rmse_all_vs_V1", "boot_p_rmse_all_vs_V1", "t_p_rmse_all_vs_V1",
            "d_rmse_all_vs_V2", "boot_p_rmse_all_vs_V2", "d_rmse_post_maint_vs_V1", "boot_p_rmse_post_maint_vs_V1"]
    print(S[show].round(3).to_string(index=False))
