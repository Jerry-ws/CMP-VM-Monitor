"""Make the result figures used in the README and dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from data import PROCESSED, ROOT  # noqa: E402
from features import feature_columns  # noqa: E402
from stream import Config, run  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
COLORS = {"fixed": "#1f77b4", "rule": "#d62728", "random": "#7f7f7f",
          "uncertainty": "#ff7f0e", "smart": "#2ca02c"}
LABELS = {"fixed": "Fixed per-group sampling", "rule": "Maintenance rule",
          "random": "Random", "uncertainty": "Per-wafer uncertainty", "smart": "Drift-aware allocation"}


def budget_curves():
    df = pd.read_csv(RES / "main.csv")
    ref = df[df.policy.isin(["none", "all"])].groupby("policy").rmse_all.mean()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for p in ["fixed", "rule", "random", "uncertainty", "smart"]:
        x = df[df.policy == p].groupby("target_rate")
        r = x.rate.mean()
        for ax, col in zip(axes, ["rmse_all", "false_alarms", "coverage"]):
            m, s = x[col].mean(), x[col].std()
            ax.errorbar(r * 100, m, yerr=s, marker="o", capsize=3, color=COLORS[p], label=LABELS[p])
    axes[0].axhline(ref["none"], ls="--", c="k", lw=1)
    axes[0].text(5, ref["none"] - 0.25, "no metrology (VM only)", fontsize=8)
    axes[0].axhline(ref["all"], ls=":", c="k", lw=1)
    axes[0].text(5, ref["all"] + 0.08, "measure every wafer", fontsize=8)
    axes[0].set_ylabel("VM RMSE (MRR units)")
    axes[1].set_ylabel("False alarms (VM says out of spec, wafer is fine)")
    axes[2].set_ylabel("Interval coverage")
    axes[2].axhline(0.9, ls="--", c="k", lw=1)
    for ax in axes:
        ax.set_xlabel("Wafers sent to metrology (%)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Same metrology budget, different sampling policies (mean ± sd over 5 seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "budget_curves.png", dpi=150)


def timeline(group="G3_ch456_B"):
    d = pd.read_parquet(PROCESSED / "wafers.parquet")
    _, L = run(d, feature_columns(d), Config(policy="fixed", rate=0.10))
    L.to_parquet(RES / "log_fixed_10.parquet", index=False)
    x = L[L.grp == group].iloc[200:450]
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.fill_between(x.gidx, x.pred - x.half, x.pred + x.half, color="#1f77b4", alpha=0.18,
                    label="90% prediction interval")
    ax.plot(x.gidx, x.y, c="k", lw=0.8, label="actual MRR (hidden unless measured)")
    ax.plot(x.gidx, x.pred, c="#1f77b4", lw=1.2, label="VM prediction")
    m = x[x.measured]
    ax.scatter(m.gidx, m.y, c="#d62728", s=22, zorder=5, label="measured wafer")
    for g in x.gidx[x.major]:
        ax.axvline(g, c="#9467bd", ls="--", lw=1)
    ax.axhline(x.lo_spec.iloc[0], c="grey", ls=":", lw=1)
    ax.axhline(x.hi_spec.iloc[0], c="grey", ls=":", lw=1, label="spec limits")
    ax.set_xlabel(f"wafer index in {group}")
    ax.set_ylabel("MRR")
    ax.set_title("Replay: VM + prediction interval with 10% fixed sampling (purple = dresser/head maintenance)")
    ax.legend(fontsize=8, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "timeline.png", dpi=150)


def ablation():
    p = RES / "ablation.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df["variant"] = df.variant.str.replace(" (system)", "", regex=False)
    g = df.groupby("variant")
    t = pd.DataFrame({"rmse": g.rmse_all.mean(), "rmse_sd": g.rmse_all.std(),
                      "coverage": g.coverage.mean(), "coverage_post": g.coverage_post_maint.mean(),
                      "false_alarms": g.false_alarms.mean()})
    t = t.sort_index(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    axes[0].barh(t.index, t.rmse, xerr=t.rmse_sd, color="#1f77b4")
    axes[0].set_xlabel("VM RMSE (lower is better)")
    axes[0].set_xlim(t.rmse.min() - 0.6, t.rmse.max() + 0.4)
    y = np.arange(len(t))
    axes[1].barh(y + 0.2, t.coverage, height=0.4, color="#2ca02c", label="all wafers")
    axes[1].barh(y - 0.2, t.coverage_post, height=0.4, color="#9467bd", label="< 20 wafers after maintenance")
    axes[1].axvline(0.9, c="k", ls="--")
    axes[1].set_xlabel("Interval coverage (target 0.90)")
    axes[1].set_xlim(0.80, 0.96)
    axes[1].legend(fontsize=8, loc="lower right")
    for ax in axes:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Ablations at 10% metrology budget (5 seeds)")
    fig.tight_layout()
    fig.savefig(FIG / "ablation.png", dpi=150)


def headroom():
    p = RES / "headroom.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    m = df.groupby(["mode", "w", "budget"])[["rmse_fixed", "rmse_best_fixed", "rmse_oracle"]].mean().reset_index()
    b = sorted(m.budget.unique())
    x = np.array(b) * 100
    t11 = m[(m["mode"] == "timing") & (m.w == 11)].set_index("budget")
    t5 = m[(m["mode"] == "timing") & (m.w == 5)].set_index("budget")
    t21 = m[(m["mode"] == "timing") & (m.w == 21)].set_index("budget")
    full = m[m["mode"] == "full"].set_index("budget")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x, t11.rmse_fixed[b], "o-", c=COLORS["fixed"], label="Fixed sampling (factory baseline)")
    ax.plot(x, t11.rmse_best_fixed[b], "s--", c="#8c564b", label="Best fixed, tuned in hindsight")
    ax.fill_between(x, t5.rmse_oracle[b], t21.rmse_oracle[b], color=COLORS["smart"], alpha=0.2)
    ax.plot(x, t11.rmse_oracle[b], "^-", c=COLORS["smart"], label="Timing oracle (knows when drift happens)")
    ax.plot(x, full.rmse_oracle[b], "v:", c="k", label="Full hindsight (also knows wafer noise)")
    ax.set_xlabel("Wafers sent to metrology (%)")
    ax.set_ylabel("RMSE (last-measurement bias correction)")
    ax.set_title("Headroom: how much better could any sampling policy be?")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "headroom.png", dpi=150)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    budget_curves()
    timeline()
    ablation()
    headroom()
    print("figures written to", FIG)
