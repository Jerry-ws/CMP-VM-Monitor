"""Results figure for the README (Chinese and English versions).

Usage:  python src/plot_readme.py
Writes docs/img/test_results.png and docs/img/test_results_en.png from results/*.csv.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "docs" / "img"

TEXT = {
    "zh": dict(
        left="同樣的量測預算，不同抽樣方式", right="同樣的固定抽樣，不同 VM 模型",
        x="送去量測的晶圓比例（%）", y="VM 預測誤差 RMSE（越低越好）",
        none="完全不量（只靠 VM）", all="每片都量",
        pol={"fixed": "各組固定抽樣（本系統）", "rule": "保養後就量（規則版）",
             "random": "隨機抽樣", "uncertainty": "挑最不確定的晶圓"},
        mod={"V1": "LightGBM + EWMA（本系統）", "V2": "TabPFN v2 + EWMA",
             "B1": "NIST OGP 線上 GP", "B2": "NIST OGP + 變異數抽樣"},
        note="5 個種子的平均；誤差棒為標準差", font=["Microsoft JhengHei", "Microsoft YaHei", "SimHei"]),
    "en": dict(
        left="Same metrology budget, different sampling", right="Same fixed sampling, different VM model",
        x="Wafers sent to metrology (%)", y="VM error, RMSE (lower is better)",
        none="no metrology (VM only)", all="measure every wafer",
        pol={"fixed": "Fixed per-group sampling (this system)", "rule": "Measure after maintenance (rule)",
             "random": "Random", "uncertainty": "Most uncertain wafers"},
        mod={"V1": "LightGBM + EWMA (this system)", "V2": "TabPFN v2 + EWMA",
             "B1": "NIST OGP online GP", "B2": "NIST OGP + variance sampling"},
        note="Mean of 5 seeds; error bars = sd", font=["DejaVu Sans"]),
}
COL = {"fixed": "#1f77b4", "V1": "#1f77b4", "V2": "#ff7f0e", "B1": "#2ca02c", "B2": "#9467bd"}
GREY = {"rule": "#7f7f7f", "random": "#b0b0b0", "uncertainty": "#c7c7c7"}


def plot(lang: str) -> Path:
    t = TEXT[lang]
    plt.rcParams["font.sans-serif"] = t["font"] + plt.rcParams["font.sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    main = pd.read_csv(RES / "main.csv")
    tab = pd.read_csv(RES / "tabpfn_main.csv")
    ogp = pd.read_csv(RES / "ogp_main.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))

    ref = main[main.policy.isin(["none", "all"])].groupby("policy").rmse_all.mean()
    for p in ["rule", "random", "uncertainty", "fixed"]:
        x = main[main.policy == p].groupby("target_rate")
        ax[0].errorbar(x.rate.mean() * 100, x.rmse_all.mean(), yerr=x.rmse_all.std(), marker="o", capsize=3,
                       color=COL.get(p, GREY.get(p)), lw=2.2 if p == "fixed" else 1.3,
                       zorder=3 if p == "fixed" else 2, label=t["pol"][p])
    ax[0].axhline(ref["none"], ls="--", c="k", lw=1)
    ax[0].text(5, ref["none"] - 0.3, t["none"], fontsize=9)
    ax[0].axhline(ref["all"], ls=":", c="k", lw=1)
    ax[0].text(5, ref["all"] + 0.1, t["all"], fontsize=9)

    runs = pd.concat([tab[tab.version.isin(["V1", "V2"])], ogp[ogp.version.isin(["B1", "B2"])]])
    for v in ["B2", "B1", "V2", "V1"]:
        x = runs[runs.version == v].groupby("target_rate")
        ax[1].errorbar(x.rate.mean() * 100, x.rmse_all.mean(), yerr=x.rmse_all.std(), marker="o", capsize=3,
                       color=COL[v], lw=2.2 if v == "V1" else 1.5, label=t["mod"][v])
    ax[1].set_xscale("log")
    ax[1].set_xticks([1, 3, 5, 10, 20])
    ax[1].set_xticklabels(["1", "3", "5", "10", "20"])

    for a, title in zip(ax, [t["left"], t["right"]]):
        a.set_title(title, fontsize=11)
        a.set_xlabel(t["x"])
        a.set_ylabel(t["y"])
        a.grid(alpha=0.3)
        a.legend(fontsize=8.5)
    fig.text(0.99, 0.01, t["note"], ha="right", fontsize=8, color="#555")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ("test_results.png" if lang == "zh" else "test_results_en.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


if __name__ == "__main__":
    for lang in ["zh", "en"]:
        print(plot(lang))
