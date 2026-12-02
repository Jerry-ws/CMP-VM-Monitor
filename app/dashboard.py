"""CMP Virtual Metrology Monitor - Streamlit dashboard.

Run:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import GROUPS, feature_columns  # noqa: E402
from stream import Config, run  # noqa: E402

st.set_page_config(page_title="CMP VM Monitor", layout="wide")

GROUP_NAMES = {"G1_ch123_A": "Chambers 1-3, stage A", "G2_ch456_A": "Chambers 4-6, stage A",
               "G3_ch456_B": "Chambers 4-6, stage B"}
POLICY_NAMES = {"fixed": "Fixed per-group sampling", "rule": "Maintenance rule",
                "smart": "Drift-aware allocation", "uncertainty": "Per-wafer uncertainty",
                "random": "Random"}


@st.cache_data(show_spinner="Replaying the CMP line...")
def replay(policy: str, rate: float, delay: int):
    d = pd.read_parquet(ROOT / "data" / "processed" / "wafers.parquet")
    s, L = run(d, feature_columns(d), Config(policy=policy, rate=rate, delay=delay))
    return s, L


@st.cache_data
def load_csv(name: str):
    p = ROOT / "results" / name
    return pd.read_csv(p) if p.exists() else None


st.title("CMP Virtual Metrology Monitor")
st.caption("PHM 2016 CMP data replayed in time order. The VM predicts every wafer's material "
           "removal rate, attaches a 90% prediction interval, and decides which wafers go to "
           "physical metrology. True values are revealed only for measured wafers, after a delay.")

with st.sidebar:
    st.header("Replay settings")
    policy = st.selectbox("Sampling policy", list(POLICY_NAMES), format_func=POLICY_NAMES.get)
    rate = st.select_slider("Metrology budget (share of wafers)", [0.05, 0.10, 0.15, 0.20], value=0.10,
                            format_func=lambda r: f"{r:.0%}")
    delay = st.select_slider("Metrology delay (wafers)", [0, 10, 30], value=10)

s, L = replay(policy, rate, delay)
base, _ = replay("fixed", rate, delay)

c = st.columns(5)
c[0].metric("Wafers measured", f"{s['rate']:.1%}")
c[1].metric("VM RMSE", f"{s['rmse_all']:.2f}",
            delta=None if policy == "fixed" else f"{s['rmse_all'] - base['rmse_all']:+.2f} vs fixed",
            delta_color="inverse")
c[2].metric("Interval coverage", f"{s['coverage']:.1%}", help="Target 90%")
c[3].metric("False alarms", s["false_alarms"],
            delta=None if policy == "fixed" else f"{s['false_alarms'] - base['false_alarms']:+d} vs fixed",
            delta_color="inverse")
c[4].metric("Excursion episodes caught", f"{s['episodes_detected']:.0%}",
            help=f"{s['n_episodes']} out-of-spec episodes in the replay")

tab1, tab2, tab3, tab4 = st.tabs(["Line monitor", "Policy comparison", "Validation", "Model comparison"])

with tab1:
    g = st.radio("Process group", GROUPS, format_func=GROUP_NAMES.get, horizontal=True)
    x = L[L.grp == g]
    lo, hi = st.slider("Wafer window", 0, int(x.gidx.max()), (0, min(300, int(x.gidx.max()))))
    w = x[(x.gidx >= lo) & (x.gidx <= hi)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.gidx, y=w.pred + w.half, line=dict(width=0), showlegend=False,
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=w.gidx, y=w.pred - w.half, fill="tonexty", line=dict(width=0),
                             fillcolor="rgba(31,119,180,0.18)", name="90% interval"))
    fig.add_trace(go.Scatter(x=w.gidx, y=w.pred, name="VM prediction", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=w.gidx, y=w.y, name="actual (for evaluation only)",
                             line=dict(color="black", width=1, dash="dot")))
    m = w[w.measured]
    fig.add_trace(go.Scatter(x=m.gidx, y=m.y, mode="markers", name="measured",
                             marker=dict(color="#d62728", size=8)))
    a = w[w.vm_alarm]
    fig.add_trace(go.Scatter(x=a.gidx, y=a.pred, mode="markers", name="VM alarm",
                             marker=dict(color="orange", size=10, symbol="x")))
    for gi in w.gidx[w.major]:
        fig.add_vline(x=gi, line=dict(color="#9467bd", dash="dash", width=1))
    fig.add_hline(y=w.lo_spec.iloc[0], line=dict(color="grey", dash="dot"))
    fig.add_hline(y=w.hi_spec.iloc[0], line=dict(color="grey", dash="dot"))
    fig.update_layout(height=430, xaxis_title="wafer index in group", yaxis_title="MRR",
                      margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Purple dashed lines = dresser or head-kit maintenance. Grey dotted lines = spec limits.")

    st.subheader("Current status by group (end of replay)")
    rows = []
    for gg in GROUPS:
        xx = L[L.grp == gg]
        last = xx.iloc[-1]
        since = int(last.gidx - xx.gidx[xx.measured].max()) if xx.measured.any() else int(last.gidx)
        err = (xx.y - xx.pred)
        rows.append({"group": GROUP_NAMES[gg], "last VM prediction": round(last.pred, 2),
                     "interval ±": round(last.half, 2),
                     "wafers since last measurement": since,
                     "group RMSE": round((err ** 2).mean() ** 0.5, 2),
                     "group coverage": f"{(err.abs() <= xx.half).mean():.0%}",
                     "status": "ALARM" if last.vm_alarm else "OK"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with tab2:
    df = load_csv("main.csv")
    if df is None:
        st.info("Run `python src/experiment.py main` to create the comparison results.")
    else:
        pol = df[df.policy.isin(POLICY_NAMES)]
        agg = pol.groupby(["policy", "target_rate"]).agg(
            rate=("rate", "mean"), rmse=("rmse_all", "mean"), rmse_sd=("rmse_all", "std"),
            coverage=("coverage", "mean"), false_alarms=("false_alarms", "mean")).reset_index()
        ref = df[df.policy.isin(["none", "all"])].groupby("policy").rmse_all.mean()
        f2 = go.Figure()
        for p in POLICY_NAMES:
            a = agg[agg.policy == p]
            f2.add_trace(go.Scatter(x=a.rate * 100, y=a.rmse, error_y=dict(array=a.rmse_sd),
                                    mode="lines+markers", name=POLICY_NAMES[p]))
        f2.add_hline(y=ref["none"], line=dict(dash="dash"), annotation_text="VM only, no metrology")
        f2.add_hline(y=ref["all"], line=dict(dash="dot"), annotation_text="measure every wafer")
        f2.update_layout(height=420, xaxis_title="wafers measured (%)", yaxis_title="VM RMSE",
                         margin=dict(t=10))
        st.plotly_chart(f2, use_container_width=True)
        show = agg.assign(policy=agg.policy.map(POLICY_NAMES),
                          budget=agg.target_rate.map("{:.0%}".format)).round(3)
        st.dataframe(show[["budget", "policy", "rate", "rmse", "rmse_sd", "coverage", "false_alarms"]],
                     hide_index=True, use_container_width=True)
        st.caption("Mean over 5 seeds; each seed starts the replay at a different point in history.")

with tab3:
    ab = load_csv("ablation.csv")
    dl = load_csv("delay.csv")
    if ab is not None:
        st.subheader("Ablations (10% budget)")
        ab = ab.assign(variant=ab.variant.str.replace(" (system)", "", regex=False))
        t = ab.groupby("variant").agg(rmse=("rmse_all", "mean"), rmse_sd=("rmse_all", "std"),
                                      coverage=("coverage", "mean"),
                                      false_alarms=("false_alarms", "mean")).round(3)
        st.dataframe(t, use_container_width=True)
    if dl is not None:
        st.subheader("Sensitivity to metrology delay (10% budget)")
        t = dl.groupby(["policy", "delay"]).agg(rmse=("rmse_all", "mean"), coverage=("coverage", "mean"),
                                                false_alarms=("false_alarms", "mean")).round(3)
        st.dataframe(t, use_container_width=True)
    fig_dir = ROOT / "results" / "figures"
    for name in ["budget_curves.png", "ablation.png"]:
        if (fig_dir / name).exists():
            st.image(str(fig_dir / name))

# ---------------------------------------------------------------------------------------
# Model comparison: reads finished results only (no TabPFN / GP is run here)
# ---------------------------------------------------------------------------------------
MODEL_NAMES = {"V1": "V1 LightGBM + EWMA", "V2": "V2 TabPFN, all returned labels",
               "V4": "V4 TabPFN, state-matched context", "B1": "B1 OGP-style GP, fixed sampling",
               "B2": "B2 OGP-style GP, variance sampling"}
T975 = 2.776                                   # t quantile, 4 degrees of freedom (5 seeds)
MODEL_COLORS = {"V1": "#1f77b4", "V2": "#ff7f0e", "V4": "#d62728", "B1": "#2ca02c", "B2": "#9467bd"}


def _verdict_text(d, p, verdict):
    if not isinstance(verdict, str) or not verdict:
        return ""
    if "no significant" in verdict:
        return f"tie (Δ {d:+.2f}, p = {p:.2f})"
    return f"{'better' if d < 0 else 'worse'} (Δ {d:+.2f}, p {'< 0.001' if p <= 0.0005 else f'= {p:.3f}'})"


with tab4:
    tm, og = load_csv("tabpfn_main.csv"), load_csv("ogp_main.csv")
    rec, ts, os_ = load_csv("tabpfn_recovery.csv"), load_csv("tabpfn_summary.csv"), load_csv("ogp_summary.csv")
    if tm is None:
        st.info("Run the TabPFN experiment (see README) to fill this tab.")
    else:
        raw = pd.concat([tm[tm.version.isin(["V1", "V2", "V4"])],
                         og[og.version.isin(["B1", "B2"])] if og is not None else None], ignore_index=True)
        agg = raw.groupby(["version", "target_rate"]).agg(
            rate=("rate", "mean"), rmse=("rmse_all", "mean"), rmse_sd=("rmse_all", "std"),
            rmse_post=("rmse_post_maint", "mean"), coverage=("coverage", "mean"),
            coverage_post=("coverage_post_maint", "mean"), width=("width_mean", "mean"),
            n=("seed", "count")).reset_index()
        agg["ci"] = T975 * agg.rmse_sd / agg.n ** 0.5

        st.subheader("Metrology share vs VM error")
        f4 = go.Figure()
        for v in MODEL_NAMES:
            a = agg[agg.version == v].sort_values("rate")
            if len(a):
                f4.add_trace(go.Scatter(x=a.rate * 100, y=a.rmse, error_y=dict(array=a.ci),
                                        mode="lines+markers", name=MODEL_NAMES[v],
                                        line=dict(color=MODEL_COLORS[v])))
        f4.update_xaxes(tickvals=[1, 3, 5, 10, 20], ticktext=["1", "3", "5", "10", "20"])
        f4.update_layout(height=420, xaxis_title="wafers measured (%)", xaxis_type="log",
                         yaxis_title="VM RMSE (mean, 95% CI over 5 seeds)", margin=dict(t=10),
                         legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(f4, use_container_width=True)

        st.subheader("Comparison table (mean of 5 seeds)")
        show = agg.assign(model=agg.version.map(MODEL_NAMES), budget=agg.target_rate.map("{:.0%}".format))
        show = show.sort_values(["target_rate", "version"], ascending=[False, True])
        st.dataframe(show[["budget", "model", "rate", "rmse", "rmse_post", "coverage", "coverage_post", "width"]]
                     .rename(columns={"rate": "measured share", "rmse": "RMSE", "rmse_post": "RMSE after maint.",
                                      "coverage": "coverage", "coverage_post": "coverage after maint.",
                                      "width": "interval width"}).round(3),
                     hide_index=True, use_container_width=True)

        if rec is not None:
            st.subheader("Recovery after maintenance: k new labels right after each dresser / head change")
            r = rec.groupby(["version", "rule_k"]).agg(rmse=("rmse_post_maint", "mean"),
                                                       sd=("rmse_post_maint", "std")).reset_index()
            f5 = go.Figure()
            for v in ["V1", "V4"]:
                a = r[r.version == v]
                f5.add_trace(go.Scatter(x=a.rule_k, y=a.rmse, error_y=dict(array=T975 * a.sd / 5 ** 0.5),
                                        mode="lines+markers", name=MODEL_NAMES[v],
                                        line=dict(color=MODEL_COLORS[v])))
            f5.update_layout(height=360, xaxis_title="k new labels after maintenance",
                             yaxis_title="RMSE, < 20 wafers after maintenance", margin=dict(t=10))
            st.plotly_chart(f5, use_container_width=True)

        st.subheader("Plain-language result (paired block bootstrap vs V1, same as README)")
        lines = []
        if ts is not None:
            m = ts[(ts.tag == "main") & ts.version.isin(["V2", "V4"])]
            for v in ["V2", "V4"]:
                parts = [f"{rr:.0%}: {_verdict_text(x.boot_d_rmse_all, x.boot_p_rmse_all, x.verdict_rmse_all)}"
                         for rr, x in m[m.version == v].sort_values("target_rate", ascending=False)
                         .set_index("target_rate").iterrows()]
                lines.append(f"- **{MODEL_NAMES[v]}** vs V1 — " + "; ".join(parts))
        if os_ is not None:
            for v in ["B1", "B2"]:
                x = os_[os_.version == v].sort_values("target_rate", ascending=False)
                parts = [f"{rr.target_rate:.0%}: {_verdict_text(rr.d_rmse_all_vs_V1, rr.boot_p_rmse_all_vs_V1, rr.verdict_rmse_all_vs_V1)}"
                         for rr in x.itertuples()]
                lines.append(f"- **{MODEL_NAMES[v]}** vs V1 — " + "; ".join(parts))
        if ts is not None:
            rr = ts[(ts.tag == "recovery") & (ts.version == "V4")].sort_values("rule_k")
            parts = [f"k={int(x.rule_k)}: {_verdict_text(x.boot_d_rmse_post_maint, x.boot_p_rmse_post_maint, x.verdict_rmse_post_maint)}"
                     for x in rr.itertuples()]
            lines.append("- **After maintenance, V4 vs V1** — " + "; ".join(parts))
        st.markdown("\n".join(lines))
        st.caption("'tie' = the 95% bootstrap interval of the RMSE difference includes zero. Only 5 seeds on one "
                   "dataset; see the README.")
