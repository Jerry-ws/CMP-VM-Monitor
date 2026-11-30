"""Leakage tests for the TabPFN context: only labels that have already come back
from metrology (sent, then `delay` wafers later) may enter the model.

Run:  python tests/test_no_leak.py      (or pytest tests/)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import TARGET, feature_columns  # noqa: E402
from data import PROCESSED  # noqa: E402
from stream import Config, check_context, run  # noqa: E402


class Spy:
    """Stand-in predictor that records every context it is given (fast: predicts the mean)."""

    def __init__(self):
        self.calls = []

    def oof(self, warm, feats):
        return np.full(len(warm), warm[TARGET].mean()), np.zeros(len(warm))

    def predict(self, ctx, q, t):
        self.calls.append((t, ctx[["_arrival", "WAFER_ID", "STAGE", "t_start"]].copy(), set(q.columns)))
        return np.full(len(q), ctx[TARGET].mean()), np.zeros(len(q))


def _replay(delay, rate=0.10):
    d = pd.read_parquet(PROCESSED / "wafers.parquet")
    spy = Spy()
    _, L = run(d, feature_columns(d), Config(policy="fixed", rate=rate, delay=delay,
                                             retrain_every=20), predictor=spy)
    return spy, L


def test_context_only_has_returned_labels():
    for delay in [0, 10, 30]:
        spy, L = _replay(delay)
        meas = set(zip(L.wafer[L.measured], L.stage[L.measured]))
        for t, ctx, qcols in spy.calls:
            assert TARGET not in qcols, "query rows carry the label"
            s = ctx[ctx._arrival >= 0]
            assert (s._arrival <= t).all(), f"label arrives after t={t}"
            # every stream wafer in the context was really measured
            assert all(k in meas for k in zip(s.WAFER_ID, s.STAGE))
            # nothing from the current or a later wafer
            first_stream_time = L.t_start.iloc[t] if t < len(L) else np.inf
            assert (s.t_start < first_stream_time).all()
        n_stream_ctx = len(spy.calls[-1][1].query("_arrival >= 0"))
        n_meas_back = int(L.measured.iloc[: len(L) - 1 - delay].sum())
        assert n_stream_ctx <= n_meas_back
        print(f"delay={delay}: {len(spy.calls)} context builds, last one holds "
              f"{n_stream_ctx} returned stream labels (<= {n_meas_back} measured & back) - OK")


def test_guard_catches_leaks():
    measured = np.array([True, False, True, True])
    check_context([0, 2], t=12, delay=10, measured=measured)          # fine
    for bad, why in [([1], "unmeasured"), ([3], "label not back")]:
        try:
            check_context(bad, t=12, delay=10, measured=measured)
        except AssertionError:
            print(f"guard caught: {why} - OK")
        else:
            raise SystemExit(f"guard missed: {why}")


def test_gpvar_policy_context():
    """The OGP-style variance sampling policy goes through the same guarded context."""
    d = pd.read_parquet(PROCESSED / "wafers.parquet")

    class VarSpy(Spy):                  # random predictive sd so the policy has something to rank
        rng = np.random.default_rng(0)

        def oof(self, warm, feats):
            mu, _ = super().oof(warm, feats)
            return mu, self.rng.uniform(1, 2, len(warm))

        def predict(self, ctx, q, t):
            mu, _ = super().predict(ctx, q, t)
            return mu, self.rng.uniform(1, 2, len(q))
    spy = VarSpy()
    _, L = run(d, feature_columns(d), Config(policy="gpvar", rate=0.10, delay=10, retrain_every=20),
               predictor=spy)
    meas = set(zip(L.wafer[L.measured], L.stage[L.measured]))
    for t, ctx, _ in spy.calls:
        s = ctx[ctx._arrival >= 0]
        assert (s._arrival <= t).all() and all(k in meas for k in zip(s.WAFER_ID, s.STAGE))
    print(f"gpvar policy: {len(spy.calls)} context builds, rate {L.measured.mean():.3f} - OK")


def test_ogp_dynamic_term():
    """The OGP 'last metrology' input only uses labels of wafers that ran >= delay
    wafers before the query, and only labels present in the context."""
    from ogp_exp import OGPPredictor
    d = pd.read_parquet(PROCESSED / "wafers.parquet").sort_values("t_start").reset_index(drop=True)
    p = OGPPredictor(d, feature_columns(d), 0, delay=10)
    g = d[d.grp == "G1_ch123_A"]
    ctx = g.iloc[[0, 5, 9, 30]]                       # labels "returned" for these wafers only
    pos_ctx = p.pos.loc[ctx.t_start.to_numpy()].to_numpy()
    for k in range(40):
        q_pos = int(p.pos.loc[g.t_start.iloc[k]])
        got = p._dyn(ctx, np.array([q_pos]), -1.0)[0]
        ok = pos_ctx <= q_pos - 10
        want = ctx[TARGET].to_numpy()[ok][-1] if ok.any() else -1.0
        assert got == want, (k, got, want)
    print("OGP dynamic term respects delay and context - OK")


if __name__ == "__main__":
    test_guard_catches_leaks()
    test_ogp_dynamic_term()
    test_gpvar_policy_context()
    test_context_only_has_returned_labels()
    print("ALL LEAK TESTS PASSED")
