"""Time-ordered replay of the CMP line with a VM model, confidence intervals and
a metrology sampling policy.

Every wafer arrives in real time order. The system:
  1. predicts MRR with a LightGBM ensemble plus a per-group bias correction,
     either the usual factory EWMA or a Kalman filter whose drift / noise
     parameters are fitted from the fully measured history (residual variogram),
  2. tracks how uncertain the bias is (it grows with every wafer since the
     group was last corrected, and jumps after a dresser / head-kit change),
  3. turns that into an adaptive conformal interval (target coverage 1 - alpha),
  4. lets a sampling policy decide whether the wafer goes to physical metrology,
  5. reveals the true MRR of measured wafers only after `delay` wafers
     (metrology queue), then updates the bias and the calibration scores,
  6. retrains the ensemble on all revealed labels every `retrain_every` wafers.

The true MRR of an unmeasured wafer is never shown to the system; it is used
only for scoring afterwards.

Policies
  fixed        every 1/rate-th wafer of each group (factory status quo)
  random       each wafer measured with probability rate
  rule         fixed + the next `rule_k` wafers after a major maintenance
  uncertainty  wafers with the widest per-wafer interval (uses wafer features ->
               a biased sample for bias estimation; kept as a cautionary baseline)
  smart        drift-aware budget allocation. From the fully measured history
               we compute each group's empirical residual variogram (how fast
               the VM error grows with wafers since the last correction) and
               choose per-group sampling intervals that minimise the expected
               total squared error under the same overall budget. Sampling is
               periodic within a group, so the measured wafers stay a
               representative sample for the bias update.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from features import GROUPS, TARGET

ENS_PARAMS = dict(n_estimators=250, learning_rate=0.05, num_leaves=15,
                  min_child_samples=10, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, n_jobs=1)
POLICIES = ["fixed", "random", "rule", "uncertainty", "smart"]


@dataclass
class Config:
    policy: str = "fixed"          # fixed | random | rule | uncertainty | smart | none | all
    rate: float = 0.10             # target fraction of wafers sent to metrology
    bias: str = "ewma"             # ewma | kalman
    delay: int = 10                # wafers between measurement and label arrival
    alpha: float = 0.10            # interval miscoverage target
    warmup_frac: float = 0.25      # first part of history is fully measured (training)
    retrain_every: int = 200
    n_models: int = 3
    ewma: float = 0.3              # EWMA bias-update weight
    calib_window: int = 60         # recent revealed scores used for the conformal quantile
    aci_gamma: float = 0.01        # adaptive conformal step size
    rule_k: int = 5                # wafers measured right after a major maintenance
    maint_window: int = 5          # wafers after maintenance treated as high-risk
    use_maint_jump: bool = True    # bias variance jumps after maintenance
    use_ens_unc: bool = True       # interval includes ensemble spread
    static_interval: bool = False  # ablation: interval ignores time since last correction
    rule_no_bias: bool = False     # rule policy: post-maintenance checks do not move the bias
    seed: int = 0
    ds_t: float = 0.8              # gpvar_cand: variance percentile among fixed-rate candidates


@dataclass
class Drift:
    """Per-group random-walk bias model fitted on the fully measured history."""
    nugget: float      # wafer-level noise variance
    slope: float       # bias variance added per wafer (drift speed)
    jump: float        # extra bias variance right after a major maintenance


@dataclass
class GroupState:
    bias: float = 0.0
    P: float = 1.0                 # variance of the bias estimate (revealed info only)
    P_dec: float = 1.0             # same, counting in-flight measurements as done
    alpha_t: float = 0.10
    scores: deque = field(default_factory=deque)
    rule_left: int = 0
    fixed_counter: int = 0
    n_seen: int = 0
    n_meas: int = 0                # measurements sent (used by the budget-paced gpvar policy)


def _fit_ensemble(X, y, n, seed):
    return [lgb.LGBMRegressor(random_state=seed * 100 + i, **ENS_PARAMS).fit(X, y)
            for i in range(n)]


def _predict(models, X):
    p = np.column_stack([m.predict(X) for m in models])
    return p.mean(1), p.std(1)


def spec_limits(warm: pd.DataFrame, k: float = 3.0) -> dict:
    """Per-group spec band: median +/- k * robust std of the fully-measured history."""
    out = {}
    for g, x in warm.groupby("grp"):
        y = x[TARGET].to_numpy()
        med = np.median(y)
        rstd = 1.4826 * np.median(np.abs(y - med))
        out[g] = (med - k * rstd, med + k * rstd)
    return out


def fit_drift(e: np.ndarray, since_major: np.ndarray, maint_window: int) -> Drift:
    """Variogram of time-ordered residuals, gamma(h) ~ a + b*h. For a random-walk
    bias plus white noise: nugget = a, per-step drift variance = 2b."""
    hs = np.arange(1, 31)
    gam = np.array([0.5 * np.mean((e[h:] - e[:-h]) ** 2) for h in hs if h < len(e)])
    hs = hs[:len(gam)]
    a, b = np.linalg.lstsq(np.column_stack([np.ones_like(hs), hs]), gam, rcond=None)[0]
    post = since_major <= maint_window
    jump = max(np.mean(e[post] ** 2) - np.mean(e ** 2), 0.0) if post.sum() >= 5 else 0.0
    return Drift(nugget=float(max(a, 0.05)), slope=float(max(2 * b, 1e-4)), jump=float(jump))


def variogram(e: np.ndarray, max_lag: int = 120) -> np.ndarray:
    """gamma[h] = 0.5 * E[(e_{t+h} - e_t)^2], made non-decreasing, h = 0..max_lag."""
    g = np.zeros(max_lag + 1)
    for h in range(1, max_lag + 1):
        g[h] = 0.5 * np.mean((e[h:] - e[:-h]) ** 2) if h < len(e) - 5 else g[h - 1]
    return np.maximum.accumulate(g)


def plan_allocation(gammas: dict, shares: dict, budget: float, delay: int,
                    t_range=range(2, 61)) -> dict:
    """Choose per-group intervals T_g minimising sum_g share_g * mean(gamma_g[D_g : D_g + T_g])
    subject to sum_g share_g / T_g <= budget. D_g = metrology delay in group wafers."""
    groups = list(gammas)
    T = np.array(list(t_range))
    cost, rate = [], []
    for g in groups:
        D = int(round(delay * shares[g]))
        gm = gammas[g]
        c = np.array([gm[np.clip(np.arange(D, D + t), 0, len(gm) - 1)].mean() for t in T])
        cost.append(shares[g] * c)
        rate.append(shares[g] / T)
    best, best_T = np.inf, None
    for i, j in np.ndindex(len(T), len(T)):
        rem = budget - rate[0][i] - rate[1][j]
        ok = rate[2] <= rem + 1e-9
        if not ok.any():
            continue
        k = np.argmin(np.where(ok, cost[2], np.inf))
        c = cost[0][i] + cost[1][j] + cost[2][k]
        if c < best:
            best, best_T = c, (T[i], T[j], T[k])
    return dict(zip(groups, map(int, best_T)))


def check_context(stream_idx, t: int, delay: int, measured) -> None:
    """Leakage guard: a stream wafer may be in the model's training context at time t
    only if it was sent to metrology and its label has already come back."""
    for j in stream_idx:
        assert measured[j], f"wafer {j} in context but never measured"
        assert j + delay <= t and j < t, f"wafer {j} label not back yet at t={t} (delay {delay})"


def run(d: pd.DataFrame, feats: list[str], cfg: Config, predictor=None) -> tuple[dict, pd.DataFrame]:
    """predictor: optional object replacing the LightGBM ensemble (see tabpfn_exp.py).
    It must offer oof(warm, feats) -> (mu, sd) and predict(ctx, query, t) -> (mu, sd).
    With predictor=None the original system runs unchanged."""
    rng = np.random.default_rng(cfg.seed)
    d = d.sort_values("t_start").reset_index(drop=True)
    d["since_major"] = np.minimum(d.since_dresser, d.since_head)
    n_warm = int(len(d) * cfg.warmup_frac)
    warm, stream = d.iloc[:n_warm], d.iloc[n_warm:].reset_index(drop=True)
    spec = spec_limits(warm)

    # ---- history: out-of-fold residuals -> drift model + calibration seed ----
    Xw, yw = warm[feats], warm[TARGET].to_numpy()
    oof_mu, oof_sd = np.zeros(len(warm)), np.zeros(len(warm))
    if predictor is not None:
        oof_mu, oof_sd = predictor.oof(warm, feats)
    else:
        for tr, te in KFold(5, shuffle=False).split(Xw):   # contiguous folds keep drift visible
            ms = _fit_ensemble(Xw.iloc[tr], yw[tr], cfg.n_models, cfg.seed)
            oof_mu[te], oof_sd[te] = _predict(ms, Xw.iloc[te])
    drift, states = {}, {}
    for g in GROUPS:
        m = warm.grp.to_numpy() == g
        e = yw[m] - oof_mu[m]
        dr = fit_drift(e, warm.since_major.to_numpy()[m], cfg.maint_window)
        drift[g] = dr
        st = GroupState(alpha_t=cfg.alpha, scores=deque(maxlen=cfg.calib_window),
                        P=dr.slope, P_dec=dr.slope)
        sig = np.sqrt(dr.nugget + (oof_sd[m] ** 2 if cfg.use_ens_unc else 0) + dr.slope)
        for s in (np.abs(e) / sig)[-cfg.calib_window:]:
            st.scores.append(s)
        states[g] = st

    alloc = {}
    if cfg.policy == "smart":
        gw = warm.grp.to_numpy()
        gammas = {g: variogram(yw[gw == g] - oof_mu[gw == g]) for g in GROUPS}
        shares = {g: float((gw == g).mean()) for g in GROUPS}
        t_max = int(min(60, np.ceil(2 / cfg.rate)))   # no group below half the average rate
        alloc = plan_allocation(gammas, shares, cfg.rate, cfg.delay, range(2, t_max + 1))

    rev_X, rev_y = [Xw], [yw]
    rev_stream: list[int] = []               # stream wafers whose label has come back
    models = None if predictor is not None else _fit_ensemble(Xw, yw, cfg.n_models, cfg.seed)
    pending: deque = deque()
    p_hist: deque = deque(maxlen=300)        # recent decision-time bias variances (smart)
    u_hist = {g: deque(maxlen=150) for g in GROUPS}
    if cfg.policy in ("gpvar", "gpvar_cand"):   # initial threshold from the history (paper: LOO)
        for g in GROUPS:
            u_hist[g].extend((oof_sd[warm.grp.to_numpy() == g] ** 2)[-150:])
    bg_rate = cfg.rate
    if cfg.policy == "rule":
        bg_rate = max(cfg.rate - warm.evt_major.mean() * cfg.rule_k, cfg.rate * 0.3)

    log: list[dict] = []
    for t in range(len(stream)):
        if predictor is not None and t % cfg.retrain_every == 0:
            measured_now = np.array([r["measured"] for r in log] + [False] * (len(stream) - t))
            check_context(rev_stream, t, cfg.delay, measured_now)
            ctx = pd.concat([warm.assign(_arrival=-1), stream.iloc[rev_stream].assign(
                _arrival=[j + cfg.delay for j in rev_stream])], ignore_index=True)
            chunk = stream.iloc[t:t + cfg.retrain_every]
            mu_chunk, sd_chunk = predictor.predict(ctx, chunk.drop(columns=[TARGET]), t)
            chunk_start = t
        elif predictor is None and t % cfg.retrain_every == 0:
            if t > 0:
                models = _fit_ensemble(pd.concat(rev_X), np.concatenate(rev_y),
                                       cfg.n_models, cfg.seed + t)
            chunk = stream.iloc[t:t + cfg.retrain_every]
            mu_chunk, sd_chunk = _predict(models, chunk[feats])
            chunk_start = t

        # ---- labels arriving now ----
        while pending and pending[0][0] <= t:
            _, j = pending.popleft()
            rec = log[j]
            st, dr = states[rec["grp"]], drift[rec["grp"]]
            y = rec["y"]
            z = y - rec["raw_pred"]                       # observed bias
            R = dr.nugget + (rec["sd_ens"] ** 2 if cfg.use_ens_unc else 0)
            K = st.P / (st.P + R)
            if not (cfg.rule_no_bias and rec["mtype"] == "rule"):
                if cfg.bias == "kalman":
                    st.bias += K * (z - st.bias)
                else:
                    st.bias = (1 - cfg.ewma) * st.bias + cfg.ewma * z
                st.P = (1 - K) * st.P
            st.scores.append(abs(y - rec["pred"]) / rec["sigma"])
            miss = float(abs(y - rec["pred"]) > rec["half"])
            st.alpha_t = float(np.clip(st.alpha_t + cfg.aci_gamma * (cfg.alpha - miss), 0.01, 0.5))
            rev_X.append(stream.iloc[[j]][feats])
            rev_y.append(np.array([y]))
            rev_stream.append(j)

        row = stream.iloc[t]
        g = row.grp
        st, dr = states[g], drift[g]
        st.n_seen += 1
        major = bool(row.evt_major)
        # bias variance grows with time (and jumps at maintenance)
        add = dr.slope + (dr.jump if (major and cfg.use_maint_jump) else 0.0)
        st.P += add
        st.P_dec += add

        raw = float(mu_chunk[t - chunk_start])
        sd_e = float(sd_chunk[t - chunk_start])
        pred = raw + st.bias
        R = dr.nugget + (sd_e ** 2 if cfg.use_ens_unc else 0)
        sigma = float(np.sqrt((dr.slope if cfg.static_interval else st.P) + R))
        q = float(np.quantile(np.asarray(st.scores), 1 - st.alpha_t))
        half = q * sigma
        lo_s, hi_s = spec[g]

        if major:
            st.rule_left = cfg.rule_k
        p = cfg.policy
        mtype = "routine"
        if p == "all":
            measure = True
        elif p == "none":
            measure = False
        elif p == "random":
            measure = bool(rng.random() < cfg.rate)
        elif p == "fixed":
            st.fixed_counter += 1
            measure = st.fixed_counter % max(1, round(1 / cfg.rate)) == 0
        elif p == "rule":
            if st.rule_left > 0:
                measure, mtype = True, "rule"
                st.rule_left -= 1
            else:
                st.fixed_counter += 1
                measure = st.fixed_counter % max(1, round(1 / bg_rate)) == 0
        elif p == "uncertainty":
            u = st.P_dec + R
            u_hist[g].append(u)
            if len(u_hist[g]) >= 30:
                measure = bool(u >= np.quantile(np.asarray(u_hist[g]), 1 - cfg.rate))
            else:
                measure = st.n_seen % max(1, round(1 / cfg.rate)) == 0
        elif p == "gpvar":
            # OGP-style dynamic sampling: measure when the model's own predictive
            # variance is above the (1 - rate) percentile of the group's recent
            # predictive variances (seeded with the history's out-of-fold variances)
            # budget pacing: GP variances shrink as labels accumulate, so a fixed
            # percentile under-spends; lower the percentile while the group is behind
            u = sd_e ** 2
            u_hist[g].append(u)
            deficit = cfg.rate * st.n_seen - st.n_meas
            q_level = float(np.clip(1 - cfg.rate - 0.05 * deficit, 0.0, 1.0))
            measure = bool(u >= np.quantile(np.asarray(u_hist[g]), q_level)
                           and st.n_meas < cfg.rate * st.n_seen + 1)       # hard budget cap
        elif p == "gpvar_cand":
            # paper-style DS: fixed-rate candidates (rate / (1 - t)), each measured only
            # if its predictive variance is above the t-th percentile of past variances
            u = sd_e ** 2
            u_hist[g].append(u)
            st.fixed_counter += 1
            cand = st.fixed_counter % max(1, round((1 - cfg.ds_t) / cfg.rate)) == 0
            measure = bool(cand and u >= np.quantile(np.asarray(u_hist[g]), cfg.ds_t))
        elif p == "smart":
            st.fixed_counter += 1
            measure = st.fixed_counter % alloc[g] == 0
        else:
            raise ValueError(p)

        if measure:
            st.n_meas += 1
            # expected variance once this label arrives (in-flight counts as done)
            st.P_dec = st.P_dec * R / (st.P_dec + R)
            pending.append((t + cfg.delay, t))

        y = float(row[TARGET])
        log.append(dict(t=t, gidx=st.n_seen, grp=g, wafer=row.WAFER_ID, stage=row.STAGE,
                        t_start=row.t_start, y=y, raw_pred=raw, pred=pred, sd_ens=sd_e,
                        sigma=sigma, half=half, bias_var=st.P, measured=measure,
                        mtype=mtype if measure else "",
                        excursion=not (lo_s <= y <= hi_s),
                        vm_alarm=not (lo_s <= pred <= hi_s),
                        major=major, since_major=float(row.since_major),
                        lo_spec=lo_s, hi_spec=hi_s))

    L = pd.DataFrame(log)
    L.attrs["alloc"] = alloc
    return summarize(L, cfg), L


def excursion_episodes(L: pd.DataFrame, delay: int, max_gap: int = 3) -> pd.DataFrame:
    """Group consecutive out-of-spec wafers (same group) into episodes and find when
    the system first knew: a VM alarm (immediate) or a measured wafer (after delay)."""
    eps = []
    for g, x in L.groupby("grp"):
        x = x.sort_values("gidx")
        exc_idx = x.index[x.excursion].to_list()
        if not exc_idx:
            continue
        cur = [exc_idx[0]]
        for i in exc_idx[1:]:
            if x.loc[i, "gidx"] - x.loc[cur[-1], "gidx"] <= max_gap:
                cur.append(i)
            else:
                eps.append((g, cur))
                cur = [i]
        eps.append((g, cur))
    rows = []
    for g, idx in eps:
        e = L.loc[idx]
        start_t = e.t.iloc[0]
        know = []
        if e.vm_alarm.any():
            know.append(e.t[e.vm_alarm].iloc[0])
        if e.measured.any():
            know.append(e.t[e.measured].iloc[0] + delay)
        rows.append(dict(grp=g, start=start_t, length=len(idx), detected=bool(know),
                         lag=(min(know) - start_t) if know else np.nan))
    return pd.DataFrame(rows)


def summarize(L: pd.DataFrame, cfg: Config) -> dict:
    err = L.y - L.pred
    um = ~L.measured
    cover = err.abs() <= L.half
    post = L.since_major < 20
    exc = L.excursion
    caught = exc & (L.measured | L.vm_alarm)
    ep = excursion_episodes(L, cfg.delay)
    by_grp = {f"rmse_{g[:2]}": float(np.sqrt((err[L.grp == g] ** 2).mean())) for g in GROUPS}
    return dict(
        policy=cfg.policy, bias=cfg.bias, target_rate=cfg.rate, delay=cfg.delay, seed=cfg.seed,
        rate=float(L.measured.mean()),
        rmse_all=float(np.sqrt((err ** 2).mean())),
        rmse_unmeasured=float(np.sqrt((err[um] ** 2).mean())) if um.any() else 0.0,
        mae_all=float(err.abs().mean()),
        rmse_post_maint=float(np.sqrt((err[post] ** 2).mean())) if post.any() else np.nan,
        coverage=float(cover.mean()),
        coverage_post_maint=float(cover[post].mean()) if post.any() else np.nan,
        mean_halfwidth=float(L.half.mean()),
        n_excursion_wafers=int(exc.sum()),
        excursion_wafers_flagged=float(caught.sum() / max(exc.sum(), 1)),
        n_episodes=int(len(ep)),
        episodes_detected=float(ep.detected.mean()) if len(ep) else np.nan,
        detection_lag=float(ep.lag.mean()) if len(ep) and ep.detected.any() else np.nan,
        false_alarms=int((L.vm_alarm & ~exc).sum()),
        n_wafers=len(L),
        **by_grp,
    )
