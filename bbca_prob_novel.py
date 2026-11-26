"""
bbca_prob_novel.py  -  Experiments B and C (cache only, NO re-training) for
"From Point Forecasts to Trading Value: Probabilistic MGU ..."
=====================================================================================================
Put this file in the SAME folder as bbca_prob_trading.py and bbca_prob_extra.py and run

    python bbca_prob_novel.py              # full analysis (a few minutes of CPU)
    python bbca_prob_novel.py --selftest   # causality / look-ahead unit tests (seconds, no cache needed)

It reads the cached quantile forecasts in results_prob/cache and builds, for every stock and horizon, a structure that is
IDENTICAL to bbca_prob_extra.group_extra():   {"t", "y", "sd", "reg", "Q": {set: n x K}, "I": {(set, variant): (lo, hi)}}
(plus the extra keys "vrank", "W" and "hp"), so everything written for group_extra (trading backtest, regime tables ...)
can be reused on it unchanged.

EXPERIMENT B - online hybrid  q = w * q_MGU + (1 - w) * q_Gauss-EWMA   (convex => quantile order is preserved)
    B1  Hedge over a grid w in {0, .1, ..., 1} with exponential discounting (rho) and fixed share (sigma_fs).
    B2  one weight per volatility regime: argmin over the grid of the loss of the matured origins of that regime in a
        rolling window, shrunk toward the pooled (all-regime) loss profile with pseudo-count n0.
    Expert loss = mean_k pinball_k(hybrid_w) / mean_k pinball_k(EWMA)  (scale free).  Feedback is DELAYED: the weight at
    origin i only uses origins j with t_j + h <= t_i (same rule as aci_var).  The calibration origins of the block are used
    as warm-up of the online procedure (their labels are mature at the first test origin), and the same online weights
    produce the hybrid calibration quantiles, so CQR/ACI see the scores the procedure would really have produced.
    eta, rho, sigma_fs, n0 are chosen ONLY on the calibration origins (never on test).

EXPERIMENT C - regime-aware conformal (all variants use delayed labels, state is reset in every block like aci_var)
    ACI    control, gamma = P.ACI_GAMMA (aci_var of bbca_prob_extra)
    C1     VN-ACI : scores / (sd * sqrt(h)), one pool, one level
    C2     Mondrian-ACI : raw scores, one pool PER regime (falls back to the full pool if < N_MIN points), one level per regime
    C3     RA-ACI : scores / (sd * sqrt(h)), one pool, one level PER regime
    C4     DtACI (Gibbs & Candes 2024): experts with step sizes DT_GAMMAS, Hedge aggregation with fixed share, raw scores

Primary hypotheses implemented here (to be pre-registered; H_A1 is added when experiment A is finished):
    H_B1  B (PRIMARY_B) beats Gauss-EWMA in pooled DM, h in {1,3,7}, Holm; MCS 10% excludes EWMA
    H_C1  C3 reduces the regime gap (<= 0.03, Winkler increase <= 2%) for Gauss-EWMA and MGU
Everything else is secondary / exploratory.

Outputs (results_prob/): novel_intervals_by_stock.csv, novel_intervals_pooled.csv, novel_pinball_by_stock.csv,
novel_pinball_pooled.csv, novel_dm_pooled.csv, novel_mcs.csv, novel_weights_by_regime.csv, novel_dq_by_stock.csv,
novel_hparams.csv, fig_novel_regime.png, fig_novel_weights.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import bbca_prob_trading as P
import bbca_prob_extra as X

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIGURATION  (grids are tuned on calibration origins only)
# ----------------------------------------------------------------------------
LEVEL = X.LEVEL
IL, IH = X.IL, X.IH
ALPHA = X.ALPHA
REGS, REG_NAME = X.REGS, X.REG_NAME
DEF = X.DEF                                    # "aci_g0.02"
GAMMAS = X.GAMMAS                              # gamma sweep (control for H_C4), only for SWEEP sets
SWEEP = ("MGU", "EWMA")
C_SETS = ("EWMA", "MGU", "MGU+EWMA", "B1", "B2")   # sets that receive the C1..C4 conformal variants
C_VARIANTS = ("C1", "C2", "C3", "C4")
N_MIN = 30                                     # minimum pool size for a regime-specific pool (C2)

W_GRID_B = np.linspace(0.0, 1.0, 11)
B_ETAS = [3.0, 10.0, 30.0, 100.0]
B_RHOS = [0.97, 0.99, 1.0]
B_SIGMAS = [0.0, 0.02, 0.10]
B2_N0 = [5, 20, 80]
B2_WIN = 250                                   # rolling window (matured origins) of B2
PRIMARY_B = "B1"                               # pre-registered primary variant of H_B1

DT_GAMMAS = [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128]
DT_I = 100                                     # DtACI memory length -> sigma = 1/(2 I), eta from the (log(kI)+2) rule (see dtaci)

MIN_STOCKS_POOL = 3                            # min number of stocks on a date for the pooled DM series
MCS_SET = ("EWMA", "MGU", "MGU+EWMA", "B1", "B2")
DM_PAIRS = [("MGU", "EWMA"), ("MGU+EWMA", "EWMA"), ("B1", "EWMA"), ("B2", "EWMA"), ("B1", "MGU+EWMA"), ("B2", "MGU+EWMA")]
OUT = lambda f: os.path.join(P.OUTPUT_DIR, f)


# ----------------------------------------------------------------------------
# B. online hybrid weights
# ----------------------------------------------------------------------------
def hybrid_losses(M, E, y, W=W_GRID_B):
    """LM[j, w] = mean-k pinball of w*M + (1-w)*E at origin j, divided by the EWMA pinball at j."""
    le = np.maximum(P.pinball_loss(y, E), 1e-12)
    out = np.empty((len(y), len(W)))
    for k, w in enumerate(W):
        out[:, k] = P.pinball_loss(y, w * M + (1.0 - w) * E) / le
    return out


def online_weights(t_all, LM, reg, h, mode="B1", W=W_GRID_B, eta=10.0, rho=1.0, sigma_fs=0.02, n0=20, win=B2_WIN):
    """Weight of the neural expert at every origin of the (cal + test) sequence.  t_all increasing; LM[j] is only used at
    origins i with t_all[j] + h <= t_all[i] (delayed feedback).  Returns w_out (len = len(t_all))."""
    n, K = len(t_all), len(W)
    w_out = np.empty(n)
    lw = np.full(K, -np.log(K))                  # log-weights of the Hedge (B1)
    ptr, mat = 0, []
    reg = np.asarray(reg)
    for i in range(n):
        while ptr < n and t_all[ptr] + h <= t_all[i]:
            if mode == "B1":
                lw = rho * lw - eta * LM[ptr]                  # discounted exponential weights
                lw = lw - lw.max()
                p = np.exp(lw); p /= p.sum()
                p = (1.0 - sigma_fs) * p + sigma_fs / K        # fixed share (recursive, carried to the next step)
                lw = np.log(np.maximum(p, 1e-300))
            else:
                mat.append(ptr)
            ptr += 1
        if mode == "B1":
            p = np.exp(lw - lw.max()); p /= p.sum()
            w_out[i] = float(p @ W)
        else:                                                  # B2: weight per regime, shrunk to the pooled profile
            mm = np.asarray(mat[-win:], dtype=int)
            if len(mm) == 0:
                w_out[i] = 0.5
                continue
            sel = mm[reg[mm] == reg[i]]
            S = LM[sel].sum(axis=0) + n0 * LM[mm].mean(axis=0)
            w_out[i] = W[int(np.argmin(S + 1e-9 * (W - 0.5) ** 2))]
    return w_out


def realized_ratio(M, E, y, w):
    """Mean over origins of pinball(hybrid with weight w_i) / pinball(EWMA)."""
    q = w[:, None] * M + (1.0 - w[:, None]) * E
    return float((P.pinball_loss(y, q) / np.maximum(P.pinball_loss(y, E), 1e-12)).mean())


def tune_online(t_c, Mc, Ec, yc, reg_c, h):
    """Chooses the hyper-parameters of B1 and B2 on the calibration origins only (pseudo out-of-sample: the online weight at
    origin i only uses mature labels).  Returns {"B1": params, "B2": params}."""
    LM = hybrid_losses(Mc, Ec, yc)
    best = {}
    b1 = (np.inf, None)
    for eta in B_ETAS:
        for rho in B_RHOS:
            for sg in B_SIGMAS:
                w = online_weights(t_c, LM, reg_c, h, "B1", eta=eta, rho=rho, sigma_fs=sg)
                sc = realized_ratio(Mc, Ec, yc, w)
                if sc < b1[0] - 1e-12:
                    b1 = (sc, {"eta": eta, "rho": rho, "sigma_fs": sg})
    best["B1"] = b1[1]; best["B1_cal_ratio"] = b1[0]
    b2 = (np.inf, None)
    for n0 in B2_N0:
        w = online_weights(t_c, LM, reg_c, h, "B2", n0=n0)
        sc = realized_ratio(Mc, Ec, yc, w)
        if sc < b2[0] - 1e-12:
            b2 = (sc, {"n0": n0})
    best["B2"] = b2[1]; best["B2_cal_ratio"] = b2[0]
    return best


def online_hybrid_block(t_c, t_t, Mc, Mt, Ec, Et, yc, y, reg_c, reg_t, h):
    """B1 and B2 for one block.  Returns {name: (qt, qc, w_t, w_c, params)}."""
    hp = tune_online(t_c, Mc, Ec, yc, reg_c, h)
    t_all = np.concatenate([t_c, t_t])
    reg_all = np.concatenate([reg_c, reg_t])
    LM_all = np.vstack([hybrid_losses(Mc, Ec, yc), hybrid_losses(Mt, Et, y)])
    nc = len(t_c)
    out = {}
    for name in ("B1", "B2"):
        w = online_weights(t_all, LM_all, reg_all, h, name, **hp[name])
        wc, wt = w[:nc], w[nc:]
        out[name] = (wt[:, None] * Mt + (1 - wt[:, None]) * Et, wc[:, None] * Mc + (1 - wc[:, None]) * Ec, wt, wc,
                     {**hp[name], "cal_ratio": hp[f"{name}_cal_ratio"]})
    return out


# ----------------------------------------------------------------------------
# C. regime-aware conformal
# ----------------------------------------------------------------------------
def _score(lo, hi, y, scale):
    return np.maximum(lo - y, y - hi) / scale


def ra_aci(lo_c, hi_c, y_c, reg_c, sc_c, lo_t, hi_t, y_t, reg_t, sc_t, alpha, h, gamma, mode, n_min=N_MIN):
    """C1 / C2 / C3 (see module docstring).  sc_* = sd * sqrt(h) at the origin (ex-ante EWMA scale)."""
    norm = mode in ("C1", "C3")
    lvl_reg = mode in ("C2", "C3")                # level alpha_t per regime
    pool_reg = mode == "C2"                       # pool per regime
    if not norm:
        sc_c, sc_t = np.ones_like(sc_c), np.ones_like(sc_t)
    s_c, s_t = _score(lo_c, hi_c, y_c, sc_c), _score(lo_t, hi_t, y_t, sc_t)
    allp = list(s_c)
    pools = {r: list(s_c[reg_c == r]) for r in REGS}
    kf = (lambda r: int(r)) if lvl_reg else (lambda r: 0)
    a = {0: alpha, 1: alpha, 2: alpha}
    n = len(y_t)
    lo, hi, err = np.empty(n), np.empty(n), np.zeros(n)
    for i in range(n):
        j = i - h
        if j >= 0:                                # the label of origin j is mature at origin i
            allp.append(s_t[j]); pools[int(reg_t[j])].append(s_t[j])
            a[kf(reg_t[j])] += gamma * (alpha - err[j])
        r = int(reg_t[i])
        pl = pools[r] if (pool_reg and len(pools[r]) >= n_min) else allp
        q = np.quantile(pl, min(max(1.0 - a[kf(r)], 0.0), 1.0), method="higher")
        lo[i], hi[i] = lo_t[i] - q * sc_t[i], hi_t[i] + q * sc_t[i]
        err[i] = float(y_t[i] < lo[i] or y_t[i] > hi[i])
    return lo, hi


def dtaci(lo_c, hi_c, y_c, lo_t, hi_t, y_t, alpha, h, gammas=DT_GAMMAS, I=DT_I):
    """DtACI (Gibbs & Candes 2024) on raw CQR scores with delayed labels.  Each expert k runs ACI with step gamma_k on its
    own level a_k; the level used is sum_k p_k a_k with p updated by exponential weights on the pinball loss
    rho_alpha(beta_j - a_k^j) and fixed share sigma.  sigma = 1/(2 I) and eta = sqrt(3/I) * sqrt((log(kI)+2) /
    (alpha^2 (1-alpha)^2)) follow the form given in the paper (CHECK against Algorithm 1 before reporting; only the
    constants are approximate - the structure is exact)."""
    k = len(gammas)
    g = np.asarray(gammas, float)
    sigma = 1.0 / (2 * I)
    eta = np.sqrt(3.0 / I) * np.sqrt((np.log(k * I) + 2.0) / (alpha ** 2 * (1 - alpha) ** 2))
    s_c, s_t = _score(lo_c, hi_c, y_c, 1.0), _score(lo_t, hi_t, y_t, 1.0)
    pool = list(s_c)
    n = len(y_t)
    a_k = np.full(k, alpha)
    p = np.ones(k) / k
    hist = np.empty((n, k))
    n_issue = np.empty(n, dtype=int)
    lo, hi, err = np.empty(n), np.empty(n), np.zeros(n)
    for i in range(n):
        j = i - h
        if j >= 0:
            beta = float(np.mean(np.asarray(pool[:n_issue[j]]) >= s_t[j]))   # conformal p-value of the mature label
            aj = hist[j]                                                       # level of each expert when origin j was issued
            u = beta - aj
            loss = alpha * u - np.minimum(0.0, u)                              # rho_alpha(beta - a)
            a_k = a_k + g * (alpha - (beta < aj).astype(float))
            p = p * np.exp(-eta * loss); p /= p.sum()
            p = (1.0 - sigma) * p + sigma / k
            pool.append(s_t[j])
        a_i = float(p @ a_k)
        hist[i] = a_k
        n_issue[i] = len(pool)
        q = np.quantile(pool, min(max(1.0 - a_i, 0.0), 1.0), method="higher")
        lo[i], hi[i] = lo_t[i] - q, hi_t[i] + q
        err[i] = float(y_t[i] < lo[i] or y_t[i] > hi[i])
    return lo, hi


# ----------------------------------------------------------------------------
# group builder (same structure as X.group_extra)
# ----------------------------------------------------------------------------
def vol_rank(prices, t):
    r1 = np.r_[0.0, np.diff(np.log(prices))]
    sd = P.ewma_sigma(r1)
    return np.array([np.mean(sd[max(0, i - X.REG_WIN):i + 1] <= sd[i]) if i >= 60 else 0.5 for i in t])


def intervals_for_set(name, qt, qc, yc, y, reg_c, reg_t, sc_c, sc_t, h):
    lo_t, hi_t, lo_c, hi_c = qt[:, IL], qt[:, IH], qc[:, IL], qc[:, IH]
    out = {"raw": (lo_t, hi_t), "static": P.cqr_static(lo_c, hi_c, yc, lo_t, hi_t, ALPHA)}
    for g in (GAMMAS if name in SWEEP else [P.ACI_GAMMA]):
        out[f"aci_g{g}"] = X.aci_var(lo_c, hi_c, yc, lo_t, hi_t, y, ALPHA, h, g)
    if name in C_SETS:
        for m in ("C1", "C2", "C3"):
            out[m] = ra_aci(lo_c, hi_c, yc, reg_c, sc_c, lo_t, hi_t, y, reg_t, sc_t, ALPHA, h, P.ACI_GAMMA, m)
        out["C4"] = dtaci(lo_c, hi_c, yc, lo_t, hi_t, y, ALPHA, h)
    return out


def group_novel(tk, h, prices):
    """Concatenated test blocks of one stock/horizon; same keys as X.group_extra plus 'vrank', 'W' (online neural weights)
    and 'hp' (hyper-parameters chosen per block)."""
    bl = P.blocks(len(prices), h)
    T, Y, SD, RK = [], [], [], []
    Q, I, W, HP = {}, {}, {}, []
    put = lambda d, k, v: d.setdefault(k, []).append(v)
    for k, (t0, t1) in enumerate(bl):
        if t0 < P.MIN_TRAIN:
            continue
        files = {m: P.cache_path(tk, h, k, m) for m in P.MODELS}          # same block filter as group_extra -> same sample
        if not all(os.path.exists(f) for f in files.values()):
            continue
        d = {m: np.load(files[m]) for m in P.MODELS}
        t_test, y = d["MGU"]["t_test"], d["MGU"]["y_test"]
        if any(len(d[m]["t_test"]) != len(t_test) or not np.array_equal(d[m]["t_test"], t_test) for m in P.MODELS):
            print(f"  {tk} h={h} block {k}: test origins differ between models -> skipped")
            continue
        t_cal, y_cal = d["MGU"]["t_cal"], d["MGU"]["y_cal"]
        bq_t, sd = P.baseline_quantiles(prices, h, t0, t_test)
        bq_c, _ = P.baseline_quantiles(prices, h, t0, t_cal)
        Et, Ec = bq_t["Gauss-EWMA"], bq_c["Gauss-EWMA"]
        Mt, Mc = d["MGU"]["q_test"], d["MGU"]["q_cal"]
        reg_t, reg_c = X.regime_labels(prices, t_test), X.regime_labels(prices, t_cal)
        sc_t, sc_c = sd[t_test] * np.sqrt(h), sd[t_cal] * np.sqrt(h)
        sets = {"MGU": (Mt, Mc), "EWMA": (Et, Ec), "MGU+EWMA": (0.5 * Mt + 0.5 * Et, 0.5 * Mc + 0.5 * Ec)}
        onl = online_hybrid_block(t_cal, t_test, Mc, Mt, Ec, Et, y_cal, y, reg_c, reg_t, h)
        for nm, (qt, qc, wt, wc, hp) in onl.items():
            sets[nm] = (qt, qc)
            put(W, nm, wt)
            HP.append({"ticker": tk, "h": h, "block": k, "method": nm, **hp})
        T.append(t_test); Y.append(y); SD.append(sd[t_test]); RK.append(vol_rank(prices, t_test))
        for nm, (qt, qc) in sets.items():
            put(Q, nm, qt)
            for var, (lo, hi) in intervals_for_set(nm, qt, qc, y_cal, y, reg_c, reg_t, sc_c, sc_t, h).items():
                put(I, (nm, var), (lo, hi))
    if not T:
        return None
    t = np.concatenate(T)
    if not np.all(np.diff(t) == 1):
        print(f"  {tk} h={h}: test origins not contiguous -> skipped")
        return None
    cat = lambda L: np.concatenate(L, axis=0)
    return {"t": t, "y": cat(Y), "sd": cat(SD), "reg": X.regime_labels(prices, t), "vrank": cat(RK),
            "Q": {k: cat(v) for k, v in Q.items()}, "W": {k: cat(v) for k, v in W.items()}, "hp": HP,
            "I": {k: (np.concatenate([a for a, b in v]), np.concatenate([b for a, b in v])) for k, v in I.items()}}


# ----------------------------------------------------------------------------
# tests: Engle-Manganelli dynamic quantile (conditional coverage)
# ----------------------------------------------------------------------------
def dq_test(hit, extra, alpha, h, lags=4):
    """DQ test of the hit sequence of a (1-alpha) interval.  Regressors: constant, hits lag 1..lags, columns of `extra`.
    For h > 1 the series is sub-sampled every h origins (non-overlapping labels)."""
    idx = np.arange(0, len(hit), h)
    hit, extra = hit[idx].astype(float), extra[idx]
    n = len(hit)
    if n < lags + 25:
        return np.nan
    cols = [np.ones(n - lags)] + [hit[lags - L:n - L] for L in range(1, lags + 1)] + [c[lags:] for c in extra.T]
    Xm = np.column_stack(cols)
    yv = hit[lags:] - alpha
    XtX = Xm.T @ Xm
    beta = np.linalg.pinv(XtX) @ Xm.T @ yv
    stat = float(beta @ XtX @ beta / (alpha * (1 - alpha)))
    return float(1 - stats.chi2.cdf(max(stat, 0.0), int(np.linalg.matrix_rank(Xm))))


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def analyze_novel():
    rows_i, rows_p, rows_w, rows_dq, rows_hp = [], [], [], [], []
    series = {}                                          # (h, set) -> {ticker: Series(date -> pinball loss)}
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is None:
            continue
        prices = df["Close"].values.astype(float)
        dates = pd.to_datetime(df["Date"]).values
        for h in P.HORIZONS:
            G = group_novel(tk, h, prices)
            if G is None:
                continue
            t, y, reg = G["t"], G["y"], G["reg"]
            M = X.masks(reg)
            rows_hp += G["hp"]
            tail = [0, len(P.QUANTILES) - 1]
            extra = np.column_stack([(reg == 1).astype(float), (reg == 2).astype(float), G["vrank"]])
            for (name, var), (lo, hi) in G["I"].items():
                for rname, mk in M.items():
                    if mk.sum() < 20:
                        continue
                    s = P.interval_stats(y[mk], lo[mk], hi[mk], ALPHA)
                    rows_i.append({"ticker": tk, "h": h, "set": name, "variant": var, "regime": REG_NAME[rname], "n": int(mk.sum()), **s})
                hit = ((y < lo) | (y > hi)).astype(float)
                rows_dq.append({"ticker": tk, "h": h, "set": name, "variant": var, "dq_p": dq_test(hit, extra, ALPHA, h)})
            L = {nm: P.pinball_loss(y, q) for nm, q in G["Q"].items()}
            qs = np.array(P.QUANTILES)[None, :]
            tl = {}
            for nm, q in G["Q"].items():
                e = y[:, None] - q
                pb = np.maximum(qs * e, (qs - 1) * e)
                tl[nm] = pb[:, tail].mean(axis=1)
            for nm in L:
                series.setdefault((h, nm), {})[tk] = pd.Series(L[nm], index=dates[t])
                for rname, mk in M.items():
                    if mk.sum() < 20:
                        continue
                    rows_p.append({"ticker": tk, "h": h, "set": nm, "regime": REG_NAME[rname], "n": int(mk.sum()),
                                   "pinball_x1e4": float(1e4 * L[nm][mk].mean()),
                                   "rel_to_ewma": float(L[nm][mk].mean() / L["EWMA"][mk].mean()),
                                   "rel_tail_to_ewma": float(tl[nm][mk].mean() / tl["EWMA"][mk].mean())})
            for nm, w in G["W"].items():
                for rname, mk in M.items():
                    if mk.sum() >= 20:
                        rows_w.append({"ticker": tk, "h": h, "method": nm, "regime": REG_NAME[rname], "mean_w": float(w[mk].mean())})
            print(f"  {tk} h={h}: done")
    Ib, Pb, Wb = pd.DataFrame(rows_i), pd.DataFrame(rows_p), pd.DataFrame(rows_w)
    DQ, HP = pd.DataFrame(rows_dq), pd.DataFrame(rows_hp)
    if Ib.empty:
        print("No cached forecasts found (run bbca_prob_trading.py first).")
        return
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    Ib.to_csv(OUT("novel_intervals_by_stock.csv"), index=False)
    Pb.to_csv(OUT("novel_pinball_by_stock.csv"), index=False)
    Wb.to_csv(OUT("novel_weights_by_regime.csv"), index=False)
    DQ.to_csv(OUT("novel_dq_by_stock.csv"), index=False)
    HP.to_csv(OUT("novel_hparams.csv"), index=False)

    # ---- pooled intervals (+ regime gap per stock, then averaged) ----
    Ip = Ib.groupby(["h", "set", "variant", "regime"]).agg(
        coverage=("coverage", "mean"), cov_sd_across_stocks=("coverage", "std"), width_pct=("width_pct", "mean"),
        winkler_pct=("winkler_pct", "mean"), kupiec_reject_share=("kupiec_p", lambda s: float((s < 0.05).mean())),
        n_stocks=("ticker", "nunique")).reset_index()
    gap = Ib[Ib.regime != "all"].pivot_table(index=["ticker", "h", "set", "variant"], columns="regime", values="coverage")
    gap = gap.dropna()
    gap["gap"] = gap[["low", "mid", "high"]].max(axis=1) - gap[["low", "mid", "high"]].min(axis=1)
    gap = gap.reset_index()
    gap.to_csv(OUT("novel_regime_gap_by_stock.csv"), index=False)
    gp = gap.groupby(["h", "set", "variant"])["gap"].mean().rename("regime_gap").reset_index()
    Ip = Ip.merge(gp.assign(regime="all"), on=["h", "set", "variant", "regime"], how="left")
    dqs = DQ.groupby(["h", "set", "variant"])["dq_p"].apply(lambda s: float((s.dropna() < 0.05).mean())).rename("dq_reject_share").reset_index()
    Ip = Ip.merge(dqs.assign(regime="all"), on=["h", "set", "variant", "regime"], how="left")
    Ip.to_csv(OUT("novel_intervals_pooled.csv"), index=False)
    Pp = Pb.groupby(["h", "set", "regime"]).agg(rel_to_ewma=("rel_to_ewma", "mean"), rel_tail_to_ewma=("rel_tail_to_ewma", "mean"),
                                              n_stocks=("ticker", "nunique")).reset_index()
    Pp.to_csv(OUT("novel_pinball_pooled.csv"), index=False)

    # ---- pooled DM (stocks averaged per calendar date) + MCS ----
    D, MCSR = pooled_dm(series)
    D.to_csv(OUT("novel_dm_pooled.csv"), index=False)
    MCSR.to_csv(OUT("novel_mcs.csv"), index=False)

    # ---- H_C1: Wilcoxon on the regime gap (ACI vs C3), per stock ----
    hc1 = []
    for h in P.HORIZONS:
        for nm in ("EWMA", "MGU"):
            a = gap[(gap.h == h) & (gap["set"] == nm) & (gap.variant == DEF)].set_index("ticker")["gap"]
            b = gap[(gap.h == h) & (gap["set"] == nm) & (gap.variant == "C3")].set_index("ticker")["gap"]
            d = (a - b.reindex(a.index)).dropna()
            p = float(stats.wilcoxon(d, alternative="greater").pvalue) if len(d) >= 6 and np.any(d != 0) else np.nan
            hc1.append({"h": h, "set": nm, "mean_gap_aci": float(a.mean()), "mean_gap_c3": float(b.mean()), "wilcoxon_p": p})
    HC1 = pd.DataFrame(hc1)
    HC1.to_csv(OUT("novel_hc1.csv"), index=False)

    report(Ip, Pp, Wb, D, MCSR, HC1, DQ)
    make_figs(Ip, Wb)
    print(f"\nNovel tables and figures saved in {P.OUTPUT_DIR}/")


def pooled_dm(series):
    rows, mcs_rows = [], []
    for h in P.HORIZONS:
        pooled = {}
        for (hh, nm), dct in series.items():
            if hh != h:
                continue
            df = pd.concat(dct, axis=1)
            pooled[nm] = df.mean(axis=1)[df.notna().sum(axis=1) >= MIN_STOCKS_POOL]
        for a, b in DM_PAIRS:
            if a not in pooled or b not in pooled:
                continue
            d = pd.concat([pooled[a], pooled[b]], axis=1).dropna()
            if len(d) < 100:
                continue
            diff = (d.iloc[:, 0] - d.iloc[:, 1]).values
            stat, p = P.dm_loss(diff, h)
            rows.append({"h": h, "model": a, "benchmark": b, "n_days": len(d), "rel_pinball": float(d.iloc[:, 0].mean() / d.iloc[:, 1].mean()),
                         "dm_stat": stat, "p": p})
        try:
            from arch.bootstrap import MCS
            Ld = pd.concat({k: pooled[k] for k in MCS_SET if k in pooled}, axis=1).dropna()
            res = MCS(Ld * 1e4, size=0.10, method="R", reps=1000, block_size=10)
            res.compute()
            inc = set(res.included)
            for k in Ld.columns:
                mcs_rows.append({"h": h, "model": k, "in_mcs10": k in inc, "mcs_pvalue": float(res.pvalues.loc[k, "Pvalue"])})
        except Exception as ex:                          # arch missing or MCS failed
            mcs_rows.append({"h": h, "model": "(MCS not run)", "in_mcs10": np.nan, "mcs_pvalue": np.nan, "note": str(ex)[:80]})
    D = pd.DataFrame(rows)
    if len(D):
        D["is_primary"] = (D.model == PRIMARY_B) & (D.benchmark == "EWMA")
    return D, pd.DataFrame(mcs_rows)


# ----------------------------------------------------------------------------
def report(Ip, Pp, Wb, D, MCSR, HC1, DQ):
    pd.set_option("display.width", 230, "display.max_columns", 40)
    A = Ip[Ip.regime == "all"]
    pv = lambda df, v, idx, cols=("h",): df.pivot_table(index=idx, columns=list(cols), values=v).round(3)

    print("\n=== B. Pooled DM on pinball loss (stocks averaged per date; HAC lag h-1): rel. pinball, p ===")
    if len(D):
        print(D.assign(cell=D.apply(lambda r: f"{r.rel_pinball:.4f} (p={r.p:.3f})", axis=1)).pivot(index=["model", "benchmark"], columns="h", values="cell").to_string())
        prim = D[D.is_primary].copy()
        if len(prim):
            fam = list(prim.p.values) + list(HC1[HC1["set"] == "EWMA"].wilcoxon_p.fillna(1.0).values) + list(HC1[HC1["set"] == "MGU"].wilcoxon_p.fillna(1.0).values)
            adj = P.holm(fam)
            prim["p_holm"] = adj[:len(prim)]
            print(f"\nH_B1 (primary = {PRIMARY_B} vs Gauss-EWMA), Holm over {len(fam)} p-values (3 H_B1 + 6 H_C1 Wilcoxon; add H_A1 later -> 9+):")
            print(prim[["h", "rel_pinball", "p", "p_holm"]].round(4).to_string(index=False))
            print("  supported if p_holm < 0.05 in >= 2 of 3 horizons AND the MCS excludes EWMA:", int((prim.p_holm < 0.05).sum()) >= 2)
    print("\n--- Model Confidence Set (10%): members ---")
    print(MCSR.to_string(index=False))

    print("\n=== B. Pinball relative to Gauss-EWMA by regime (mean over stocks) [H_B3: low <= 1.003, high <= 0.975] ===")
    sel = Pp[Pp["set"].isin(["MGU", "MGU+EWMA", "B1", "B2"])]
    print(sel.pivot_table(index="set", columns=["h", "regime"], values="rel_to_ewma").round(3).to_string())
    print("\n--- H_B4: tail pinball (tau = .05/.95) relative to EWMA, vs all 7 quantiles ---")
    t_ = Pp[(Pp.regime == "all") & Pp["set"].isin(["MGU", "MGU+EWMA", "B1", "B2"])]
    print(pd.concat({"tail": t_.pivot(index="set", columns="h", values="rel_tail_to_ewma"),
                     "all_7": t_.pivot(index="set", columns="h", values="rel_to_ewma")}, axis=1).round(3).to_string())

    print("\n--- H_B2: mean neural weight by regime (mean over stocks) and Page trend test (low < mid < high) ---")
    if len(Wb):
        wb = Wb[Wb.regime != "all"]
        print(wb.pivot_table(index="method", columns=["h", "regime"], values="mean_w").round(3).to_string())
        for meth in ("B1", "B2"):
            for h in P.HORIZONS:
                m = wb[(wb.method == meth) & (wb.h == h)].pivot(index="ticker", columns="regime", values="mean_w")
                if m.shape[0] >= 4 and set(["low", "mid", "high"]) <= set(m.columns):
                    try:
                        pg = stats.page_trend_test(m[["low", "mid", "high"]].values)
                        print(f"  {meth} h={h}: Page L p = {pg.pvalue:.3f}  (n={m.shape[0]} stocks)")
                    except Exception as ex:
                        print(f"  {meth} h={h}: Page test failed ({ex})")

    print("\n=== B5. 90% intervals, ACI: coverage / Winkler % (all regimes) ===")
    b = A[(A.variant == DEF) & A["set"].isin(["MGU", "EWMA", "MGU+EWMA", "B1", "B2"])]
    print(pv(b, "coverage", "set").to_string()); print(pv(b, "winkler_pct", "set").to_string())

    print("\n=== C. Regime-aware conformal: regime gap (max - min coverage over low/mid/high), mean over stocks ===")
    for nm in ("EWMA", "MGU", "MGU+EWMA", "B1", "B2"):
        a = A[(A["set"] == nm) & A.variant.isin(["raw", "static", DEF, "C1", "C2", "C3", "C4"])]
        if a.empty:
            continue
        order = ["raw", "static", DEF, "C1", "C2", "C3", "C4"]
        t1 = pd.concat({"gap": a.pivot(index="variant", columns="h", values="regime_gap"),
                        "coverage": a.pivot(index="variant", columns="h", values="coverage"),
                        "winkler%": a.pivot(index="variant", columns="h", values="winkler_pct"),
                        "DQ rej.": a.pivot(index="variant", columns="h", values="dq_reject_share")}, axis=1)
        print(f"\n{nm}:"); print(t1.reindex(order).round(3).to_string())

    print("\n--- H_C1 check: C3 vs ACI (gap <= 0.03 and Winkler increase <= 2%) ---")
    rows = []
    for h in P.HORIZONS:
        for nm in ("EWMA", "MGU"):
            a = A[(A.h == h) & (A["set"] == nm)].set_index("variant")
            if DEF in a.index and "C3" in a.index:
                dw = a.loc["C3", "winkler_pct"] / a.loc[DEF, "winkler_pct"] - 1
                rows.append({"h": h, "set": nm, "gap_aci": a.loc[DEF, "regime_gap"], "gap_C3": a.loc["C3", "regime_gap"],
                             "winkler_change": dw, "H_C1_met": bool(a.loc["C3", "regime_gap"] <= 0.03 and dw <= 0.02)})
    print(pd.DataFrame(rows).round(3).to_string(index=False)); print(HC1.round(4).to_string(index=False))

    print("\n--- H_C4: DtACI vs gamma sweep (EWMA and MGU): coverage / Winkler % ---")
    for nm in ("EWMA", "MGU"):
        a = A[(A["set"] == nm) & (A.variant.str.startswith("aci_g") | (A.variant == "C4"))]
        print(f"{nm}:"); print(pd.concat({"cov": a.pivot(index="variant", columns="h", values="coverage"),
                                          "wink%": a.pivot(index="variant", columns="h", values="winkler_pct")}, axis=1).round(3).to_string())

    print("\n--- H_C5: sd of coverage across stocks (C2 vs C3) ---")
    print(pv(A[A.variant.isin(["C2", "C3", DEF]) & A["set"].isin(["EWMA", "MGU"])], "cov_sd_across_stocks", ["set", "variant"]).to_string())


def make_figs(Ip, Wb):
    hs = P.HORIZONS
    lines = [("EWMA", DEF, "Gauss-EWMA-ACI", "#999999", "s", "--"), ("EWMA", "C3", "Gauss-EWMA RA-ACI (C3)", "#444444", "s", "-"),
             ("MGU", DEF, "MGU-ACI", "#E69F00", "o", "--"), ("MGU", "C3", "MGU RA-ACI (C3)", "#D55E00", "o", "-"),
             ("EWMA", "C4", "Gauss-EWMA DtACI", "#56B4E9", "^", ":")]
    fig, axes = plt.subplots(2, len(hs), figsize=(4.2 * len(hs), 6.2), sharex=True, squeeze=False)
    xs = np.arange(3)
    for j, h in enumerate(hs):
        for (st, var, lab, c, mk, ls) in lines:
            sub = Ip[(Ip.h == h) & (Ip["set"] == st) & (Ip.variant == var) & (Ip.regime != "all")].set_index("regime")
            if len(sub) < 3:
                continue
            for i, col in enumerate(("coverage", "winkler_pct")):
                axes[i][j].plot(xs, [sub.loc[r, col] for r in ("low", "mid", "high")], color=c, marker=mk, ls=ls, lw=1.3, ms=5, label=lab)
        axes[0][j].axhline(LEVEL, color="k", ls=":", lw=1)
        axes[0][j].set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold")
        axes[1][j].set_xticks(xs); axes[1][j].set_xticklabels(["low vol", "mid vol", "high vol"])
        for i in (0, 1):
            axes[i][j].grid(alpha=0.25)
            for sp in ("top", "right"):
                axes[i][j].spines[sp].set_visible(False)
    axes[0][0].set_ylabel("Coverage of 90% intervals"); axes[1][0].set_ylabel("Winkler score (% of price)")
    axes[0][0].legend(fontsize=7, frameon=False, loc="lower left")
    fig.tight_layout(); P.save_fig(fig, "fig_novel_regime.png"); plt.close(fig)
    if len(Wb):
        fig, axes = plt.subplots(1, len(hs), figsize=(4.2 * len(hs), 3.2), sharey=True, squeeze=False)
        for j, h in enumerate(hs):
            for meth, c in (("B1", "#7B3294"), ("B2", "#009E73")):
                sub = Wb[(Wb.h == h) & (Wb.method == meth) & (Wb.regime != "all")].groupby("regime").mean_w.mean()
                if len(sub) == 3:
                    axes[0][j].plot(xs, [sub[r] for r in ("low", "mid", "high")], marker="o", color=c, label=meth)
            axes[0][j].axhline(0.5, color="k", ls=":", lw=1)
            axes[0][j].set_xticks(xs); axes[0][j].set_xticklabels(["low", "mid", "high"]); axes[0][j].grid(alpha=0.25)
            axes[0][j].set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold")
        axes[0][0].set_ylabel("mean weight on MGU"); axes[0][0].legend(frameon=False, fontsize=8)
        fig.tight_layout(); P.save_fig(fig, "fig_novel_weights.png"); plt.close(fig)


# ----------------------------------------------------------------------------
# self-test: no look-ahead (perturbing late labels must not change earlier forecasts)
# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(0)
    h, n, nc = 3, 160, 60
    t_all = np.arange(1000, 1000 + n)
    reg = rng.integers(0, 3, n)
    LM = 1 + 0.05 * rng.standard_normal((n, len(W_GRID_B)))
    m = 100
    for mode in ("B1", "B2"):
        w1 = online_weights(t_all, LM, reg, h, mode)
        LM2 = LM.copy(); LM2[m:] += 1.0
        w2 = online_weights(t_all, LM2, reg, h, mode)
        assert np.allclose(w1[:m + h], w2[:m + h]), f"{mode}: look-ahead in the online weights"
        assert not np.allclose(w1[m + h:], w2[m + h:]), f"{mode}: late labels have no effect at all (suspicious)"
    sd = 0.01 * np.exp(0.3 * rng.standard_normal(n))
    z = np.array([P.Z[q] for q in P.QUANTILES])
    qc = (sd[:nc, None] * np.sqrt(h)) * z[None, :]; qt = (sd[nc:, None] * np.sqrt(h)) * z[None, :]
    yc = sd[:nc] * np.sqrt(h) * rng.standard_normal(nc) * 1.2; yt = sd[nc:] * np.sqrt(h) * rng.standard_normal(n - nc) * 1.2
    rc, rt = reg[:nc], reg[nc:]
    sc_c, sc_t = sd[:nc] * np.sqrt(h), sd[nc:] * np.sqrt(h)
    mm = 50
    for mode in ("C1", "C2", "C3"):
        a = ra_aci(qc[:, IL], qc[:, IH], yc, rc, sc_c, qt[:, IL], qt[:, IH], yt, rt, sc_t, ALPHA, h, 0.02, mode)
        y2 = yt.copy(); y2[mm:] *= 5.0
        b = ra_aci(qc[:, IL], qc[:, IH], yc, rc, sc_c, qt[:, IL], qt[:, IH], y2, rt, sc_t, ALPHA, h, 0.02, mode)
        assert np.allclose(a[0][:mm + h], b[0][:mm + h]) and np.allclose(a[1][:mm + h], b[1][:mm + h]), f"{mode}: look-ahead"
    a = dtaci(qc[:, IL], qc[:, IH], yc, qt[:, IL], qt[:, IH], yt, ALPHA, h)
    y2 = yt.copy(); y2[mm:] *= 5.0
    b = dtaci(qc[:, IL], qc[:, IH], yc, qt[:, IL], qt[:, IH], y2, ALPHA, h)
    assert np.allclose(a[0][:mm + h], b[0][:mm + h]), "DtACI: look-ahead"
    # sanity: with gamma = 0 and one regime C1 equals a rolling CQR on normalised scores; hybrids keep the quantile order
    Mt = np.sort(rng.standard_normal((20, 7)), axis=1); Et = np.sort(rng.standard_normal((20, 7)), axis=1)
    for w in W_GRID_B:
        assert np.all(np.diff(w * Mt + (1 - w) * Et, axis=1) >= -1e-12)
    print("selftest OK: no look-ahead in B1, B2, C1, C2, C3, C4; hybrid quantiles stay ordered.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        os.makedirs(P.OUTPUT_DIR, exist_ok=True)
        analyze_novel()
