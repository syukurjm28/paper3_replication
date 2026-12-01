"""
bbca_prob_baselines.py  -  Experiments #1 (strong classical baselines + combination controls) and #2 (exogenous regimes)
(cache only, NO re-training) for "From Point Forecasts to Trading Value: Probabilistic MGU ..."
=====================================================================================================================
Put this file in the SAME folder as bbca_prob_trading.py, bbca_prob_extra.py and bbca_prob_novel.py and run

    python bbca_prob_baselines.py               # full analysis (several minutes of CPU, no TensorFlow)
    python bbca_prob_baselines.py --selftest    # causality / correctness unit tests (seconds, no cache needed)
    python bbca_prob_baselines.py --index data_multi/^JKSE.csv   # use the IHSG index (columns Date, Close) as market regime

Needs only numpy / pandas / scipy (the GARCH models are fitted here with scipy, the `arch` package is NOT required;
`pip install arch` is only used, if present, for the optional Model Confidence Set).

EXPERIMENT #1 - is the neural component worth more than a second classical model?
   New classical forecasters (all zero-mean, quantiles of the h-day log-return, ex-ante at origin t):
     GT   GARCH(1,1) with Student-t innovations      GJ   GJR-GARCH(1,1)-t (leverage)
     FHS  filtered historical simulation: matured h-day returns standardised by the EWMA scale, trailing 500 origins
     EM   EWMA mix: average variance of lambda = 0.94 and 0.99        EL   EWMA shrunk 50/50 to the trailing 250-day variance
   GARCH parameters are re-estimated every REFIT = 60 days on returns up to the refit date (no look-ahead); the h-day
   variance is the sum of the forecast variance path, and the t quantile uses nu_h = 4 + h (nu - 4) (excess kurtosis / h).
   50/50 combinations (same rule as the paper's MGU+EWMA):
     MGU+EWMA, EWMA+GT, EWMA+GJ, EWMA+HistSim, EWMA+FHS, MGU+GT, MGU+GJ
   Primary hypothesis (to be written down BEFORE reading the output)
     H_1 : MGU+EWMA has a lower pooled pinball loss than the best-prepared classical combination EWMA+GJ
           (pooled Diebold-Mariano, h in {1,3,7}).  If it does not, the "complementary neural information" claim is not
           specific to the neural model.

EXPERIMENT #2 - are the regime results an artefact of defining the regime with EWMA volatility?
   Three regime definitions (terciles of the rank within the trailing 250 days, ex-ante, as in E1):
     ewma  EWMA volatility of the stock (the definition used in the paper)
     mkt   EWMA volatility of the market return (equal-weight average of the stocks, or the IHSG if --index is given)
     rv    20-day realised volatility of the stock
   Every set is evaluated by all three definitions.  The conformal variants C2 (Mondrian) and C3 (regime-aware) are
   calibrated with the regime 'ewma' or 'mkt' (variants C2@ewma, C3@ewma, C2@mkt, C3@mkt) and ALL are evaluated under
   all three definitions, so "calibrate by ewma, evaluate by mkt" is a test that does not use the calibration partition.
   Primary hypotheses
     H_2 : under 'mkt' regimes, MGU+EWMA has a lower pinball loss than EWMA in the high-volatility regime (ratio < 1;
           one-sided Wilcoxon across stocks, h in {1,3,7})
     H_3 : C3@ewma reduces the 'mkt'-regime coverage gap relative to ACI, for Gauss-EWMA and for MGU
           (one-sided Wilcoxon across stocks, h in {1,3,7}, 6 tests)
   Holm correction over the 12 p-values of H_1, H_2, H_3.  Everything else is exploratory.

Outputs (results_prob/): base_pinball_by_stock.csv, base_pinball_pooled.csv, base_dm_pooled.csv, base_dm_by_stock.csv,
base_intervals_by_stock.csv, base_intervals_pooled.csv, base_dq_by_stock.csv, base_hypotheses.csv, base_garch_params.csv,
base_mcs.csv, fig_base_regime.png
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, optimize, signal
from scipy.special import gammaln

import bbca_prob_trading as P
import bbca_prob_extra as X
import bbca_prob_novel as N

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
IL, IH, ALPHA, LEVEL = X.IL, X.IH, X.ALPHA, X.LEVEL
DEF = X.DEF
REFIT = 60                       # GARCH re-estimation interval (days)
FIRST_FIT = 200                  # first origin with a GARCH forecast (calibration origins start before MIN_TRAIN)
EWMA_SLOW = 0.99
LR_WIN, LR_W = 250, 0.5          # EL: trailing window and weight of the long-run variance
FHS_WIN = 500
RV_WIN = 20
REG_WIN = X.REG_WIN
REGDEFS = ("ewma", "mkt", "rv")
RNAME = {0: "low", 1: "mid", 2: "high"}
OUT = lambda f: os.path.join(P.OUTPUT_DIR, f)

BASE_SETS = ["EWMA", "MGU", "HistSim", "GT", "GJ", "FHS", "EM", "EL"]
COMBOS = {"MGU+EWMA": ("MGU", "EWMA"), "EWMA+GT": ("EWMA", "GT"), "EWMA+GJ": ("EWMA", "GJ"), "EWMA+HistSim": ("EWMA", "HistSim"),
          "EWMA+FHS": ("EWMA", "FHS"), "MGU+GT": ("MGU", "GT"), "MGU+GJ": ("MGU", "GJ")}
ALL_SETS = BASE_SETS + list(COMBOS)
C_SETS = ("EWMA", "MGU", "MGU+EWMA", "GJ", "EWMA+GJ")          # sets that receive C2 / C3
CAL_DEFS = ("ewma", "mkt")                                     # regime used to calibrate C2 / C3
DM_PAIRS = [("GT", "EWMA"), ("GJ", "EWMA"), ("FHS", "EWMA"), ("EM", "EWMA"), ("EL", "EWMA"), ("MGU", "EWMA"), ("MGU+EWMA", "EWMA"),
            ("EWMA+GT", "EWMA"), ("EWMA+GJ", "EWMA"), ("EWMA+HistSim", "EWMA"), ("EWMA+FHS", "EWMA"),
            ("MGU+EWMA", "EWMA+GT"), ("MGU+EWMA", "EWMA+GJ"), ("MGU+EWMA", "EWMA+HistSim"), ("MGU+EWMA", "EWMA+FHS"),
            ("MGU+EWMA", "GJ"), ("MGU+GJ", "GJ"), ("MGU+GT", "GT"), ("MGU+GJ", "EWMA+GJ")]
PRIMARY_PAIR = ("MGU+EWMA", "EWMA+GJ")
KEY_PAIRS = [("MGU+EWMA", "EWMA"), ("EWMA+GJ", "EWMA"), ("MGU+EWMA", "EWMA+GJ"), ("GJ", "EWMA")]
MIN_STOCKS_POOL = 3
Z = np.array([P.Z[q] for q in P.QUANTILES])
QS = np.array(P.QUANTILES)


# ----------------------------------------------------------------------------
# GARCH(1,1)-t / GJR-GARCH(1,1)-t with scipy (variance recursion by linear filtering)
# ----------------------------------------------------------------------------
def garch_filter(rp, th, s2_init):
    """y[t] = sigma^2_{t+1|t} for t = 0..len(rp)-1 (rp in percent).  th = (omega, alpha, beta, gamma, nu)."""
    om, al, be, ga, _ = th
    x = om + (al + ga * (rp < 0)) * rp ** 2
    y, _ = signal.lfilter([1.0], [1.0, -be], x, zi=np.array([be * s2_init]))
    return y


def _nll(th, rp, s2_init, gjr):
    om, al, be, ga, nu = th
    if not gjr:
        th = (om, al, be, 0.0, nu)
        ga = 0.0
    if al + be + ga / 2 >= 0.9995:
        return 1e12
    y = garch_filter(rp, th, s2_init)
    v = np.r_[s2_init, y[:-1]]
    v = np.maximum(v, 1e-10)
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2)) - 0.5 * np.log(v)
          - (nu + 1) / 2 * np.log1p(rp ** 2 / ((nu - 2) * v)))
    return -float(ll.mean())


def fit_garch(rp, gjr, prev=None):
    """MLE on percent returns rp.  Returns (theta, ok)."""
    s2_init = float(np.var(rp[:60])) if len(rp) >= 60 else float(np.var(rp))
    v = float(np.var(rp))
    th0 = np.array(prev, float) if prev is not None else np.array([v * 0.05, 0.08, 0.88, 0.04 if gjr else 0.0, 8.0])
    bounds = [(1e-8, None), (1e-6, 0.4), (1e-6, 0.999), (0.0, 0.5) if gjr else (0.0, 1e-12), (4.5, 80.0)]
    try:
        res = optimize.minimize(_nll, th0, args=(rp, s2_init, gjr), method="L-BFGS-B", bounds=bounds,
                                options={"maxiter": 200, "ftol": 1e-9})
        if np.isfinite(res.fun) and res.fun < 1e11:
            return res.x, True
    except Exception:
        pass
    return th0, False


def garch_path(r1, gjr, first=FIRST_FIT, refit=REFIT):
    """Ex-ante GARCH state for every origin t >= first (arrays aligned with the price index):
    s2 = sigma^2_{t+1|t} (daily, return units), phi = persistence, s2u = unconditional variance, nu.
    The parameters used at origin t were estimated on returns up to the refit date e <= t only."""
    n = len(r1)
    rp = 100.0 * np.asarray(r1, float).copy()
    rp[0] = 0.0
    s2, phi, s2u, nu = (np.full(n, np.nan) for _ in range(4))
    prev, nfail, params = None, 0, []
    for e in range(first, n, refit):
        e2 = min(e + refit, n)
        th, ok = fit_garch(rp[1:e + 1], gjr, prev)
        nfail += (not ok)
        prev = th
        s2_init = float(np.var(rp[1:61]))
        y = garch_filter(rp[1:e2], th, s2_init)               # y[j] -> origin t = j + 1
        s2[e:e2] = y[e - 1:e2 - 1] * 1e-4
        ph = th[1] + th[2] + (th[3] / 2 if gjr else 0.0)
        phi[e:e2] = ph
        s2u[e:e2] = th[0] * 1e-4 / max(1.0 - ph, 1e-4)
        nu[e:e2] = th[4]
        params.append({"epoch": e, "omega": th[0], "alpha": th[1], "beta": th[2], "gamma": th[3] if gjr else 0.0, "nu": th[4],
                       "persistence": ph, "ok": ok})
    return {"s2": s2, "phi": phi, "s2u": s2u, "nu": nu, "params": params, "nfail": nfail}


def garch_quantiles(G, t, h):
    """h-day quantiles (n x K) at origins t from a garch_path state."""
    s2, phi, s2u, nu = G["s2"][t], G["phi"][t], G["s2u"][t], G["nu"][t]
    if np.any(np.isnan(s2)):
        raise ValueError("GARCH forecast requested before the first fit date (increase FIRST_FIT margin)")
    Vh = h * s2u + (s2 - s2u) * (1.0 - phi ** h) / (1.0 - phi)
    Vh = np.maximum(Vh, 1e-12)
    nuh = 4.0 + h * (nu - 4.0)
    tq = stats.t.ppf(QS[None, :], nuh[:, None])
    return np.sqrt(Vh)[:, None] * tq / np.sqrt(nuh / (nuh - 2.0))[:, None]


# ----------------------------------------------------------------------------
# other classical forecasters
# ----------------------------------------------------------------------------
def classical_features(prices):
    logp = np.log(prices)
    r1 = np.r_[0.0, np.diff(logp)]
    n = len(r1)
    sd94 = P.ewma_sigma(r1)
    sd99 = P.ewma_sigma(r1, lam=EWMA_SLOW)
    em = np.sqrt(0.5 * sd94 ** 2 + 0.5 * sd99 ** 2)
    r2 = r1 ** 2
    cs = np.cumsum(r2)
    lr = np.empty(n)
    for i in range(n):
        lo = max(1, i - LR_WIN + 1)
        lr[i] = (cs[i] - cs[lo - 1]) / max(i - lo + 1, 1) if i >= 60 else np.nan
    el = np.sqrt(LR_W * np.where(np.isnan(lr), sd94 ** 2, lr) + (1 - LR_W) * sd94 ** 2)
    rv = np.full(n, np.nan)
    for i in range(RV_WIN, n):
        rv[i] = np.sqrt(np.mean(r2[i - RV_WIN + 1:i + 1]))
    return {"r1": r1, "sd94": sd94, "em": em, "el": el, "rv": rv, "GT": garch_path(r1, False), "GJ": garch_path(r1, True)}


def classical_quantiles(F, prices, h, t):
    """EM, EL, GT, GJ, FHS quantiles at origins t (ex-ante; FHS uses only matured labels)."""
    logp = np.log(prices)
    rh = np.full(len(prices), np.nan)
    rh[:len(prices) - h] = logp[h:] - logp[:-h]
    sd = F["sd94"]
    sh = np.sqrt(h)
    out = {"EM": (F["em"][t] * sh)[:, None] * Z[None, :], "EL": (F["el"][t] * sh)[:, None] * Z[None, :],
           "GT": garch_quantiles(F["GT"], t, h), "GJ": garch_quantiles(F["GJ"], t, h)}
    zh = rh / (np.maximum(sd, 1e-12) * sh)
    fh = np.empty((len(t), len(QS)))
    for i, ti in enumerate(t):
        w = zh[max(1, ti - h - FHS_WIN + 1): ti - h + 1]
        fh[i] = np.quantile(w, QS) * sd[ti] * sh
    out["FHS"] = fh
    return out


# ----------------------------------------------------------------------------
# regimes
# ----------------------------------------------------------------------------
def rank_of(vol, win=REG_WIN):
    n = len(vol)
    rk = np.full(n, 0.5)
    for i in range(60, n):
        seg = vol[max(0, i - win):i + 1]
        seg_ok = seg[~np.isnan(seg)]
        if len(seg_ok) and not np.isnan(vol[i]):
            rk[i] = np.mean(seg_ok <= vol[i])
    return rk


def to_regime(rank):
    return np.where(rank < 1 / 3, 0, np.where(rank > 2 / 3, 2, 1))


def read_index(path):
    raw = pd.read_csv(path, sep=None, engine="python", usecols=["Date", "Close"])
    dayfirst = not str(raw["Date"].iloc[0])[:4].isdigit()
    s = pd.Series(pd.to_numeric(raw["Close"], errors="coerce").values,
                  index=pd.to_datetime(raw["Date"], dayfirst=dayfirst, errors="coerce"))
    s = s[~s.index.isna()].sort_index()
    return s[~s.index.duplicated(keep="last")].dropna()


def market_vol(frames, index_path=None):
    """EWMA volatility of the market return by date: IHSG if given, otherwise the equal-weight mean of the stocks' log-returns."""
    if index_path and os.path.exists(index_path):
        s = read_index(index_path)
        r = np.log(s).diff()
        src = f"index file {index_path}"
    else:
        cols = {tk: pd.Series(df["Close"].values, index=pd.to_datetime(df["Date"]).values) for tk, df in frames.items()}
        R = pd.concat({k: np.log(v).diff() for k, v in cols.items()}, axis=1)
        r = R.mean(axis=1).where(R.notna().sum(axis=1) >= MIN_STOCKS_POOL)
        src = "equal-weight average of the stocks"
    r = r.fillna(0.0)
    vol = pd.Series(P.ewma_sigma(r.values.astype(float)), index=r.index)
    print(f"  market regime based on: {src}")
    return vol


# ----------------------------------------------------------------------------
# group builder
# ----------------------------------------------------------------------------
def intervals_for_set(name, qt, qc, yc, y, labs_c, labs_t, sc_c, sc_t, h):
    lo_t, hi_t, lo_c, hi_c = qt[:, IL], qt[:, IH], qc[:, IL], qc[:, IH]
    out = {"raw": (lo_t, hi_t), "static": P.cqr_static(lo_c, hi_c, yc, lo_t, hi_t, ALPHA),
           DEF: X.aci_var(lo_c, hi_c, yc, lo_t, hi_t, y, ALPHA, h, P.ACI_GAMMA)}
    if name in C_SETS:
        for cd in CAL_DEFS:
            for m in ("C2", "C3"):
                out[f"{m}@{cd}"] = N.ra_aci(lo_c, hi_c, yc, labs_c[cd], sc_c, lo_t, hi_t, y, labs_t[cd], sc_t, ALPHA, h, P.ACI_GAMMA, m)
    return out


def group_base(tk, h, prices, F, lab, rk):
    """Concatenated test blocks of one stock/horizon.  lab[def] / rk[def]: regime labels / ranks aligned with the price index."""
    bl = P.blocks(len(prices), h)
    T, Y = [], []
    Q, I = {}, {}
    put = lambda d, k, v: d.setdefault(k, []).append(v)
    for k, (t0, t1) in enumerate(bl):
        if t0 < P.MIN_TRAIN:
            continue
        files = {m: P.cache_path(tk, h, k, m) for m in P.MODELS}
        if not all(os.path.exists(f) for f in files.values()):
            continue
        d = {m: np.load(files[m]) for m in P.MODELS}
        t_test, y = d["MGU"]["t_test"], d["MGU"]["y_test"]
        if any(len(d[m]["t_test"]) != len(t_test) or not np.array_equal(d[m]["t_test"], t_test) for m in P.MODELS):
            print(f"  {tk} h={h} block {k}: test origins differ between models -> skipped")
            continue
        t_cal, y_cal = d["MGU"]["t_cal"], d["MGU"]["y_cal"]
        bq_t, _ = P.baseline_quantiles(prices, h, t0, t_test)
        bq_c, _ = P.baseline_quantiles(prices, h, t0, t_cal)
        cl_t = classical_quantiles(F, prices, h, t_test)
        cl_c = classical_quantiles(F, prices, h, t_cal)
        base_t = {"EWMA": bq_t["Gauss-EWMA"], "HistSim": bq_t["HistSim"], "MGU": d["MGU"]["q_test"], **cl_t}
        base_c = {"EWMA": bq_c["Gauss-EWMA"], "HistSim": bq_c["HistSim"], "MGU": d["MGU"]["q_cal"], **cl_c}
        sets = {s: (base_t[s], base_c[s]) for s in BASE_SETS}
        for nm, (a, b) in COMBOS.items():
            sets[nm] = (0.5 * base_t[a] + 0.5 * base_t[b], 0.5 * base_c[a] + 0.5 * base_c[b])
        sc_t, sc_c = F["sd94"][t_test] * np.sqrt(h), F["sd94"][t_cal] * np.sqrt(h)
        labs_t = {c: lab[c][t_test] for c in REGDEFS}
        labs_c = {c: lab[c][t_cal] for c in REGDEFS}
        T.append(t_test); Y.append(y)
        for nm, (qt, qc) in sets.items():
            put(Q, nm, qt)
            for var, (lo, hi) in intervals_for_set(nm, qt, qc, y_cal, y, labs_c, labs_t, sc_c, sc_t, h).items():
                put(I, (nm, var), (lo, hi))
    if not T:
        return None
    t = np.concatenate(T)
    if not np.all(np.diff(t) == 1):
        print(f"  {tk} h={h}: test origins not contiguous -> skipped")
        return None
    cat = lambda L: np.concatenate(L, axis=0)
    return {"t": t, "y": cat(Y), "reg": {c: lab[c][t] for c in REGDEFS}, "rk": {c: rk[c][t] for c in REGDEFS},
            "Q": {k: cat(v) for k, v in Q.items()},
            "I": {k: (np.concatenate([a for a, b in v]), np.concatenate([b for a, b in v])) for k, v in I.items()}}


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def masks_of(reg):
    out = {"all": np.ones(len(reg), bool)}
    for r in (0, 1, 2):
        out[RNAME[r]] = reg == r
    return out


def analyze():
    frames = {}
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is not None:
            frames[tk] = df
    if not frames:
        print("No data found.")
        return
    idx_path = None
    for a, v in zip(sys.argv, sys.argv[1:]):
        if a == "--index":
            idx_path = v
    mv = market_vol(frames, idx_path)
    rows_i, rows_p, rows_dq, rows_gp = [], [], [], []
    series = {}
    for tk, df in frames.items():
        prices = df["Close"].values.astype(float)
        dates = pd.to_datetime(df["Date"]).values
        F = classical_features(prices)
        for kind in ("GT", "GJ"):
            for pr in F[kind]["params"]:
                rows_gp.append({"ticker": tk, "model": kind, **pr})
            if F[kind]["nfail"]:
                print(f"  {tk} {kind}: {F[kind]['nfail']} GARCH fits did not converge (previous parameters kept)")
        mkt_vol_aligned = mv.reindex(pd.DatetimeIndex(dates), method="ffill").values
        rk = {"ewma": rank_of(F["sd94"]), "mkt": rank_of(mkt_vol_aligned), "rv": rank_of(F["rv"])}
        lab = {c: to_regime(rk[c]) for c in REGDEFS}
        for h in P.HORIZONS:
            G = group_base(tk, h, prices, F, lab, rk)
            if G is None:
                continue
            t, y = G["t"], G["y"]
            L = {nm: P.pinball_loss(y, q) for nm, q in G["Q"].items()}
            tail = {nm: np.maximum(QS[[0, -1]][None, :] * (y[:, None] - q[:, [0, -1]]),
                                   (QS[[0, -1]][None, :] - 1) * (y[:, None] - q[:, [0, -1]])).mean(axis=1) for nm, q in G["Q"].items()}
            for nm in L:
                series.setdefault((h, nm), {})[tk] = pd.Series(L[nm], index=dates[t])
            for cd in REGDEFS:
                for rname, mk in masks_of(G["reg"][cd]).items():
                    if mk.sum() < 20:
                        continue
                    for nm in L:
                        rows_p.append({"ticker": tk, "h": h, "regdef": cd, "regime": rname, "set": nm, "n": int(mk.sum()),
                                       "rel_to_ewma": float(L[nm][mk].mean() / L["EWMA"][mk].mean()),
                                       "rel_tail_to_ewma": float(tail[nm][mk].mean() / tail["EWMA"][mk].mean())})
            ex = np.column_stack([(G["reg"]["mkt"] == 1).astype(float), (G["reg"]["mkt"] == 2).astype(float), G["rk"]["mkt"]])
            for (nm, var), (lo, hi) in G["I"].items():
                hit = ((y < lo) | (y > hi)).astype(float)
                rows_dq.append({"ticker": tk, "h": h, "set": nm, "variant": var, "dq_p_mkt": N.dq_test(hit, ex, ALPHA, h)})
                for cd in REGDEFS:
                    for rname, mk in masks_of(G["reg"][cd]).items():
                        if mk.sum() < 20:
                            continue
                        s = P.interval_stats(y[mk], lo[mk], hi[mk], ALPHA)
                        rows_i.append({"ticker": tk, "h": h, "regdef": cd, "regime": rname, "set": nm, "variant": var, "n": int(mk.sum()), **s})
            print(f"  {tk} h={h}: done")
    Pb, Ib, DQ, GP = map(pd.DataFrame, (rows_p, rows_i, rows_dq, rows_gp))
    if Pb.empty:
        print("No cached forecasts found (run bbca_prob_trading.py first).")
        return
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    Pb.to_csv(OUT("base_pinball_by_stock.csv"), index=False)
    Ib.to_csv(OUT("base_intervals_by_stock.csv"), index=False)
    DQ.to_csv(OUT("base_dq_by_stock.csv"), index=False)
    GP.to_csv(OUT("base_garch_params.csv"), index=False)
    Pp = Pb.groupby(["h", "regdef", "regime", "set"]).agg(rel_to_ewma=("rel_to_ewma", "mean"), rel_tail_to_ewma=("rel_tail_to_ewma", "mean"),
                                                         n_stocks=("ticker", "nunique")).reset_index()
    Pp.to_csv(OUT("base_pinball_pooled.csv"), index=False)

    # regime gap per stock (max - min coverage over low/mid/high) for every (regdef, set, variant)
    gap = Ib[Ib.regime != "all"].pivot_table(index=["ticker", "h", "regdef", "set", "variant"], columns="regime", values="coverage").dropna()
    gap["gap"] = gap[["low", "mid", "high"]].max(axis=1) - gap[["low", "mid", "high"]].min(axis=1)
    gap = gap.reset_index()
    Ip = Ib.groupby(["h", "regdef", "regime", "set", "variant"]).agg(
        coverage=("coverage", "mean"), width_pct=("width_pct", "mean"), winkler_pct=("winkler_pct", "mean"),
        kupiec_reject_share=("kupiec_p", lambda s: float((s < 0.05).mean())), n_stocks=("ticker", "nunique")).reset_index()
    gp = gap.groupby(["h", "regdef", "set", "variant"])["gap"].mean().rename("regime_gap").reset_index()
    Ip = Ip.merge(gp.assign(regime="all"), on=["h", "regdef", "regime", "set", "variant"], how="left")
    dqs = DQ.groupby(["h", "set", "variant"])["dq_p_mkt"].apply(lambda s: float((s.dropna() < 0.05).mean())).rename("dq_reject_share_mkt").reset_index()
    Ip = Ip.merge(dqs.assign(regime="all", regdef="mkt"), on=["h", "set", "variant", "regime", "regdef"], how="left")
    Ip.to_csv(OUT("base_intervals_pooled.csv"), index=False)

    D, S, MC = dm_tables(series)
    D.to_csv(OUT("base_dm_pooled.csv"), index=False)
    S.to_csv(OUT("base_dm_by_stock.csv"), index=False)
    MC.to_csv(OUT("base_mcs.csv"), index=False)
    H = hypotheses(D, Pb, gap)
    H.to_csv(OUT("base_hypotheses.csv"), index=False)
    report(Pp, Ip, D, S, MC, H, GP)
    make_fig(Pp)
    print(f"\nBaseline / exogenous-regime tables and figure saved in {P.OUTPUT_DIR}/")


def dm_tables(series):
    rows, srows, mcs = [], [], []
    for h in P.HORIZONS:
        pooled = {}
        for (hh, nm), dct in series.items():
            if hh == h:
                df = pd.concat(dct, axis=1)
                pooled[nm] = df.mean(axis=1)[df.notna().sum(axis=1) >= MIN_STOCKS_POOL]
        for a, b in DM_PAIRS:
            if a in pooled and b in pooled:
                d = pd.concat([pooled[a], pooled[b]], axis=1).dropna()
                if len(d) >= 100:
                    stat, p = P.dm_loss((d.iloc[:, 0] - d.iloc[:, 1]).values, h)
                    rows.append({"h": h, "model": a, "benchmark": b, "n_days": len(d), "rel_pinball": float(d.iloc[:, 0].mean() / d.iloc[:, 1].mean()),
                                 "dm_stat": stat, "p": p, "is_primary": (a, b) == PRIMARY_PAIR})
        for a, b in KEY_PAIRS:                                         # per-stock tests: number of stocks better / worse
            better = worse = n = 0
            for tk in series.get((h, a), {}):
                if tk in series.get((h, b), {}):
                    d = pd.concat([series[(h, a)][tk], series[(h, b)][tk]], axis=1).dropna()
                    stat, p = P.dm_loss((d.iloc[:, 0] - d.iloc[:, 1]).values, h)
                    n += 1
                    if p < 0.05:
                        better += stat < 0
                        worse += stat > 0
            srows.append({"h": h, "model": a, "benchmark": b, "n_stocks": n, "n_better": int(better), "n_worse": int(worse)})
        try:
            from arch.bootstrap import MCS
            keep = [k for k in ("EWMA", "MGU", "GJ", "MGU+EWMA", "EWMA+GJ", "EWMA+FHS") if k in pooled]
            Ld = pd.concat({k: pooled[k] for k in keep}, axis=1).dropna()
            res = MCS(Ld * 1e4, size=0.10, method="R", reps=1000, block_size=10)
            res.compute()
            inc = set(res.included)
            for k in Ld.columns:
                mcs.append({"h": h, "model": k, "in_mcs10": k in inc, "mcs_pvalue": float(res.pvalues.loc[k, "Pvalue"])})
        except Exception as ex:
            mcs.append({"h": h, "model": "(MCS not run)", "in_mcs10": np.nan, "mcs_pvalue": np.nan, "note": str(ex)[:80]})
    return pd.DataFrame(rows), pd.DataFrame(srows), pd.DataFrame(mcs)


def hypotheses(D, Pb, gap):
    """H_1 (3 p), H_2 (3 p), H_3 (6 p): one-sided p-values, Holm over the 12."""
    recs = []
    for h in P.HORIZONS:
        r = D[(D.h == h) & (D.model == PRIMARY_PAIR[0]) & (D.benchmark == PRIMARY_PAIR[1])]
        if len(r):
            r = r.iloc[0]
            p1 = r.p / 2 if r.dm_stat < 0 else 1 - r.p / 2           # one-sided: MGU+EWMA better
            recs.append({"hyp": "H_1", "h": h, "detail": "MGU+EWMA vs EWMA+GJ (pooled DM, one-sided)", "estimate": r.rel_pinball, "p": p1})
    for h in P.HORIZONS:
        x = Pb[(Pb.h == h) & (Pb.regdef == "mkt") & (Pb.regime == "high") & (Pb.set == "MGU+EWMA")].set_index("ticker")["rel_to_ewma"]
        if len(x) >= 6 and np.any(x != 1):
            recs.append({"hyp": "H_2", "h": h, "detail": "MGU+EWMA high-vol (mkt) pinball ratio < 1 (Wilcoxon)", "estimate": float(x.mean()),
                         "p": float(stats.wilcoxon(x - 1.0, alternative="less").pvalue)})
    for h in P.HORIZONS:
        for nm in ("EWMA", "MGU"):
            a = gap[(gap.h == h) & (gap.regdef == "mkt") & (gap.set == nm) & (gap.variant == DEF)].set_index("ticker")["gap"]
            b = gap[(gap.h == h) & (gap.regdef == "mkt") & (gap.set == nm) & (gap.variant == "C3@ewma")].set_index("ticker")["gap"]
            d = (a - b.reindex(a.index)).dropna()
            if len(d) >= 6 and np.any(d != 0):
                recs.append({"hyp": "H_3", "h": h, "detail": f"{nm}: gap(ACI) > gap(C3@ewma) evaluated by mkt (Wilcoxon)",
                             "estimate": float(a.mean() - b.mean()), "p": float(stats.wilcoxon(d, alternative="greater").pvalue)})
    H = pd.DataFrame(recs)
    if len(H):
        H["p_holm"] = P.holm(H["p"].values)
        H["supported_5pct"] = H["p_holm"] < 0.05
    return H


def report(Pp, Ip, D, S, MC, H, GP):
    pd.set_option("display.width", 230, "display.max_columns", 40, "display.max_rows", 400)
    print("\n=== GARCH diagnostics (mean over refits and stocks) ===")
    if len(GP):
        print(GP.groupby("model")[["alpha", "beta", "gamma", "nu", "persistence"]].mean().round(3).to_string())
        print("  converged fits:", GP.groupby("model")["ok"].mean().round(3).to_dict())
    print("\n=== #1  pooled pinball relative to Gauss-EWMA, ewma-regime 'all' (mean over stocks) ===")
    a = Pp[(Pp.regdef == "ewma") & (Pp.regime == "all")]
    print(pd.concat({"all7": a.pivot(index="set", columns="h", values="rel_to_ewma"),
                     "tail": a.pivot(index="set", columns="h", values="rel_tail_to_ewma")}, axis=1).reindex(ALL_SETS).round(4).to_string())
    print("\n=== #1  pooled Diebold-Mariano (stocks averaged per date): rel. pinball (p) ===")
    if len(D):
        print(D.assign(cell=D.apply(lambda r: f"{r.rel_pinball:.4f} (p={r.p:.3f})", axis=1)).pivot(index=["model", "benchmark"], columns="h", values="cell").to_string())
    print("\n--- per-stock DM (5%): number of stocks where the first model is better / worse ---")
    print(S.to_string(index=False))
    print("\n--- Model Confidence Set 10% (needs `pip install arch`) ---")
    print(MC.to_string(index=False))
    print("\n=== #2  pinball relative to Gauss-EWMA by regime, for each regime definition ===")
    for cd in REGDEFS:
        a = Pp[(Pp.regdef == cd) & (Pp.regime != "all") & Pp["set"].isin(["MGU", "MGU+EWMA", "GJ", "EWMA+GJ", "FHS", "EL"])]
        print(f"\nregime = {cd}")
        print(a.pivot_table(index="set", columns=["h", "regime"], values="rel_to_ewma").reindex(["MGU", "MGU+EWMA", "GJ", "EWMA+GJ", "FHS", "EL"])
              [[(h, r) for h in P.HORIZONS for r in ("low", "mid", "high")]].round(3).to_string())
    print("\n=== #2  regime gap of 90% coverage (max-min over low/mid/high), by EVALUATION regime definition ===")
    A = Ip[Ip.regime == "all"]
    for nm in ("EWMA", "MGU", "MGU+EWMA", "GJ", "EWMA+GJ"):
        a = A[(A["set"] == nm) & A.variant.isin(["raw", DEF, "C2@ewma", "C3@ewma", "C2@mkt", "C3@mkt"])]
        print(f"\n{nm}:")
        print(a.pivot_table(index="variant", columns=["regdef", "h"], values="regime_gap").reindex(["raw", DEF, "C2@ewma", "C3@ewma", "C2@mkt", "C3@mkt"])
              .round(3).to_string())
    print("\n--- Winkler % (all regimes) and DQ rejection share (market-regime regressors) ---")
    a = A[(A.regdef == "ewma") & A["set"].isin(["EWMA", "MGU", "GJ", "EWMA+GJ"]) & A.variant.isin([DEF, "C2@ewma", "C3@ewma", "C2@mkt", "C3@mkt"])]
    print(pd.concat({"wink%": a.pivot_table(index=["set", "variant"], columns="h", values="winkler_pct"),
                     "cov": a.pivot_table(index=["set", "variant"], columns="h", values="coverage")}, axis=1).round(3).to_string())
    d = Ip[(Ip.regdef == "mkt") & (Ip.regime == "all")]
    print(d[d.variant.isin([DEF, "C3@ewma", "C3@mkt"]) & d["set"].isin(["EWMA", "MGU"])].pivot_table(
        index=["set", "variant"], columns="h", values="dq_reject_share_mkt").round(2).to_string())
    print("\n=== Pre-specified hypotheses (Holm over the 12 one-sided p-values) ===")
    if len(H):
        print(H.round(4).to_string(index=False))
        for hyp in ("H_1", "H_2", "H_3"):
            s = H[H.hyp == hyp]
            print(f"  {hyp} supported in {int(s.supported_5pct.sum())} of {len(s)} tests after Holm")


def make_fig(Pp):
    sets = [("MGU", "#D55E00", "-"), ("MGU+EWMA", "#7B3294", "-"), ("GJ", "#0072B2", "--"), ("EWMA+GJ", "#009E73", "--")]
    fig, axes = plt.subplots(len(REGDEFS), len(P.HORIZONS), figsize=(4.2 * len(P.HORIZONS), 2.8 * len(REGDEFS)), sharex=True, squeeze=False)
    xs = np.arange(3)
    for i, cd in enumerate(REGDEFS):
        for j, h in enumerate(P.HORIZONS):
            for nm, c, ls in sets:
                s = Pp[(Pp.regdef == cd) & (Pp.h == h) & (Pp["set"] == nm) & (Pp.regime != "all")].set_index("regime")["rel_to_ewma"]
                if len(s) == 3:
                    axes[i][j].plot(xs, [s[r] for r in ("low", "mid", "high")], color=c, ls=ls, marker="o", ms=4, lw=1.3, label=nm)
            axes[i][j].axhline(1.0, color="k", ls=":", lw=1)
            axes[i][j].grid(alpha=0.25)
            axes[i][j].set_title(f"{h}-day, regime = {cd}", loc="left", fontsize=9, fontweight="bold")
            axes[i][j].set_xticks(xs)
            axes[i][j].set_xticklabels(["low", "mid", "high"])
    axes[0][0].set_ylabel("pinball loss / Gauss-EWMA")
    axes[0][0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    P.save_fig(fig, "fig_base_regime.png")
    plt.close(fig)


# ----------------------------------------------------------------------------
# self-test
# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(1)
    n = 1800
    # simulate a GJR-GARCH(1,1)-t (percent units)
    om, al, be, ga, nu = 0.02, 0.05, 0.90, 0.06, 7.0
    r = np.zeros(n)
    s2 = om / (1 - al - be - ga / 2)
    for t in range(n):
        e = rng.standard_t(nu) / np.sqrt(nu / (nu - 2))
        r[t] = np.sqrt(s2) * e
        s2 = om + (al + ga * (r[t] < 0)) * r[t] ** 2 + be * s2
    th, ok = fit_garch(r[:1500], True)
    assert ok and abs(th[1] + th[2] + th[3] / 2 - (al + be + ga / 2)) < 0.05, f"GJR persistence not recovered: {th}"
    assert 4.5 < th[4] < 15, f"nu not recovered: {th}"
    r1 = r / 100.0
    G = garch_path(r1, True, first=700, refit=100)
    # no look-ahead: changing returns from index m on must not change the state before m
    m = 1100
    r1b = r1.copy(); r1b[m:] *= 3.0
    Gb = garch_path(r1b, True, first=700, refit=100)
    assert np.allclose(G["s2"][700:m], Gb["s2"][700:m]) and np.allclose(G["phi"][700:m], Gb["phi"][700:m]), "GARCH look-ahead"
    assert not np.allclose(G["s2"][m + 5:m + 50], Gb["s2"][m + 5:m + 50]), "later returns have no effect (suspicious)"
    # quantiles: symmetric zero-mean, increasing, scale grows with h
    t = np.arange(800, 900)
    q1, q7 = garch_quantiles(G, t, 1), garch_quantiles(G, t, 7)
    assert np.all(np.diff(q1, axis=1) > 0) and np.all(np.diff(q7, axis=1) > 0), "quantiles not increasing"
    assert np.all(q7[:, -1] > q1[:, -1]), "h-day quantile not wider than 1-day"
    # rolling regime labels are ex-ante
    v = np.abs(rng.standard_normal(500)) + 0.1
    rk = rank_of(v); v2 = v.copy(); v2[300:] *= 10
    assert np.allclose(rk[:300], rank_of(v2)[:300]), "regime rank look-ahead"
    # FHS / EL / EM features do not use future returns
    px = np.exp(np.cumsum(r1))
    F = classical_features(px)
    px2 = px.copy(); px2[1300:] *= np.exp(np.cumsum(rng.standard_normal(len(px) - 1300) * 0.05))
    F2 = classical_features(px2)
    tt = np.arange(900, 1290)
    for h in (1, 3, 7):
        c1, c2 = classical_quantiles(F, px, h, tt), classical_quantiles(F2, px2, h, tt)
        for k in ("EM", "EL", "GT", "GJ"):
            assert np.allclose(c1[k], c2[k]), f"{k} h={h}: look-ahead"
        # FHS uses matured labels only: origins tt <= 1289 - h only see returns up to index 1289
        ok = tt <= 1299 - h
        assert np.allclose(c1["FHS"][ok], c2["FHS"][ok]), f"FHS h={h}: look-ahead"
    print("selftest OK: GJR fit recovers persistence and nu; no look-ahead in GARCH, EWMA-mix, EWMA-LR, FHS and regime ranks.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        os.makedirs(P.OUTPUT_DIR, exist_ok=True)
        analyze()
