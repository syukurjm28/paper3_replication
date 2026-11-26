"""
bbca_prob_var.py  -  Experiment #4: Value-at-Risk / Expected-Shortfall backtests on the cached forecasts (NO re-training)
=========================================================================================================================
Put this file in the folder of bbca_prob_trading.py, bbca_prob_extra.py, bbca_prob_novel.py and bbca_prob_baselines.py and run

    python bbca_prob_var.py                    # all sets of bbca_prob_baselines.py (EWMA, MGU, GT, GJ, FHS, ..., MGU+EWMA, ...)
    python bbca_prob_var.py --selftest         # unit tests (seconds, no cache needed)
    python bbca_prob_var.py --out results_prob_lq45 --index data_multi/^JKSE.csv

VaR_a is the a-quantile of the h-day log-return (a = 5% and 10%, taken from the cached quantile grid).  Two VaR variants per set:
    raw   the quantile itself;      aci   the lower bound of the 90% two-sided ACI interval (its 5% tail; ACI controls the
                                          two-sided miscoverage, so this is an approximation) - only for a = 5%.
Backtests per stock / horizon / set (h > 1: independence and DQ tests use every h-th origin so labels do not overlap; the
Kupiec test uses all origins, as in the paper, and is therefore optimistic for h > 1):
    hit rate, Kupiec unconditional coverage, Christoffersen independence and conditional coverage, Engle-Manganelli DQ
    (4 lagged hits + volatility rank), quantile (pinball) score at tau = a, FZ0 joint VaR-ES loss (Patton-Ziegel-Chen 2019),
    Acerbi-Szekely Z2 statistic of the ES forecast.
ES forecast: the cached grid only reaches the 5% quantile, so ES_a is the integral of the quantile function from 0 to a, with the
part below the lowest cached quantile extrapolated by a Gaussian tail fitted to the two lowest quantiles (an APPROXIMATION that
is the same for every set; it compares the scale information of the sets, not the tail shape).  For a genuine ES evaluation add
levels 0.01 and 0.025 to P.QUANTILES and re-run bbca_prob_trading.py (the code then integrates the finer grid automatically).

Outputs (results_prob/): var_by_stock.csv, var_pooled.csv (shares of stocks rejected, mean hit rate), var_by_year.csv (hit rate by
calendar year, pooled), var_by_regime.csv, var_dm.csv (pooled DM tests of QS and FZ0 differences vs EWMA), risk_series.csv
(pooled per-date losses, input of bbca_prob_mcs.py), fig_var_hits.png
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
import bbca_prob_baselines as B
import bbca_prob_novel as N

warnings.filterwarnings("ignore")
ALPHAS = (0.05, 0.10)
OUT = lambda f: os.path.join(P.OUTPUT_DIR, f)
MIN_STOCKS_POOL = 3
DM_VS = "EWMA"


# ----------------------------------------------------------------------------
# forecasts -> VaR, ES, losses, tests
# ----------------------------------------------------------------------------
def es_from_q(q, levels, alpha):
    """ES_alpha (mean of the quantile function over (0, alpha)) from a quantile grid (n x K, increasing) at `levels`."""
    levels = np.asarray(levels, float)
    u1, u2 = levels[0], levels[1]
    z1, z2 = stats.norm.ppf(u1), stats.norm.ppf(u2)
    sig = np.maximum((q[:, 1] - q[:, 0]) / (z2 - z1), 1e-12)
    m = q[:, 0] - sig * z1
    area = u1 * m - sig * stats.norm.pdf(z1)                    # integral of the Gaussian-tail quantile function over (0, u1)
    k = 0
    while k + 1 < len(levels) and levels[k + 1] <= alpha + 1e-12:
        area = area + 0.5 * (q[:, k] + q[:, k + 1]) * (levels[k + 1] - levels[k])
        k += 1
    if alpha > levels[k] + 1e-12 and k + 1 < len(levels):
        qa = q[:, k] + (q[:, k + 1] - q[:, k]) * (alpha - levels[k]) / (levels[k + 1] - levels[k])
        area = area + 0.5 * (q[:, k] + qa) * (alpha - levels[k])
    return area / alpha


def fz0(y, v, e, alpha):
    """Fissler-Ziegel FZ0 loss for left-tail VaR v and ES e (both < 0): lower is better (Patton, Ziegel & Chen 2019)."""
    e = np.minimum(e, -1e-8)
    hit = (y <= v).astype(float)
    return -(1.0 / (alpha * e)) * hit * (v - y) + v / e + np.log(-e) - 1.0


def qscore(y, v, alpha):
    d = y - v
    return np.maximum(alpha * d, (alpha - 1) * d)


def _xlogy(x, y):
    return np.where(x > 0, x * np.log(np.where(y > 0, y, 1.0)), 0.0)


def lr_uc(hit, alpha):
    n, x = len(hit), float(hit.sum())
    if n == 0:
        return np.nan
    ll1 = float(_xlogy(x, x / n) + _xlogy(n - x, 1 - x / n))
    ll0 = float(x * np.log(alpha) + (n - x) * np.log(1 - alpha))
    return max(-2 * (ll0 - ll1), 0.0)


def lr_ind(hit):
    s = hit.astype(int)
    a, b = s[:-1], s[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    if n00 + n01 == 0 or n10 + n11 == 0:
        return np.nan
    p01, p11, p = n01 / (n00 + n01), n11 / (n10 + n11), (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    ll1 = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    return float(max(-2 * (ll0 - ll1), 0.0))


def tests(y, v, e, alpha, h, ex):
    """All backtests of one VaR/ES forecast series."""
    hit = (y <= v).astype(float)
    sub = hit[::h]
    uc = lr_uc(hit, alpha)
    uc_s, ind = lr_uc(sub, alpha), lr_ind(sub)
    cc = uc_s + ind if np.isfinite(ind) else np.nan
    z = np.where(hit > 0, y / np.minimum(e, -1e-8) / alpha, 0.0) - 1.0       # Acerbi-Szekely Z2 contributions (mean 0 under H0)
    zs, zp = P.dm_loss(z, h) if np.std(z) > 0 else (np.nan, np.nan)
    return {"hit_rate": float(hit.mean()), "n": len(hit),
            "kupiec_p": float(1 - stats.chi2.cdf(uc, 1)),
            "christ_ind_p": float(1 - stats.chi2.cdf(ind, 1)) if np.isfinite(ind) else np.nan,
            "christ_cc_p": float(1 - stats.chi2.cdf(cc, 2)) if np.isfinite(cc) else np.nan,
            "dq_p": N.dq_test(hit, ex, alpha, h), "z2": float(z.mean()), "z2_p": zp}


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def risk_forecasts(G, nm, alpha):
    """Returns {variant: (v, e)} for set nm at tail level alpha."""
    q = G["Q"][nm]
    lv = np.array(P.QUANTILES)
    i = P.QUANTILES.index(alpha)
    v, e = q[:, i], es_from_q(q, lv, alpha)
    out = {"raw": (v, e)}
    if abs(alpha - 0.05) < 1e-9 and (nm, B.DEF) in G["I"]:
        v2 = G["I"][(nm, B.DEF)][0]
        out["aci"] = (v2, e + (v2 - v))
    return out


def analyze():
    frames = {}
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is not None:
            frames[tk] = df
    if not frames:
        print("No data found."); return
    idx_path = None
    for a, v in zip(sys.argv, sys.argv[1:]):
        if a == "--index":
            idx_path = v
    mv = B.market_vol(frames, idx_path)
    rows, rows_year, rows_reg = [], [], []
    series = {}                                          # (h, set, kind) -> {ticker: Series}
    for tk, df in frames.items():
        prices = df["Close"].values.astype(float)
        dates = pd.to_datetime(df["Date"]).values
        F = B.classical_features(prices)
        rk = {"ewma": B.rank_of(F["sd94"]), "mkt": B.rank_of(mv.reindex(pd.DatetimeIndex(dates), method="ffill").values), "rv": B.rank_of(F["rv"])}
        lab = {c: B.to_regime(rk[c]) for c in B.REGDEFS}
        for h in P.HORIZONS:
            G = B.group_base(tk, h, prices, F, lab, rk)
            if G is None:
                continue
            t, y = G["t"], G["y"]
            dts = pd.DatetimeIndex(dates[t])
            ex = G["rk"]["ewma"][:, None]
            pin = {nm: P.pinball_loss(y, q) for nm, q in G["Q"].items()}
            for nm in G["Q"]:
                series.setdefault((h, nm, "pin"), {})[tk] = pd.Series(pin[nm], index=dts)
                for alpha in ALPHAS:
                    tag = f"{int(round(alpha * 100)):02d}"
                    for var, (v, e) in risk_forecasts(G, nm, alpha).items():
                        qs, fz = qscore(y, v, alpha), fz0(y, v, e, alpha)
                        rows.append({"ticker": tk, "h": h, "set": nm, "alpha": alpha, "variant": var, **tests(y, v, e, alpha, h, ex),
                                     "qs": float(qs.mean()), "fz0": float(fz.mean())})
                        if var == "raw":
                            series.setdefault((h, nm, "qs" + tag), {})[tk] = pd.Series(qs, index=dts)
                            series.setdefault((h, nm, "fz" + tag), {})[tk] = pd.Series(fz, index=dts)
                        hit = (y <= v).astype(float)
                        for yr in np.unique(dts.year):
                            mk = dts.year == yr
                            if mk.sum() >= 30:
                                rows_year.append({"ticker": tk, "h": h, "set": nm, "alpha": alpha, "variant": var, "year": int(yr), "n": int(mk.sum()), "hits": float(hit[mk].sum())})
                        for cd in B.REGDEFS:
                            for r, rn in B.RNAME.items():
                                mk = G["reg"][cd] == r
                                if mk.sum() >= 20:
                                    rows_reg.append({"ticker": tk, "h": h, "set": nm, "alpha": alpha, "variant": var, "regdef": cd, "regime": rn, "n": int(mk.sum()), "hits": float(hit[mk].sum())})
            print(f"  {tk} h={h}: done")
    R = pd.DataFrame(rows)
    if R.empty:
        print("No cached forecasts found (run bbca_prob_trading.py first)."); return
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    R.to_csv(OUT("var_by_stock.csv"), index=False)
    pooled = R.groupby(["h", "set", "alpha", "variant"]).agg(
        hit_rate=("hit_rate", "mean"), n_stocks=("ticker", "nunique"), qs=("qs", "mean"), fz0=("fz0", "mean"), z2=("z2", "mean"),
        kupiec_rej=("kupiec_p", lambda s: float((s < 0.05).mean())), ind_rej=("christ_ind_p", lambda s: float((s.dropna() < 0.05).mean())),
        cc_rej=("christ_cc_p", lambda s: float((s.dropna() < 0.05).mean())), dq_rej=("dq_p", lambda s: float((s.dropna() < 0.05).mean())),
        z2_rej=("z2_p", lambda s: float((s.dropna() < 0.05).mean()))).reset_index()
    pooled.to_csv(OUT("var_pooled.csv"), index=False)
    Y = pd.DataFrame(rows_year).groupby(["h", "set", "alpha", "variant", "year"])[["hits", "n"]].sum().reset_index()
    Y["hit_rate"] = Y.hits / Y.n
    Y.to_csv(OUT("var_by_year.csv"), index=False)
    Rg = pd.DataFrame(rows_reg).groupby(["h", "set", "alpha", "variant", "regdef", "regime"])[["hits", "n"]].sum().reset_index()
    Rg["hit_rate"] = Rg.hits / Rg.n
    Rg.to_csv(OUT("var_by_regime.csv"), index=False)
    D, S = pooled_tables(series)
    D.to_csv(OUT("var_dm.csv"), index=False)
    S.to_csv(OUT("risk_series.csv"), index=False)
    report(pooled, Y, Rg, D)
    make_fig(Rg)
    print(f"\nVaR / ES tables and figure saved in {P.OUTPUT_DIR}/   (next: python bbca_prob_mcs.py --out {P.OUTPUT_DIR})")


def pooled_tables(series):
    drows, srows = [], []
    for h in P.HORIZONS:
        for kind in ("pin", "qs05", "qs10", "fz05", "fz10"):
            pooled = {}
            for (hh, nm, kk), dct in series.items():
                if hh == h and kk == kind:
                    df = pd.concat(dct, axis=1)
                    pooled[nm] = df.mean(axis=1)[df.notna().sum(axis=1) >= MIN_STOCKS_POOL]
            for nm, s in pooled.items():
                srows.append(pd.DataFrame({"h": h, "kind": kind, "set": nm, "date": s.index, "loss": s.values}))
            if DM_VS not in pooled:
                continue
            for nm, s in pooled.items():
                if nm == DM_VS:
                    continue
                d = pd.concat([s, pooled[DM_VS]], axis=1).dropna()
                if len(d) < 100:
                    continue
                diff = (d.iloc[:, 0] - d.iloc[:, 1]).values
                stat, p = P.dm_loss(diff, h)
                drows.append({"h": h, "kind": kind, "model": nm, "benchmark": DM_VS, "n_days": len(d), "mean_diff": float(diff.mean()),
                              "ratio": float(d.iloc[:, 0].mean() / d.iloc[:, 1].mean()), "dm_stat": stat, "p_two_sided": p,
                              "p_one_sided": (p / 2 if stat < 0 else 1 - p / 2) if np.isfinite(p) else np.nan})
    return pd.DataFrame(drows), (pd.concat(srows) if srows else pd.DataFrame(columns=["h", "kind", "set", "date", "loss"]))


def report(pooled, Y, Rg, D):
    pd.set_option("display.width", 220, "display.max_columns", 30)
    key = ["EWMA", "MGU", "GJ", "MGU+EWMA", "EWMA+GJ", "EWMA+HistSim"]
    print("\n--- VaR 5%: hit rate and share of stocks rejected at 5% (raw quantile) ---")
    t = pooled[(pooled.alpha == 0.05) & (pooled.variant == "raw") & (pooled.set.isin(key))]
    print(t[["h", "set", "hit_rate", "kupiec_rej", "ind_rej", "cc_rej", "dq_rej", "z2", "z2_rej"]].round(3).to_string(index=False))
    t = pooled[(pooled.alpha == 0.05) & (pooled.variant == "aci") & (pooled.set.isin(key))]
    if len(t):
        print("\n--- VaR 5% with the ACI lower bound ---")
        print(t[["h", "set", "hit_rate", "kupiec_rej", "cc_rej", "dq_rej"]].round(3).to_string(index=False))
    print("\n--- pooled DM vs EWMA: FZ0 (negative mean_diff = better), unadjusted one-sided p ---")
    t = D[(D.kind.isin(["fz05", "fz10"])) & (D.model.isin(key))]
    print(t[["h", "kind", "model", "mean_diff", "p_one_sided"]].round(4).to_string(index=False))
    print("\n--- VaR 5% hit rate by calendar year, EWMA vs MGU+EWMA (h = 1) ---")
    t = Y[(Y.alpha == 0.05) & (Y.variant == "raw") & (Y.h == P.HORIZONS[0]) & (Y.set.isin(["EWMA", "MGU+EWMA"]))]
    print(t.pivot(index="year", columns="set", values="hit_rate").round(3).to_string())


def make_fig(Rg):
    t = Rg[(Rg.alpha == 0.05) & (Rg.variant == "raw") & (Rg.regdef == "ewma") & (Rg.set.isin(["EWMA", "MGU", "GJ", "MGU+EWMA"]))]
    if t.empty:
        return
    hs = sorted(t.h.unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(4 * len(hs), 3.2), sharey=True, squeeze=False)
    for ax, h in zip(axes[0], hs):
        for nm, c in zip(["EWMA", "MGU", "GJ", "MGU+EWMA"], ["#444444", "#D55E00", "#0072B2", "#009E73"]):
            g = t[(t.h == h) & (t.set == nm)].set_index("regime").reindex(["low", "mid", "high"])
            ax.plot(g.index, g.hit_rate, "o-", color=c, label=nm)
        ax.axhline(0.05, color="k", ls=":"); ax.set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold"); ax.grid(alpha=0.25)
    axes[0][0].set_ylabel("VaR 5% hit rate"); axes[0][0].legend(fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(OUT("fig_var_hits.png"), dpi=200); plt.close(fig)


# ----------------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(5)
    # ES of a Gaussian grid: should be close to the analytic value
    lv = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    s, m = 0.02, 0.0
    q = np.tile(m + s * stats.norm.ppf(lv), (3, 1))
    for a in (0.05, 0.10):
        an = m - s * stats.norm.pdf(stats.norm.ppf(a)) / a
        assert np.allclose(es_from_q(q, lv, a), an, rtol=0.02), (a, es_from_q(q, lv, a), an)
    q2 = np.tile(s * stats.norm.ppf(np.array([0.01, 0.025, 0.05, 0.10, 0.25, 0.5, 0.75])), (2, 1))
    assert np.allclose(es_from_q(q2, np.array([0.01, 0.025, 0.05, 0.10, 0.25, 0.5, 0.75]), 0.05), -s * stats.norm.pdf(stats.norm.ppf(.05)) / .05, rtol=0.02)
    # correct VaR/ES: tests do not reject, FZ0 of the true forecast beats a mis-scaled one, hit rate ~ alpha
    n = 4000
    sd = 0.01 * (1 + 0.5 * np.sin(np.arange(n) / 50.0))
    y = sd * rng.standard_normal(n)
    a = 0.05
    v = sd * stats.norm.ppf(a)
    e = -sd * stats.norm.pdf(stats.norm.ppf(a)) / a
    tt = tests(y, v, e, a, 1, sd[:, None])
    assert abs(tt["hit_rate"] - a) < 0.02 and tt["kupiec_p"] > 0.01 and tt["christ_cc_p"] > 0.01 and tt["dq_p"] > 0.01, tt
    assert abs(tt["z2"]) < 0.25, tt
    assert fz0(y, v, e, a).mean() < fz0(y, 0.6 * v, 0.6 * e, a).mean() and fz0(y, v, e, a).mean() < fz0(y, 1.6 * v, 1.6 * e, a).mean(), "FZ0 not minimised at the truth"
    # a VaR that is too small must be rejected; a clustered-hit sequence must fail the independence test
    assert tests(y, 0.5 * v, 0.5 * e, a, 1, sd[:, None])["kupiec_p"] < 0.01
    hit = np.zeros(n); hit[::2] = 0; hit[1000:1100] = 1; hit[2000:2100] = 1
    assert lr_ind(hit) > 10, lr_ind(hit)
    print("selftest OK: ES integration, FZ0 minimised at the truth, Kupiec / Christoffersen / DQ / Z2 behave under H0 and H1.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        for a, v in zip(sys.argv, sys.argv[1:]):
            if a == "--out":
                P.OUTPUT_DIR = v
        os.makedirs(P.OUTPUT_DIR, exist_ok=True)
        analyze()
