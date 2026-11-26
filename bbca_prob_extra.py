"""
bbca_prob_extra.py  -  Extra experiments for "From Point Forecasts to Trading Value: Probabilistic MGU ..."
=====================================================================================================
Put this file in the SAME folder as bbca_prob_trading.py and run

    python bbca_prob_extra.py

It re-uses the cached quantile forecasts in results_prob/cache (NO re-training; a few minutes of CPU) and adds three
experiments that sharpen the contribution of the paper:

  E1  VOLATILITY-REGIME ANALYSIS. Every test origin is labelled low / mid / high volatility from the ex-ante rank of the
      EWMA volatility within its own trailing 250 days (tercile cut-offs; no look-ahead). Coverage, width, Winkler score
      and pinball loss are reported per regime, and so is the net Sharpe ratio of the trading rules. It answers:
      does ACI keep coverage in the high-volatility regime, does the neural model help where risk is highest, and where
      does volatility targeting lose against buy-and-hold?
  E2  ABLATION OF THE CONFORMAL LAYER. raw quantile band -> static CQR -> ACI with gamma in {0, .005, .01, .02, .05, .1}
      and a 'level-only' variant (the alpha_t update without growing the calibration pool); done for MGU and for the
      Gaussian-EWMA interval. gamma = 0 is a rolling CQR (pool grows, level fixed). It separates the effect of the
      model, of the calibration pool and of the adaptive level.
  E3  HYBRID INTERVALS. q = w * q_MGU + (1 - w) * q_EWMA (w = 0.5 is the pre-specified main version; 0.25 and 0.75 are
      sensitivity checks) and an ensemble of the three networks (Ens3, Ens3+EWMA), each followed by CQR/ACI. Pinball
      loss is tested against Gauss-EWMA (Diebold-Mariano) and trading rules are re-run with the hybrid forecasts.

Outputs (in the same folder as the main results, results_prob/): extra_intervals_by_stock.csv, extra_intervals_pooled.csv,
extra_pinball_by_stock.csv, extra_pinball_pooled.csv, extra_trading_by_stock.csv, extra_trading_pooled.csv,
fig_regime.png, fig_ablation.png.  All tests here are EXPLORATORY (no multiple-testing correction) except where stated.
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

import bbca_prob_trading as P

warnings.filterwarnings("ignore")

GAMMAS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
W_MAIN = 0.5
W_GRID = [0.25, 0.5, 0.75]
REG_WIN = 250                      # trailing window (days) for the volatility rank
LEVEL = 0.90
IL, IH = P.LEVELS[LEVEL]
ALPHA = P.ALPHA_OF[LEVEL]
COST = P.MAIN_COST
REGS = [0, 1, 2]
REG_NAME = {0: "low", 1: "mid", 2: "high", "all": "all"}
SWEEP = ("MGU", "EWMA")            # sets that get the full gamma sweep / ablation
DEF = f"aci_g{P.ACI_GAMMA}"        # key of the default ACI interval


# ----------------------------------------------------------------------------
def aci_var(lo_c, hi_c, y_c, lo_t, hi_t, y_t, alpha, h, gamma, update_pool=True):
    """ACI on CQR scores. update_pool=False keeps the calibration pool fixed (only the level alpha_t adapts)."""
    pool = list(np.maximum(lo_c - y_c, y_c - hi_c))
    s_test = np.maximum(lo_t - y_t, y_t - hi_t)
    n = len(y_t)
    a_t = alpha
    lo, hi, err = np.empty(n), np.empty(n), np.zeros(n)
    for i in range(n):
        j = i - h
        if j >= 0:
            if update_pool:
                pool.append(s_test[j])
            a_t += gamma * (alpha - err[j])
        level = min(max(1.0 - a_t, 0.0), 1.0)
        qhat = np.quantile(pool, level, method="higher")
        lo[i], hi[i] = lo_t[i] - qhat, hi_t[i] + qhat
        err[i] = float(y_t[i] < lo[i] or y_t[i] > hi[i])
    return lo, hi


def regime_labels(prices, t):
    """0/1/2 = low/mid/high: rank of the EWMA volatility at origin t within its trailing REG_WIN days (ex-ante)."""
    r1 = np.r_[0.0, np.diff(np.log(prices))]
    sd = P.ewma_sigma(r1)
    rank = np.array([np.mean(sd[max(0, i - REG_WIN):i + 1] <= sd[i]) if i >= 60 else 0.5 for i in t])
    return np.where(rank < 1 / 3, 0, np.where(rank > 2 / 3, 2, 1))


def group_extra(tk, h, prices):
    """Concatenates the test blocks of one stock/horizon and builds all quantile sets and intervals."""
    bl = P.blocks(len(prices), h)
    T, Y, SD = [], [], []
    Q, I = {}, {}

    def put(d, key, v):
        d.setdefault(key, []).append(v)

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
        # calibration sets can differ between models (different look-back windows) -> every set carries its own y_cal
        t_cal, y_cal = d["MGU"]["t_cal"], d["MGU"]["y_cal"]
        tc = {m: d[m]["t_cal"] for m in P.MODELS}
        common = np.intersect1d(np.intersect1d(tc["MGU"], tc["LSTM"]), tc["GRU"])
        sel = {m: np.searchsorted(tc[m], common) for m in P.MODELS}
        y_com = d["MGU"]["y_cal"][sel["MGU"]]
        bq_t, sd = P.baseline_quantiles(prices, h, t0, t_test)
        bq_c, _ = P.baseline_quantiles(prices, h, t0, t_cal)
        bq_k, _ = P.baseline_quantiles(prices, h, t0, common)
        Et, Ec, Ek = bq_t["Gauss-EWMA"], bq_c["Gauss-EWMA"], bq_k["Gauss-EWMA"]
        Mt, Mc = d["MGU"]["q_test"], d["MGU"]["q_cal"]
        m3t = np.mean([d[m]["q_test"] for m in P.MODELS], axis=0)
        m3k = np.mean([d[m]["q_cal"][sel[m]] for m in P.MODELS], axis=0)
        sets = {"MGU": (Mt, Mc, y_cal), "EWMA": (Et, Ec, y_cal), "Ens3": (m3t, m3k, y_com),
                "Ens3+EWMA": (0.5 * m3t + 0.5 * Et, 0.5 * m3k + 0.5 * Ek, y_com)}
        for w in W_GRID:
            nm = "MGU+EWMA" if w == W_MAIN else f"MGU+EWMA@{w}"
            sets[nm] = (w * Mt + (1 - w) * Et, w * Mc + (1 - w) * Ec, y_cal)
        T.append(t_test); Y.append(y); SD.append(sd[t_test])
        for name, (qt, qc, yc) in sets.items():
            put(Q, name, qt)
            lo_t, hi_t, lo_c, hi_c = qt[:, IL], qt[:, IH], qc[:, IL], qc[:, IH]
            put(I, (name, "raw"), (lo_t, hi_t))
            put(I, (name, "static"), P.cqr_static(lo_c, hi_c, yc, lo_t, hi_t, ALPHA))
            for g in (GAMMAS if name in SWEEP else [P.ACI_GAMMA]):
                put(I, (name, f"aci_g{g}"), aci_var(lo_c, hi_c, yc, lo_t, hi_t, y, ALPHA, h, g))
            if name in SWEEP:
                put(I, (name, "level_only"), aci_var(lo_c, hi_c, yc, lo_t, hi_t, y, ALPHA, h, P.ACI_GAMMA, update_pool=False))
    if not T:
        return None
    t = np.concatenate(T)
    if not np.all(np.diff(t) == 1):
        print(f"  {tk} h={h}: test origins not contiguous -> skipped")
        return None
    cat = lambda L: np.concatenate(L, axis=0)
    return {"t": t, "y": cat(Y), "sd": cat(SD), "reg": regime_labels(prices, t),
            "Q": {k: cat(v) for k, v in Q.items()},
            "I": {k: (np.concatenate([a for a, b in v]), np.concatenate([b for a, b in v])) for k, v in I.items()}}


def masks(reg):
    out = {"all": np.ones(len(reg), bool)}
    for r in REGS:
        out[r] = reg == r
    return out


# ----------------------------------------------------------------------------
def analyze_extra():
    rng = np.random.default_rng(777)
    rows_i, rows_p, rows_t = [], [], []
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is None:
            continue
        prices = df["Close"].values.astype(float)
        simple = np.r_[np.nan, prices[1:] / prices[:-1] - 1.0]
        for h in P.HORIZONS:
            G = group_extra(tk, h, prices)
            if G is None:
                continue
            t, y, sd, reg = G["t"], G["y"], G["sd"], G["reg"]
            n = len(t)
            M = masks(reg)
            # ---------- intervals by regime ----------
            for (name, var), (lo, hi) in G["I"].items():
                for rname, mk in M.items():
                    if mk.sum() < 20:
                        continue
                    s = P.interval_stats(y[mk], lo[mk], hi[mk], ALPHA)
                    rows_i.append({"ticker": tk, "h": h, "set": name, "variant": var, "regime": REG_NAME[rname], "n": int(mk.sum()), **s})
            # ---------- pinball by regime ----------
            L = {name: P.pinball_loss(y, q) for name, q in G["Q"].items()}
            for name in L:
                for rname, mk in M.items():
                    if mk.sum() < 20:
                        continue
                    rel = float(L[name][mk].mean() / L["EWMA"][mk].mean())
                    p = np.nan
                    if rname == "all" and name != "EWMA":
                        p = P.dm_loss(L[name] - L["EWMA"], h)[1]
                    rows_p.append({"ticker": tk, "h": h, "set": name, "regime": REG_NAME[rname], "n": int(mk.sum()),
                                   "pinball_x1e4": float(1e4 * L[name][mk].mean()), "rel_to_ewma": rel, "dm_p": p})
            # ---------- trading by regime ----------
            k_idx = np.arange(n - h + 1)
            day = t[k_idx + h - 1] + 1
            r_day = simple[day]
            reg_day = reg[k_idx + h - 1]
            sig_target = P.SIGMA_TARGET_ANNUAL / P.SQRT252
            strat = {"buy_hold": np.ones(n), "volt_bh": np.minimum(1.0, sig_target / sd)}
            for lab, name in (("MGU", "MGU"), ("Hybrid", "MGU+EWMA")):
                q = G["Q"][name]
                med = q[:, P.QUANTILES.index(0.5)]
                pu = P.p_up_from_quantiles(q)
                lo, hi = G["I"][(name, DEF)]
                sig_m = np.maximum((hi - lo) / (2 * 1.645) / np.sqrt(h), 1e-6)
                strat[f"{lab}|sign_LO"] = (med > 0).astype(float)
                strat[f"{lab}|volt_only"] = np.minimum(1.0, sig_target / sig_m)
                strat[f"{lab}|prob_size"] = np.clip(2 * (pu - 0.5), 0, 1)
            for sname, pos in strat.items():
                net, gross, turn = P.backtest(pos, h, r_day, COST)
                e = P.exposure(pos, h)
                for rname in ["all"] + REGS:
                    mk = np.ones(len(net), bool) if rname == "all" else reg_day == rname
                    if mk.sum() < 30:
                        continue
                    x = net[mk]
                    sdv = x.std(ddof=1)
                    rows_t.append({"ticker": tk, "h": h, "strategy": sname, "regime": REG_NAME[rname], "n_days": int(mk.sum()),
                                   "sharpe": float(x.mean() / sdv * P.SQRT252) if sdv > 0 else np.nan,
                                   "ann_return": float(x.mean() * 252), "exposure": float(e[mk].mean())})
            print(f"  {tk} h={h}: done")
    Ib, Pb, Tb = pd.DataFrame(rows_i), pd.DataFrame(rows_p), pd.DataFrame(rows_t)
    out = P.OUTPUT_DIR
    Ib.to_csv(os.path.join(out, "extra_intervals_by_stock.csv"), index=False)
    Pb.to_csv(os.path.join(out, "extra_pinball_by_stock.csv"), index=False)
    Tb.to_csv(os.path.join(out, "extra_trading_by_stock.csv"), index=False)

    # ---------- pooling ----------
    Ip = Ib.groupby(["h", "set", "variant", "regime"]).agg(coverage=("coverage", "mean"), width_pct=("width_pct", "mean"),
                                                         winkler_pct=("winkler_pct", "mean"), kupiec_reject_share=("kupiec_p", lambda s: float((s < 0.05).mean())),
                                                         n_stocks=("ticker", "nunique")).reset_index()
    Ip.to_csv(os.path.join(out, "extra_intervals_pooled.csv"), index=False)
    Pp = Pb.groupby(["h", "set", "regime"]).agg(rel_to_ewma=("rel_to_ewma", "mean"), n_stocks=("ticker", "nunique"),
                                              share_better_p05=("dm_p", lambda s: np.nan), share_worse_p05=("dm_p", lambda s: np.nan)).reset_index()
    for i, r in Pp.iterrows():
        if r["regime"] != "all" or r["set"] == "EWMA":
            continue
        sub = Pb[(Pb.h == r["h"]) & (Pb["set"] == r["set"]) & (Pb.regime == "all")]
        Pp.loc[i, "share_better_p05"] = float(((sub["dm_p"] < 0.05) & (sub["rel_to_ewma"] < 1)).mean())
        Pp.loc[i, "share_worse_p05"] = float(((sub["dm_p"] < 0.05) & (sub["rel_to_ewma"] > 1)).mean())
    Pp.to_csv(os.path.join(out, "extra_pinball_pooled.csv"), index=False)
    rows = []
    for (h, rg), g in Tb.groupby(["h", "regime"]):
        bh = g[g.strategy == "buy_hold"].set_index("ticker")["sharpe"]
        for sname, gs in g.groupby("strategy"):
            s = gs.set_index("ticker")["sharpe"]
            d = (s - bh.reindex(s.index)).dropna()
            p = np.nan
            if sname != "buy_hold" and len(d) >= 6 and np.any(d != 0):
                p = float(stats.wilcoxon(d).pvalue)
            rows.append({"h": h, "regime": rg, "strategy": sname, "sharpe": float(s.mean()),
                         "exposure": float(gs["exposure"].mean()), "ann_return": float(gs["ann_return"].mean()),
                         "mean_d_sharpe_vs_bh": float(d.mean()) if sname != "buy_hold" else np.nan, "wilcoxon_p": p, "n_stocks": len(s)})
    Tp = pd.DataFrame(rows)
    Tp.to_csv(os.path.join(out, "extra_trading_pooled.csv"), index=False)
    report(Ip, Pp, Tp)
    make_figs(Ip)
    print(f"\nExtra tables and figures saved in {out}/")


# ----------------------------------------------------------------------------
def report(Ip, Pp, Tp):
    pd.set_option("display.width", 220, "display.max_columns", 40)
    hs = P.HORIZONS

    def piv(df, value, index, cols=("h",)):
        return df.pivot_table(index=index, columns=list(cols), values=value).round(3)

    print("\n=== E1. Regime analysis, 90% intervals: coverage (low / mid / high), pooled over stocks ===")
    pick = [("MGU", DEF), ("EWMA", "raw"), ("EWMA", DEF), ("MGU+EWMA", DEF)]
    d = Ip[Ip.apply(lambda r: (r["set"], r["variant"]) in pick, axis=1) & (Ip.regime != "all")].copy()
    d["method"] = d["set"].replace({"EWMA": "Gauss-EWMA"}) + "/" + d["variant"].replace({DEF: "ACI"})
    print(piv(d, "coverage", "method", ("h", "regime")).to_string())
    print("\n--- Winkler score (% of price) by regime ---")
    print(piv(d, "winkler_pct", "method", ("h", "regime")).to_string())
    print("\n--- Pinball loss relative to Gauss-EWMA by regime (mean over stocks) ---")
    print(Pp[Pp["set"].isin(["MGU", "Ens3", "MGU+EWMA"])].pivot_table(index="set", columns=["h", "regime"], values="rel_to_ewma").round(3).to_string())
    print("\n--- Net Sharpe by regime (mean over stocks; 20 bp) ---")
    print(Tp.pivot_table(index="strategy", columns=["h", "regime"], values="sharpe").round(2).to_string())
    print("\n--- Mean exposure by regime ---")
    print(Tp[Tp.strategy.isin(["volt_bh", "MGU|volt_only", "MGU|sign_LO"])].pivot_table(index="strategy", columns=["h", "regime"], values="exposure").round(2).to_string())
    print("\n--- Sharpe difference vs buy-and-hold by regime: mean (Wilcoxon p) ---")
    z = Tp[Tp.strategy.isin(["volt_bh", "MGU|volt_only", "MGU|sign_LO", "MGU|prob_size", "Hybrid|volt_only", "Hybrid|sign_LO", "Hybrid|prob_size"])].copy()
    z["cell"] = z.apply(lambda r: f"{r['mean_d_sharpe_vs_bh']:+.2f} ({r['wilcoxon_p']:.2f})", axis=1)
    print(z.pivot(index="strategy", columns=["h", "regime"], values="cell").to_string())

    print("\n=== E2. Ablation of the conformal layer (90%, all regimes): coverage / Winkler % ===")
    for nm in SWEEP:
        a = Ip[(Ip["set"] == nm) & (Ip.regime == "all")]
        order = ["raw", "static"] + [f"aci_g{g}" for g in GAMMAS] + ["level_only"]
        c = a.pivot(index="variant", columns="h", values="coverage").reindex(order).round(3)
        w = a.pivot(index="variant", columns="h", values="winkler_pct").reindex(order).round(2)
        print(f"\n{nm}: coverage"); print(c.to_string()); print(f"{nm}: Winkler"); print(w.to_string())

    print("\n=== E3. Hybrid and ensemble: pinball loss relative to Gauss-EWMA (all regimes) ===")
    a = Pp[(Pp.regime == "all") & (Pp["set"] != "EWMA")]
    print(a.pivot(index="set", columns="h", values="rel_to_ewma").round(4).to_string())
    print("\nshare of stocks with DM p < 0.05 BETTER than EWMA / WORSE than EWMA")
    print(a.pivot(index="set", columns="h", values="share_better_p05").round(2).to_string())
    print(a.pivot(index="set", columns="h", values="share_worse_p05").round(2).to_string())
    print("\n=== E3. Hybrid intervals, 90%: coverage / Winkler % (all regimes) ===")
    b = Ip[(Ip.regime == "all") & (Ip.variant.isin([DEF, "raw"]))]
    b = b[b["set"].isin(["MGU", "EWMA", "Ens3", "MGU+EWMA", "Ens3+EWMA", "MGU+EWMA@0.25", "MGU+EWMA@0.75"])]
    b = b.assign(method=b["set"] + "/" + b["variant"].replace({DEF: "ACI"}))
    print(b.pivot(index="method", columns="h", values="coverage").round(3).to_string())
    print(b.pivot(index="method", columns="h", values="winkler_pct").round(2).to_string())


def make_figs(Ip):
    names = [("MGU", DEF, "MGU CQR-ACI", "#D55E00", "o", "-"), ("EWMA", "raw", "Gauss-EWMA", "#444444", "s", "-"),
             ("EWMA", DEF, "Gauss-EWMA-ACI", "#999999", "s", "--"), ("MGU+EWMA", DEF, "MGU+EWMA ACI (hybrid)", "#7B3294", "^", "-")]
    hs = P.HORIZONS
    fig, axes = plt.subplots(2, len(hs), figsize=(4.2 * len(hs), 6.2), sharex=True, squeeze=False)
    xs = np.arange(3)
    for j, h in enumerate(hs):
        for (st, var, lab, c, mk, ls) in names:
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
    axes[0][0].legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout(); P.save_fig(fig, "fig_regime.png"); plt.close(fig)

    fig, axes = plt.subplots(2, len(hs), figsize=(4.2 * len(hs), 5.6), sharex=True, squeeze=False)
    gl = [f"aci_g{g}" for g in GAMMAS]
    for j, h in enumerate(hs):
        for st, c, lab in (("MGU", "#D55E00", "MGU"), ("EWMA", "#444444", "Gauss-EWMA")):
            sub = Ip[(Ip.h == h) & (Ip["set"] == st) & (Ip.regime == "all")].set_index("variant")
            if not all(v in sub.index for v in gl):
                continue
            for i, col in enumerate(("coverage", "winkler_pct")):
                axes[i][j].plot(range(len(gl)), [sub.loc[v, col] for v in gl], color=c, marker="o", lw=1.3, ms=4, label=f"{lab} ACI")
                axes[i][j].axhline(sub.loc["static", col], color=c, ls="--", lw=0.9)
        axes[0][j].axhline(LEVEL, color="k", ls=":", lw=1)
        axes[0][j].set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold")
        axes[1][j].set_xticks(range(len(gl))); axes[1][j].set_xticklabels([str(g) for g in GAMMAS]); axes[1][j].set_xlabel("ACI step size gamma")
        for i in (0, 1):
            axes[i][j].grid(alpha=0.25)
            for sp in ("top", "right"):
                axes[i][j].spines[sp].set_visible(False)
    axes[0][0].set_ylabel("Coverage of 90% intervals"); axes[1][0].set_ylabel("Winkler score (% of price)")
    hnd, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(hnd, lab, fontsize=8, frameon=False, loc="upper right", ncol=2)
    fig.suptitle("Ablation: ACI step size (dashed: static CQR; dotted: nominal)", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); P.save_fig(fig, "fig_ablation.png"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    analyze_extra()
