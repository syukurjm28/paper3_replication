"""
bbca_multi_eval.py  -  Multi-stock, rolling-origin evaluation with extra baselines
===================================================================================
Put this file in the SAME folder as bbca_mgu_tuned.py (it re-uses its MGU/LSTM/GRU code) and run it:

    python bbca_multi_eval.py

What it does
  1. Downloads (yfinance) or reads (data_multi/<TICKER>.csv) the daily closing prices of several Indonesian stocks.
  2. Rolling-origin evaluation: N_ORIGINS consecutive test blocks of TEST_LEN trading days; for each block every model is
     trained only on data BEFORE the block (expanding window, 80/20 train/validation split, scalers fitted on train only,
     an embargo of h days so that no target overlaps the test block).
  3. Models: naive, naive+drift, AR(5), Ridge-AR(20), gradient boosting (all predict the h-day log-return) and the
     recurrent models MGU / LSTM / GRU (log-return target, BBCA-tuned hyperparameters transferred to every stock).
  4. Metrics per stock/origin/horizon: RMSE, MAE, MAPE, relative RMSE and relative MAE versus naive, directional accuracy.
     Tests: Diebold-Mariano versus naive and MGU versus GRU/LSTM per stock (HAC, Harvey-Leybourne-Newbold), Holm-corrected,
     plus a cross-sectional Wilcoxon test over stocks.
  5. Writes CSV tables and a relative-RMSE figure to OUTPUT_DIR (results_multi).

The run is RESUMABLE: finished (stock, horizon) predictions are kept in results_multi/preds and every recurrent model fit in
results_multi/cache. Run it again after an interruption and it continues. Set STAGE = "analyze" to only rebuild tables/figure.

Runtime guide (laptop CPU, about 25 s per model fit): the default (10 stocks x 3 origins x 3 horizons x 3 models x 2 seeds
= 540 fits) takes roughly 4 hours. Use QUICK_TEST = True first (a few minutes) and RUN_DL = False for baselines only.
"""
import os
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
TICKERS = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "TLKM.JK",
           "ASII.JK", "UNVR.JK", "ICBP.JK", "ADRO.JK", "ANTM.JK"]
DATA_DIR = "data_multi"              # <TICKER>.csv with columns Date,Close (downloaded here if missing)
START, END = "2013-01-01", None      # None = up to today
HORIZONS = [1, 3, 7]
N_ORIGINS = 3                        # consecutive test blocks (rolling origin, expanding training window)
TEST_LEN = 250                       # trading days per test block (about one year)
MIN_TRAIN = 600                      # minimum number of training samples before the first block
RUN_DL = True                        # False = baselines only
DL_MODELS = ["MGU", "LSTM", "GRU"]
SEEDS = [42, 43]                     # seeds per recurrent model; predictions are averaged over seeds
PARAMS_DIR = "results_tuned_full"    # BBCA best_params_return_h<h>_<model>.json from bbca_mgu_tuned.py
DEFAULT_PARAMS = {"units": 114, "dropout": 0.135, "lr": 6.661e-3, "look_back": 50,
                  "batch_size": 32, "n_layers": 1, "loss": "mse"}
TAB_LAGS = 20                        # number of lagged daily log-returns used by the tabular baselines
MAX_FFILL_DAYS = 3
OUTLIER_THRESHOLD = 0.20
RESUME = True
STAGE = "all"                        # "all" = predict + analyze, "analyze" = only analyze existing predictions
QUICK_TEST = False
OUTPUT_DIR = "results_multi_quick" if QUICK_TEST else "results_multi"

if QUICK_TEST:
    TICKERS, HORIZONS, N_ORIGINS, TEST_LEN, SEEDS = TICKERS[:2], [1], 1, 150, [42]
    RESUME = False

BASELINES = ["naive", "drift", "ar5", "ridge_ar", "hgb"]
BASELINE_LABEL = {"naive": "Naive", "drift": "Naive + drift", "ar5": "AR(5)", "ridge_ar": "Ridge-AR(20)", "hgb": "Grad. boosting"}


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def load_prices(ticker):
    """Returns a cleaned DataFrame (Date, Close) or None. Downloads with yfinance (split/dividend-adjusted) if needed."""
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{ticker}.csv")
    if not os.path.exists(path):
        try:
            import yfinance as yf
        except ImportError:
            print(f"  {ticker}: no {path} and yfinance is not installed (pip install yfinance) -> skipped")
            return None
        d = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
        if d is None or len(d) == 0:
            print(f"  {ticker}: download failed -> skipped")
            return None
        close = d["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        pd.DataFrame({"Date": close.index, "Close": close.values}).to_csv(path, index=False)
    raw = pd.read_csv(path, sep=None, engine="python", usecols=["Date", "Close"])
    dayfirst = not str(raw["Date"].iloc[0])[:4].isdigit()
    df = pd.DataFrame({"Date": pd.to_datetime(raw["Date"], dayfirst=dayfirst, errors="coerce"),
                       "Close": pd.to_numeric(raw["Close"], errors="coerce")})
    df.loc[df["Close"] <= 0, "Close"] = np.nan
    df = df.dropna(subset=["Date"]).drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    df["Close"] = df["Close"].ffill(limit=MAX_FFILL_DAYS)
    df = df.dropna(subset=["Close"]).reset_index(drop=True)
    jumps = int((df["Close"].pct_change().abs() > OUTLIER_THRESHOLD).sum())
    msg = f"  {ticker}: {len(df)} days, {df['Date'].iloc[0].date()} to {df['Date'].iloc[-1].date()}"
    if jumps:
        msg += f"  WARNING: {jumps} daily moves above {OUTLIER_THRESHOLD:.0%} (check for unadjusted splits!)"
    print(msg)
    return df


def blocks(n, h):
    """Rolling-origin test blocks as ranges [t0, t1) of the forecast-origin index t (target day = t + h)."""
    t_max = n - h - 1
    out = []
    for k in range(N_ORIGINS):
        t1 = t_max + 1 - (N_ORIGINS - 1 - k) * TEST_LEN
        out.append((t1 - TEST_LEN, t1))
    return out


# ----------------------------------------------------------------------------
# DATASET FOR ONE BLOCK (recurrent models): same logic as bbca_mgu_tuned.prepare, return target, with embargo
# ----------------------------------------------------------------------------
def prepare_block(prices, h, look_back, t0, t1):
    n = len(prices)
    logp = np.log(prices)
    r1 = np.zeros(n)
    r1[1:] = np.diff(logp)
    t_all = np.arange(look_back, n - h)
    t_known = t_all[t_all <= t0 - h]                  # target t+h is observed before the test block starts
    cut = int(0.8 * len(t_known))
    ts = {"train": t_known[:cut], "val": t_known[cut:], "test": t_all[(t_all >= t0) & (t_all < t1)]}
    in_sc = StandardScaler().fit(r1[1:ts["train"][-1] + 1].reshape(-1, 1))
    feat = in_sc.transform(r1.reshape(-1, 1)).ravel()
    out_sc = StandardScaler().fit((logp[ts["train"] + h] - logp[ts["train"]]).reshape(-1, 1))

    def y_of(t):
        return out_sc.transform((logp[t + h] - logp[t]).reshape(-1, 1)).ravel()

    def to_price(pred, t):
        return prices[t] * np.exp(out_sc.inverse_transform(pred.reshape(-1, 1)).ravel())

    data = {"ts": ts, "to_price": to_price}
    for name, t in ts.items():
        data[f"X_{name}"] = np.stack([feat[i - look_back + 1: i + 1] for i in t])[:, :, None]
        data[f"y_{name}"] = y_of(t)
    return data


# ----------------------------------------------------------------------------
# BASELINES (predict the h-day log-return, price = P[t] * exp(prediction))
# ----------------------------------------------------------------------------
def baseline_predictions(prices, h, t0, t1):
    n = len(prices)
    logp = np.log(prices)
    r1 = np.zeros(n)
    r1[1:] = np.diff(logp)
    t_test = np.arange(t0, t1)
    t_train = np.arange(TAB_LAGS, t0 - h + 1)         # fully observed targets only (embargo)

    def feats(t, lags):
        return np.stack([r1[i - lags + 1: i + 1] for i in t])

    def feats_hgb(t):
        w = feats(t, TAB_LAGS)
        return np.column_stack([w, w[:, -5:].std(axis=1), w.std(axis=1), w.mean(axis=1)])

    ytr = logp[t_train + h] - logp[t_train]
    p0 = prices[t_test]
    out = {"naive": p0.copy(), "drift": p0 * np.exp(h * r1[1:t0 + 1].mean())}

    ar = LinearRegression().fit(feats(t_train, 5), ytr)
    out["ar5"] = p0 * np.exp(ar.predict(feats(t_test, 5)))
    rd = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13))).fit(feats(t_train, TAB_LAGS), ytr)
    out["ridge_ar"] = p0 * np.exp(rd.predict(feats(t_test, TAB_LAGS)))
    gb = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                       random_state=0).fit(feats_hgb(t_train), ytr)
    out["hgb"] = p0 * np.exp(gb.predict(feats_hgb(t_test)))
    return out


# ----------------------------------------------------------------------------
# RECURRENT MODELS (lazy import of TensorFlow through bbca_mgu_tuned)
# ----------------------------------------------------------------------------
_BASE = None


def base_module():
    global _BASE
    if _BASE is None:
        import bbca_mgu_tuned as b
        b.EPOCHS = 3 if QUICK_TEST else b.EPOCHS
        _BASE = b
    return _BASE


def load_params(kind, h):
    import json
    path = os.path.join(PARAMS_DIR, f"best_params_return_h{h}_{kind}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    print(f"  WARNING: {path} not found -> default configuration for {kind}, h={h}")
    return dict(DEFAULT_PARAMS)


def run_dl(prices, h, t0, t1, kind, p, seeds):
    b = base_module()
    data = prepare_block(prices, h, p["look_back"], t0, t1)
    preds = []
    for s in seeds:
        model, _ = b.fit_model(kind, data, p, s, b.EPOCHS)
        preds.append(b.predict_price(model, data, "test"))
        b.tf.keras.backend.clear_session()
    return np.mean(preds, axis=0)


# ----------------------------------------------------------------------------
# STAGE 1: predictions
# ----------------------------------------------------------------------------
def predict_all():
    os.makedirs(os.path.join(OUTPUT_DIR, "preds"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "cache"), exist_ok=True)
    t_start = time.time()
    for tk in TICKERS:
        df = load_prices(tk)
        if df is None:
            continue
        prices, dates = df["Close"].values.astype(float), df["Date"].values
        n = len(prices)
        for h in HORIZONS:
            out_path = os.path.join(OUTPUT_DIR, "preds", f"{tk}_h{h}.npz")
            if RESUME and os.path.exists(out_path):
                continue
            bl = blocks(n, h)
            if bl[0][0] - h < MIN_TRAIN:
                print(f"  {tk} h={h}: too little history for {N_ORIGINS} blocks -> skipped")
                continue
            rec = {"y": [], "base": [], "origin": [], "date": []}
            for m in BASELINES + (DL_MODELS if RUN_DL else []):
                rec[m] = []
            for k, (t0, t1) in enumerate(bl):
                t_test = np.arange(t0, t1)
                rec["y"].append(prices[t_test + h])
                rec["base"].append(prices[t_test])
                rec["origin"].append(np.full(len(t_test), k))
                rec["date"].append(dates[t_test + h].astype("datetime64[D]").astype(str))
                for name, pr in baseline_predictions(prices, h, t0, t1).items():
                    rec[name].append(pr)
                if RUN_DL:
                    for kind in DL_MODELS:
                        cpath = os.path.join(OUTPUT_DIR, "cache", f"{tk}_h{h}_o{k}_{kind}.npy")
                        if os.path.exists(cpath) and RESUME:
                            pr = np.load(cpath)
                        else:
                            t1_ = time.time()
                            pr = run_dl(prices, h, t0, t1, kind, load_params(kind, h), SEEDS)
                            np.save(cpath, pr)
                            print(f"  {tk} h={h} origin {k + 1}/{N_ORIGINS} {kind}: "
                                  f"RMSE={np.sqrt(np.mean((rec['y'][-1] - pr) ** 2)):.4g} "
                                  f"({time.time() - t1_:.0f}s, total {(time.time() - t_start) / 60:.0f} min)")
                        rec[kind].append(pr)
            np.savez_compressed(out_path, **{k_: np.concatenate(v) for k_, v in rec.items()})
            print(f"{tk} h={h} done")


# ----------------------------------------------------------------------------
# STATISTICS
# ----------------------------------------------------------------------------
def dm_test(y, p_model, p_ref, h):
    """Diebold-Mariano (squared error, HAC with h-1 lags, HLN correction, t distribution). Negative = model better."""
    d = (y - p_model) ** 2 - (y - p_ref) ** 2
    n = len(d)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1)))


def holm(p):
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    adj = np.full(len(p), np.nan)
    order = np.argsort(np.where(ok, p, np.inf))
    m, run = int(ok.sum()), 0.0
    for rank, i in enumerate(order[:m]):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def metrics(y, pred):
    return (float(np.sqrt(np.mean((y - pred) ** 2))), float(np.mean(np.abs(y - pred))),
            float(np.mean(np.abs((y - pred) / y)) * 100))


def dir_acc(y, pred, base):
    s_true, s_pred = np.sign(y - base), np.sign(pred - base)
    keep = (s_true != 0) & (s_pred != 0)
    return float(np.mean(s_true[keep] == s_pred[keep])) if keep.any() else float("nan")


# ----------------------------------------------------------------------------
# STAGE 2: analysis
# ----------------------------------------------------------------------------
def analyze():
    rows, tests = [], []
    pred_dir = os.path.join(OUTPUT_DIR, "preds")
    files = sorted(f for f in os.listdir(pred_dir) if f.endswith(".npz")) if os.path.isdir(pred_dir) else []
    if not files:
        print("No prediction files found; run the prediction stage first.")
        return
    for f in files:
        tk, hs = f[:-4].rsplit("_h", 1)
        h = int(hs)
        z = np.load(os.path.join(pred_dir, f))
        y, base, origin = z["y"], z["base"], z["origin"]
        models = [m for m in BASELINES + DL_MODELS if m in z.files]
        for m in models:
            for k in sorted(set(origin)) + ["pooled"]:
                msk = np.ones(len(y), bool) if k == "pooled" else origin == k
                rmse, mae, mape = metrics(y[msk], z[m][msk])
                rmse_n, mae_n, _ = metrics(y[msk], z["naive"][msk])
                rows.append({"ticker": tk, "horizon": h, "model": m, "origin": k, "n": int(msk.sum()),
                             "rmse": rmse, "mae": mae, "mape": mape, "rel_rmse": rmse / rmse_n, "rel_mae": mae / mae_n,
                             "dir_acc": dir_acc(y[msk], z[m][msk], base[msk]) if m != "naive" else np.nan})
            if m != "naive":
                s, p = dm_test(y, z[m], z["naive"], h)
                tests.append({"ticker": tk, "horizon": h, "comparison": f"{m} vs naive", "model": m,
                              "dm_stat": s, "p": p})
        for a in ("LSTM", "GRU"):
            if "MGU" in z.files and a in z.files:
                s, p = dm_test(y, z["MGU"], z[a], h)
                tests.append({"ticker": tk, "horizon": h, "comparison": f"MGU vs {a}", "model": "MGU", "dm_stat": s, "p": p})
    res = pd.DataFrame(rows)
    dm = pd.DataFrame(tests)
    dm["p_holm"] = np.nan
    for (h, comp_kind), idx in dm.groupby(["horizon", dm["comparison"].str.endswith("vs naive")]).groups.items():
        dm.loc[idx, "p_holm"] = holm(dm.loc[idx, "p"].values)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    res.to_csv(os.path.join(OUTPUT_DIR, "metrics_by_block.csv"), index=False)
    dm.to_csv(os.path.join(OUTPUT_DIR, "dm_tests.csv"), index=False)

    pooled = res[res["origin"].astype(str) == "pooled"]
    pooled.to_csv(os.path.join(OUTPUT_DIR, "metrics_pooled_per_ticker.csv"), index=False)

    agg = []
    block = res[res["origin"].astype(str) != "pooled"]
    for (h, m), g in pooled.groupby(["horizon", "model"]):
        if m == "naive":
            continue
        gb = block[(block["horizon"] == h) & (block["model"] == m)]
        lr = np.log(g["rel_rmse"].values)
        try:
            w_p = float(stats.wilcoxon(lr).pvalue) if len(lr) >= 6 else float("nan")
        except ValueError:
            w_p = float("nan")
        sig = dm[(dm["horizon"] == h) & (dm["model"] == m) & (dm["comparison"] == f"{m} vs naive")]
        agg.append({"horizon": h, "model": m, "n_tickers": len(g),
                    "mean_rel_rmse": g["rel_rmse"].mean(), "median_rel_rmse": g["rel_rmse"].median(),
                    "tickers_better_than_naive": int((g["rel_rmse"] < 1).sum()),
                    "blocks_better_than_naive": f"{int((gb['rel_rmse'] < 1).sum())}/{len(gb)}",
                    "mean_rel_mae": g["rel_mae"].mean(), "mean_dir_acc": g["dir_acc"].mean(),
                    "wilcoxon_p_rel_rmse": w_p,
                    "n_better_raw_p05": int(((sig["p"] < 0.05) & (sig["dm_stat"] < 0)).sum()),
                    "n_better_holm_p05": int(((sig["p_holm"] < 0.05) & (sig["dm_stat"] < 0)).sum())})
    agg = pd.DataFrame(agg).sort_values(["horizon", "mean_rel_rmse"])
    agg.to_csv(os.path.join(OUTPUT_DIR, "aggregate_by_horizon.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n=== AGGREGATE (relative RMSE < 1 = better than naive) ===")
    print(agg.round(4).to_string(index=False))
    print("\n=== MGU vs LSTM/GRU (DM, Holm-corrected) ===")
    cmp_ = dm[dm["comparison"].isin(["MGU vs LSTM", "MGU vs GRU"])]
    if len(cmp_):
        print(cmp_.groupby(["horizon", "comparison"]).agg(n=("p", "size"), sig_raw=("p", lambda s: int((s < .05).sum())),
                                                          sig_holm=("p_holm", lambda s: int((s < .05).sum()))).to_string())
    plot_relative(pooled)
    print(f"\nTables and figure written to {OUTPUT_DIR}/")


def plot_relative(pooled):
    colors = {"drift": "#999999", "ar5": "#56B4E9", "ridge_ar": "#009E73", "hgb": "#CC79A7",
              "MGU": "#D55E00", "LSTM": "#0072B2", "GRU": "#E69F00"}
    labels = dict(BASELINE_LABEL, MGU="MGU", LSTM="LSTM", GRU="GRU")
    hs = sorted(pooled["horizon"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(4.6 * len(hs), 0.45 * pooled["ticker"].nunique() + 2.2),
                             sharey=True, squeeze=False)
    tickers = sorted(pooled["ticker"].unique())
    for ax, h in zip(axes[0], hs):
        g = pooled[pooled["horizon"] == h]
        for j, m in enumerate([m for m in colors if m in set(g["model"])]):
            gm = g[g["model"] == m].set_index("ticker").reindex(tickers)
            ax.scatter(gm["rel_rmse"], np.arange(len(tickers)) + (j - 3) * 0.08, s=22, color=colors[m], label=labels[m])
        ax.axvline(1, color="black", lw=1)
        ax.set_yticks(range(len(tickers)))
        ax.set_yticklabels([t.replace(".JK", "") for t in tickers])
        ax.invert_yaxis()
        ax.set_title(f"{h}-day horizon")
        ax.set_xlabel("RMSE relative to naive (< 1 = better)")
        ax.grid(axis="x", alpha=0.3)
    axes[0][0].legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_relative_rmse.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if STAGE == "all":
        predict_all()
    analyze()
