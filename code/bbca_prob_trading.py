"""
bbca_prob_trading.py  -  From point forecasts to trading value: probabilistic MGU for risk-aware stock prediction
=================================================================================================================
Put this file in the SAME folder as bbca_mgu_tuned.py (it re-uses the MGU cell and the tuned hyperparameters in
results_tuned_full) and run

    python bbca_prob_trading.py

Motivation. The point-forecast benchmark (MGU vs LSTM vs GRU) found that no model beats the naive last-value forecast
significantly. This script changes WHAT is evaluated: instead of the accuracy of a price, it evaluates (a) whether the
model gives well-calibrated predictive distributions / prediction intervals and (b) whether those forecasts add value in
a decision (trading signal, position sizing, Sharpe ratio net of costs).

Pipeline (per stock, horizon h in {1, 3, 7}, rolling-origin block; models MGU, LSTM, GRU - same protocol for all)
  1. QUANTILE RNN: the recurrent network outputs K quantiles of the h-day log-return (pinball loss, non-crossing output).
  2. CONFORMAL: split conformalized quantile regression (CQR, Romano et al. 2019) on a chronological calibration set that
     is NOT used for training or early stopping, plus an online adaptive version (ACI, Gibbs & Candes 2021) that
     tracks non-stationarity (labels arrive h days late, which is respected).
  3. INTERVAL BASELINES: Gaussian with constant volatility, Gaussian with EWMA (RiskMetrics) volatility, historical simulation.
  4. METRICS: coverage (PICP), width, interval (Winkler) score, pinball loss, Kupiec test, DM test on pinball loss.
  5. TRADING: signals and sizing derived from the forecasts (sign, probability gate, probability sizing, conformal gate,
     volatility targeting from the interval), overlapping-tranche backtest with transaction costs; Sharpe, return,
     max drawdown, turnover; compared with buy-and-hold, EWMA volatility-targeted buy-and-hold and momentum;
     stationary-bootstrap tests of the Sharpe difference and cross-sectional Wilcoxon tests, Holm-corrected.

Outputs (results_prob/): interval_metrics.csv, interval_pooled.csv, pinball_tests.csv, trading_metrics.csv,
trading_pooled.csv, sharpe_tests.csv, fig_coverage.png, fig_interval_bbca.png, fig_equity_bbca.png, fig_sharpe_diff.png.

RESUMABLE: every model fit group is cached in results_prob/cache; run again after an interruption. STAGE = "analyze"
rebuilds the tables and figures only. Runtime (laptop CPU): about as long as bbca_multi_eval.py (10 stocks x 3 origins x
3 horizons x 3 models x 2 seeds = 540 fits, about 4 hours). Use QUICK_TEST = True first (a few minutes).
Prices: reads data_multi/<TICKER>.csv (created by bbca_multi_eval.py) or downloads with yfinance.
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

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
QUICK_TEST = False
TICKERS = ["BBCA.JK", "BBRI.JK", "BMRI.JK", "BBNI.JK", "TLKM.JK",
           "ASII.JK", "UNVR.JK", "ICBP.JK", "ADRO.JK", "ANTM.JK"]
DATA_DIR = "data_multi"
START, END = "2013-01-01", None
HORIZONS = [1, 3, 7]
N_ORIGINS = 3                         # consecutive test blocks (expanding window)
TEST_LEN = 250                        # trading days per block
MIN_TRAIN = 600
MODELS = ["MGU", "LSTM", "GRU"]
SEEDS = [42, 43]                      # quantile forecasts are averaged over seeds
PARAMS_DIR = "results_tuned_full"     # BBCA-tuned hyperparameters (best_params_return_h<h>_<model>.json)
DEFAULT_PARAMS = {"units": 114, "dropout": 0.135, "lr": 6.661e-3, "look_back": 50,
                  "batch_size": 32, "n_layers": 1, "loss": "mse"}
QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
LEVELS = {0.90: (0, 6), 0.80: (1, 5)}  # nominal coverage -> (lower, upper) index in QUANTILES
ALPHA_OF = {0.90: 0.10, 0.80: 0.20}
ACI_GAMMA = 0.02
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15     # the rest of the known samples is the calibration set (most recent)
# trading
COST_BPS = [0, 20, 40]                # one-way transaction cost per unit of turnover, in basis points
MAIN_COST = 20
P_THRESH = 0.55                       # probability gate: long if P(return > 0) >= P_THRESH
SIGMA_TARGET_ANNUAL = 0.15            # volatility target (annualized); positions are capped at 1 (no leverage)
EWMA_LAMBDA = 0.94
HIST_WINDOW = 500
PRIMARY = ["sign_LO", "volt_only"]    # pre-specified primary strategies (Holm correction is applied to these)
N_BOOT = 1000
BOOT_BLOCK = 10
MAX_FFILL_DAYS = 3
OUTLIER_THRESHOLD = 0.20
RESUME = True
STAGE = "all"                         # "all" | "predict" | "analyze"
OUTPUT_DIR = "results_prob_quick" if QUICK_TEST else "results_prob"
FAKE_DL = os.environ.get("FAKE_DL") == "1"   # developer switch: synthetic forecasts instead of TensorFlow fits

if QUICK_TEST:
    TICKERS, HORIZONS, N_ORIGINS, TEST_LEN, SEEDS, N_BOOT = TICKERS[:2], [1], 1, 150, [42], 200
    RESUME = False

Z = {q: float(stats.norm.ppf(q)) for q in QUANTILES}
SQRT252 = np.sqrt(252.0)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ----------------------------------------------------------------------------
# DATA (same cleaning as bbca_multi_eval.py)
# ----------------------------------------------------------------------------
def load_prices(ticker):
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


def prepare_split(prices, h, look_back, t0, t1):
    """Train / validation (early stopping) / calibration (conformal) / test, chronological, with an embargo of h days
    between the parts, so that no target overlaps the next part. Scalers are fitted on the training part only."""
    n = len(prices)
    logp = np.log(prices)
    r1 = np.zeros(n)
    r1[1:] = np.diff(logp)
    t_all = np.arange(look_back, n - h)
    t_known = t_all[t_all <= t0 - h]
    m = len(t_known)
    i1, i2 = int(TRAIN_FRAC * m), int((TRAIN_FRAC + VAL_FRAC) * m)
    ts = {"train": t_known[:max(i1 - h, 1)], "val": t_known[i1:max(i2 - h, i1 + 1)], "cal": t_known[i2:],
          "test": t_all[(t_all >= t0) & (t_all < t1)]}
    in_sc = StandardScaler().fit(r1[1:ts["train"][-1] + 1].reshape(-1, 1))
    feat = in_sc.transform(r1.reshape(-1, 1)).ravel()
    yr = lambda t: logp[t + h] - logp[t]
    out_sc = StandardScaler().fit(yr(ts["train"]).reshape(-1, 1))
    d = {"ts": ts, "out_sc": out_sc}
    for name, t in ts.items():
        d[f"X_{name}"] = np.stack([feat[i - look_back + 1: i + 1] for i in t])[:, :, None]
        d[f"y_{name}"] = out_sc.transform(yr(t).reshape(-1, 1)).ravel()      # standardized target (training scale)
        d[f"ret_{name}"] = yr(t)                                              # h-day log-return
    return d


# ----------------------------------------------------------------------------
# QUANTILE RECURRENT NETWORK (MGU / LSTM / GRU)
# ----------------------------------------------------------------------------
_BASE = None


def base_module():
    global _BASE
    if _BASE is None:
        import bbca_mgu_tuned as b
        if QUICK_TEST:
            b.EPOCHS = 3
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


def build_qmodel(b, kind, input_shape, p):
    tf, layers, models = b.tf, b.layers, b.models
    K = len(QUANTILES)
    qt = tf.constant([QUANTILES], dtype=tf.float32)

    def pinball(y_true, y_pred):
        y = tf.reshape(tf.cast(y_true, tf.float32), (-1, 1))
        e = y - y_pred
        return tf.reduce_mean(tf.maximum(qt * e, (qt - 1.0) * e))

    inp = layers.Input(shape=input_shape)
    x = inp
    for i in range(p["n_layers"]):
        last = i == p["n_layers"] - 1
        if kind == "MGU":
            x = layers.RNN(b.MGUCell(p["units"]), return_sequences=not last)(x)
        elif kind == "LSTM":
            x = layers.LSTM(p["units"], return_sequences=not last)(x)
        else:
            x = layers.GRU(p["units"], return_sequences=not last)(x)
    x = layers.Dropout(p["dropout"])(x)
    z = layers.Dense(K)(x)
    # non-crossing quantiles: first output + cumulative sum of positive increments
    out = layers.Lambda(lambda z_: tf.concat([z_[:, :1], z_[:, :1] + tf.cumsum(tf.nn.softplus(z_[:, 1:]), axis=1)],
                                             axis=1))(z)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(p["lr"], clipnorm=b.CLIPNORM), loss=pinball)
    return model


def run_qdl(prices, h, t0, t1, kind, p, seeds):
    """Returns dict with the averaged h-day log-return quantiles on the calibration and test sets."""
    d = prepare_split(prices, h, p["look_back"], t0, t1)
    if FAKE_DL:
        return fake_q(prices, h, d, kind)
    b = base_module()
    qc, qt_ = [], []
    for s in seeds:
        b.set_seed(s)
        model = build_qmodel(b, kind, d["X_train"].shape[1:], p)
        es = b.tf.keras.callbacks.EarlyStopping("val_loss", patience=b.PATIENCE, restore_best_weights=True)
        model.fit(d["X_train"], d["y_train"], validation_data=(d["X_val"], d["y_val"]), epochs=b.EPOCHS,
                  batch_size=p["batch_size"], callbacks=[es], verbose=0)
        for X, store in ((d["X_cal"], qc), (d["X_test"], qt_)):
            z = model.predict(X, verbose=0)
            store.append(z * d["out_sc"].scale_[0] + d["out_sc"].mean_[0])    # back to log-return units
        b.tf.keras.backend.clear_session()
    q_cal = np.sort(np.mean(qc, axis=0), axis=1)
    q_test = np.sort(np.mean(qt_, axis=0), axis=1)
    return {"t_cal": d["ts"]["cal"], "q_cal": q_cal, "y_cal": d["ret_cal"],
            "t_test": d["ts"]["test"], "q_test": q_test, "y_test": d["ret_test"]}


def fake_q(prices, h, d, kind):
    """Developer-only: overconfident Gaussian quantiles with a weak signal, to test the analysis without TensorFlow."""
    rng = np.random.default_rng(abs(hash(kind)) % 2 ** 31)
    logp = np.log(prices)
    r1 = np.r_[0.0, np.diff(logp)]
    sd = pd.Series(r1).rolling(40, min_periods=10).std().bfill().values
    out = {}
    for name in ("cal", "test"):
        t = d["ts"][name]
        mu = 0.02 * (r1[t] / (sd[t] + 1e-9)) * sd[t] * h
        s = 0.75 * sd[t] * np.sqrt(h)
        q = mu[:, None] + s[:, None] * np.array([Z[x] for x in QUANTILES])[None, :]
        out[name] = q + rng.normal(0, 0.1, q.shape) * s[:, None]
    return {"t_cal": d["ts"]["cal"], "q_cal": np.sort(out["cal"], axis=1), "y_cal": d["ret_cal"],
            "t_test": d["ts"]["test"], "q_test": np.sort(out["test"], axis=1), "y_test": d["ret_test"]}


# ----------------------------------------------------------------------------
# STAGE 1: predictions (cached per ticker / horizon / block / model)
# ----------------------------------------------------------------------------
def cache_path(tk, h, k, kind):
    return os.path.join(OUTPUT_DIR, "cache", f"{tk.replace('.', '_')}_h{h}_b{k}_{kind}.npz")


def predict_all():
    os.makedirs(os.path.join(OUTPUT_DIR, "cache"), exist_ok=True)
    t_start = time.time()
    for tk in TICKERS:
        df = load_prices(tk)
        if df is None:
            continue
        prices = df["Close"].values.astype(float)
        for h in HORIZONS:
            for k, (t0, t1) in enumerate(blocks(len(prices), h)):
                if t0 < MIN_TRAIN:
                    print(f"  {tk} h={h} block {k}: not enough history -> skipped")
                    continue
                for kind in MODELS:
                    path = cache_path(tk, h, k, kind)
                    if RESUME and os.path.exists(path):
                        continue
                    p = load_params(kind, h)
                    t_fit = time.time()
                    r = run_qdl(prices, h, t0, t1, kind, p, SEEDS)
                    np.savez(path, **r)
                    print(f"  {tk} h={h} block {k} {kind}: done in {time.time() - t_fit:.0f}s "
                          f"(total {(time.time() - t_start) / 60:.1f} min)")


# ----------------------------------------------------------------------------
# STAGE 2: intervals
# ----------------------------------------------------------------------------
def cqr_static(lo_cal, hi_cal, y_cal, lo_t, hi_t, alpha):
    s = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    qhat = np.sort(s)[min(k, n) - 1]
    return lo_t - qhat, hi_t + qhat


def cqr_aci(lo_cal, hi_cal, y_cal, lo_t, hi_t, y_t, alpha, h, gamma=ACI_GAMMA):
    """Adaptive conformal inference on CQR scores; the label of origin j is known at origin i when j + h <= i."""
    pool = list(np.maximum(lo_cal - y_cal, y_cal - hi_cal))
    s_test = np.maximum(lo_t - y_t, y_t - hi_t)
    n = len(y_t)
    a_t = alpha
    lo, hi, err = np.empty(n), np.empty(n), np.zeros(n)
    for i in range(n):
        j = i - h
        if j >= 0:
            pool.append(s_test[j])
            a_t += gamma * (alpha - err[j])
        level = min(max(1.0 - a_t, 0.0), 1.0)
        qhat = np.quantile(pool, level, method="higher")
        lo[i], hi[i] = lo_t[i] - qhat, hi_t[i] + qhat
        err[i] = float(y_t[i] < lo[i] or y_t[i] > hi[i])
    return lo, hi


def ewma_sigma(r1, lam=EWMA_LAMBDA, init=30):
    n = len(r1)
    s2 = np.empty(n)
    s2[:init] = np.var(r1[1:init + 1])
    for i in range(init, n):
        s2[i] = lam * s2[i - 1] + (1 - lam) * r1[i] ** 2
    return np.sqrt(s2)


def baseline_quantiles(prices, h, t0, t_test):
    """Quantiles of the h-day log-return for the test origins: constant-vol Gaussian, EWMA-vol Gaussian, hist. simulation."""
    logp = np.log(prices)
    r1 = np.r_[0.0, np.diff(logp)]
    z = np.array([Z[q] for q in QUANTILES])
    rh = np.full(len(prices), np.nan)
    rh[:len(prices) - h] = logp[h:] - logp[:-h]          # rh[t] = realized h-day return from origin t
    hist = rh[1:t0 - h + 1]
    out = {"Gauss-const": np.tile(np.nanstd(hist) * z, (len(t_test), 1))}
    sd = ewma_sigma(r1)
    out["Gauss-EWMA"] = (sd[t_test] * np.sqrt(h))[:, None] * z[None, :]
    hs = np.empty((len(t_test), len(QUANTILES)))
    for i, t in enumerate(t_test):
        w = rh[max(1, t - h - HIST_WINDOW + 1): t - h + 1]
        hs[i] = np.quantile(w, QUANTILES)
    out["HistSim"] = hs
    return out, sd


def pinball_loss(y, q):
    qs = np.array(QUANTILES)[None, :]
    e = y[:, None] - q
    return np.maximum(qs * e, (qs - 1) * e).mean(axis=1)


def interval_stats(y, lo, hi, alpha):
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    score = width + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    n, x = len(y), int((~cover).sum())
    p = alpha
    # Kupiec unconditional-coverage likelihood-ratio test
    if x in (0, n):
        ll1 = 0.0
    else:
        ll1 = x * np.log(x / n) + (n - x) * np.log(1 - x / n)
    ll0 = x * np.log(p) + (n - x) * np.log(1 - p)
    lr = -2 * (ll0 - ll1)
    return {"coverage": float(cover.mean()), "width_pct": float(100 * width.mean()), "winkler_pct": float(100 * score.mean()),
            "kupiec_p": float(1 - stats.chi2.cdf(max(lr, 0), 1))}


def dm_loss(d, h):
    """DM test on a loss differential series d (negative = first model better); HAC with h-1 lags, HLN correction."""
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
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


# ----------------------------------------------------------------------------
# STAGE 3: trading backtest (overlapping tranches: the position taken at origin t is held for h days with weight 1/h)
# ----------------------------------------------------------------------------
def exposure(pos, h):
    """pos[i] = position decided at origin i (consecutive origins). Returns exposure e[d] for days with all h tranches."""
    n = len(pos)
    c = np.r_[0.0, np.cumsum(pos)]
    # day index k = 0..n-h : tranches origins k .. k+h-1  ->  day return from (origin k+h-1) to (k+h)
    return np.array([(c[k + h] - c[k]) / h for k in range(n - h + 1)])


def backtest(pos, h, simple_ret_daily, cost_bps):
    """simple_ret_daily[k] = return of the day following origin (k + h - 1), aligned with exposure()."""
    e = exposure(pos, h)
    gross = e * simple_ret_daily
    turn = np.r_[0.0, np.abs(np.diff(e))]
    net = gross - cost_bps / 1e4 * turn
    return net, gross, turn


def perf(net, turn):
    mu, sd = net.mean(), net.std(ddof=1)
    eq = np.cumprod(1 + net)
    dd = (eq / np.maximum.accumulate(eq) - 1).min()
    return {"ann_return": float(mu * 252), "ann_vol": float(sd * SQRT252), "sharpe": float(mu / sd * SQRT252) if sd > 0 else np.nan,
            "max_drawdown": float(dd), "turnover_per_year": float(turn.mean() * 252), "n_days": int(len(net))}


def stationary_boot_idx(n, B, mean_block, rng):
    p = 1.0 / mean_block
    idx = np.empty((B, n), dtype=np.int32)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    starts = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def sharpe_diff_boot(a, b, rng):
    """Stationary-bootstrap p-value for H0: Sharpe(a) == Sharpe(b) (paired daily returns)."""
    n = len(a)
    sh = lambda x: x.mean(axis=-1) / (x.std(axis=-1, ddof=1) + 1e-12)
    d_hat = sh(a) - sh(b)
    idx = stationary_boot_idx(n, N_BOOT, BOOT_BLOCK, rng)
    d_b = sh(a[idx]) - sh(b[idx])
    p = float(np.mean(np.abs(d_b - d_hat) >= abs(d_hat)))
    return float(d_hat * SQRT252), max(p, 1.0 / (N_BOOT + 1))


def p_up_from_quantiles(q):
    """P(return > 0) by linear interpolation of the quantile function (q: n x K, increasing)."""
    lv = np.array(QUANTILES)
    out = np.empty(len(q))
    for i in range(len(q)):
        out[i] = 1.0 - np.interp(0.0, q[i], lv, left=0.0, right=1.0)
    return out


# ----------------------------------------------------------------------------
# ANALYSIS
# ----------------------------------------------------------------------------
def load_group(tk, h, prices):
    """Concatenates the test blocks of one stock/horizon: returns dict with model quantiles, intervals, baselines."""
    bl = blocks(len(prices), h)
    G = {"t": [], "y": []}
    per = {m: {"q": [], "raw": {}, "cqr": {}, "aci": {}} for m in MODELS}
    for m in MODELS:
        for lv in LEVELS:
            for key in ("raw", "cqr", "aci"):
                per[m][key][lv] = ([], [])
    base = {k: [] for k in ("Gauss-const", "Gauss-EWMA", "HistSim")}
    ewma_aci = {lv: ([], []) for lv in LEVELS}     # control: the same ACI procedure applied to the Gaussian-EWMA interval
    sd_list = []
    for k, (t0, t1) in enumerate(bl):
        if t0 < MIN_TRAIN:
            continue
        files = {m: cache_path(tk, h, k, m) for m in MODELS}
        if not all(os.path.exists(f) for f in files.values()):
            continue
        data = {m: np.load(files[m]) for m in MODELS}
        t_test, y = data[MODELS[0]]["t_test"], data[MODELS[0]]["y_test"]
        G["t"].append(t_test)
        G["y"].append(y)
        bq, sd = baseline_quantiles(prices, h, t0, t_test)
        for kname in base:
            base[kname].append(bq[kname])
        sd_list.append(sd[t_test])
        bq_cal, _ = baseline_quantiles(prices, h, t0, data[MODELS[0]]["t_cal"])
        for lv, (il, ih) in LEVELS.items():
            qc, qe = bq_cal["Gauss-EWMA"], bq[ "Gauss-EWMA"]
            l_, h_ = cqr_aci(qc[:, il], qc[:, ih], data[MODELS[0]]["y_cal"], qe[:, il], qe[:, ih], y, ALPHA_OF[lv], h)
            ewma_aci[lv][0].append(l_); ewma_aci[lv][1].append(h_)
        for m in MODELS:
            z = data[m]
            per[m]["q"].append(z["q_test"])
            for lv, (il, ih) in LEVELS.items():
                lo_t, hi_t = z["q_test"][:, il], z["q_test"][:, ih]
                lo_c, hi_c = z["q_cal"][:, il], z["q_cal"][:, ih]
                a = ALPHA_OF[lv]
                per[m]["raw"][lv][0].append(lo_t); per[m]["raw"][lv][1].append(hi_t)
                l1, h1 = cqr_static(lo_c, hi_c, z["y_cal"], lo_t, hi_t, a)
                per[m]["cqr"][lv][0].append(l1); per[m]["cqr"][lv][1].append(h1)
                l2, h2 = cqr_aci(lo_c, hi_c, z["y_cal"], lo_t, hi_t, y, a, h)
                per[m]["aci"][lv][0].append(l2); per[m]["aci"][lv][1].append(h2)
    if not G["t"]:
        return None
    cat = lambda L: np.concatenate(L, axis=0)
    out = {"t": cat(G["t"]), "y": cat(G["y"]), "sd_daily": cat(sd_list), "base": {k: cat(v) for k, v in base.items()}, "models": {},
           "ewma_aci": {lv: (cat(a), cat(b)) for lv, (a, b) in ewma_aci.items()}}
    for m in MODELS:
        out["models"][m] = {"q": cat(per[m]["q"])}
        for key in ("raw", "cqr", "aci"):
            out["models"][m][key] = {lv: (cat(per[m][key][lv][0]), cat(per[m][key][lv][1])) for lv in LEVELS}
    return out


def analyze():
    rng = np.random.default_rng(12345)
    rows_int, rows_pin, rows_trd, rows_sh = [], [], [], []
    store = {}
    for tk in TICKERS:
        df = load_prices(tk)
        if df is None:
            continue
        prices = df["Close"].values.astype(float)
        dates = df["Date"].values
        logp = np.log(prices)
        simple = np.r_[np.nan, prices[1:] / prices[:-1] - 1.0]
        for h in HORIZONS:
            G = load_group(tk, h, prices)
            if G is None:
                continue
            t, y = G["t"], G["y"]
            if not np.all(np.diff(t) == 1):
                # blocks are contiguous by construction; guard against partially cached groups
                print(f"  {tk} h={h}: test origins not contiguous -> skipped"); continue
            n = len(t)
            # ---------- interval metrics ----------
            methods = {}
            for m in MODELS:
                for key, lab in (("raw", "raw"), ("cqr", "CQR"), ("aci", "CQR-ACI")):
                    methods[f"{m}-{lab}"] = {lv: G["models"][m][key][lv] for lv in LEVELS}
            for bname in G["base"]:
                q = G["base"][bname]
                methods[bname] = {lv: (q[:, il], q[:, ih]) for lv, (il, ih) in LEVELS.items()}
            methods["Gauss-EWMA-ACI"] = G["ewma_aci"]
            for name, iv in methods.items():
                for lv in LEVELS:
                    s = interval_stats(y, iv[lv][0], iv[lv][1], ALPHA_OF[lv])
                    rows_int.append({"ticker": tk, "h": h, "method": name, "nominal": lv, **s})
            # ---------- pinball loss of the quantile sets ----------
            Lb = pinball_loss(y, G["base"]["Gauss-EWMA"])
            qsets = {m: G["models"][m]["q"] for m in MODELS}
            qsets.update(G["base"])
            for name, q in qsets.items():
                L = pinball_loss(y, q)
                stat, p = (np.nan, np.nan) if name == "Gauss-EWMA" else dm_loss(L - Lb, h)
                rows_pin.append({"ticker": tk, "h": h, "method": name, "pinball_x1e4": float(1e4 * L.mean()),
                                 "rel_to_gauss_ewma": float(L.mean() / Lb.mean()), "dm_vs_gauss_ewma_p": p})
            # ---------- trading ----------
            # returns aligned with exposure(): day following origin (t[k+h-1]) i.e. index t[k+h-1]+1 in the price array
            k_idx = np.arange(n - h + 1)
            day = t[k_idx + h - 1] + 1
            r_day = simple[day]
            sig_d = G["sd_daily"]
            sig_target = SIGMA_TARGET_ANNUAL / SQRT252
            strategies = {}
            strategies["buy_hold"] = np.ones(n)
            strategies["volt_bh"] = np.minimum(1.0, sig_target / sig_d)
            mom = (logp[t] - logp[t - h]) > 0
            strategies["momentum_LO"] = mom.astype(float)
            for m in MODELS:
                q = G["models"][m]["q"]
                med = q[:, QUANTILES.index(0.5)]
                pu = p_up_from_quantiles(q)
                lo90, hi90 = G["models"][m]["aci"][0.90]
                lo80, _ = G["models"][m]["aci"][0.80]
                sig_m = np.maximum((hi90 - lo90) / (2 * 1.645) / np.sqrt(h), 1e-6)   # daily vol implied by the conformal interval
                vt = np.minimum(1.0, sig_target / sig_m)
                strategies[f"{m}|sign_LO"] = (med > 0).astype(float)
                strategies[f"{m}|sign_LS"] = np.sign(med)
                strategies[f"{m}|prob_gate"] = (pu >= P_THRESH).astype(float)
                strategies[f"{m}|prob_size"] = np.clip(2 * (pu - 0.5), 0, 1)
                strategies[f"{m}|cp_gate"] = (lo80 > 0).astype(float)
                strategies[f"{m}|volt_sign"] = (med > 0) * vt
                strategies[f"{m}|volt_only"] = vt
            nets = {}
            for name, pos in strategies.items():
                for c in COST_BPS:
                    net, gross, turn = backtest(pos, h, r_day, c)
                    nets[(name, c)] = net
                    mdl, strat = (name.split("|") + [name])[:2] if "|" in name else ("-", name)
                    if "|" not in name:
                        mdl, strat = "-", name
                    rows_trd.append({"ticker": tk, "h": h, "model": mdl, "strategy": strat, "cost_bps": c,
                                     "mean_exposure": float(exposure(pos, h).mean()), **perf(net, turn)})
            bh = nets[("buy_hold", MAIN_COST)]
            for name in strategies:
                if name == "buy_hold":
                    continue
                d, p = sharpe_diff_boot(nets[(name, MAIN_COST)], bh, rng)
                mdl, strat = name.split("|") if "|" in name else ("-", name)
                rows_sh.append({"ticker": tk, "h": h, "model": mdl, "strategy": strat, "vs": "buy_hold",
                                "d_sharpe": d, "p_boot": p})
            if "volt_bh" in strategies:
                for m in MODELS:
                    nm = f"{m}|volt_only"
                    d, p = sharpe_diff_boot(nets[(nm, MAIN_COST)], nets[("volt_bh", MAIN_COST)], rng)
                    rows_sh.append({"ticker": tk, "h": h, "model": m, "strategy": "volt_only", "vs": "volt_bh",
                                    "d_sharpe": d, "p_boot": p})
            store[(tk, h)] = {"dates": dates[day], "nets": {k: v for k, v in nets.items() if k[1] == MAIN_COST},
                              "dates_t": dates[t + h], "y": y, "methods": methods, "sd": G["sd_daily"], "n": n}
    if not rows_int:
        print("No cached predictions found: run with STAGE = 'all' first."); return
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    I = pd.DataFrame(rows_int); I.to_csv(os.path.join(OUTPUT_DIR, "interval_metrics.csv"), index=False)
    Pn = pd.DataFrame(rows_pin); Pn.to_csv(os.path.join(OUTPUT_DIR, "pinball_tests.csv"), index=False)
    T = pd.DataFrame(rows_trd); T.to_csv(os.path.join(OUTPUT_DIR, "trading_metrics.csv"), index=False)
    S = pd.DataFrame(rows_sh)
    # Holm over the pre-specified primary strategies, within horizon and benchmark (all models/tickers)
    S["p_holm"] = np.nan
    prim = S["strategy"].isin(PRIMARY)
    for (h, vs), g in S[prim].groupby(["h", "vs"]):
        S.loc[g.index, "p_holm"] = holm(g["p_boot"].values)
    S.to_csv(os.path.join(OUTPUT_DIR, "sharpe_tests.csv"), index=False)

    # pooled tables
    Ip = (I.groupby(["h", "method", "nominal"]).agg(coverage=("coverage", "mean"), width_pct=("width_pct", "mean"),
          winkler_pct=("winkler_pct", "mean"), kupiec_reject_share=("kupiec_p", lambda s: float((s < 0.05).mean())),
          n_stocks=("ticker", "nunique")).reset_index())
    Ip.to_csv(os.path.join(OUTPUT_DIR, "interval_pooled.csv"), index=False)
    Tm = T[T["cost_bps"] == MAIN_COST]
    Tp = (Tm.groupby(["h", "model", "strategy"]).agg(sharpe=("sharpe", "mean"), ann_return=("ann_return", "mean"),
          ann_vol=("ann_vol", "mean"), max_drawdown=("max_drawdown", "mean"), turnover=("turnover_per_year", "mean"),
          exposure=("mean_exposure", "mean"), n_stocks=("ticker", "nunique")).reset_index())
    # cross-sectional Wilcoxon of the Sharpe difference vs buy-and-hold
    wl = []
    for (h, mdl, strat), g in S[S["vs"] == "buy_hold"].groupby(["h", "model", "strategy"]):
        d = g["d_sharpe"].values
        p = stats.wilcoxon(d).pvalue if len(d) >= 6 and np.any(d != 0) else np.nan
        wl.append({"h": h, "model": mdl, "strategy": strat, "mean_d_sharpe_vs_bh": float(d.mean()),
                   "share_positive": float((d > 0).mean()), "wilcoxon_p": p})
    Tp = Tp.merge(pd.DataFrame(wl), on=["h", "model", "strategy"], how="left")
    Tp.to_csv(os.path.join(OUTPUT_DIR, "trading_pooled.csv"), index=False)

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print("\n=== Interval calibration, pooled over stocks (nominal 90%) ===")
    print(Ip[Ip["nominal"] == 0.90].pivot(index="method", columns="h", values="coverage").round(3).to_string())
    print("\n=== Mean width (% of price) at nominal 90% ===")
    print(Ip[Ip["nominal"] == 0.90].pivot(index="method", columns="h", values="width_pct").round(2).to_string())
    print("\n=== Winkler (interval) score, % of price, nominal 90% (lower is better) ===")
    print(Ip[Ip["nominal"] == 0.90].pivot(index="method", columns="h", values="winkler_pct").round(2).to_string())
    print("\n=== Pinball loss relative to Gauss-EWMA (mean over stocks; <1 better) ===")
    print(Pn.groupby(["method", "h"])["rel_to_gauss_ewma"].mean().unstack().round(4).to_string())
    print(f"\n=== Trading, cost {MAIN_COST} bp: mean Sharpe over stocks ===")
    print(Tp.pivot_table(index=["model", "strategy"], columns="h", values="sharpe").round(2).to_string())
    print("\n=== Primary strategies: Sharpe difference vs buy-and-hold (mean over stocks), Wilcoxon p ===")
    print(Tp[Tp["strategy"].isin(PRIMARY)][["h", "model", "strategy", "mean_d_sharpe_vs_bh", "share_positive", "wilcoxon_p"]].round(3).to_string(index=False))
    make_figures(I, Tm, S, store)


# ----------------------------------------------------------------------------
# FIGURES
# ----------------------------------------------------------------------------
COL = {"MGU": "#D55E00", "LSTM": "#0072B2", "GRU": "#009E73", "Gauss-const": "#999999", "Gauss-EWMA": "#444444", "HistSim": "#CC79A7"}


def save_fig(fig, name, dpi=300):
    """Save a figure; never let a file-system problem abort the analysis (tables are already written)."""
    path = os.path.join(OUTPUT_DIR, name)
    for p in (path, os.path.join(OUTPUT_DIR, "alt_" + name)):
        try:
            if os.path.exists(p):
                os.remove(p)
            fig.savefig(p, dpi=dpi)
            return
        except OSError as e:
            print(f"  WARNING: could not save {p}: {e}")
    print(f"  WARNING: figure {name} skipped")


def make_figures(I, Tm, S, store):
    # 1. coverage: nominal 90% (and 80%) for raw / CQR / ACI of MGU and baselines
    sub = I.groupby(["h", "method", "nominal"])["coverage"].mean().reset_index()
    hs = sorted(sub["h"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(4.2 * len(hs), 4.0), sharey=True, squeeze=False)
    order = [f"MGU-{x}" for x in ("raw", "CQR", "CQR-ACI")] + ["LSTM-CQR-ACI", "GRU-CQR-ACI", "Gauss-const", "Gauss-EWMA", "Gauss-EWMA-ACI", "HistSim"]
    for ax, h in zip(axes[0], hs):
        for j, name in enumerate(order):
            for lv, mk in ((0.90, "o"), (0.80, "s")):
                v = sub[(sub["h"] == h) & (sub["method"] == name) & (sub["nominal"] == lv)]["coverage"]
                if len(v):
                    c = COL.get(name.split("-")[0], "#777")
                    ax.scatter(v.values[0], j, marker=mk, color=c, s=40, zorder=3)
        for lv in (0.80, 0.90):
            ax.axvline(lv, color="k", ls=":", lw=1)
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=8); ax.tick_params(labelleft=(ax is axes[0][0]))
        ax.set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold"); ax.set_xlabel("Empirical coverage")
        ax.grid(axis="x", alpha=0.25); ax.set_ylim(len(order) - 0.5, -0.5)
    fig.suptitle("Coverage of prediction intervals (dotted: nominal 80% and 90%; circle = 90%, square = 80%; mean over stocks)", fontsize=9)
    fig.tight_layout(); save_fig(fig, "fig_coverage.png"); plt.close(fig)

    # 2. interval example: first ticker, shortest horizon
    key = next((k for k in store if k[1] == min(HORIZONS)), None)
    if key:
        s = store[key]
        iv = s["methods"]["MGU-CQR-ACI"][0.90]
        K = min(120, s["n"])
        d = pd.to_datetime(s["dates_t"])[-K:]
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.fill_between(d, 100 * iv[0][-K:], 100 * iv[1][-K:], color=COL["MGU"], alpha=0.25, label="MGU CQR-ACI 90% interval")
        g = s["methods"]["Gauss-EWMA"][0.90]
        ax.plot(d, 100 * g[0][-K:], color="#444", lw=0.8, ls="--", label="Gaussian-EWMA 90% interval"); ax.plot(d, 100 * g[1][-K:], color="#444", lw=0.8, ls="--")
        ax.plot(d, 100 * s["y"][-K:], color="k", lw=1.0, label="Realized return")
        ax.axhline(0, color="#999", lw=0.6); ax.set_ylabel(f"{key[1]}-day log-return (%)"); ax.set_title(f"{key[0]}: last {K} test origins", loc="left", fontsize=10, fontweight="bold")
        ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.2)); ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); save_fig(fig, "fig_interval_bbca.png"); plt.close(fig)
        # 3. equity curves net of cost
        fig, ax = plt.subplots(figsize=(8, 3.6))
        dd = pd.to_datetime(s["dates"])
        for nm, c, ls in (("buy_hold", "#222", "-"), ("volt_bh", "#999", "--"), ("MGU|sign_LO", COL["MGU"], "-"), ("MGU|volt_only", COL["MGU"], "--"),
                          ("LSTM|sign_LO", COL["LSTM"], "-"), ("GRU|sign_LO", COL["GRU"], "-")):
            net = s["nets"].get((nm, MAIN_COST))
            if net is not None:
                ax.plot(dd, np.cumprod(1 + net), color=c, ls=ls, lw=1.1, label=nm.replace("|", " "))
        ax.set_ylabel(f"Growth of 1 (net of {MAIN_COST} bp)"); ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
        ax.set_title(f"{key[0]}, {key[1]}-day horizon", loc="left", fontsize=10, fontweight="bold"); ax.grid(alpha=0.25)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); save_fig(fig, "fig_equity_bbca.png"); plt.close(fig)
    # 4. Sharpe difference vs buy-and-hold per strategy (MGU), one dot per stock
    g = S[(S["vs"] == "buy_hold") & (S["model"].isin(["MGU", "-"]))]
    strats = list(g["strategy"].unique())
    hs = sorted(g["h"].unique())
    fig, axes = plt.subplots(1, len(hs), figsize=(4.2 * len(hs), 0.45 * len(strats) + 1.6), sharey=True, squeeze=False)
    for ax, h in zip(axes[0], hs):
        for j, st in enumerate(strats):
            v = g[(g["h"] == h) & (g["strategy"] == st)]["d_sharpe"].values
            ax.scatter(v, np.full(len(v), j), s=14, color="#D55E00", alpha=0.6, zorder=3)
            if len(v):
                ax.scatter([v.mean()], [j], marker="D", s=40, color="k", zorder=4)
        ax.axvline(0, color="k", lw=1); ax.set_yticks(range(len(strats))); ax.set_yticklabels(strats, fontsize=8); ax.tick_params(labelleft=(ax is axes[0][0]))
        ax.set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold"); ax.set_xlabel("Sharpe(strategy) - Sharpe(buy & hold)"); ax.grid(axis="x", alpha=0.25); ax.set_ylim(len(strats) - 0.5, -0.5)
    fig.suptitle(f"Sharpe difference vs buy-and-hold, net of {MAIN_COST} bp (dots: stocks; diamond: mean)", fontsize=9)
    fig.tight_layout(); save_fig(fig, "fig_sharpe_diff.png"); plt.close(fig)
    print(f"\nTables and figures saved in {OUTPUT_DIR}/")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if STAGE in ("all", "predict"):
        predict_all()
    if STAGE in ("all", "analyze"):
        analyze()


if __name__ == "__main__":
    main()
