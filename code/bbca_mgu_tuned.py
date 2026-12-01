"""
BBCA multi-horizon forecasting: tuned RNN-MGU vs. tuned LSTM / GRU, with two target definitions.

Experiment A (fair tuning)
  Optuna tunes MGU, LSTM and GRU separately for each horizon, with the SAME search space and trial budget.
  The objective is the RMSE on the VALIDATION set only (price scale). The test set is used once, at the end,
  with several seeds. The default hyperparameters of the previous study are enqueued as trial 0, so the tuned
  configuration is never worse than the default one on the validation set.

Experiment B (target definition)
  "level"  : input = scaled price window, target = scaled price at t+h (as in the previous script).
  "return" : input = window of standardized daily log-returns, target = standardized h-day log-return
             log(P[t+h] / P[t]); the price forecast is P[t] * exp(predicted return).
             A predicted return of 0 is the naive baseline (a scaled output of 0 corresponds to the small mean training
             return), so the model must add information to beat it.

Test set: identical for every look-back, mode, model and horizon (defined by target dates from REF_LOOK_BACK).
Extras: per-seed results, ensemble of seeds, Diebold-Mariano test against the naive baseline,
        default-vs-tuned comparison, resumable tuning (best parameters are saved after every study).

Requirements: numpy, pandas, scipy, scikit-learn, tensorflow, matplotlib, optuna
Run: python bbca_mgu_tuned.py   (set QUICK_TEST = True first to check that everything works, ~ few minutes)
"""

import os
import json
import time
import random

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import tensorflow as tf
from tensorflow.keras import layers, models

# ----------------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------------
CSV_PATH = "BBCA_Close_2013_2024.csv"
HORIZONS = [1, 3, 7]
TARGET_MODES = ["level", "return"]
MODELS_TO_RUN = ["MGU", "LSTM", "GRU"]
SEEDS = [42, 43, 44, 45, 46]          # seeds of the final evaluation
TRAIN_RATIO, VAL_RATIO = 0.7, 0.2     # remainder = test set
REF_LOOK_BACK = 50                    # defines the fixed split (same test targets for every look-back)
EPOCHS = 100
PATIENCE = 5
CLIPNORM = 1.0                        # gradient clipping for all models (stabilizes training)

PRICE_MULTIPLIER = 1                  # 1000 if the CSV is in thousand rupiah and you want rupiah
PRICE_UNIT = "IDR" if PRICE_MULTIPLIER == 1000 else "thousand IDR"

# Hyperparameters of the previous study (Optuna trial 32), used as the "default" configuration
DEFAULT_PARAMS = {"units": 114, "dropout": 0.135, "lr": 6.661e-3,
                  "look_back": 50, "batch_size": 32, "n_layers": 1, "loss": "mse"}
INCLUDE_DEFAULT = True                # also evaluate the default configuration (to show the gain from tuning)

# Tuning
USE_TUNING = True
N_TRIALS = 30
TUNE_SEEDS = [42]                     # seeds averaged in the objective ([42, 43] = less noise, 2x time)
TUNE_EPOCHS = 60
RESUME = True                         # reuse saved best parameters if they exist
SEARCH_SPACE = {
    "units": (16, 192),
    "dropout": (0.0, 0.5),
    "lr": (1e-4, 1e-2),
    "look_back": [20, 30, 50, 80, 120],
    "batch_size": [16, 32, 64],
    "n_layers": [1, 2],
    "loss": ["mse", "huber"],
}

# Data cleaning (same as the previous script)
MAX_FFILL_DAYS = 3
OUTLIER_THRESHOLD = 0.20
PRICE_BASIS_ADJUSTMENTS = [("2019-09-19", 5.0)]   # prices before this date are divided by the ratio
OFFICIAL_SPLITS = {"2021-10-13": 5.0}

# Quick smoke test: tiny run to verify the environment and the code path
QUICK_TEST = False
if QUICK_TEST:
    HORIZONS, SEEDS, MODELS_TO_RUN = [1], [42], ["MGU"]
    N_TRIALS, TUNE_EPOCHS, EPOCHS = 3, 5, 5
    RESUME = False

# Next-price forecast with the final model (beyond the last date in the data)
RUN_EVALUATION = False       # False = skip the evaluation and only run the forecast (takes a few minutes)
RUN_FORECAST = True
FORECAST_MODEL = "MGU"      # final model: "MGU", "LSTM", or "GRU"
FORECAST_MODE = "return"    # final target definition: "return" (recommended) or "level"
FORECAST_VAL_RATIO = 0.1    # last share of the samples used for early stopping when training the final model

OUTPUT_DIR = "results_tuned_quick" if QUICK_TEST else "results_tuned_full"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# UTILITIES AND DATA CLEANING
# ----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_data(path):
    df = pd.read_csv(path, sep=";", usecols=["Date", "Close"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    return df


def clean_data(df):
    """Invalid/duplicate/missing handling, price-basis adjustment, split check, flagging (see previous script)."""
    report = {"rows_raw": len(df)}
    df = df.copy()
    report["bad_dates_dropped"] = int(df["Date"].isna().sum())
    df = df.dropna(subset=["Date"])
    invalid = df["Close"].isna() | (df["Close"] <= 0)
    report["invalid_or_missing_close"] = int(invalid.sum())
    df.loc[invalid, "Close"] = np.nan
    report["duplicate_dates_removed"] = int(df.duplicated(subset="Date", keep="last").sum())
    df = df.drop_duplicates(subset="Date", keep="last").sort_values("Date").reset_index(drop=True)
    n_missing = int(df["Close"].isna().sum())
    df["Close"] = df["Close"].ffill(limit=MAX_FFILL_DAYS)
    report["missing_close_forward_filled"] = n_missing - int(df["Close"].isna().sum())
    report["rows_dropped_unfilled"] = int(df["Close"].isna().sum())
    df = df.dropna(subset=["Close"]).reset_index(drop=True)

    for date_str, ratio in PRICE_BASIS_ADJUSTMENTS:
        adj_date = pd.Timestamp(date_str)
        after = df.index[df["Date"] >= adj_date]
        if len(after) == 0 or after[0] == 0:
            print(f"WARNING: adjustment date {date_str} not inside the data range; no adjustment applied.")
            continue
        i = after[0]
        observed = df.loc[i - 1, "Close"] / df.loc[i, "Close"]
        if abs(observed / ratio - 1) > 0.10:
            print(f"WARNING: observed price ratio at {date_str} is {observed:.2f}, expected about {ratio}.")
        mask = df["Date"] < adj_date
        df.loc[mask, "Close"] = df.loc[mask, "Close"] / ratio
        report[f"rows_rebased_before_{date_str}"] = int(mask.sum())

    for date_str, ratio in OFFICIAL_SPLITS.items():
        idx = df.index[df["Date"] >= pd.Timestamp(date_str)]
        if len(idx) == 0 or idx[0] == 0:
            continue
        i = idx[0]
        observed = df.loc[i - 1, "Close"] / df.loc[i, "Close"]
        status = "OK (adjusted)" if observed < 1 + (ratio - 1) / 2 else "NOT ADJUSTED"
        print(f"Official split {date_str} (ratio {ratio:g}): close {df.loc[i-1, 'Close']:.3f} -> "
              f"{df.loc[i, 'Close']:.3f} (ratio {observed:.2f}) -> {status}")
        report[f"split_check_{date_str}"] = status

    daily_change = df["Close"].pct_change().abs()
    flagged = df.loc[daily_change > OUTLIER_THRESHOLD, ["Date", "Close"]].copy()
    flagged["abs_daily_change"] = daily_change[flagged.index]
    report["suspicious_daily_changes_flagged"] = len(flagged)
    gap_days = df["Date"].diff().dt.days
    report["calendar_gaps_over_10_days"] = int((gap_days > 10).sum())
    report["rows_clean"] = len(df)

    print("\n=== DATA CLEANING REPORT ===")
    for k, v in report.items():
        print(f"{k}: {v}")
    if len(flagged):
        print(flagged.to_string(index=False))
    pd.Series(report).to_csv(os.path.join(OUTPUT_DIR, "data_cleaning_report.csv"), header=["value"])
    return df


def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return rmse, mae, mape


def dm_test(y, p_model, p_ref, h):
    """Diebold-Mariano test (squared error, HLN small-sample correction, t distribution).
    Returns (statistic, two-sided p-value). Negative statistic = the model has lower squared error than the reference."""
    d = (y - p_model) ** 2 - (y - p_ref) ** 2
    n = len(d)
    dc = d - d.mean()
    gamma = [np.sum(dc[k:] * dc[:n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return float("nan"), float("nan")
    stat = d.mean() / np.sqrt(var)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)


# ----------------------------------------------------------------------------
# DATA PREPARATION (one horizon, one look-back, one target mode)
# ----------------------------------------------------------------------------
def prepare(df, horizon, look_back, mode):
    """
    Sample = last observed index t. Input uses the look_back values ending at t; the target is at t + horizon.
    The train/validation/test boundaries are fixed in terms of t from REF_LOOK_BACK, so the TEST targets are identical
    for every look_back. Scalers are fitted on the training part only.
    """
    prices = df["Close"].values.astype(float)
    dates = df["Date"].values
    N = len(prices)
    n_ref = N - horizon - REF_LOOK_BACK
    t_val0 = REF_LOOK_BACK + int(TRAIN_RATIO * n_ref)
    t_test0 = t_val0 + int(VAL_RATIO * n_ref)
    t_all = np.arange(look_back, N - horizon)
    ts = {"train": t_all[t_all < t_val0],
          "val": t_all[(t_all >= t_val0) & (t_all < t_test0)],
          "test": t_all[t_all >= t_test0]}

    if mode == "level":
        sc = MinMaxScaler().fit(prices[:t_val0 + horizon].reshape(-1, 1))
        s = sc.transform(prices.reshape(-1, 1)).ravel()
        feat = s

        def y_of(t):
            return s[t + horizon]

        def to_price(pred, t):
            return sc.inverse_transform(pred.reshape(-1, 1)).ravel()
    elif mode == "return":
        logp = np.log(prices)
        r1 = np.zeros(N)
        r1[1:] = np.diff(logp)
        in_sc = StandardScaler().fit(r1[1:t_val0 + horizon].reshape(-1, 1))
        feat = in_sc.transform(r1.reshape(-1, 1)).ravel()
        t_tr = ts["train"]
        out_sc = StandardScaler().fit((logp[t_tr + horizon] - logp[t_tr]).reshape(-1, 1))

        def y_of(t):
            return out_sc.transform((logp[t + horizon] - logp[t]).reshape(-1, 1)).ravel()

        def to_price(pred, t):
            return prices[t] * np.exp(out_sc.inverse_transform(pred.reshape(-1, 1)).ravel())
    else:
        raise ValueError(mode)

    def X_of(t):
        return np.stack([feat[i - look_back + 1: i + 1] for i in t])[:, :, None]

    data = {"to_price": to_price, "ts": ts}
    for name, t in ts.items():
        data[f"X_{name}"] = X_of(t)
        data[f"y_{name}"] = y_of(t)
        data[f"true_{name}"] = prices[t + horizon]        # price level of the target (original scale)
    data["base_test"] = prices[ts["test"]]                # last observed price (naive forecast)
    data["dates_test"] = dates[ts["test"] + horizon]
    return data


# ----------------------------------------------------------------------------
# MODELS
# ----------------------------------------------------------------------------
class MGUCell(layers.Layer):
    """Minimal Gated Unit (Zhou et al., 2016): f = s(Wf x + Uf h + bf); h~ = tanh(Wh x + Uh (f*h) + bh); h = (1-f)h + f h~"""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.state_size = units
        self.output_size = units

    def build(self, input_shape):
        dim = input_shape[-1]
        self.W_f = self.add_weight(shape=(dim, self.units), initializer="glorot_uniform", name="W_f")
        self.U_f = self.add_weight(shape=(self.units, self.units), initializer="orthogonal", name="U_f")
        self.b_f = self.add_weight(shape=(self.units,), initializer="zeros", name="b_f")
        self.W_h = self.add_weight(shape=(dim, self.units), initializer="glorot_uniform", name="W_h")
        self.U_h = self.add_weight(shape=(self.units, self.units), initializer="orthogonal", name="U_h")
        self.b_h = self.add_weight(shape=(self.units,), initializer="zeros", name="b_h")
        super().build(input_shape)

    def call(self, inputs, states):
        h_prev = states[0] if isinstance(states, (list, tuple)) else states
        f = tf.sigmoid(tf.matmul(inputs, self.W_f) + tf.matmul(h_prev, self.U_f) + self.b_f)
        h_tilde = tf.tanh(tf.matmul(inputs, self.W_h) + tf.matmul(f * h_prev, self.U_h) + self.b_h)
        h = (1.0 - f) * h_prev + f * h_tilde
        return h, [h]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


def build_model(kind, input_shape, p):
    inp = layers.Input(shape=input_shape)
    x = inp
    for i in range(p["n_layers"]):
        last = i == p["n_layers"] - 1
        if kind == "MGU":
            x = layers.RNN(MGUCell(p["units"]), return_sequences=not last)(x)
        elif kind == "LSTM":
            x = layers.LSTM(p["units"], return_sequences=not last)(x)
        elif kind == "GRU":
            x = layers.GRU(p["units"], return_sequences=not last)(x)
        else:
            raise ValueError(kind)
    x = layers.Dropout(p["dropout"])(x)
    out = layers.Dense(1)(x)
    model = models.Model(inp, out)
    loss = "mse" if p["loss"] == "mse" else tf.keras.losses.Huber()
    model.compile(optimizer=tf.keras.optimizers.Adam(p["lr"], clipnorm=CLIPNORM), loss=loss,
                  metrics=[tf.keras.metrics.MeanSquaredError(name="mse")])
    return model


def fit_model(kind, data, p, seed, epochs, extra_callbacks=()):
    set_seed(seed)
    model = build_model(kind, data["X_train"].shape[1:], p)
    es = tf.keras.callbacks.EarlyStopping("val_mse", patience=PATIENCE, restore_best_weights=True)
    t0 = time.time()
    model.fit(data["X_train"], data["y_train"], validation_data=(data["X_val"], data["y_val"]),
              epochs=epochs, batch_size=p["batch_size"], callbacks=[es, *extra_callbacks], verbose=0)
    return model, time.time() - t0


def predict_price(model, data, split):
    pred = model.predict(data[f"X_{split}"], verbose=0).ravel()
    return data["to_price"](pred, data["ts"][split]) * PRICE_MULTIPLIER


# ----------------------------------------------------------------------------
# TUNING (objective = validation RMSE on the price scale; test set never touched)
# ----------------------------------------------------------------------------
def tune(kind, df, horizon, mode):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    path = os.path.join(OUTPUT_DIR, f"best_params_{mode}_h{horizon}_{kind}.json")
    if RESUME and os.path.exists(path):
        with open(path) as f:
            best = json.load(f)
        print(f"  [{mode} h={horizon} {kind}] loaded saved parameters: {best}")
        return best

    cache = {}

    def get_data(lb):
        if lb not in cache:
            cache[lb] = prepare(df, horizon, lb, mode)
        return cache[lb]

    class PruneCallback(tf.keras.callbacks.Callback):
        def __init__(self, trial):
            super().__init__()
            self.trial = trial

        def on_epoch_end(self, epoch, logs=None):
            self.trial.report(float(logs["val_mse"]), epoch)
            if self.trial.should_prune():
                raise optuna.TrialPruned()

    def objective(trial):
        S = SEARCH_SPACE
        p = {"units": trial.suggest_int("units", *S["units"]),
             "dropout": trial.suggest_float("dropout", *S["dropout"]),
             "lr": trial.suggest_float("lr", *S["lr"], log=True),
             "look_back": trial.suggest_categorical("look_back", S["look_back"]),
             "batch_size": trial.suggest_categorical("batch_size", S["batch_size"]),
             "n_layers": trial.suggest_categorical("n_layers", S["n_layers"]),
             "loss": trial.suggest_categorical("loss", S["loss"])}
        data = get_data(p["look_back"])
        y_val = data["true_val"] * PRICE_MULTIPLIER
        scores = []
        for i, seed in enumerate(TUNE_SEEDS):
            cbs = [PruneCallback(trial)] if i == 0 else []
            model, _ = fit_model(kind, data, p, seed, TUNE_EPOCHS, cbs)
            scores.append(compute_metrics(y_val, predict_price(model, data, "val"))[0])
            tf.keras.backend.clear_session()
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=SEEDS[0]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5))
    study.enqueue_trial(DEFAULT_PARAMS)   # trial 0 = previous-study configuration
    study.optimize(objective, n_trials=N_TRIALS)
    study.trials_dataframe().to_csv(os.path.join(OUTPUT_DIR, f"trials_{mode}_h{horizon}_{kind}.csv"), index=False)
    best = dict(study.best_params)
    print(f"  [{mode} h={horizon} {kind}] best validation RMSE {study.best_value:.4f} with {best}")
    with open(path, "w") as f:
        json.dump(best, f)
    return best


# ----------------------------------------------------------------------------
# FINAL EVALUATION (test set, several seeds)
# ----------------------------------------------------------------------------
def evaluate(kind, df, horizon, mode, p, source, naive_pred):
    data = prepare(df, horizon, p["look_back"], mode)
    y = data["true_test"] * PRICE_MULTIPLIER
    runs, seed_rows = [], []
    for seed in SEEDS:
        model, t = fit_model(kind, data, p, seed, EPOCHS)
        pred = predict_price(model, data, "test")
        rmse, mae, mape = compute_metrics(y, pred)
        runs.append({"rmse": rmse, "mae": mae, "mape": mape, "time": t, "n_params": int(model.count_params()), "pred": pred})
        seed_rows.append({"target_mode": mode, "horizon": horizon, "model": kind, "params_source": source,
                          "seed": seed, "rmse": rmse, "mae": mae, "mape": mape, "train_time_s": t})
        print(f"    {mode:6s} h={horizon} {kind:4s} {source:7s} seed={seed}: RMSE={rmse:.3f} MAE={mae:.3f} "
              f"MAPE={mape:.2f}% time={t:.1f}s")
        tf.keras.backend.clear_session()

    arr = lambda k: np.array([r[k] for r in runs])
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0
    ens = np.mean([r["pred"] for r in runs], axis=0)
    ens_rmse, _, ens_mape = compute_metrics(y, ens)
    dm_stat, dm_p = dm_test(y, ens, naive_pred, horizon)
    row = {"target_mode": mode, "horizon": horizon, "model": kind, "params_source": source,
           "rmse_mean": arr("rmse").mean(), "rmse_std": sd(arr("rmse")),
           "mae_mean": arr("mae").mean(), "mae_std": sd(arr("mae")),
           "mape_mean": arr("mape").mean(), "mape_std": sd(arr("mape")),
           "ens_rmse": ens_rmse, "ens_mape": ens_mape, "dm_stat_vs_naive": dm_stat, "dm_p_vs_naive": dm_p,
           "train_time_s": float(arr("time").mean()), "n_params": runs[0]["n_params"], **p}
    return row, seed_rows, runs[0]["pred"], data["dates_test"], y


def plot_horizon(horizon, mode, dates, y, naive_pred, preds):
    plt.figure(figsize=(9, 3.6))
    plt.plot(dates, y, label="Actual", color="tab:blue", lw=1.2)
    plt.plot(dates, naive_pred, label="Naive", color="tab:gray", lw=0.8, ls=":")
    for name, p in preds.items():
        plt.plot(dates, p, label=name, lw=1.0)
    plt.title(f"{horizon}-day horizon, target = {mode} (seed {SEEDS[0]}, tuned parameters)")
    plt.xlabel("Date")
    plt.ylabel(f"Closing price ({PRICE_UNIT})")
    plt.legend(fontsize=8)
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"forecast_{mode}_horizon_{horizon}.png"), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# NEXT-PRICE FORECAST WITH THE FINAL MODEL
#   For every horizon the final model uses the tuned hyperparameters saved by the tuning step
#   (best_params_<mode>_h<horizon>_<model>.json in OUTPUT_DIR; the default configuration if the file is missing).
#   It is retrained on ALL available data (the last FORECAST_VAL_RATIO of the samples is used only for early
#   stopping), with each seed in SEEDS, and the forecast is the average over the seeds.
#   Return mode: price(t+h) = last close * exp(predicted log-return).
# ----------------------------------------------------------------------------
def load_params(kind, mode, horizon):
    path = os.path.join(OUTPUT_DIR, f"best_params_{mode}_h{horizon}_{kind}.json")
    if os.path.exists(path):
        with open(path) as f:
            p = json.load(f)
        print(f"  h={horizon}: tuned parameters loaded from {path}")
        return p
    print(f"  h={horizon}: WARNING no tuned parameters at {path}; using the default configuration")
    return dict(DEFAULT_PARAMS)


def load_test_rmse(kind, mode):
    """Test RMSE of the tuned model per horizon (from results_summary_tuned.csv), used for an indicative range."""
    path = os.path.join(OUTPUT_DIR, "results_summary_tuned.csv")
    if not os.path.exists(path):
        return {}
    s = pd.read_csv(path)
    s = s[(s["model"] == kind) & (s["target_mode"] == mode) & (s["params_source"] == "tuned")]
    return {int(r["horizon"]): float(r["rmse_mean"]) for _, r in s.iterrows()}


def prepare_final(df, horizon, look_back, mode):
    """Training data for the final model (all samples; the last part is the early-stopping set) and the last input window."""
    prices = df["Close"].values.astype(float)
    N = len(prices)
    t_all = np.arange(look_back, N - horizon)
    n_val = max(1, int(FORECAST_VAL_RATIO * len(t_all)))
    tr, va = t_all[:-n_val], t_all[-n_val:]

    if mode == "level":
        sc = MinMaxScaler().fit(prices.reshape(-1, 1))
        feat = sc.transform(prices.reshape(-1, 1)).ravel()
        y_of = lambda t: feat[t + horizon]
        to_price = lambda pred: sc.inverse_transform(np.asarray(pred).reshape(-1, 1)).ravel()
    elif mode == "return":
        logp = np.log(prices)
        r1 = np.zeros(N)
        r1[1:] = np.diff(logp)
        in_sc = StandardScaler().fit(r1[1:].reshape(-1, 1))
        feat = in_sc.transform(r1.reshape(-1, 1)).ravel()
        out_sc = StandardScaler().fit((logp[tr + horizon] - logp[tr]).reshape(-1, 1))
        y_of = lambda t: out_sc.transform((logp[t + horizon] - logp[t]).reshape(-1, 1)).ravel()
        to_price = lambda pred: prices[-1] * np.exp(out_sc.inverse_transform(np.asarray(pred).reshape(-1, 1)).ravel())
    else:
        raise ValueError(mode)

    X_of = lambda t: np.stack([feat[i - look_back + 1: i + 1] for i in t])[:, :, None]
    return {"X_train": X_of(tr), "y_train": y_of(tr), "X_val": X_of(va), "y_val": y_of(va),
            "X_last": feat[N - look_back: N].reshape(1, look_back, 1), "to_price": to_price}


def forecast_future(df, kind=None, mode=None):
    kind, mode = kind or FORECAST_MODEL, mode or FORECAST_MODE
    last_date = pd.Timestamp(df["Date"].iloc[-1])
    last_close = float(df["Close"].iloc[-1]) * PRICE_MULTIPLIER
    test_rmse = load_test_rmse(kind, mode)
    print(f"\n=== NEXT-PRICE FORECAST ({kind}, target = {mode}) ===")

    rows = []
    for horizon in HORIZONS:
        p = load_params(kind, mode, horizon)
        data = prepare_final(df, horizon, p["look_back"], mode)
        preds = []
        for seed in SEEDS:
            model, _ = fit_model(kind, data, p, seed, EPOCHS)
            price = float(data["to_price"](model.predict(data["X_last"], verbose=0).ravel())[0]) * PRICE_MULTIPLIER
            preds.append(price)
            print(f"    forecast t+{horizon} seed={seed}: {price:,.3f}")
            tf.keras.backend.clear_session()
        mean_pred = float(np.mean(preds))
        rmse = test_rmse.get(horizon)
        rows.append({
            "horizon_trading_days": horizon,
            "last_data_date": last_date.date(),
            "target_date_estimate": (last_date + pd.offsets.BDay(horizon)).date(),
            "last_close": last_close,
            "forecast": mean_pred,
            "std_across_seeds": float(np.std(preds, ddof=1)) if len(preds) > 1 else 0.0,
            "change_pct": (mean_pred / last_close - 1) * 100,
            "range_lower (forecast - test RMSE)": mean_pred - rmse if rmse else None,
            "range_upper (forecast + test RMSE)": mean_pred + rmse if rmse else None,
            "units": p["units"], "n_layers": p["n_layers"], "look_back": p["look_back"], "loss": p["loss"],
        })

    result = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, f"next_price_forecast_{kind}_{mode}.csv")
    result.to_csv(out_csv, index=False)

    hist = df.tail(60)
    plt.figure(figsize=(9, 3.8))
    plt.plot(hist["Date"], hist["Close"].values * PRICE_MULTIPLIER, label="Actual", color="tab:blue")
    fut = [pd.Timestamp(d) for d in result["target_date_estimate"]]
    plt.plot([last_date] + fut, [last_close] + list(result["forecast"]), "o--", label=f"{kind} forecast", color="tab:orange")
    if result["range_lower (forecast - test RMSE)"].notna().all():
        plt.fill_between(fut, result["range_lower (forecast - test RMSE)"], result["range_upper (forecast + test RMSE)"],
                         color="tab:orange", alpha=0.2, label="Forecast ± test RMSE")
    plt.title(f"BBCA next closing price forecast (1, 3, and 7 trading days ahead; {kind}, {mode} target)")
    plt.xlabel("Date")
    plt.ylabel(f"Closing price ({PRICE_UNIT})")
    plt.legend()
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"next_price_forecast_{kind}_{mode}.png"), dpi=200)
    plt.close()

    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
    print(result.drop(columns=["units", "n_layers", "look_back", "loss"]).to_string(index=False))
    print("Notes: the model is only marginally better than the naive forecast (the last close), so each forecast stays "
          "close to the last close. Target dates use Monday-Friday business days and ignore Indonesia Stock Exchange "
          "holidays. The range is indicative only (it is not a prediction interval), and nothing here is investment advice.")
    print(f"Saved: {out_csv}")
    return result


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    df = clean_data(load_data(CSV_PATH))
    print(f"\nData: {len(df)} rows, {df['Date'].min().date()} to {df['Date'].max().date()}")
    if RUN_EVALUATION:
        run_evaluation(df)
    if RUN_FORECAST:
        forecast_future(df)


def run_evaluation(df):
    rows, seed_rows_all = [], []
    summary_path = os.path.join(OUTPUT_DIR, "results_summary_tuned.csv")

    for horizon in HORIZONS:
        print(f"\n=== Horizon {horizon} ===")
        ref = prepare(df, horizon, REF_LOOK_BACK, "level")
        y_ref = ref["true_test"] * PRICE_MULTIPLIER
        naive_pred = ref["base_test"] * PRICE_MULTIPLIER
        nr, nm, nmape = compute_metrics(y_ref, naive_pred)
        rows.append({"target_mode": "-", "horizon": horizon, "model": "Naive", "params_source": "-",
                     "rmse_mean": nr, "rmse_std": 0.0, "mae_mean": nm, "mae_std": 0.0,
                     "mape_mean": nmape, "mape_std": 0.0, "train_time_s": 0.0, "n_params": 0})
        print(f"Naive: RMSE={nr:.3f} MAE={nm:.3f} MAPE={nmape:.2f}%  (test samples: {len(y_ref)})")

        for mode in TARGET_MODES:
            plot_preds = {}
            for kind in MODELS_TO_RUN:
                sources = []
                if INCLUDE_DEFAULT:
                    sources.append(("default", dict(DEFAULT_PARAMS)))
                if USE_TUNING:
                    sources.append(("tuned", tune(kind, df, horizon, mode)))
                for source, p in sources:
                    d = prepare(df, horizon, p["look_back"], mode)
                    assert np.array_equal(d["true_test"] * PRICE_MULTIPLIER, y_ref), "test set differs between configurations"
                    row, srows, pred0, dates, y = evaluate(kind, df, horizon, mode, p, source, naive_pred)
                    rows.append(row)
                    seed_rows_all += srows
                    if source == "tuned" or not USE_TUNING:
                        plot_preds[f"{kind} ({source})"] = pred0
                pd.DataFrame(rows).to_csv(summary_path, index=False)          # save progress after each model
                pd.DataFrame(seed_rows_all).to_csv(os.path.join(OUTPUT_DIR, "per_seed_results.csv"), index=False)
            if plot_preds:
                plot_horizon(horizon, mode, dates, y, naive_pred, plot_preds)

    summary = pd.DataFrame(rows)
    summary.to_csv(summary_path, index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
    print("\n=== SUMMARY (test set, original price scale; mean +- std across seeds) ===")
    print(summary[["target_mode", "horizon", "model", "params_source", "rmse_mean", "rmse_std", "mape_mean",
                   "ens_rmse", "dm_p_vs_naive", "train_time_s", "n_params"]].to_string(index=False))
    print(f"\nSaved to '{OUTPUT_DIR}/': results_summary_tuned.csv, per_seed_results.csv, best_params_*.json, "
          f"trials_*.csv, forecast_*.png")


if __name__ == "__main__":
    main()
