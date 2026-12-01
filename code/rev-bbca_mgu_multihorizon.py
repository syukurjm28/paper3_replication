"""
Prediksi Multi-Horizon Harga Saham BBCA dengan RNN-Minimal Gated Unit (MGU)
Versi perbaikan.

Perbaikan dibanding versi awal:
  1. Scaler di-fit HANYA pada data latih (tidak ada data leakage).
  2. MGUCell memakai bobot rekuren (units x units) sesuai definisi MGU (Zhou dkk., 2016).
  3. Optuna opsional (USE_OPTUNA) untuk tuning hyperparameter per horizon.
  4. Random seed tetap + beberapa seed -> laporan rata-rata +- simpangan baku.
  5. Baseline: Naive (harga terakhir), LSTM, dan GRU dengan prosedur yang sama.
  6. Pencatatan waktu pelatihan dan jumlah parameter (bukti efisiensi MGU).
  7. Satuan harga dapat diatur (PRICE_MULTIPLIER) agar RMSE/MAE terbaca dalam rupiah.

Kebutuhan: numpy, pandas, scikit-learn, tensorflow, matplotlib (optuna jika USE_OPTUNA=True)
"""

import os
import time
import random

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # simpan gambar ke file; hapus baris ini jika ingin plt.show()
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import tensorflow as tf
from tensorflow.keras import layers, models

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------
CSV_PATH = "BBCA_Close_2013_2024.csv"
LOOK_BACK = 50
HORIZONS = [1, 3, 7]
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2            # sisanya (0.1) = data uji
EPOCHS = 100
BATCH_SIZE = 32
PATIENCE = 5
SEEDS = [42, 43, 44, 45, 46]   # kurangi (mis. [42]) jika ingin cepat
MODELS_TO_RUN = ["MGU", "LSTM", "GRU"]  # baseline Naive selalu dihitung

# Jika kolom Close dalam ribuan rupiah (mis. 8.2 = Rp 8.200), isi 1000.
# Jika sudah dalam rupiah penuh, isi 1.
PRICE_MULTIPLIER = 1

# Hyperparameter bawaan (hasil optimasi penelitian terdahulu)
DEFAULT_PARAMS = {"units": 114, "dropout": 0.135, "lr": 6.661e-3}

# Optuna: jalankan tuning per horizon dan per model (lebih lama)
USE_OPTUNA = False
OPTUNA_TRIALS = 20
OPTUNA_EPOCHS = 50

# Prediksi harga berikutnya (di luar data historis)
RUN_EVALUATION = True      # False = lewati evaluasi, langsung ke prediksi harga berikutnya
RUN_FORECAST = True
FORECAST_MODEL = "MGU"     # "MGU", "LSTM", atau "GRU"
FORECAST_VAL_RATIO = 0.1   # porsi akhir data untuk early stopping saat melatih model final

OUTPUT_DIR = "hasil"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# UTILITAS
# ----------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_data(path):
    df = pd.read_csv(
        path,
        sep=";",
        parse_dates=["Date"],
        dayfirst=True,
        dtype={"Close": float},
    )
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def create_windows(series, look_back, horizon):
    """series: array (n, 1). Return X (m, look_back, 1) dan y (m,)."""
    X, y = [], []
    for i in range(len(series) - look_back - horizon + 1):
        X.append(series[i: i + look_back, 0])
        y.append(series[i + look_back + horizon - 1, 0])
    return np.array(X)[:, :, np.newaxis], np.array(y)


def compute_metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return rmse, mae, mape


def prepare_horizon(df, look_back, horizon):
    """
    Siapkan data satu horizon tanpa kebocoran:
    scaler di-fit hanya pada bagian deret yang dipakai oleh sampel latih.
    """
    prices = df["Close"].values.reshape(-1, 1)
    n = len(prices) - look_back - horizon + 1
    n_train = int(TRAIN_RATIO * n)
    n_val = int(VAL_RATIO * n)

    # indeks akhir (eksklusif) deret yang tercakup oleh seluruh sampel latih
    train_end = n_train + look_back + horizon - 1
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(prices[:train_end])
    scaled = scaler.transform(prices)

    X, y = create_windows(scaled, look_back, horizon)
    dates = df["Date"].values[look_back + horizon - 1:]  # tanggal target tiap sampel

    split = {
        "X_train": X[:n_train], "y_train": y[:n_train],
        "X_val": X[n_train:n_train + n_val], "y_val": y[n_train:n_train + n_val],
        "X_test": X[n_train + n_val:], "y_test": y[n_train + n_val:],
        "dates_test": dates[n_train + n_val:],
        "scaler": scaler,
    }
    return split


# ----------------------------------------------------------------------------
# MGU CELL (Zhou dkk., 2016)
#   f_t  = sigmoid(W_f x_t + U_f h_{t-1} + b_f)
#   h~_t = tanh(W_h x_t + U_h (f_t * h_{t-1}) + b_h)
#   h_t  = (1 - f_t) * h_{t-1} + f_t * h~_t
# ----------------------------------------------------------------------------
class MGUCell(layers.Layer):
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.state_size = units
        self.output_size = units

    def build(self, input_shape):
        dim = input_shape[-1]
        # Gerbang (forget gate)
        self.W_f = self.add_weight(shape=(dim, self.units), initializer="glorot_uniform", name="W_f")
        self.U_f = self.add_weight(shape=(self.units, self.units), initializer="orthogonal", name="U_f")
        self.b_f = self.add_weight(shape=(self.units,), initializer="zeros", name="b_f")
        # Kandidat state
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


def build_model(kind, input_shape, units, dropout, lr):
    inp = layers.Input(shape=input_shape)
    if kind == "MGU":
        x = layers.RNN(MGUCell(units))(inp)
    elif kind == "LSTM":
        x = layers.LSTM(units)(inp)
    elif kind == "GRU":
        x = layers.GRU(units)(inp)
    else:
        raise ValueError(f"Model tidak dikenal: {kind}")
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1)(x)
    model = models.Model(inp, out)
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="mse")
    return model


# ----------------------------------------------------------------------------
# OPTUNA (opsional)
# ----------------------------------------------------------------------------
def tune_with_optuna(kind, data, input_shape):
    import optuna

    def objective(trial):
        units = trial.suggest_int("units", 32, 160)
        dropout = trial.suggest_float("dropout", 0.0, 0.4)
        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        set_seed(SEEDS[0])
        model = build_model(kind, input_shape, units, dropout, lr)
        es = tf.keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True)
        hist = model.fit(
            data["X_train"], data["y_train"],
            validation_data=(data["X_val"], data["y_val"]),
            epochs=OPTUNA_EPOCHS, batch_size=BATCH_SIZE,
            callbacks=[es], verbose=0,
        )
        return float(min(hist.history["val_loss"]))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEEDS[0]))
    study.optimize(objective, n_trials=OPTUNA_TRIALS)
    return study.best_params


# ----------------------------------------------------------------------------
# TRAIN & EVALUATE
# ----------------------------------------------------------------------------
def train_and_evaluate(kind, data, params, seed):
    set_seed(seed)
    input_shape = data["X_train"].shape[1:]
    model = build_model(kind, input_shape, params["units"], params["dropout"], params["lr"])
    es = tf.keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True)

    t0 = time.time()
    model.fit(
        data["X_train"], data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[es], verbose=0,
    )
    train_time = time.time() - t0

    scaler = data["scaler"]
    y_pred_s = model.predict(data["X_test"], verbose=0).flatten()
    y_pred = scaler.inverse_transform(y_pred_s.reshape(-1, 1)).flatten() * PRICE_MULTIPLIER
    y_true = scaler.inverse_transform(data["y_test"].reshape(-1, 1)).flatten() * PRICE_MULTIPLIER

    rmse, mae, mape = compute_metrics(y_true, y_pred)
    return {
        "rmse": rmse, "mae": mae, "mape": mape,
        "train_time_s": train_time,
        "n_params": int(model.count_params()),
        "y_pred": y_pred, "y_true": y_true,
    }


def naive_baseline(data):
    """Prediksi = harga terakhir pada jendela masukan."""
    scaler = data["scaler"]
    last_scaled = data["X_test"][:, -1, 0]
    y_pred = scaler.inverse_transform(last_scaled.reshape(-1, 1)).flatten() * PRICE_MULTIPLIER
    y_true = scaler.inverse_transform(data["y_test"].reshape(-1, 1)).flatten() * PRICE_MULTIPLIER
    rmse, mae, mape = compute_metrics(y_true, y_pred)
    return {"rmse": rmse, "mae": mae, "mape": mape, "y_pred": y_pred, "y_true": y_true}


def plot_horizon(horizon, dates, y_true, preds, metrics_mgu):
    plt.figure(figsize=(9, 3.6))
    plt.plot(dates, y_true, label="Aktual", color="tab:blue")
    plt.plot(dates, preds["MGU"], label=f"Prediksi MGU {horizon}-hari", color="tab:orange")
    plt.title(
        f"Horizon {horizon}-hari | RMSE: {metrics_mgu['rmse']:.2f}, "
        f"MAE: {metrics_mgu['mae']:.2f}, MAPE: {metrics_mgu['mape']:.2f}%"
    )
    plt.xlabel("Tanggal")
    plt.ylabel("Harga penutupan")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"prediksi_horizon_{horizon}.png"), dpi=200)
    plt.close()


# ----------------------------------------------------------------------------
# PREDIKSI HARGA BERIKUTNYA (di luar data historis)
#   Model final dilatih ulang pada seluruh data (scaler di-fit pada seluruh data;
#   porsi akhir dipakai sebagai validasi untuk early stopping), lalu dipakai
#   memprediksi harga pada t+1, t+3, dan t+7 hari bursa dari 50 hari terakhir.
# ----------------------------------------------------------------------------
def load_test_rmse(kind):
    """Ambil RMSE data uji dari ringkasan_hasil.csv (jika ada) sebagai rentang indikatif."""
    path = os.path.join(OUTPUT_DIR, "ringkasan_hasil.csv")
    if not os.path.exists(path):
        return {}
    s = pd.read_csv(path)
    s = s[s["model"] == kind]
    return {int(r["horizon"]): float(r["rmse_mean"]) for _, r in s.iterrows()}


def forecast_future(df, kind, params, test_rmse=None):
    test_rmse = test_rmse or {}
    prices = df["Close"].values.reshape(-1, 1)
    last_date = pd.Timestamp(df["Date"].iloc[-1])
    last_close = float(prices[-1, 0]) * PRICE_MULTIPLIER

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(prices)
    scaled = scaler.transform(prices)
    last_window = scaled[-LOOK_BACK:, 0].reshape(1, LOOK_BACK, 1)

    rows = []
    for horizon in HORIZONS:
        X, y = create_windows(scaled, LOOK_BACK, horizon)
        n_val = max(1, int(FORECAST_VAL_RATIO * len(X)))
        X_tr, y_tr = X[:-n_val], y[:-n_val]
        X_va, y_va = X[-n_val:], y[-n_val:]

        preds = []
        for seed in SEEDS:
            set_seed(seed)
            model = build_model(kind, (LOOK_BACK, 1), params["units"], params["dropout"], params["lr"])
            es = tf.keras.callbacks.EarlyStopping("val_loss", patience=PATIENCE, restore_best_weights=True)
            model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                      epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es], verbose=0)
            p_scaled = model.predict(last_window, verbose=0)[0, 0]
            p = scaler.inverse_transform([[p_scaled]])[0, 0] * PRICE_MULTIPLIER
            preds.append(float(p))
            print(f"Forecast t+{horizon} seed={seed}: {p:,.2f}")

        mean_pred = float(np.mean(preds))
        std_pred = float(np.std(preds, ddof=1)) if len(preds) > 1 else 0.0
        rmse = test_rmse.get(horizon)
        rows.append({
            "horizon_hari_bursa": horizon,
            "tanggal_terakhir_data": last_date.date(),
            "tanggal_target_perkiraan": (last_date + pd.offsets.BDay(horizon)).date(),
            "harga_terakhir": last_close,
            "prediksi": mean_pred,
            "std_antar_seed": std_pred,
            "perubahan_pct": (mean_pred / last_close - 1) * 100,
            "rentang_bawah (prediksi - RMSE uji)": mean_pred - rmse * 1.0 if rmse else None,
            "rentang_atas (prediksi + RMSE uji)": mean_pred + rmse * 1.0 if rmse else None,
        })

    result = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, "prediksi_harga_berikutnya.csv")
    result.to_csv(out_csv, index=False)

    # Grafik: 60 hari terakhir + titik prediksi
    hist = df.tail(60)
    plt.figure(figsize=(9, 3.8))
    plt.plot(hist["Date"], hist["Close"].values * PRICE_MULTIPLIER, label="Aktual", color="tab:blue")
    fut_dates = [pd.Timestamp(d) for d in result["tanggal_target_perkiraan"]]
    plt.plot(fut_dates, result["prediksi"], "o--", label=f"Prediksi {kind}", color="tab:orange")
    if result["rentang_bawah (prediksi - RMSE uji)"].notna().all():
        plt.fill_between(fut_dates,
                         result["rentang_bawah (prediksi - RMSE uji)"],
                         result["rentang_atas (prediksi + RMSE uji)"],
                         color="tab:orange", alpha=0.2, label="Prediksi ± RMSE uji")
    plt.title("Prediksi harga penutupan BBCA berikutnya")
    plt.xlabel("Tanggal")
    plt.ylabel("Harga penutupan")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "prediksi_harga_berikutnya.png"), dpi=200)
    plt.close()

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.2f}")
    print("\n=== PREDIKSI HARGA BERIKUTNYA ===")
    print(result.to_string(index=False))
    print("Catatan: tanggal target memakai hari kerja Senin-Jumat dan belum memperhitungkan "
          "hari libur BEI. Rentang hanya indikatif, bukan jaminan atau saran investasi.")
    print(f"Tersimpan: {out_csv}")
    return result


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    df = load_data(CSV_PATH)
    print(f"Data: {len(df)} baris, {df['Date'].min().date()} s.d. {df['Date'].max().date()}")

    if RUN_EVALUATION:
        run_evaluation(df)

    if RUN_FORECAST:
        forecast_future(df, FORECAST_MODEL, DEFAULT_PARAMS, load_test_rmse(FORECAST_MODEL))


def run_evaluation(df):
    rows = []

    for horizon in HORIZONS:
        print(f"\n=== Horizon {horizon} hari ===")
        data = prepare_horizon(df, LOOK_BACK, horizon)
        input_shape = data["X_train"].shape[1:]
        print(f"Sampel latih/val/uji: {len(data['X_train'])}/{len(data['X_val'])}/{len(data['X_test'])}")

        # Baseline Naive (deterministik)
        nv = naive_baseline(data)
        rows.append({
            "horizon": horizon, "model": "Naive",
            "rmse_mean": nv["rmse"], "rmse_std": 0.0,
            "mae_mean": nv["mae"], "mae_std": 0.0,
            "mape_mean": nv["mape"], "mape_std": 0.0,
            "train_time_s": 0.0, "n_params": 0,
            "units": None, "dropout": None, "lr": None,
        })
        print(f"Naive: RMSE={nv['rmse']:.3f} MAE={nv['mae']:.3f} MAPE={nv['mape']:.2f}%")

        first_run_preds = {}
        first_run_metrics = {}

        for kind in MODELS_TO_RUN:
            params = dict(DEFAULT_PARAMS)
            if USE_OPTUNA:
                print(f"Tuning Optuna: {kind} ...")
                params.update(tune_with_optuna(kind, data, input_shape))
                print(f"  Parameter terbaik: {params}")

            runs = []
            for seed in SEEDS:
                r = train_and_evaluate(kind, data, params, seed)
                runs.append(r)
                print(f"{kind} seed={seed}: RMSE={r['rmse']:.3f} MAE={r['mae']:.3f} "
                      f"MAPE={r['mape']:.2f}% waktu={r['train_time_s']:.1f}s")

            rmse_arr = np.array([r["rmse"] for r in runs])
            mae_arr = np.array([r["mae"] for r in runs])
            mape_arr = np.array([r["mape"] for r in runs])
            rows.append({
                "horizon": horizon, "model": kind,
                "rmse_mean": rmse_arr.mean(), "rmse_std": rmse_arr.std(ddof=1) if len(runs) > 1 else 0.0,
                "mae_mean": mae_arr.mean(), "mae_std": mae_arr.std(ddof=1) if len(runs) > 1 else 0.0,
                "mape_mean": mape_arr.mean(), "mape_std": mape_arr.std(ddof=1) if len(runs) > 1 else 0.0,
                "train_time_s": float(np.mean([r["train_time_s"] for r in runs])),
                "n_params": runs[0]["n_params"],
                "units": params["units"], "dropout": params["dropout"], "lr": params["lr"],
            })
            first_run_preds[kind] = runs[0]["y_pred"]
            first_run_metrics[kind] = runs[0]

        if "MGU" in first_run_preds:
            plot_horizon(horizon, data["dates_test"], first_run_metrics["MGU"]["y_true"],
                         first_run_preds, first_run_metrics["MGU"])

    summary = pd.DataFrame(rows)
    out_csv = os.path.join(OUTPUT_DIR, "ringkasan_hasil.csv")
    summary.to_csv(out_csv, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
    print("\n=== RINGKASAN (skala harga asli; rata-rata +- std antar seed) ===")
    print(summary[["horizon", "model", "rmse_mean", "rmse_std", "mae_mean", "mae_std",
                   "mape_mean", "mape_std", "train_time_s", "n_params"]].to_string(index=False))
    print(f"\nTersimpan: {out_csv} dan gambar prediksi di folder '{OUTPUT_DIR}/'")


if __name__ == "__main__":
    main()
