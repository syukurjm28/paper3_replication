"""
bbca_figures.py  -  Clean English figures for the BBCA article (replaces Figures 3-5)
=====================================================================================
Put this file in the SAME folder as bbca_mgu_tuned.py, BBCA_Close_2013_2024.csv and the results folder
(results_tuned_full, with best_params_return_h<h>_<model>.json and results_summary_tuned.csv), then run:

    python bbca_figures.py

It retrains MGU, LSTM and GRU once (seed 42, tuned parameters, log-return target) for each horizon - 9 fits, about
5-10 minutes - and saves forecasts in results_figures/forecasts_h<h>.npz so that re-running only redraws the figures.
Outputs (PNG, 300 dpi, English labels):
    fig_forecasts_test.png    actual vs forecasts on the whole test set, one panel per horizon (replaces Figures 3-5)
    fig_forecasts_zoom.png    the last 60 test days, where forecast lag and the naive overlap are visible
    fig_rmse_models.png       RMSE (mean +/- sd over 5 seeds) of every model per horizon, naive as reference line
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HORIZONS = [1, 3, 7]
MODELS = ["MGU", "LSTM", "GRU"]
MODE = "return"
SEED = 42
OUT = "results_figures"
SUMMARY_DIR = "results_tuned_full"


def find_summary():
    """Finds results_summary_tuned* (any extension, also .xls that really holds CSV text) and returns a DataFrame or None."""
    import glob
    for pat in ("results_summary_tuned.*", "results_summary_tuned*"):
        files = sorted(glob.glob(os.path.join(SUMMARY_DIR, pat)) + glob.glob(os.path.join(SUMMARY_DIR, "**", pat), recursive=True))
        files = [f for f in files if f.lower().endswith((".csv", ".xls", ".xlsx", ".txt", ""))]
        # prefer the plain/latest-numbered name
        for f in sorted(set(files), key=lambda p: (len(os.path.basename(p)), p)):
            try:
                d = pd.read_csv(f, sep=None, engine="python")
                if "rmse_mean" in d.columns:
                    print(f"Summary read from {f}")
                    return d
            except Exception:
                pass
            try:
                d = pd.read_excel(f)
                if "rmse_mean" in d.columns:
                    print(f"Summary read from {f}")
                    return d
            except Exception:
                pass
    return None
ZOOM_DAYS = 60
COLORS = {"Actual": "#222222", "Naive": "#8C8C8C", "MGU": "#D55E00", "LSTM": "#0072B2", "GRU": "#009E73"}


def get_forecasts(h):
    """Returns dates, actual, naive and {model: forecast}; trains the models only if no saved file exists."""
    path = os.path.join(OUT, f"forecasts_h{h}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z["dates"], z["y"], z["naive"], {m: z[m] for m in MODELS}
    import bbca_mgu_tuned as b
    df = b.clean_data(b.load_data(b.CSV_PATH))
    preds = {}
    for kind in MODELS:
        p = b.load_params(kind, MODE, h)
        data = b.prepare(df, h, p["look_back"], MODE)
        model, _ = b.fit_model(kind, data, p, SEED, b.EPOCHS)
        preds[kind] = b.predict_price(model, data, "test")
        b.tf.keras.backend.clear_session()
        print(f"  h={h} {kind}: RMSE={np.sqrt(np.mean((data['true_test'] * b.PRICE_MULTIPLIER - preds[kind]) ** 2)):.2f}")
    dates, y = data["dates_test"], data["true_test"] * b.PRICE_MULTIPLIER
    naive = data["base_test"] * b.PRICE_MULTIPLIER
    np.savez(path, dates=dates, y=y, naive=naive, **preds)
    return dates, y, naive, preds


UNIT = "IDR"


def style(ax, h, ylabel=True):
    ax.set_title(f"{h}-day-ahead forecast", loc="left", fontsize=10, fontweight="bold")
    if ylabel:
        ax.set_ylabel(f"Closing price ({UNIT})")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def lines(ax, dates, y, naive, preds, sl=slice(None), lw=1.0):
    ax.plot(dates[sl], y[sl], color=COLORS["Actual"], lw=lw * 1.6, label="Actual", zorder=3)
    ax.plot(dates[sl], naive[sl], color=COLORS["Naive"], lw=lw, ls=":", label="Naive", zorder=2)
    for m in MODELS:
        ax.plot(dates[sl], preds[m][sl], color=COLORS[m], lw=lw, label=m, alpha=0.9)


def main():
    global UNIT
    os.makedirs(OUT, exist_ok=True)
    res = {h: list(get_forecasts(h)) for h in HORIZONS}
    # prices in the CSV are in thousand rupiah -> show everything in rupiah (matches the article tables)
    scale = 1000.0 if np.median(res[HORIZONS[0]][1]) < 1000 else 1.0
    UNIT = "IDR"
    for h in HORIZONS:
        res[h][1] = res[h][1] * scale
        res[h][2] = res[h][2] * scale
        res[h][3] = {m: v * scale for m, v in res[h][3].items()}
    thousands = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")

    for name, sl, lw, zoom in (("fig_forecasts_test.png", slice(None), 0.9, False),
                               ("fig_forecasts_zoom.png", slice(-ZOOM_DAYS, None), 1.2, True)):
        fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(8, 2.9 * len(HORIZONS)))
        for ax, h in zip(np.atleast_1d(axes), HORIZONS):
            dates, y, naive, preds = res[h]
            lines(ax, pd.to_datetime(dates), y, naive, preds, sl, lw)
            style(ax, h)
            ax.yaxis.set_major_formatter(thousands)
            if zoom:
                ax.xaxis.set_major_locator(matplotlib.dates.WeekdayLocator(byweekday=0, interval=2))
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b %Y"))
            else:
                ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
                ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
        handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, fontsize=9, frameon=False, loc="upper center")
        np.atleast_1d(axes)[-1].set_xlabel("Date")
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        fig.savefig(os.path.join(OUT, name), dpi=300)
        plt.close(fig)

    # one file per horizon (drop-in replacements for Figures 3, 4 and 5 of the article)
    for h in HORIZONS:
        dates, y, naive, preds = res[h]
        fig, ax = plt.subplots(figsize=(8, 3.3))
        lines(ax, pd.to_datetime(dates), y, naive, preds, slice(None), 0.9)
        style(ax, h)
        ax.yaxis.set_major_formatter(thousands)
        ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
        ax.set_xlabel("Date")
        ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"fig_forecast_h{h}.png"), dpi=300)
        plt.close(fig)

    s = find_summary()
    if s is not None:
        s = s[(s["target_mode"] == MODE) & (s["params_source"] == "tuned")].copy()
        s[["rmse_mean", "rmse_std"]] = s[["rmse_mean", "rmse_std"]] * scale
        fig, axes = plt.subplots(1, len(HORIZONS), figsize=(9.5, 3.4))
        for ax, h in zip(axes, HORIZONS):
            naive_rmse = float(np.sqrt(np.mean((res[h][1] - res[h][2]) ** 2)))
            g = s[s["horizon"] == h].set_index("model").reindex(MODELS)
            x = np.arange(len(MODELS))
            ax.errorbar(x, g["rmse_mean"], yerr=g["rmse_std"], fmt="none", ecolor="#444444", capsize=4, lw=1.2, zorder=2)
            ax.scatter(x, g["rmse_mean"], s=55, color=[COLORS[m] for m in MODELS], zorder=3)
            for xi, v in zip(x, g["rmse_mean"]):
                ax.annotate(f"{v:,.1f}", (xi, v), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
            ax.axhline(naive_rmse, color=COLORS["Naive"], ls="--", lw=1.2, label=f"Naive ({naive_rmse:,.1f})")
            lo = min(g["rmse_mean"].min(), naive_rmse)
            hi = max(g["rmse_mean"].max(), naive_rmse)
            pad = (hi - lo) * 0.6 + 1e-9
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks(x)
            ax.set_xticklabels(MODELS)
            ax.set_xlim(-0.6, len(MODELS) - 0.4)
            ax.set_title(f"{h}-day", loc="left", fontsize=10, fontweight="bold")
            if h == HORIZONS[0]:
                ax.set_ylabel(f"RMSE ({UNIT})")
            ax.legend(fontsize=8, frameon=False, loc="lower right")
            ax.grid(axis="y", alpha=0.25)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        fig.suptitle("Test RMSE of the tuned models (log-return target; mean +/- sd over 5 seeds). "
                     "Note the narrow axis range: differences are about 1-2%.", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_rmse_models.png"), dpi=300)
        plt.close(fig)
    else:
        print(f"No results_summary_tuned* file with an rmse_mean column found in {SUMMARY_DIR}: fig_rmse_models.png skipped")
    print(f"Figures saved in {OUT}/")


if __name__ == "__main__":
    main()
