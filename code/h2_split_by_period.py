#!/usr/bin/env python3
"""
H2 by period (pre-crisis / crisis / post-crisis)  --  Table 9, last row.

H2: in the high-volatility market (mkt) regime, pinball-loss ratio
    MGU+EWMA / EWMA < 1, tested per stock with a one-sided Wilcoxon
    signed-rank test (ratio - 1, alternative 'less').

WHAT IT NEEDS
  1. cache/{STOCK}_JK_h{h}_b{b}_MGU.npz   (keys: t_test, y_test, q_test)
  2. data_multi/{STOCK}.JK.csv            (columns: Date, Close)
  3. IHSG (^JKSE) daily close CSV         (columns: Date, Close)   <-- the missing file
     If you do not have it yet, run with --proxy (equal-weight index of the
     stocks; flagged in the output, NOT for the final manuscript).

USAGE
  python h2_split_by_period.py --cache-dir path\\to\\cache --price-dir path\\to\\data_multi
      (^JKSE.csv is auto-detected inside --price-dir; or add --ihsg path\\to\\^JKSE.csv)
  Folders are searched recursively, so a parent folder also works.
  python h2_split_by_period.py --proxy

OUTPUT
  h2_by_period.csv        period x horizon summary
  h2_by_period_stock.csv  per-stock ratios (for audit)
  A line formatted for Table 9 is printed at the end.

The script first reproduces the MAIN-SAMPLE H2 (Table 3: 0.9950 / 0.9956 / 0.9944)
and warns if it differs by more than 0.0005; do not use the period results
if that check fails.
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

TAUS = np.array([.05, .10, .25, .50, .75, .90, .95])
Z = None  # set below (norm.ppf)
from scipy.stats import norm
Z = norm.ppf(TAUS)

HORIZONS = (1, 3, 7)
N_BLOCKS = 8
CRISIS_START = pd.Timestamp("2020-02-01")
CRISIS_END = pd.Timestamp("2021-06-30")
TARGET_MAIN = {1: 0.9950, 3: 0.9956, 7: 0.9944}   # Table 3, H2 (IHSG regime, as registered)


# ----------------------------------------------------------------- helpers
def pinball(q, y):
    d = y[:, None] - q
    return np.mean(np.maximum(TAUS * d, (TAUS - 1) * d), axis=1)


def ewma_var(lr, lam=0.94, init=30):
    """RiskMetrics variance, initialised with the mean square of the first
    `init` returns (reproduces Tables 2 and 7 exactly)."""
    r = np.diff(lr, prepend=np.nan)
    r[0] = 0.0
    v = np.full(len(r), np.nan)
    v[init] = np.mean(r[1:init + 1] ** 2)
    for k in range(init + 1, len(r)):
        v[k] = lam * v[k - 1] + (1 - lam) * r[k] ** 2
    return v


def read_prices(path, last_date):
    p = pd.read_csv(path)
    p["Date"] = pd.to_datetime(p["Date"])
    p = p[p["Date"] <= pd.Timestamp(last_date)].sort_values("Date").reset_index(drop=True)
    return p


def _norm(name):
    """basename that also works for names with literal backslashes (Windows zips)."""
    return re.split(r"[\\/]", name)[-1]


def index_files(root):
    """normalised basename -> full path, searching `root` recursively."""
    idx = {}
    for dp, _, fs in os.walk(root):
        for f in fs:
            idx.setdefault(_norm(f), os.path.join(dp, f))
    return idx


CACHE_RE = re.compile(r"^([A-Za-z0-9]+)[._]JK_h(\d+)_b(\d+)_MGU\.npz$")


def build_cache_index(cache_dir):
    idx = {}
    for name, path in index_files(cache_dir).items():
        m = CACHE_RE.match(name)
        if m:
            idx[(m.group(1), int(m.group(2)), int(m.group(3)))] = path
    return idx


def diagnose(cache_dir):
    print("\nDIAGNOSIS")
    print("  working directory :", os.getcwd())
    ap_ = os.path.abspath(cache_dir)
    print("  cache dir (abs)   :", ap_, "| exists:", os.path.isdir(ap_))
    if os.path.isdir(ap_):
        items = sorted(os.listdir(ap_))[:8]
        print("  first entries     :", items)
        n = sum(1 for _ in index_files(ap_))
        print("  files found (recursive):", n)
    print("  Looking for names like  BBCA_JK_h1_b0_MGU.npz . Point --cache-dir to the folder "
          "that contains them (it can be a parent folder; the search is recursive).")
    # look around for any candidate folders
    hits = []
    for dp, _, fs in os.walk(os.getcwd()):
        if any(CACHE_RE.match(_norm(f)) for f in fs[:200]):
            hits.append(dp)
        if len(hits) >= 5:
            break
    if hits:
        print("  Candidate cache folders under the working directory:")
        for h_ in hits:
            print("   ", h_)
    else:
        print("  No candidate cache folder under the working directory either "
              "(unzip data_sensitivitas.zip and use its 'cache' folder).")


def find_ihsg(price_dir, explicit):
    if explicit:
        return explicit
    idx = index_files(price_dir)
    for cand in ("^JKSE.csv", "JKSE.csv", "^JKSE.JK.csv", "IHSG.csv"):
        if cand in idx:
            return idx[cand]
    for name, path in idx.items():
        if "JKSE" in name.upper() or "IHSG" in name.upper():
            return path
    return None


def market_regime(vol_returns, window=250, lam=0.94, init=30, strict=False):
    """Tercile of the rank of current EWMA volatility within its trailing
    `window` days (current day included), computed ex ante.
    low: rank <= 1/3, high: rank > 2/3."""
    r = vol_returns.values.astype(float)
    v = np.full(len(r), np.nan)
    v[init] = np.mean(r[1:init + 1] ** 2)
    for k in range(init + 1, len(r)):
        v[k] = lam * v[k - 1] + (1 - lam) * r[k] ** 2
    s = pd.Series(np.sqrt(v), index=vol_returns.index)
    if strict:
        rk = s.rolling(window).apply(lambda x: (x < x[-1]).mean(), raw=True)
    else:
        rk = s.rolling(window).apply(lambda x: (x <= x[-1]).mean(), raw=True)
    reg = pd.Series("na", index=s.index, dtype=object)
    reg[rk <= 1 / 3] = "low"
    reg[(rk > 1 / 3) & (rk <= 2 / 3)] = "mid"
    reg[rk > 2 / 3] = "high"
    reg[rk.isna()] = "na"
    return reg


def load_stock(cidx, pidx, stock, h, last_date):
    p = read_prices(pidx[f"{stock}.JK.csv"], last_date)
    lr = np.log(p["Close"].values)
    dates = pd.DatetimeIndex(p["Date"].values)
    v = ewma_var(lr)
    T, QM = [], []
    for b in range(N_BLOCKS):
        z = np.load(cidx[(stock, h, b)])
        T.append(z["t_test"])
        QM.append(z["q_test"].astype(float))
        # consistency check between cache and price file
        t = z["t_test"]
        err = np.max(np.abs(z["y_test"] - (lr[t + h] - lr[t])))
        if err > 1e-8:
            raise ValueError(f"{stock} h={h} b={b}: y_test does not match prices "
                             f"(max err {err:.2e}). Check last-date cut / price file.")
    T = np.concatenate(T)
    QM = np.concatenate(QM)
    QE = np.sqrt(v[T] * h)[:, None] * Z[None, :]
    Y = lr[T + h] - lr[T]
    return dict(date=dates[T], Y=Y, QM=QM, QE=QE)


def period_mask(dt, period):
    if period == "all":
        return np.ones(len(dt), bool)
    if period == "pre":
        return dt < CRISIS_START
    if period == "crisis":
        return (dt >= CRISIS_START) & (dt <= CRISIS_END)
    if period == "post":
        return dt > CRISIS_END
    raise ValueError(period)


def fmt_p(p):
    if np.isnan(p):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--price-dir", default="data_multi")
    ap.add_argument("--ihsg", "--index", dest="ihsg", default=None,
                    help="CSV with Date, Close for ^JKSE (default: auto-detect ^JKSE.csv inside --price-dir)")
    ap.add_argument("--proxy", action="store_true",
                    help="equal-weight index of the stocks instead of IHSG (testing only)")
    ap.add_argument("--last-date", default="2026-11-11")
    ap.add_argument("--min-origins", type=int, default=20)
    ap.add_argument("--min-stocks", type=int, default=6)
    ap.add_argument("--strict-rank", action="store_true",
                    help="rank with '<' instead of '<=' (use only if the main check fails)")
    ap.add_argument("--out", default="h2_by_period.csv")
    a = ap.parse_args()

    cidx = build_cache_index(a.cache_dir)
    stocks = sorted({k[0] for k in cidx if k[1] == 1 and k[2] == 0})
    if not stocks:
        print(f"No cache files found in {a.cache_dir}")
        diagnose(a.cache_dir)
        sys.exit(1)
    missing = [(s_, h_, b_) for s_ in stocks for h_ in HORIZONS for b_ in range(N_BLOCKS) if (s_, h_, b_) not in cidx]
    if missing:
        sys.exit(f"Incomplete cache: {len(missing)} files missing, e.g. {missing[:3]}")
    pidx = index_files(a.price_dir)
    nofile = [s_ for s_ in stocks if f"{s_}.JK.csv" not in pidx]
    if nofile:
        sys.exit(f"Price files not found in {a.price_dir} for: {nofile[:5]} (expected NAME.JK.csv)")
    print(f"{len(stocks)} stocks found.")

    if not a.proxy:
        a.ihsg = find_ihsg(a.price_dir, a.ihsg)
        if not a.ihsg or not os.path.isfile(a.ihsg):
            sys.exit("IHSG file not found. Give --ihsg <path to ^JKSE.csv> or put ^JKSE.csv in the price dir "
                     "(or use --proxy for a test run).")
        print("IHSG file:", a.ihsg)

    # ---- market regime
    if a.ihsg:
        m = pd.read_csv(a.ihsg)
        m.columns = [str(c).strip() for c in m.columns]
        if "Date" not in m.columns:                      # e.g. yfinance: first column is 'Price'
            m = m.rename(columns={m.columns[0]: "Date"})
        if "Close" not in m.columns:
            alt = [c for c in m.columns if c.lower().replace(" ", "") in ("adjclose", "close*", "price")]
            if not alt:
                sys.exit(f"IHSG file needs a 'Close' column; found {list(m.columns)}")
            m["Close"] = m[alt[0]]
        m["Close"] = pd.to_numeric(m["Close"], errors="coerce")
        m["Date"] = pd.to_datetime(m["Date"], errors="coerce")   # drops yfinance extra header rows
        m = m.dropna(subset=["Date"])
        m = m[m["Date"] <= pd.Timestamp(a.last_date)].sort_values("Date")
        m = m.dropna(subset=["Close"])
        mr = pd.Series(np.diff(np.log(m["Close"].values)), index=pd.DatetimeIndex(m["Date"].values[1:]))
        source = "IHSG (^JKSE)"
    else:
        R = []
        for s in stocks:
            p = read_prices(pidx[f"{s}.JK.csv"], a.last_date)
            R.append(pd.Series(np.diff(np.log(p["Close"].values)), index=pd.DatetimeIndex(p["Date"].values[1:])))
        mr = pd.concat(R, axis=1, sort=True).mean(axis=1).sort_index()
        source = "EQUAL-WEIGHT PROXY (not IHSG)"
    reg = market_regime(mr, strict=a.strict_rank)
    print(f"Regime source: {source}; regime days: {reg.value_counts().to_dict()}")

    # ---- per stock ratios by period
    periods = ("all", "pre", "crisis", "post")
    rows, stock_rows = [], []
    data = {}
    for h in HORIZONS:
        for s in stocks:
            data[(s, h)] = load_stock(cidx, pidx, s, h, a.last_date)
    for per in periods:
        for h in HORIZONS:
            ratios, names, norig = [], [], []
            for s in stocks:
                d = data[(s, h)]
                r = reg.reindex(d["date"], method="ffill").values
                mask = (r == "high") & period_mask(d["date"], per)
                if mask.sum() < a.min_origins:
                    continue
                hy = (d["QM"] + d["QE"]) / 2
                ratio = pinball(hy[mask], d["Y"][mask]).mean() / pinball(d["QE"][mask], d["Y"][mask]).mean()
                ratios.append(ratio); names.append(s); norig.append(int(mask.sum()))
                stock_rows.append(dict(period=per, h=h, stock=s, n_origins_high=int(mask.sum()), ratio=ratio))
            ratios = np.array(ratios)
            if len(ratios) >= a.min_stocks:
                p = wilcoxon(ratios - 1, alternative="less").pvalue
            else:
                p = np.nan
            rows.append(dict(period=per, h=h, n_stocks=len(ratios),
                             mean_ratio=ratios.mean() if len(ratios) else np.nan,
                             median_ratio=np.median(ratios) if len(ratios) else np.nan,
                             n_stocks_below_1=int((ratios < 1).sum()),
                             total_high_origins=int(sum(norig)), p_raw=p))
    res = pd.DataFrame(rows)
    res.to_csv(a.out, index=False)
    pd.DataFrame(stock_rows).to_csv(a.out.replace(".csv", "_stock.csv"), index=False)

    # ---- validation against the main analysis
    print("\nCHECK vs Table 3 (main-sample H2):")
    ok = True
    for h in HORIZONS:
        r = res[(res.period == "all") & (res.h == h)].iloc[0]
        diff = r.mean_ratio - TARGET_MAIN[h]
        flag = "OK" if abs(diff) <= 0.0005 else "<<< DIFFERS"
        ok &= abs(diff) <= 0.0005
        print(f"  h={h}: {r.mean_ratio:.4f} (target {TARGET_MAIN[h]:.4f}, diff {diff:+.4f}) {flag}")
    if not ok:
        print("  WARNING: main-sample check failed. Try --strict-rank, check the IHSG file "
              "(adjusted close? last date? gaps?), or the regime definition in your pipeline.")

    # ---- report
    print("\nH2 by period (hybrid/EWMA pinball ratio in high-volatility mkt regime; "
          "one-sided Wilcoxon, raw p, not Holm-adjusted)")
    labels = {"pre": "Pre-crisis", "crisis": "Crisis", "post": "Post-crisis"}
    for per in ("pre", "crisis", "post"):
        s = res[res.period == per].sort_values("h")
        print(f"  {labels[per]:<12} stocks={list(s.n_stocks)}  "
              f"{' / '.join(f'{x:.4f}' for x in s.mean_ratio)}; "
              f"p: {' / '.join(fmt_p(x) for x in s.p_raw)}")
    print("\nPaste-ready for Table 9 (H2 cells):")
    for per in ("pre", "crisis", "post"):
        s = res[res.period == per].sort_values("h")
        print(f"  {labels[per]}: H2 {' / '.join(f'{x:.4f}' for x in s.mean_ratio)}; "
              f"raw p {' / '.join(fmt_p(x) for x in s.p_raw)}")
    print(f"\nSaved {a.out} and {a.out.replace('.csv', '_stock.csv')}")
    if a.proxy:
        print("NOTE: --proxy was used. Re-run with --ihsg before using these numbers.")


if __name__ == "__main__":
    main()
