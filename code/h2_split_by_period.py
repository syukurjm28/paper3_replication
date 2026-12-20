#!/usr/bin/env python3
"""
H2 by period (pre-crisis / crisis / post-crisis)  --  Table 9, Panel B (H2 rows).

H2: in the high-volatility market (mkt) regime, pinball-loss ratio
    MGU+EWMA / EWMA < 1, tested across stocks with a one-sided Wilcoxon
    signed-rank test (ratio - 1, alternative 'less').

REVISION (regime rule)
  The market regime is now built EXACTLY as in the main pipeline
  (bbca_prob_baselines.market_vol / rank_of / to_regime, as used by bbca_prob_h4h5.py):
    1. index log-returns on the INDEX calendar, first return set to 0, EWMA volatility
       (lambda = 0.94, init = 30, bbca_prob_trading.ewma_sigma);
    2. the index VOLATILITY is carried forward (ffill) onto each stock's own calendar, so
       the 52 dates on which the IHSG file has no close receive the most recent volatility;
    3. the rank of that volatility within its trailing 250 days (current day included, i.e.
       251 values, '<=' ties) is computed ON THE STOCK'S CALENDAR;
    4. high regime: rank > 2/3.
  The earlier version of this script carried the regime LABEL forward and ranked on the index
  calendar. That variant is still available with --legacy-label-ffill (for comparison with the
  0.9958 / 0.9942 values reported in Section 3.10, item 7); do not use it for the manuscript.

WHAT IT NEEDS
  1. cache/{STOCK}_JK_h{h}_b{b}_MGU.npz   (keys: t_test, y_test, q_test)
  2. data_multi/{STOCK}.JK.csv            (columns: Date, Close)
  3. IHSG (^JKSE) daily close CSV         (columns: Date, Close); in the repository: data/raw/JKSE.csv
     (--proxy builds an equal-weight index of the stocks instead; testing only)

USAGE
  python h2_split_by_period.py --cache-dir path/to/cache --price-dir path/to/data_multi --ihsg data/raw/JKSE.csv
  (folders are searched recursively; ^JKSE.csv / JKSE.csv is auto-detected inside --price-dir)

OUTPUT
  h2_by_period.csv        period x horizon summary
  h2_by_period_stock.csv  per-stock ratios (for audit)
  A paste-ready block for Table 9 is printed at the end.

CHECK
  The script first reproduces the MAIN-SAMPLE H2 (Table 3: 0.9950 / 0.9956 / 0.9944; raw p
  <0.001 / 0.042 / 0.0503) and warns if the mean ratio differs by more than --tol (default 0.0005).
  Do not use the period results if that check fails.
"""
import argparse, os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon

TAUS = np.array([.05, .10, .25, .50, .75, .90, .95])
Z = norm.ppf(TAUS)
LAMBDA = 0.94                      # bbca_prob_trading.EWMA_LAMBDA
REG_WIN = 250                      # bbca_prob_extra.REG_WIN

HORIZONS = (1, 3, 7)
N_BLOCKS = 8
CRISIS_START = pd.Timestamp("2020-02-01")
CRISIS_END = pd.Timestamp("2021-06-30")
TARGET_MAIN = {1: 0.9950, 3: 0.9956, 7: 0.9944}        # Table 3, H2 (IHSG regime, as registered)
TARGET_P = {1: None, 3: 0.042, 7: 0.0503}              # Table 3 raw p (h = 1 is < 0.001)


# ----------------------------------------------------------------- helpers
def pinball(q, y):
    d = y[:, None] - q
    return np.mean(np.maximum(TAUS * d, (TAUS - 1) * d), axis=1)


def ewma_sigma(r1, lam=LAMBDA, init=30):
    """Identical to bbca_prob_trading.ewma_sigma (r1 starts with a leading 0.0)."""
    n = len(r1)
    s2 = np.empty(n)
    s2[:init] = np.var(r1[1:init + 1])
    for i in range(init, n):
        s2[i] = lam * s2[i - 1] + (1 - lam) * r1[i] ** 2
    return np.sqrt(s2)


def rank_of(vol, win=REG_WIN):
    """Identical to bbca_prob_baselines.rank_of."""
    n = len(vol)
    rk = np.full(n, 0.5)
    for i in range(60, n):
        seg = vol[max(0, i - win):i + 1]
        seg_ok = seg[~np.isnan(seg)]
        if len(seg_ok) and not np.isnan(vol[i]):
            rk[i] = np.mean(seg_ok <= vol[i])
    return rk


def to_regime(rank):
    """Identical to bbca_prob_baselines.to_regime: 0 = low, 1 = mid, 2 = high."""
    return np.where(rank < 1 / 3, 0, np.where(rank > 2 / 3, 2, 1))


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


def read_index_close(path, last_date):
    """IHSG closes as a Series indexed by date (tolerates yfinance-style extra header rows)."""
    m = pd.read_csv(path)
    m.columns = [str(c).strip() for c in m.columns]
    if "Date" not in m.columns:
        m = m.rename(columns={m.columns[0]: "Date"})
    if "Close" not in m.columns:
        alt = [c for c in m.columns if c.lower().replace(" ", "") in ("adjclose", "close*", "price")]
        if not alt:
            sys.exit(f"IHSG file needs a 'Close' column; found {list(m.columns)}")
        m["Close"] = m[alt[0]]
    m["Close"] = pd.to_numeric(m["Close"], errors="coerce")
    m["Date"] = pd.to_datetime(m["Date"], errors="coerce")
    m = m.dropna(subset=["Date"])
    s = pd.Series(m["Close"].values, index=pd.DatetimeIndex(m["Date"].values)).sort_index()
    s = s[~s.index.duplicated(keep="last")].dropna()
    return s[s.index <= pd.Timestamp(last_date)]


def market_vol_index(s):
    """EWMA volatility of the index return on the INDEX calendar (as bbca_prob_baselines.market_vol)."""
    r = np.log(s).diff().fillna(0.0)
    return pd.Series(ewma_sigma(r.values.astype(float)), index=r.index)


def market_vol_proxy(stock_prices, min_stocks=3):
    """Equal-weight proxy (as bbca_prob_baselines.market_vol without an index file). Testing only."""
    cols = {k: pd.Series(np.log(v["Close"].values), index=pd.DatetimeIndex(v["Date"].values)).diff()
            for k, v in stock_prices.items()}
    R = pd.concat(cols, axis=1)
    r = R.mean(axis=1).where(R.notna().sum(axis=1) >= min_stocks).fillna(0.0)
    return pd.Series(ewma_sigma(r.values.astype(float)), index=r.index)


def high_regime(vol_index, dates_stock, T, legacy_label_ffill=False):
    """Boolean array: is origin T (index into the stock's price series) in the high-volatility regime?"""
    if legacy_label_ffill:        # superseded variant: rank on the INDEX calendar, carry the LABEL forward
        lab = pd.Series(to_regime(rank_of(vol_index.values)), index=vol_index.index)
        lab = lab.reindex(dates_stock, method="ffill")
        return (lab.values[T] == 2)
    aligned = vol_index.reindex(dates_stock, method="ffill").values      # carry the VOLATILITY forward
    return to_regime(rank_of(aligned))[T] == 2


def load_stock(cidx, pidx, stock, h, last_date):
    p = read_prices(pidx[f"{stock}.JK.csv"], last_date)
    lr = np.log(p["Close"].values)
    dates = pd.DatetimeIndex(p["Date"].values)
    r1 = np.r_[0.0, np.diff(lr)]
    sd = ewma_sigma(r1)
    T, QM = [], []
    for b in range(N_BLOCKS):
        z = np.load(cidx[(stock, h, b)])
        T.append(z["t_test"])
        QM.append(z["q_test"].astype(float))
        t = z["t_test"]
        err = np.max(np.abs(z["y_test"] - (lr[t + h] - lr[t])))
        if err > 1e-8:
            raise ValueError(f"{stock} h={h} b={b}: y_test does not match prices "
                             f"(max err {err:.2e}). Check last-date cut / price file.")
    T = np.concatenate(T)
    QM = np.concatenate(QM)
    QE = (sd[T] * np.sqrt(h))[:, None] * Z[None, :]
    Y = lr[T + h] - lr[T]
    return dict(date=dates[T], dates_all=dates, T=T, Y=Y, QM=QM, QE=QE)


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
                    help="CSV with Date, Close for ^JKSE (default: auto-detect ^JKSE.csv / JKSE.csv inside --price-dir)")
    ap.add_argument("--proxy", action="store_true",
                    help="equal-weight index of the stocks instead of IHSG (testing only)")
    ap.add_argument("--legacy-label-ffill", action="store_true",
                    help="superseded variant: carry the regime LABEL forward (comparison only)")
    ap.add_argument("--last-date", default="2026-11-11")
    ap.add_argument("--min-origins", type=int, default=20)
    ap.add_argument("--min-stocks", type=int, default=6)
    ap.add_argument("--tol", type=float, default=0.0005, help="tolerance of the main-sample check")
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

    # ---- market volatility (index calendar)
    if a.proxy:
        vol = market_vol_proxy({s_: read_prices(pidx[f"{s_}.JK.csv"], a.last_date) for s_ in stocks})
        source = "EQUAL-WEIGHT PROXY (not IHSG)"
    else:
        a.ihsg = find_ihsg(a.price_dir, a.ihsg)
        if not a.ihsg or not os.path.isfile(a.ihsg):
            sys.exit("IHSG file not found. Give --ihsg <path to JKSE.csv> or put it in the price dir "
                     "(or use --proxy for a test run).")
        s_idx = read_index_close(a.ihsg, a.last_date)
        vol = market_vol_index(s_idx)
        source = f"IHSG (^JKSE), {len(s_idx)} closes, {s_idx.index.min().date()} to {s_idx.index.max().date()}"
        print("IHSG file:", a.ihsg)
    rule = "LABEL carried forward (legacy variant)" if a.legacy_label_ffill else "index VOLATILITY carried forward, rank on the stock calendar (main-pipeline rule)"
    print(f"Regime source: {source}\nRegime rule  : {rule}")

    # ---- per-stock data and high-volatility flag
    data = {}
    for h in HORIZONS:
        for s in stocks:
            d = load_stock(cidx, pidx, s, h, a.last_date)
            d["high"] = high_regime(vol, d["dates_all"], d["T"], a.legacy_label_ffill)
            data[(s, h)] = d
    share = np.mean([data[(s, 1)]["high"].mean() for s in stocks])
    print(f"Mean share of high-regime origins per stock (h=1): {share:.3f}")

    # ---- per-stock ratios by period
    periods = ("all", "pre", "crisis", "post")
    rows, stock_rows = [], []
    for per in periods:
        for h in HORIZONS:
            ratios, norig = [], []
            for s in stocks:
                d = data[(s, h)]
                mask = d["high"] & period_mask(d["date"], per)
                if mask.sum() < a.min_origins:
                    continue
                hy = (d["QM"] + d["QE"]) / 2
                ratio = pinball(hy[mask], d["Y"][mask]).mean() / pinball(d["QE"][mask], d["Y"][mask]).mean()
                ratios.append(ratio); norig.append(int(mask.sum()))
                stock_rows.append(dict(period=per, h=h, stock=s, n_origins_high=int(mask.sum()), ratio=ratio))
            ratios = np.array(ratios)
            p = wilcoxon(ratios - 1, alternative="less").pvalue if len(ratios) >= a.min_stocks else np.nan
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
        good = abs(diff) <= a.tol
        ok &= good
        tp = TARGET_P[h]
        ptxt = f"raw p {fmt_p(r.p_raw)} (Table 3: {'<0.001' if tp is None else tp})"
        print(f"  h={h}: {r.mean_ratio:.4f} (target {TARGET_MAIN[h]:.4f}, diff {diff:+.4f}) "
              f"{'OK' if good else '<<< DIFFERS'}; {ptxt}")
    if not ok:
        print("  WARNING: main-sample check failed. Check the IHSG file (adjusted close? last date? gaps?), "
              "the --last-date cut and that the cache is the one behind Table 3. "
              "Do NOT use the period results below until the check passes.")
    if a.proxy or a.legacy_label_ffill:
        print("  NOTE: --proxy / --legacy-label-ffill selected: results are for comparison only.")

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


if __name__ == "__main__":
    main()
