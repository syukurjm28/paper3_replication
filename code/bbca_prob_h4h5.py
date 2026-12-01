"""
bbca_prob_h4h5.py - Confirmatory tests H4 and H5 (Keluarga 2, pre-registered on OSF)
=====================================================================================
ADDITIVE script: does NOT modify bbca_prob_var.py, bbca_prob_baselines.py, bbca_prob_trading.py or
bbca_prob_scale.py. It only imports and reuses their library functions and the cache that --stage predict
already wrote (classical_features, group_base, risk_forecasts, fz0, dm_loss, holm).

CRITICAL - read before running: each `python ...` invocation is a FRESH process, so bbca_prob_trading's
module-level defaults (the ORIGINAL 10-stock, 3-block sample) apply unless configured. This script
therefore parses the IDENTICAL command-line arguments as bbca_prob_scale.py by importing and calling its
own parse()/configure()/set_end()/check_universe() directly - the same functions --stage predict itself
used - so the universe, block count, end-date cut, and output folder can never silently drift from
whatever you actually used to build the cache. It prints the resolved configuration BEFORE computing
anything, specifically so a wrong universe is caught in the first two seconds, not after the final table.

    python bbca_prob_h4h5.py --index data_multi/^JKSE.csv
    python bbca_prob_h4h5.py --tickers LQ45 --blocks 8 --test-len 250 --out results_prob_lq45 --index data_multi/^JKSE.csv

Use EXACTLY the same --tickers/--blocks/--test-len/--out/--start/--end/--data/--min-blocks flags you
passed to `python bbca_prob_scale.py --stage predict` (bare `python bbca_prob_h4h5.py` alone now matches
bbca_prob_scale.py's own defaults: --tickers LQ45, --blocks 8, --out results_prob_lq45).

Pre-registered hypotheses (Keluarga 2, Holm-corrected SEPARATELY from Keluarga 1's 12 p-values):
    H4  Pooled FZ0 loss (alpha=0.05) of MGU+EWMA is lower than EWMA+GJ (one-sided pooled Diebold-Mariano,
        HAC with h-1 lags, HLN correction), h in {1,3,7}.
    H5  During the pre-specified crisis test blocks (2020-02-01 to 2021-06-30), the absolute deviation of
        MGU+EWMA's 5% VaR hit rate from the nominal 5% level is no larger than that of Gauss-EWMA
        (one-sided paired Wilcoxon signed-rank across stocks), h in {1,3,7}.

Disclosed discrepancy (see the pre-registration's post-registration addendum): the registered text states
that a HAC variance <= 0 in the DM test should fall back to p = 1 rather than propagate as NaN, but no
function in the frozen commit implements this. SAFE_DM_NAN_POLICY below implements exactly that fallback
ONLY for that specific case (it prints an explicit warning whenever it actually fires). A p-value that is
NaN for any OTHER reason (too few dates, too few stocks) is left as NaN and excluded from the Holm
correction rather than silently treated as 1.0 - that is a materially different situation (a test that
could not be run at all) and must be disclosed separately.

Output: <P.OUTPUT_DIR>/keluarga2_h4_h5.csv (OUTPUT_DIR is whatever --out resolves to, e.g. results_prob_lq45).
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import bbca_prob_trading as P
import bbca_prob_baselines as B
import bbca_prob_var as V
import bbca_prob_scale as S   # reused ONLY for its parse()/configure()/set_end()/check_universe(), so
                              # this script's notion of "the universe" can never drift from --stage predict's.

ALPHA = 0.05
CRISIS_START, CRISIS_END = pd.Timestamp("2020-02-01"), pd.Timestamp("2021-06-30")
SET_H4_MODEL, SET_H4_BENCH = "MGU+EWMA", "EWMA+GJ"
SET_H5_MODEL, SET_H5_BENCH = "MGU+EWMA", "EWMA"
MIN_H5_CRISIS_ORIGINS = 20
MIN_STOCKS_POOL = 3
OUT = lambda f: os.path.join(P.OUTPUT_DIR, f)
SAFE_DM_NAN_POLICY = True


def safe_dm_loss(d, h, context):
    stat, p = P.dm_loss(np.asarray(d, dtype=float), h)
    if not np.isfinite(p):
        print(f"  WARNING [{context}]: dm_loss returned NaN (HAC variance <= 0, n={len(d)} dates). "
              + ("Falling back to p=1.0 per the OSF registration text."
                 if SAFE_DM_NAN_POLICY else "NaN left as-is (SAFE_DM_NAN_POLICY=False)."))
        if SAFE_DM_NAN_POLICY:
            return stat, 1.0
    return stat, p


def one_sided(stat, p):
    if not np.isfinite(p):
        return np.nan
    return p / 2 if stat < 0 else 1 - p / 2


def load_all():
    """ticker -> price DataFrame (Date, Close); P.TICKERS and P.load_prices are whatever check_universe()
    and set_end() just configured, so this already reflects the real --stage predict universe and end-date cut."""
    dfs, prices, dates = {}, {}, {}
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is None:
            continue
        dfs[tk] = df
        prices[tk] = df["Close"].values.astype(float)
        dates[tk] = pd.to_datetime(df["Date"]).values
    return dfs, prices, dates


def build_groups(dfs, prices, dates, index_path):
    mv = B.market_vol(dfs, index_path)
    G = {}
    for tk, px in prices.items():
        F = B.classical_features(px)
        mkt_vol_aligned = mv.reindex(pd.DatetimeIndex(dates[tk]), method="ffill").values
        rk = {"ewma": B.rank_of(F["sd94"]), "mkt": B.rank_of(mkt_vol_aligned), "rv": B.rank_of(F["rv"])}
        lab = {c: B.to_regime(rk[c]) for c in B.REGDEFS}
        for h in P.HORIZONS:
            g = B.group_base(tk, h, px, F, lab, rk)
            if g is not None:
                G[(tk, h)] = g
        print(f"  {tk}: classical features + regimes done ({len(P.HORIZONS)} horizons)")
    return G


def h4_fz0(G, dates):
    rows = []
    for h in P.HORIZONS:
        per_stock = {}
        for (tk, hh), g in G.items():
            if hh != h or SET_H4_MODEL not in g["Q"] or SET_H4_BENCH not in g["Q"]:
                continue
            t, y = g["t"], g["y"]
            d_index = pd.DatetimeIndex(dates[tk][t])
            for nm in (SET_H4_MODEL, SET_H4_BENCH):
                v, e = V.risk_forecasts(g, nm, ALPHA)["raw"]
                fz = V.fz0(y, v, e, ALPHA)
                per_stock.setdefault(nm, {})[tk] = pd.Series(fz, index=d_index)
        if SET_H4_MODEL not in per_stock or SET_H4_BENCH not in per_stock:
            rows.append({"h": h, "n_days": 0, "rel_fz0": np.nan, "dm_stat": np.nan, "p_one_sided": np.nan})
            continue
        dA, dB = pd.concat(per_stock[SET_H4_MODEL], axis=1), pd.concat(per_stock[SET_H4_BENCH], axis=1)
        a = dA.mean(axis=1)[dA.notna().sum(axis=1) >= MIN_STOCKS_POOL]
        b = dB.mean(axis=1)[dB.notna().sum(axis=1) >= MIN_STOCKS_POOL]
        d = pd.concat([a, b], axis=1).dropna()
        if len(d) < 100:
            rows.append({"h": h, "n_days": len(d), "rel_fz0": np.nan, "dm_stat": np.nan, "p_one_sided": np.nan})
            continue
        diff = (d.iloc[:, 0] - d.iloc[:, 1]).values
        stat, p = safe_dm_loss(diff, h, f"H4 h={h}")
        rows.append({"h": h, "n_days": len(d), "rel_fz0": float(d.iloc[:, 0].mean() / d.iloc[:, 1].mean()),
                     "dm_stat": stat, "p_one_sided": one_sided(stat, p)})
    return pd.DataFrame(rows)


def h5_crisis_coverage(G, dates):
    rows = []
    for h in P.HORIZONS:
        dev = {}
        for (tk, hh), g in G.items():
            if hh != h or SET_H5_MODEL not in g["Q"] or SET_H5_BENCH not in g["Q"]:
                continue
            t, y = g["t"], g["y"]
            d_index = pd.DatetimeIndex(dates[tk][t])
            crisis = (d_index >= CRISIS_START) & (d_index <= CRISIS_END)
            if crisis.sum() < MIN_H5_CRISIS_ORIGINS:
                continue
            for nm in (SET_H5_MODEL, SET_H5_BENCH):
                v, _ = V.risk_forecasts(g, nm, ALPHA)["raw"]
                hit = (y[crisis] <= v[crisis]).astype(float)
                dev.setdefault(nm, {})[tk] = abs(float(hit.mean()) - ALPHA)
        a, b = pd.Series(dev.get(SET_H5_MODEL, {})), pd.Series(dev.get(SET_H5_BENCH, {}))
        common = a.index.intersection(b.index)
        diff = (a[common] - b[common]).dropna()
        p = float(stats.wilcoxon(diff, alternative="less").pvalue) if len(diff) >= 6 and np.any(diff != 0) else np.nan
        rows.append({"h": h, "n_stocks": len(diff),
                     "mean_dev_model": float(a[common].mean()) if len(common) else np.nan,
                     "mean_dev_bench": float(b[common].mean()) if len(common) else np.nan,
                     "p_one_sided": p})
    return pd.DataFrame(rows)


def print_config_banner(a):
    print("=" * 78)
    print("KONFIGURASI (harus identik dengan yang dipakai untuk --stage predict!)")
    print("=" * 78)
    sample = ", ".join(P.TICKERS[:6]) + (", ..." if len(P.TICKERS) > 6 else "")
    print(f"  --tickers     : {a.tickers}  ->  {len(P.TICKERS)} saham lolos filter ({sample})")
    print(f"  --blocks      : {P.N_ORIGINS}    --test-len: {P.TEST_LEN}")
    print(f"  --start/--end : {a.start} / {a.end}   (END_CUT efektif: {S.END_CUT})")
    print(f"  --out         : {P.OUTPUT_DIR}")
    print(f"  --index       : {a.index}")
    print("=" * 78)
    if a.tickers.upper() == "LQ45" and len(P.TICKERS) < 25:
        print(f"  !! PERINGATAN: universe LQ45 semestinya sekitar 40 saham (sebelum filter data), "
              f"tapi hanya {len(P.TICKERS)} yang lolos. Cek jumps_audit.csv / tickers_used.csv di {P.OUTPUT_DIR}/.")
    if P.N_ORIGINS * P.TEST_LEN < 1500:
        print(f"  !! PERINGATAN: {P.N_ORIGINS} blok x {P.TEST_LEN} hari = {P.N_ORIGINS * P.TEST_LEN} hari mundur "
              f"dari akhir data - mungkin TIDAK menjangkau periode krisis 2020-2021. Cek H5 di bawah dengan cermat.")
    if a.max_jumps is None:
        print("  !! PERINGATAN: --max-jumps tidak diset (None) - kriteria inklusi (b) Bagian 4.1 pra-registrasi "
              "(<=5 lonjakan harian >20%, kecuali split resmi terverifikasi) TIDAK ditegakkan sama sekali. "
              "Cek jumps_audit.csv di atas - saham dengan >5 lonjakan tetap ikut dianalisis kecuali Anda "
              "menambahkan --max-jumps 5 (atau memverifikasi tiap lonjakan sebagai split resmi secara manual).")
    seeds_str = ",".join(str(s) for s in P.SEEDS)
    print(f"  --seeds (hanya relevan untuk cache baru, BUKAN untuk cache lama yang sudah ada): {seeds_str}")
    print("     Angka 'networks to fit' pada log check_universe() di atas dihitung dari --seeds invokasi INI, "
          "bukan dibaca dari cache - itu TIDAK membuktikan berapa seed yang dipakai saat cache ini dibangun.")
    print()


def main():
    a = S.parse()
    a.stage = "analyze"          # prefer the authoritative end_used.txt recorded by the real predict run,
                                  # over recomputing it, whenever that file already exists
    sys.argv = [sys.argv[0]] + (["--index", a.index] if a.index else [])
    S.configure(a)
    S.MIN_BLOCKS, S.MAX_JUMPS = a.min_blocks, a.max_jumps
    S.set_end(a)
    S.check_universe()           # resolves P.TICKERS down to what --stage predict ACTUALLY used
    print_config_banner(a)

    dfs, prices, dates = load_all()
    if not dfs:
        print("Tidak ada data harga - jalankan bbca_prob_scale.py --stage download dulu dengan flag yang sama.")
        return
    print(f"{len(dfs)} saham dimuat; membangun classical features dan rezim...")
    G = build_groups(dfs, prices, dates, a.index)

    H4 = h4_fz0(G, dates).assign(hyp="H4")
    H5 = h5_crisis_coverage(G, dates).assign(hyp="H5")
    fam2 = pd.concat([H4, H5], ignore_index=True)

    if (fam2[fam2.hyp == "H5"]["n_stocks"].fillna(0) == 0).all():
        print("\n  !! PERINGATAN KERAS: H5 mendapat NOL saham dengan origin pada blok krisis "
              "(2020-02-01 s.d. 2021-06-30) di SEMUA horizon.\n"
              "     Ini hampir pasti berarti --blocks/--test-len/--end di atas tidak menjangkau periode "
              "itu. JANGAN lanjut ke H4 juga sebelum ini diperbaiki - periksa ulang argumen CLI Anda.")

    mask = fam2["p_one_sided"].notna()
    fam2["p_holm"] = np.nan
    if mask.sum() > 0:
        fam2.loc[mask, "p_holm"] = P.holm(fam2.loc[mask, "p_one_sided"].values)
    fam2["supported_5pct"] = fam2["p_holm"] < 0.05

    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    fam2.to_csv(OUT("keluarga2_h4_h5.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== Keluarga 2 (H4, H5) - Holm atas p-value yang berhasil dihitung, TERPISAH dari Keluarga 1 ===")
    cols = ["hyp", "h", "n_days", "n_stocks", "rel_fz0", "mean_dev_model", "mean_dev_bench",
            "dm_stat", "p_one_sided", "p_holm", "supported_5pct"]
    print(fam2[cols].round(4).to_string(index=False))
    if mask.sum() < len(fam2):
        print(f"\n  CATATAN: {len(fam2) - int(mask.sum())} dari {len(fam2)} uji tidak bisa dihitung "
              f"(data tidak cukup) - laporkan ini eksplisit di Bagian 8 naskah final.")
    for hyp in ("H4", "H5"):
        s = fam2[fam2.hyp == hyp]
        print(f"  {hyp}: didukung (p_holm < 0.05) di {int(s.supported_5pct.sum())} dari "
              f"{int(s['p_one_sided'].notna().sum())} horizon yang berhasil diuji")
    print(f"\nTersimpan: {OUT('keluarga2_h4_h5.csv')}")


if __name__ == "__main__":
    main()
