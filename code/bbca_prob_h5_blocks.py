"""
bbca_prob_h5_blocks.py - H5 on the registered crisis BLOCKS, and Family 2 (H4 + block-based H5)
==========================================================================================
This script produces the block-based H5 results (Table 6 and the H5 rows of Table 9) and the Holm
adjustment of Family 2 (H4 and H5 together, 6 p-values).  It is ADDITIVE: it does not modify any
other script.  It imports bbca_prob_h4h5.py and reuses its functions unchanged (build_groups for the
cached forecasts, h4_fz0 for H4, h5_crisis_coverage for the superseded date-window H5), so H4 is
computed exactly as before.

H5 (registered):  during the crisis test blocks, the absolute deviation of the 5% VaR hit rate of
MGU+EWMA from the nominal 5% is no larger than that of Gaussian-EWMA (one-sided paired Wilcoxon
signed-rank test across stocks; alternative: the hybrid's deviation is smaller), h in {1, 3, 7}.

Definition of the crisis sample (the point in which this script differs from bbca_prob_h4h5.py):
    bbca_prob_h4h5.py (superseded)   test origins dated 2020-02-01 .. 2021-06-30 (date window)
    this script                      ALL test origins of every 250-day test block that overlaps
                                     2020-02-01 .. 2021-06-30 (about 500 origins per stock and
                                     horizon, about August 2019 to August 2021 with 8 blocks ending
                                     on 11 November 2026).
A block overlaps the window if its first origin date is <= 2021-06-30 and its last origin date is
>= 2020-02-01.  Blocks are the ones defined by bbca_prob_trading.blocks(), so they are identical to
the blocks of the forecasting run.

USAGE (same flags as the forecasting run, exactly as for bbca_prob_h4h5.py):
    python bbca_prob_h5_blocks.py --tickers LQ45 --blocks 8 --test-len 250 --out results_prob_lq45 \
           --max-jumps 5 --index data_multi/^JKSE.csv
H4 and H5 do not depend on the market-regime series; --index only keeps the configuration identical
to the main run.  Check the printed configuration banner first: it must show 33 stocks, 8 blocks x 250.

OUTPUT (in <--out>/):
    keluarga2_h4_h5_blocks.csv        H4 and block-based H5, with Holm over the 6 p-values (Family 2)
    h5_blocks_by_stock.csv            per-stock audit: crisis blocks, origins, hit rates, deviations
    h5_date_window_comparison.csv     date-window H5 (superseded), NOT included in the Holm correction
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

import bbca_prob_trading as P
import bbca_prob_var as V
import bbca_prob_scale as S
import bbca_prob_h4h5 as H

ALPHA = H.ALPHA
CRISIS_START, CRISIS_END = H.CRISIS_START, H.CRISIS_END
MODEL, BENCH = H.SET_H5_MODEL, H.SET_H5_BENCH
MIN_CRISIS_ORIGINS = H.MIN_H5_CRISIS_ORIGINS
MIN_STOCKS_WILCOXON = 6
OUT = lambda f: os.path.join(P.OUTPUT_DIR, f)


def crisis_mask_by_blocks(t, d_index, bl, start=CRISIS_START, end=CRISIS_END):
    """Boolean mask over the concatenated test origins `t` (indices into the price series) that
    belong to a block overlapping [start, end].  `bl` is the list of (t0, t1) block ranges of the
    origin index (bbca_prob_trading.blocks).  Returns (mask, ids of the crisis blocks)."""
    t = np.asarray(t)
    d_index = pd.DatetimeIndex(d_index)
    mask = np.zeros(len(t), bool)
    crisis_blocks = []
    for k, (t0, t1) in enumerate(bl):
        inblk = (t >= t0) & (t < t1)
        if not inblk.any():
            continue
        first, last = d_index[inblk].min(), d_index[inblk].max()
        if first <= end and last >= start:
            mask |= inblk
            crisis_blocks.append(k)
    return mask, crisis_blocks


def h5_block_based(G, dates, prices):
    """Per-stock deviations on the crisis blocks and the one-sided paired Wilcoxon test per horizon."""
    summary, audit = [], []
    for h in P.HORIZONS:
        dev = {}
        for (tk, hh), g in G.items():
            if hh != h or MODEL not in g["Q"] or BENCH not in g["Q"]:
                continue
            t, y = g["t"], g["y"]
            d_index = pd.DatetimeIndex(dates[tk][t])
            bl = P.blocks(len(prices[tk]), h)
            crisis, cblocks = crisis_mask_by_blocks(t, d_index, bl)
            if crisis.sum() < MIN_CRISIS_ORIGINS:
                continue
            row = dict(stock=tk, h=h, crisis_blocks=",".join(map(str, cblocks)), n_crisis_origins=int(crisis.sum()),
                       first_origin=str(d_index[crisis].min().date()), last_origin=str(d_index[crisis].max().date()))
            for nm in (MODEL, BENCH):
                v, _ = V.risk_forecasts(g, nm, ALPHA)["raw"]
                hit = float((y[crisis] <= v[crisis]).mean())
                dev.setdefault(nm, {})[tk] = abs(hit - ALPHA)
                row[f"hit_{nm}"] = hit
                row[f"dev_{nm}"] = abs(hit - ALPHA)
            audit.append(row)
        a, b = pd.Series(dev.get(MODEL, {})), pd.Series(dev.get(BENCH, {}))
        common = a.index.intersection(b.index)
        diff = (a[common] - b[common]).dropna()
        p = float(stats.wilcoxon(diff, alternative="less").pvalue) if len(diff) >= MIN_STOCKS_WILCOXON and np.any(diff != 0) else np.nan
        summary.append({"h": h, "n_stocks": len(diff),
                        "mean_dev_model": float(a[common].mean()) if len(common) else np.nan,
                        "mean_dev_bench": float(b[common].mean()) if len(common) else np.nan,
                        "p_one_sided": p})
    return pd.DataFrame(summary), pd.DataFrame(audit)


def analyze(G, dates, prices):
    H4 = H.h4_fz0(G, dates).assign(hyp="H4")
    H5, audit = h5_block_based(G, dates, prices)
    H5 = H5.assign(hyp="H5")
    fam2 = pd.concat([H4, H5], ignore_index=True)
    mask = fam2["p_one_sided"].notna()
    fam2["p_holm"] = np.nan
    if mask.sum() > 0:
        fam2.loc[mask, "p_holm"] = P.holm(fam2.loc[mask, "p_one_sided"].values)
    fam2["supported_5pct"] = fam2["p_holm"] < 0.05
    return fam2, audit


def main():
    a = S.parse()
    a.stage = "analyze"
    sys.argv = [sys.argv[0]] + (["--index", a.index] if a.index else [])
    S.configure(a)
    S.MIN_BLOCKS, S.MAX_JUMPS = a.min_blocks, a.max_jumps
    S.set_end(a)
    S.check_universe()
    H.print_config_banner(a)

    dfs, prices, dates = H.load_all()
    if not dfs:
        print("Tidak ada data harga - jalankan bbca_prob_scale.py --stage download dulu dengan flag yang sama.")
        return
    print(f"{len(dfs)} saham dimuat; membangun classical features dan rezim...")
    G = H.build_groups(dfs, prices, dates, a.index)

    fam2, audit = analyze(G, dates, prices)
    window = H.h5_crisis_coverage(G, dates).assign(hyp="H5_date_window")

    # sanity checks on the crisis sample
    if len(audit):
        sets = audit.groupby("h")["crisis_blocks"].agg(lambda s: sorted(set(s)))
        med = audit.groupby("h")["n_crisis_origins"].median()
        print("\nCrisis blocks per horizon (block indices, 0 = oldest):")
        for h in P.HORIZONS:
            print(f"  h={h}: blocks {sets.get(h)}; median crisis origins per stock {med.get(h)}; "
                  f"origin dates {audit[audit.h == h].first_origin.min()} .. {audit[audit.h == h].last_origin.max()}")
        if any(len(s) > 1 for s in sets):
            print("  !! PERINGATAN: blok krisis tidak sama antar saham - periksa kalender/tanggal data.")
        if (med < 400).any() or (med > 600).any():
            print("  !! PERINGATAN: median origin krisis jauh dari sekitar 500 (2 blok x 250). "
                  "Cek --blocks 8 --test-len 250 dan --end.")
    else:
        print("\n  !! PERINGATAN KERAS: tidak ada saham dengan origin pada blok krisis. Cek --blocks/--test-len/--end.")

    os.makedirs(P.OUTPUT_DIR, exist_ok=True)
    fam2.to_csv(OUT("keluarga2_h4_h5_blocks.csv"), index=False)
    audit.to_csv(OUT("h5_blocks_by_stock.csv"), index=False)
    window.to_csv(OUT("h5_date_window_comparison.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== Keluarga 2 (H4 + H5 berbasis blok), Holm atas 6 p-value ===")
    cols = ["hyp", "h", "n_days", "n_stocks", "rel_fz0", "mean_dev_model", "mean_dev_bench",
            "dm_stat", "p_one_sided", "p_holm", "supported_5pct"]
    print(fam2[[c for c in cols if c in fam2.columns]].round(4).to_string(index=False))
    print("\n=== H5 versi jendela tanggal (digantikan; TIDAK ikut Holm) ===")
    print(window[["h", "n_stocks", "mean_dev_model", "mean_dev_bench", "p_one_sided"]].round(4).to_string(index=False))
    for hyp in ("H4", "H5"):
        s = fam2[fam2.hyp == hyp]
        print(f"  {hyp}: didukung (p_holm < 0.05) di {int(s.supported_5pct.sum())} dari "
              f"{int(s['p_one_sided'].notna().sum())} horizon yang berhasil diuji")
    print(f"\nTersimpan: {OUT('keluarga2_h4_h5_blocks.csv')}, {OUT('h5_blocks_by_stock.csv')}, "
          f"{OUT('h5_date_window_comparison.csv')}")


if __name__ == "__main__":
    main()
