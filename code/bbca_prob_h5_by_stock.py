"""
bbca_prob_h5_by_stock.py - ADDITIVE helper: dumps the per-stock VaR-5% hit counts that H5 is built from,
split into pre-crisis / crisis / post-crisis by DATE, so H5 can be recomputed for any stock subset.

It reuses bbca_prob_h4h5.py unchanged (same universe, same cache, same CLI flags), exactly like that script does.
Run it with EXACTLY the same flags you used for bbca_prob_h4h5.py, for example:

    python bbca_prob_h5_by_stock.py --index data_multi/^JKSE.csv

Output: <OUTPUT_DIR>/h5_hits_by_stock_period.csv with columns
    ticker, h, set, period, n, hits, hit_rate
where period is one of pre (< CRISIS_START), crisis (CRISIS_START..CRISIS_END inclusive), post (> CRISIS_END).
Sanity check before using it: for period == "crisis", the mean over stocks of |hit_rate - 0.05| for
MGU+EWMA and EWMA must reproduce mean_dev_model / mean_dev_bench in keluarga2_h4_h5.csv
(0.0149 vs 0.0093 at h=1, 0.0222 vs 0.0109 at h=3, 0.0209 vs 0.0148 at h=7).
NOTE: this file was written without access to your bbca_prob_* modules, so it has not been executed.
"""
import sys

import numpy as np
import pandas as pd

import bbca_prob_h4h5 as H


def main():
    a = H.S.parse()
    a.stage = "analyze"
    sys.argv = [sys.argv[0]] + (["--index", a.index] if a.index else [])
    H.S.configure(a)
    H.S.MIN_BLOCKS, H.S.MAX_JUMPS = a.min_blocks, a.max_jumps
    H.S.set_end(a)
    H.S.check_universe()
    H.print_config_banner(a)

    dfs, prices, dates = H.load_all()
    if not dfs:
        print("Tidak ada data harga - jalankan bbca_prob_scale.py --stage download dulu dengan flag yang sama.")
        return
    G = H.build_groups(dfs, prices, dates, a.index)

    rows = []
    for (tk, h), g in G.items():
        sets = (H.SET_H5_MODEL, H.SET_H5_BENCH, H.SET_H4_BENCH)
        if any(s not in g["Q"] for s in sets):
            continue
        t, y = g["t"], g["y"]
        d_index = pd.DatetimeIndex(dates[tk][t])
        masks = {
            "pre": d_index < H.CRISIS_START,
            "crisis": (d_index >= H.CRISIS_START) & (d_index <= H.CRISIS_END),
            "post": d_index > H.CRISIS_END,
        }
        for nm in sets:
            v, _ = H.V.risk_forecasts(g, nm, H.ALPHA)["raw"]
            hit = (y <= v).astype(float)
            for per, m in masks.items():
                n = int(m.sum())
                rows.append({"ticker": tk, "h": h, "set": nm, "period": per, "n": n,
                             "hits": float(hit[m].sum()),
                             "hit_rate": float(hit[m].mean()) if n > 0 else np.nan})

    out = pd.DataFrame(rows)
    path = H.OUT("h5_hits_by_stock_period.csv")
    out.to_csv(path, index=False)
    print(f"Tersimpan: {path}  ({len(out)} baris)")
    c = out[out.period == "crisis"].assign(dev=lambda d: (d.hit_rate - H.ALPHA).abs())
    print(c.groupby(["h", "set"]).dev.mean().round(4).unstack("set").to_string())


if __name__ == "__main__":
    main()
