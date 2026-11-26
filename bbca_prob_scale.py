"""
bbca_prob_scale.py  -  Experiment #3: a larger and longer sample (LQ45-type universe, up to 8 test blocks incl. 2020)
======================================================================================================================
Runs the pipeline of the paper on a wider universe and a longer test period in a SEPARATE output folder, so the results of the
ten-stock study stay untouched:  download prices -> quantile MGU (TensorFlow) -> bbca_prob_baselines (E6/E7 hypotheses, with
Wilcoxon tests across ~30 stocks instead of 10) -> bbca_prob_var (VaR/ES) -> bbca_prob_mcs (Model Confidence Set).

    python bbca_prob_scale.py --stage download              # fetch / check prices, list the stocks and blocks that will be used
    python bbca_prob_scale.py --stage predict               # slow: TensorFlow fits, resumable (cache per ticker/horizon/block)
    python bbca_prob_scale.py --stage analyze               # fast: baselines + VaR/ES + MCS on the cache
    python bbca_prob_scale.py                               # all stages
    python bbca_prob_scale.py --tickers @my_lq45.txt --blocks 8 --models MGU --out results_prob_lq45 --index data_multi/^JKSE.csv
    python bbca_prob_scale.py --selftest                    # checks the configuration logic (seconds, no TensorFlow)

Defaults: 8 blocks x 250 days = 2000 test origins (about 8 years, the sample must end after 2020 to contain the Covid crash),
MGU only (the E6/E7/VaR experiments use MGU, EWMA and the classical models; LSTM / GRU are not needed), seeds 42 and 43,
hyper-parameters of the BBCA search (as in the paper).

BEFORE reading the output: the hypotheses H_1, H_2, H_3 of bbca_prob_baselines.py (Holm over 12 p-values) and the VaR comparison
(FZ0 difference of MGU+EWMA vs EWMA and vs EWMA+GJ, h in {1,3,7}) are the pre-specified tests of this larger sample; write them
down as such and report the results of the ten-stock sample as the exploratory discovery sample.

Compute: fits = stocks x horizons x blocks x models x seeds (30 x 3 x 8 x 1 x 2 = 1440 networks).  Estimate with --stage download
(prints the number) and run `--stage predict` overnight; it resumes where it stopped.
Universe: LQ45_CORE below lists large IDX stocks that were liquid over the whole period; the LQ45 index changes every six months,
so check the current constituents (IDX website) and pass your own list with --tickers (comma separated or @file, one per line).
Using today's constituents introduces survivorship bias; say so in the paper, or use the constituents of the first test year.
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

import bbca_prob_trading as P

LQ45_CORE = ["BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "UNVR", "ICBP", "ADRO", "ANTM", "INDF", "KLBF", "CPIN", "PGAS", "PTBA", "SMGR",
             "INKP", "MEDC", "EXCL", "ITMG", "JPFA", "INCO", "MIKA", "TOWR", "TBIG", "BRPT", "AKRA", "MNCN", "SCMA", "HRUM", "BSDE", "CTRA",
             "PWON", "ACES", "MAPI", "AMRT", "TPIA", "ESSA", "INTP", "JSMR"]


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="LQ45", help="'LQ45' (built-in core list), comma list (BBCA,BBRI or BBCA.JK,...) or @file")
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--test-len", type=int, default=250)
    ap.add_argument("--models", default="MGU")
    ap.add_argument("--horizons", default="1,3,7")
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--data", default="data_multi")
    ap.add_argument("--out", default="results_prob_lq45")
    ap.add_argument("--index", default=None, help="IHSG csv (Date, Close) for the market regime")
    ap.add_argument("--stage", default="all", choices=["all", "download", "predict", "analyze"])
    ap.add_argument("--end", default="auto", help="'auto' = earliest last date among the stocks (all stocks end on the same day, so test blocks align), a date YYYY-MM-DD, or 'none'")
    ap.add_argument("--max-jumps", type=int, default=None, help="drop stocks with more than this many daily moves above 20%% (speculative stocks / unadjusted splits); see jumps_audit.csv")
    ap.add_argument("--reuse-cache", default=None, help="folder of an earlier run (e.g. results_prob): its cached forecasts are copied when the test blocks are identical")
    ap.add_argument("--min-blocks", type=int, default=1, help="drop stocks with fewer usable test blocks (e.g. 4 keeps a comparable period)")
    ap.add_argument("--no-var", action="store_true")
    ap.add_argument("--no-mcs", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    return ap.parse_args(argv)


def tickers_of(spec):
    if spec == "LQ45":
        lst = LQ45_CORE
    elif spec.startswith("@"):
        lst = [l.strip() for l in open(spec[1:]) if l.strip() and not l.startswith("#")]
    else:
        lst = [s.strip() for s in spec.split(",") if s.strip()]
    lst = [t.upper() for t in lst]
    return [t if t.endswith(".JK") else t + ".JK" for t in lst]


def configure(a):
    P.TICKERS = tickers_of(a.tickers)
    P.N_ORIGINS, P.TEST_LEN = a.blocks, a.test_len
    P.MODELS = [m for m in a.models.split(",") if m]
    P.HORIZONS = [int(x) for x in a.horizons.split(",")]
    P.SEEDS = [int(x) for x in a.seeds.split(",")]
    P.START, P.DATA_DIR, P.OUTPUT_DIR = a.start, a.data, a.out
    P.RESUME = True
    os.makedirs(P.OUTPUT_DIR, exist_ok=True)


MIN_BLOCKS = 1
MAX_JUMPS = None
END_CUT = None
_ORIG_LOAD = P.load_prices


def _cut_load(tk):
    df = _ORIG_LOAD(tk)
    if df is not None and END_CUT is not None:
        df = df[df["Date"] <= END_CUT].reset_index(drop=True)
    return df


def set_end(a):
    """All stocks are cut at the same last date so that the test blocks (counted back from the end) cover the same calendar days."""
    global END_CUT
    f = os.path.join(P.OUTPUT_DIR, "end_used.txt")
    if a.end == "none":
        END_CUT = None
    elif a.end != "auto":
        END_CUT = pd.Timestamp(a.end)
    elif a.stage == "analyze" and os.path.exists(f):
        END_CUT = pd.Timestamp(open(f).read().strip())
    else:
        import io, contextlib
        last = {}
        for tk in P.TICKERS:
            with contextlib.redirect_stdout(io.StringIO()):
                df = _ORIG_LOAD(tk)
            if df is not None:
                last[tk] = df["Date"].iloc[-1]
        END_CUT = min(last.values())
        late = sorted(last.items(), key=lambda kv: kv[1])[:3]
        print(f"\nall stocks cut at {END_CUT.date()} (earliest last date: {', '.join(f'{k} {v.date()}' for k, v in late)})")
        print("  -> if one stock is stale (halted / delisted) pass --end YYYY-MM-DD explicitly")
    if END_CUT is not None:
        open(f, "w").write(str(END_CUT.date()))
    P.load_prices = _cut_load


def reuse_cache(old_dir):
    oc, nc = os.path.join(old_dir, "cache"), os.path.join(P.OUTPUT_DIR, "cache")
    os.makedirs(nc, exist_ok=True)
    copied = skipped = 0
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is None:
            continue
        prices = df["Close"].values.astype(float)
        for h in P.HORIZONS:
            bl = P.blocks(len(prices), h)
            for kind in P.MODELS:
                for kold in range(20):
                    fo = os.path.join(oc, f"{tk.replace('.', '_')}_h{h}_b{kold}_{kind}.npz")
                    if not os.path.exists(fo):
                        continue
                    d = np.load(fo)
                    t = d["t_test"]
                    knew = [k for k, (t0, t1) in enumerate(bl) if t0 == t[0] and t1 - t0 == len(t)]
                    ok = bool(knew) and np.allclose(d["y_test"], np.log(prices[t + h] / prices[t]), atol=1e-6)
                    fn = os.path.join(nc, f"{tk.replace('.', '_')}_h{h}_b{knew[0]}_{kind}.npz") if ok else None
                    if ok and not os.path.exists(fn):
                        import shutil
                        shutil.copyfile(fo, fn); copied += 1
                    elif not ok:
                        skipped += 1
    print(f"reused {copied} cached forecasts from {old_dir}; {skipped} did not match the new blocks / prices (they will be re-fitted)")


def check_universe():
    """Downloads missing prices, keeps stocks with at least one usable block, writes tickers_used.csv."""
    rows, keep, jumps = [], [], []
    for tk in P.TICKERS:
        df = P.load_prices(tk)
        if df is None:
            rows.append({"ticker": tk, "days": 0, "blocks": 0, "used": False}); continue
        n = len(df)
        ret = df["Close"].pct_change()
        jm = ret.abs() > 0.20
        for i in np.where(jm.values)[0]:
            jumps.append({"ticker": tk, "date": str(df["Date"].iloc[i].date()), "return": float(ret.iloc[i]), "likely_split_error": bool(abs(ret.iloc[i]) > 0.40)})
        nb = sum(1 for (t0, t1) in P.blocks(n, max(P.HORIZONS)) if t0 >= P.MIN_TRAIN)
        rows.append({"ticker": tk, "days": n, "first": str(df["Date"].iloc[0].date()), "last": str(df["Date"].iloc[-1].date()), "blocks": nb, "jumps": int(jm.sum()), "used": nb >= MIN_BLOCKS and (MAX_JUMPS is None or int(jm.sum()) <= MAX_JUMPS)})
        if nb >= MIN_BLOCKS and (MAX_JUMPS is None or int(jm.sum()) <= MAX_JUMPS):
            keep.append(tk)
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(P.OUTPUT_DIR, "tickers_used.csv"), index=False)
    J = pd.DataFrame(jumps)
    J.to_csv(os.path.join(P.OUTPUT_DIR, "jumps_audit.csv"), index=False)
    if len(J):
        print(f"\n{len(J)} daily moves above 20% in {J.ticker.nunique()} stocks; {int(J.likely_split_error.sum())} above 40% (likely unadjusted splits / data errors) -> see jumps_audit.csv")
        print(J[J.likely_split_error].to_string(index=False) if J.likely_split_error.any() else "")
    print("\n" + T.to_string(index=False))
    P.TICKERS = keep
    nfit = sum(int(r["blocks"]) for r in rows if r["used"]) * len(P.HORIZONS) * len(P.MODELS) * len(P.SEEDS)
    print(f"\n{len(keep)} stocks usable; networks to fit: {nfit} (resumable; cached ones are skipped)")
    return keep


def analyze_all(a):
    import bbca_prob_baselines as B
    B.analyze()
    if not a.no_var:
        import bbca_prob_var as V
        V.analyze()
        if not a.no_mcs:
            import bbca_prob_mcs as M
            M.run(P.OUTPUT_DIR)


def selftest():
    a = parse(["--tickers", "bbca, BBRI.JK", "--blocks", "4", "--models", "MGU", "--horizons", "1,7", "--out", "tmp_scale_test"])
    assert tickers_of(a.tickers) == ["BBCA.JK", "BBRI.JK"]
    configure(a)
    assert P.N_ORIGINS == 4 and P.MODELS == ["MGU"] and P.HORIZONS == [1, 7] and P.OUTPUT_DIR == "tmp_scale_test"
    bl = P.blocks(3000, 1)
    assert len(bl) == 4 and all(b[1] - b[0] == P.TEST_LEN for b in bl) and bl[0][0] >= P.MIN_TRAIN and all(bl[i][1] == bl[i + 1][0] for i in range(3)), bl
    assert len(tickers_of("LQ45")) == len(set(tickers_of("LQ45")))
    os.rmdir("tmp_scale_test")
    print("selftest OK: configuration is propagated to bbca_prob_trading; test blocks are contiguous and leave >= MIN_TRAIN days of history.")


if __name__ == "__main__":
    a = parse()
    if a.selftest:
        selftest(); sys.exit(0)
    sys.argv = [sys.argv[0]] + (["--index", a.index] if a.index else [])      # the modules read --index / --out from argv
    configure(a)
    MIN_BLOCKS, MAX_JUMPS = a.min_blocks, a.max_jumps
    set_end(a)
    if a.stage in ("all", "download", "predict"):
        check_universe()
    else:
        P.TICKERS = [t for t in P.TICKERS if os.path.exists(os.path.join(P.DATA_DIR, f"{t}.csv"))]
    if a.stage in ("all", "predict"):
        if a.reuse_cache:
            reuse_cache(a.reuse_cache)
        P.predict_all()
    if a.stage in ("all", "analyze"):
        analyze_all(a)
