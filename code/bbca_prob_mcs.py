"""
bbca_prob_mcs.py  -  Model Confidence Set (Hansen, Lunde & Nason, 2011) WITHOUT the `arch` package
=================================================================================================
Pure numpy implementation of the MCS elimination procedure with the stationary bootstrap, statistics T_max (default) and T_R.

Use as a library
    from bbca_prob_mcs import mcs
    res = mcs(L, alpha=0.10)          # L: DataFrame (dates x models) of losses, lower = better

or from the command line, on the pooled loss series written by bbca_prob_var.py (results_prob/risk_series.csv):

    python bbca_prob_mcs.py                       # all sets, all horizons and loss kinds, 10% MCS
    python bbca_prob_mcs.py --sets EWMA,MGU,GJ,MGU+EWMA,EWMA+GJ,EWMA+HistSim --stat range --reps 5000
    python bbca_prob_mcs.py --out results_prob_lq45 --selftest

Loss kinds in risk_series.csv: pin (mean pinball over the 7 quantiles), qs05 / qs10 (pinball at tau = 0.05 / 0.10 = VaR
quantile score), fz05 / fz10 (Fissler-Ziegel FZ0 joint VaR-ES loss).

Procedure: start with all M models; compute d_i. = mean_j (Lbar_i - Lbar_j) and its bootstrap standard error; t_i = d_i. / se_i;
T_max = max_i t_i; the bootstrap p-value is P*(T*_max >= T_max).  If p < alpha, drop the model with the largest t_i and repeat.
The MCS p-value of a model is the running maximum of the elimination p-values up to its removal; models that are never removed
get the last p-value (>= alpha) and are 'in' the set.  Output: results_prob/mcs_results.csv
"""
import os
import sys

import numpy as np
import pandas as pd


def _boot_idx(n, B, block, rng):
    """Stationary bootstrap indices (B x n), mean block length `block`."""
    p = 1.0 / block
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, B)
    new = rng.random((B, n)) < p
    start = rng.integers(0, n, (B, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], start[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def mcs(L, alpha=0.10, reps=2000, block=10, stat="max", seed=1):
    """Model Confidence Set.  L: DataFrame (T x M).  Returns DataFrame [model, mean_loss, p_mcs, in_mcs, elim_order]."""
    names = list(L.columns)
    X = np.asarray(L.values, float)
    T, M = X.shape
    if M < 2:
        raise ValueError("need at least two models")
    rng = np.random.default_rng(seed)
    idx = _boot_idx(T, reps, block, rng)
    mu = X.mean(axis=0)
    mub = np.column_stack([X[:, m][idx].mean(axis=1) for m in range(M)])     # reps x M bootstrap means
    alive = list(range(M))
    pv, order = {}, {}
    pmax, step = 0.0, 0
    while len(alive) > 1:
        a = np.array(alive)
        m = len(a)
        d = mu[a][:, None] - mu[a][None, :]                                    # dbar_ij
        db = mub[:, a][:, :, None] - mub[:, a][:, None, :]                      # reps x m x m
        if stat == "range":
            v = ((db - d[None]) ** 2).mean(axis=0)
            np.fill_diagonal(v, 1.0)
            tij = d / np.sqrt(v)
            tij_b = (db - d[None]) / np.sqrt(v)[None]
            t_obs = tij.max()
            tb = tij_b.max(axis=(1, 2))
            elim = int(np.argmax(tij.max(axis=1)))
        else:
            di = d.mean(axis=1)
            dib = db.mean(axis=2)
            se = np.sqrt(((dib - di[None]) ** 2).mean(axis=0))
            se = np.where(se <= 0, 1e-12, se)
            ti = di / se
            t_obs = ti.max()
            tb = ((dib - di[None]) / se[None]).max(axis=1)
            elim = int(np.argmax(ti))
        p = float((tb >= t_obs).mean())
        pmax = max(pmax, p)
        step += 1
        if p >= alpha:                                                         # remaining set is the MCS
            for j in alive:
                pv[names[j]] = pmax
            break
        pv[names[a[elim]]] = pmax
        order[names[a[elim]]] = step
        alive.remove(int(a[elim]))
    else:
        pv[names[alive[0]]] = 1.0
    out = pd.DataFrame({"model": names, "mean_loss": mu, "p_mcs": [pv[n] for n in names]})
    out["in_mcs"] = out.p_mcs >= alpha
    out["elim_order"] = [order.get(n, np.nan) for n in names]
    return out.sort_values("mean_loss").reset_index(drop=True)


def selftest():
    rng = np.random.default_rng(3)
    T = 800
    base = rng.standard_normal(T) * 0.3
    L = pd.DataFrame({f"m{i}": 1.0 + base + 0.15 * rng.standard_normal(T) for i in range(5)})
    L["bad"] = L["m0"] + 0.35
    L["worse"] = L["m0"] + 0.6
    for st in ("max", "range"):
        r = mcs(L, 0.10, reps=1000, stat=st)
        inn = set(r[r.in_mcs].model)
        assert "bad" not in inn and "worse" not in inn, f"{st}: clearly worse models kept: {inn}"
        assert {"m0", "m1", "m2", "m3", "m4"} <= inn, f"{st}: equal models dropped: {inn}"
    # size: with identical models the MCS should contain all of them in about 1 - alpha of the draws
    keep = 0
    for s in range(40):
        rr = np.random.default_rng(100 + s)
        b = rr.standard_normal(500) * 0.3
        Lq = pd.DataFrame({f"m{i}": 1.0 + b + 0.1 * rr.standard_normal(500) for i in range(4)})
        keep += int(mcs(Lq, 0.10, reps=400, seed=s).in_mcs.all())
    assert keep >= 30, f"MCS drops equal models too often ({keep}/40 kept all)"
    print(f"selftest OK: bad models removed, equal models kept ({keep}/40 full sets, nominal 36/40).")


def run(out="results_prob", sets="", alpha=0.10, reps=2000, block=10, stat="max"):
    f = os.path.join(out, "risk_series.csv")
    if not os.path.exists(f):
        sys.exit(f"{f} not found: run bbca_prob_var.py first")
    S = pd.read_csv(f)
    keep = [s for s in sets.split(",") if s]
    rows = []
    for (h, kind), g in S.groupby(["h", "kind"]):
        W = g.pivot(index="date", columns="set", values="loss").dropna()
        if keep:
            W = W[[c for c in keep if c in W.columns]]
        if W.shape[1] < 2 or len(W) < 100:
            continue
        r = mcs(W, alpha, reps, block, stat)
        r.insert(0, "kind", kind); r.insert(0, "h", h); r["n_days"] = len(W)
        rows.append(r)
        print(f"h={h} {kind:5s} MCS({alpha:.0%}): " + ", ".join(r[r.in_mcs].model))
    if rows:
        pd.concat(rows).to_csv(os.path.join(out, "mcs_results.csv"), index=False)
        print(f"\nsaved {os.path.join(out, 'mcs_results.csv')}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit(0)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_prob")
    ap.add_argument("--sets", default="")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--stat", default="max", choices=["max", "range"])
    a = ap.parse_args()
    run(a.out, a.sets, a.alpha, a.reps, a.block, a.stat)
