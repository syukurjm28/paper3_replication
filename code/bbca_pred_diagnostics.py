"""
bbca_pred_diagnostics.py - are the log-return forecasts close to a constant (i.e. to the naive forecast)?
Run in the folder that contains results_figures/ (created by bbca_figures.py):

    python bbca_pred_diagnostics.py

For every horizon and model (seed 42, tuned parameters, test set) it reports
  - std_pred / std_actual : standard deviation of the predicted price change divided by that of the actual change
                            (about 0 = the model almost repeats the last price; about 1 = as variable as reality)
  - corr                  : Pearson correlation between predicted and actual price change
  - dir_acc               : share of days on which the direction of the change is predicted correctly
Output: results_figures/prediction_diagnostics.csv  (use it for the sentence in the Limitations)
"""
import os
import numpy as np
import pandas as pd

rows = []
for h in (1, 3, 7):
    z = np.load(os.path.join("results_figures", f"forecasts_h{h}.npz"), allow_pickle=True)
    y, naive = z["y"], z["naive"]
    d_true = y - naive
    for m in ("MGU", "LSTM", "GRU"):
        d_pred = z[m] - naive
        keep = (np.sign(d_pred) != 0) & (np.sign(d_true) != 0)
        rows.append({"horizon": h, "model": m,
                     "std_pred_over_std_actual": float(d_pred.std(ddof=1) / d_true.std(ddof=1)),
                     "corr": float(np.corrcoef(d_pred, d_true)[0, 1]),
                     "dir_acc": float(np.mean(np.sign(d_pred[keep]) == np.sign(d_true[keep])))})
out = pd.DataFrame(rows)
out.to_csv(os.path.join("results_figures", "prediction_diagnostics.csv"), index=False)
print(out.round(3).to_string(index=False))
