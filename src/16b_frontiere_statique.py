"""Stricter static thresholds, used to judge recalibration.

Threshold at the quantile q in {0.99, 0.995, 0.998, 0.999, 0.9995} of Monday's benign validation
flows: false positive rate, recall, alerts per day and precision at a prevalence of 1 % and
0.1 %, 10 seeds.

Output: reports/experiences/p5_frontiere_statique.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

QS = [0.99, 0.995, 0.998, 0.999, 0.9995]
DETS = ["AE reconstruction", "IF ACP(32)"]


def main():
    _, _, cfg = import_module("12_ablation_fuite").final_config()
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{cfg}_test_meta.npz"))
    y, ts = meta["y"], meta["ts"]
    days = pd.to_datetime(ts).date.astype(str)
    D = sorted(set(days))
    R = {"configuration_finale": cfg, "quantiles_lundi": QS, "detecteurs": {}}
    for det in DETS:
        rows = {q: [] for q in QS}
        for seed in C.SEEDS:
            z = np.load(os.path.join(C.SCORE_DIR, f"p1_{cfg}_s{seed}.npz"))
            va, te = z[f"{det}|va"], z[f"{det}|te"]
            for q in QS:
                p = te >= np.quantile(va, q)
                fpr = p[y == 0].mean()
                tpr = p[y == 1].mean()
                r = {
                    "fpr": fpr,
                    "rappel": tpr,
                    "alertes_par_jour": p.sum() / len(D),
                    "ecart_abs_fpr_cible_moyen": np.mean(
                        [abs(p[(days == d) & (y == 0)].mean() - C.ALPHA) for d in D]
                    ),
                }
                for pi in (0.01, 0.001):
                    r[f"precision_pi_{pi}"] = tpr * pi / (tpr * pi + fpr * (1 - pi))
                rows[q].append(r)
        R["detecteurs"][det] = {
            str(q): {k: C.summarize([r[k] for r in v]) for k in v[0]} for q, v in rows.items()
        }
    json.dump(
        R, open(os.path.join(C.REPORT_DIR, "p5_frontiere_statique.json"), "w"), indent=2, ensure_ascii=False
    )
    C.log("frontière écrite")


if __name__ == "__main__":
    main()
