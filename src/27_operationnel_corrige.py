"""Operational measures on the corrected CICIDS2017, from the scores of 24_cicids2017_corrige.py.

"Attempted" flows relabelled benign, 10 seeds: recall at 1 % and 0.1 % false positives, alerts
per day (true and false), precision at the threshold and at a prevalence of 1 % and 0.1 %, and
incidents ((source IP, destination IP) pair, 10-minute window) as in 25_agregation_soc.py.

Output: reports/experiences/p16_operationnel_corrige.json
"""

import json
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

M12 = import_module("12_ablation_fuite")
M24 = import_module("24_cicids2017_corrige")
OUT = os.path.join(C.REPORT_DIR, "p16_operationnel_corrige.json")


def precision_prevalence(tpr, fpr, pi):
    den = tpr * pi + fpr * (1 - pi)
    return tpr * pi / den if den > 0 else 0.0


def main():
    df, _ = M24.charger()
    _, final_drop, _ = M12.final_config()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    s = C.split(mat, seed=C.SEEDS[0])
    y, ts = s["yte"], pd.DatetimeIndex(s["tste"])
    jours = len(set(ts.date))
    base = pd.DataFrame(
        {"src": mat["src_ip"][s["ite"]], "dst": mat["dst_ip"][s["ite"]], "fen": ts.floor("10min"), "y": y}
    )
    R = {
        "source": "scores de 24_cicids2017_corrige.py (Attempted bénins)",
        "journees_test": jours,
        "flux_test": int(len(y)),
        "prevalence": float(y.mean()),
        "resultats": {},
    }
    for det in M12.METHODS:
        rows = []
        for seed in C.SEEDS:
            z = np.load(os.path.join(C.SCORE_DIR, f"p12_corrige_s{seed}.npz"))
            va, te = z[f"{det}|va"], z[f"{det}|te"]
            thr = float(np.quantile(va, 0.99))
            alerte = te >= thr
            tp, fp = int((alerte & (y == 1)).sum()), int((alerte & (y == 0)).sum())
            tpr, fpr = tp / int((y == 1).sum()), fp / int((y == 0).sum())
            g = (
                base.assign(alerte=alerte)
                .groupby(["fen", "src", "dst"], sort=False)
                .agg(alerte=("alerte", "max"), mal=("y", "max"))
            )
            al, mal = g["alerte"].astype(bool), g["mal"].astype(bool)
            vp = int((al & mal).sum())
            rows.append(
                {
                    "rappel_fpr_1": C.recall_at_fpr(te, y, 0.01),
                    "rappel_fpr_01": C.recall_at_fpr(te, y, 0.001),
                    "tfp": fpr,
                    "rappel_seuil": tpr,
                    "alertes_par_jour": (tp + fp) / jours,
                    "fausses_alertes_par_jour": fp / jours,
                    "precision_seuil": tp / (tp + fp) if tp + fp else 0.0,
                    "precision_pi_1": precision_prevalence(tpr, fpr, 0.01),
                    "precision_pi_01": precision_prevalence(tpr, fpr, 0.001),
                    "incidents_alertes_par_jour": int(al.sum()) / jours,
                    "incidents_malveillants": int(mal.sum()),
                    "precision_incident": vp / int(al.sum()) if al.any() else 0.0,
                    "rappel_incident": vp / int(mal.sum()) if mal.any() else float("nan"),
                }
            )
        R["resultats"][det] = {k: C.summarize([r[k] for r in rows]) for k in rows[0]}
        r = R["resultats"][det]
        C.log(
            f"{det}: rappel@1% {r['rappel_fpr_1']['moy']:.3f} ; "
            f"rappel@0,1% {r['rappel_fpr_01']['moy']:.3f} ; "
            f"alertes/jour {r['alertes_par_jour']['moy']:.0f} ; incidents/jour "
            f"{r['incidents_alertes_par_jour']['moy']:.0f} (précision {r['precision_incident']['moy']:.3f}, "
            f"rappel {r['rappel_incident']['moy']:.3f}) ; précision π=0,1 % {r['precision_pi_01']['moy']:.3f}"
        )
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
