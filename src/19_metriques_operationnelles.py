"""Prevalence-independent metrics and day-by-day results.

From the saved scores of the reference protocol, 10 seeds:
  - normalised PR-AUC, (PR-AUC - pi) / (1 - pi);
  - recall at 1 % and 0.1 % false positives (threshold set on the benign test flows: a measure
    of capacity, not achievable in operation);
  - PR-AUC per day;
  - detector chosen on Tuesday only, evaluated from Wednesday to Friday.

Output: reports/experiences/p7_metriques.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

PRINCIPAUX = ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]
CLES = ["pr_auc", "pr_auc_norm", "rappel_fpr_1", "rappel_fpr_01", "fpr", "tpr", "prevalence"]


def scores(seed):
    z = np.load(os.path.join(C.SCORE_DIR, f"p1_base_s{seed}.npz"))
    out = {m: (z[f"{m}|va"], z[f"{m}|te"]) for m in PRINCIPAUX}
    a = np.load(os.path.join(C.SCORE_DIR, f"p3_acprecon32_s{seed}.npz"))
    out["ACP reconstruction(32)"] = (a["va"], a["te"])
    d = np.load(os.path.join(C.SCORE_DIR, f"p3_deep_s{seed}.npz"))
    out["IF latent AE profond"] = (d["if_va"], d["if_te"])
    out["AE profond reconstruction"] = (d["rec_va"], d["rec_te"])
    return out


def main():
    meta = np.load(os.path.join(C.SCORE_DIR, "p1_base_test_meta.npz"))
    y, ts = meta["y"], meta["ts"]
    jour = pd.DatetimeIndex(ts).date
    masques = {n: jour == d for n, d in C.DAYS.items()}
    mer_ven = jour > C.DAYS["mardi"]
    R = {
        "note": "PR-AUC normalisé = (PR-AUC − π)/(1 − π). Rappel à TFP fixé : seuil choisi sur le "
        "bénin du test (capacité, non réalisable).",
        "prevalence": {
            "test": round(float(y.mean()), 4),
            **{n: round(float(y[m].mean()), 4) for n, m in masques.items()},
            "mercredi_vendredi": round(float(y[mer_ven].mean()), 4),
        },
        "familles_mardi": sorted(
            {C.FAMILY.get(l, l) for l in meta["lab"][masques["mardi"]] if l != "BENIGN"}
        ),
        "test_complet": {},
        "par_jour": {},
        "selection_mardi": {},
    }

    rows, jours, choix = [], [], []
    methods = None
    for seed in C.SEEDS:
        sc = scores(seed)
        methods = list(sc)
        rows.append({m: C.metrics_ext(v, t, y) for m, (v, t) in sc.items()})
        pj = {}
        for n, msk in masques.items():
            prev = float(y[msk].mean())
            pj[n] = {}
            for m, (v, t) in sc.items():
                ap = float(average_precision_score(y[msk], t[msk]))
                pj[n][m] = {"pr_auc": ap, "pr_auc_norm": C.ap_norm(ap, prev)}
        jours.append(pj)
        # detector chosen on Tuesday (Tuesday PR-AUC), evaluated Wednesday to Friday
        best = max(PRINCIPAUX, key=lambda m: pj["mardi"][m]["pr_auc"])
        mv = {m: C.metrics_ext(sc[m][0], sc[m][1][mer_ven], y[mer_ven]) for m in PRINCIPAUX}
        choix.append({"choisi": best, "mer_ven": mv})
        C.log(f"graine {seed}: choisi sur le mardi = {best} ; mer→ven PR-AUC = {mv[best]['pr_auc']:.3f}")

    R["test_complet"] = C.summarize_rows(rows, methods, CLES)
    R["par_jour"] = {
        n: {
            m: {k: C.summarize([j[n][m][k] for j in jours]) for k in ("pr_auc", "pr_auc_norm")}
            for m in methods
        }
        for n in masques
    }
    R["selection_mardi"] = {
        "choix_par_graine": [c["choisi"] for c in choix],
        "mer_ven_detecteur_choisi": {
            k: C.summarize([c["mer_ven"][c["choisi"]][k] for c in choix])
            for k in ("pr_auc", "pr_auc_norm", "rappel_fpr_1", "fpr")
        },
        "mer_ven_par_detecteur": C.summarize_rows(
            [c["mer_ven"] for c in choix], PRINCIPAUX, ["pr_auc", "pr_auc_norm", "rappel_fpr_1", "fpr"]
        ),
    }
    json.dump(R, open(os.path.join(C.REPORT_DIR, "p7_metriques.json"), "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
