"""Per-family recall at 1 % false positives on the corrected CICIDS2017.

Scores come from 24_cicids2017_corrige.py.
The threshold is set a posteriori on the benign test flows (oracle), as for the recall columns of Table 4.
Explains why the detectors differ so much at this operating point (port scans), 10 seeds.

Output: reports/experiences/p17_familles_corrige.json
"""

import json
import os
import sys
from importlib import import_module

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

M12 = import_module("12_ablation_fuite")
M24 = import_module("24_cicids2017_corrige")
OUT = os.path.join(C.REPORT_DIR, "p17_familles_corrige.json")


def main():
    df, _ = M24.charger()
    _, final_drop, _ = M12.final_config()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    rows = {m: [] for m in M12.METHODS}
    effectifs = None
    for seed in C.SEEDS:
        s = C.split(mat, seed=seed)
        y, lab = s["yte"], s["labte"]
        familles = sorted(set(lab[y == 1]))
        if effectifs is None:
            effectifs = {f: int((lab == f).sum()) for f in familles}
            effectifs["total_attaques"] = int((y == 1).sum())
        z = np.load(os.path.join(C.SCORE_DIR, f"p12_corrige_s{seed}.npz"))
        for m in M12.METHODS:
            te = z[f"{m}|te"]
            alerte = te > np.quantile(te[y == 0], 0.99)
            r = {f: float(alerte[lab == f].mean()) for f in familles}
            r["toutes"] = float(alerte[y == 1].mean())
            rows[m].append(r)
    R = {
        "source": "scores de 24_cicids2017_corrige.py (Attempted bénins)",
        "effectifs_graine_42": effectifs,
        "rappel_fpr_1": {m: {k: C.summarize([r[k] for r in v]) for k in v[0]} for m, v in rows.items()},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)
    for m, v in R["rappel_fpr_1"].items():
        C.log(f"{m}: " + " ; ".join(f"{k} {x['moy']:.3f}" for k, x in v.items()))
    C.log("done")


if __name__ == "__main__":
    main()
