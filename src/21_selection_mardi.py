"""Settings chosen without looking at the test set.

k and max_samples (same grids as 13_representations.py) and the detector are chosen on Tuesday's
PR-AUC only (3 seeds), then evaluated from Wednesday to Friday (10 seeds), with the threshold
calibrated on Monday. Saved scores are reused when the chosen setting is the default.

Output: reports/experiences/p9_selection_mardi.json
"""

import json
import os
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

K_GRID = [8, 16, 24, 32, 48]
MS_GRID = [256, 4096, 0.1, 0.5, 1.0]
SEL_SEEDS = [42, 43, 44]
DEF = {"k": 32, "ms": 0.5}
NOMS = {
    "IF origine": "IF origine",
    "IF ACP": "IF ACP(32)",
    "IF latent": "IF latent AE(32)",
    "AE reconstruction": "AE reconstruction",
}
OUT = os.path.join(C.REPORT_DIR, "p9_selection_mardi.json")


def cfg(ms):
    return dict(n_estimators=300, max_samples=int(ms) if ms > 1 else ms)


def scores_detecteur(det, s, seed, k, ms, idx_eval):
    """Scores (validation, subset of the test set) of a detector for a given setting."""
    Xte = s["Xte"][idx_eval]
    if det == "IF origine":
        return C.if_scores(s["Xtr"], [s["Xva"], Xte], seed, cfg(ms))
    if det == "IF ACP":
        pca = C.pca_fit(s["Xtr"], k)
        P = [pca.transform(X) for X in (s["Xtr"], s["Xva"], Xte)]
        return C.if_scores(P[0], P[1:], seed, cfg(ms))
    ae, enc, _ = C.train_ae(s["Xtr"], s["Xva"], seed, k=k)
    if det == "IF latent":
        Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], Xte)]
        return C.if_scores(Z[0], Z[1:], seed, cfg(ms))
    return C.recon_error(ae, s["Xva"]), C.recon_error(ae, Xte)


def main():
    _, final_drop, final_cfg = import_module("12_ablation_fuite").final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    y = meta["y"]
    jour = pd.DatetimeIndex(meta["ts"]).date
    mar = np.flatnonzero(jour == C.DAYS["mardi"])
    mv = np.flatnonzero(jour > C.DAYS["mardi"])
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    R.update(
        {
            "graines_selection": SEL_SEEDS,
            "graines_evaluation": C.SEEDS,
            "n_mardi": int(len(mar)),
            "prevalence_mardi": round(float(y[mar].mean()), 4),
            "n_mer_ven": int(len(mv)),
            "prevalence_mer_ven": round(float(y[mv].mean()), 4),
        }
    )
    R.setdefault("grille_mardi", {})

    # 1. grid on Tuesday
    if not R.get("grille_terminee"):
        G = {}
        for seed in SEL_SEEDS:
            t0 = time.time()
            s = C.split(mat, seed=seed)
            Xmar = s["Xte"][mar]

            def ap(t):
                return float(average_precision_score(y[mar], t))

            reps32 = {}
            for k in K_GRID:
                pca = C.pca_fit(s["Xtr"], k)
                P = [pca.transform(X) for X in (s["Xtr"], s["Xva"], Xmar)]
                ae, enc, _ = C.train_ae(s["Xtr"], s["Xva"], seed, k=k)
                Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], Xmar)]
                G.setdefault(f"IF ACP|k={k}|ms=0.5", []).append(
                    ap(C.if_scores(P[0], P[1:], seed, cfg(0.5))[1])
                )
                G.setdefault(f"IF latent|k={k}|ms=0.5", []).append(
                    ap(C.if_scores(Z[0], Z[1:], seed, cfg(0.5))[1])
                )
                G.setdefault(f"AE reconstruction|k={k}", []).append(ap(C.recon_error(ae, Xmar)))
                if k == 32:
                    reps32 = {"IF ACP": P, "IF latent": Z}
            for ms in MS_GRID:
                G.setdefault(f"IF origine|ms={ms}", []).append(
                    ap(C.if_scores(s["Xtr"], [s["Xva"], Xmar], seed, cfg(ms))[1])
                )
                if ms != 0.5:
                    for det, (a, b, c) in reps32.items():
                        G.setdefault(f"{det}|k=32|ms={ms}", []).append(
                            ap(C.if_scores(a, [b, c], seed, cfg(ms))[1])
                        )
            C.log(f"grille mardi, graine {seed} terminée ({time.time() - t0:.0f} s)")
            R["grille_mardi"] = {key: C.summarize(v) for key, v in G.items()}
            json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False)
        R["grille_terminee"] = True

    # 2. choice
    def parse(key):
        det, *opts = key.split("|")
        o = dict(x.split("=") for x in opts)
        return det, int(o.get("k", 32)), float(o["ms"]) if "ms" in o else None

    choix = {}
    for key, v in R["grille_mardi"].items():
        det, k, ms = parse(key)
        if det not in choix or v["moy"] > choix[det]["pr_auc_mardi"]:
            choix[det] = {"k": k, "max_samples": ms, "pr_auc_mardi": v["moy"]}
    R["choix_par_detecteur"] = choix
    R["detecteur_choisi"] = max(choix, key=lambda d: choix[d]["pr_auc_mardi"])
    C.log(f"choix : {choix} ; détecteur retenu : {R['detecteur_choisi']}")

    # 3. Wednesday to Friday evaluation
    ev = R.setdefault("evaluation_mer_ven", {})
    for det, c in choix.items():
        if det in ev and len(ev[det].get("pr_auc", {}).get("valeurs", [])) == len(C.SEEDS):
            continue
        defaut = c["k"] == DEF["k"] and (c["max_samples"] in (None, DEF["ms"]))
        rows = []
        for seed in C.SEEDS:
            t0 = time.time()
            if defaut:
                z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
                va, te = z[f"{NOMS[det]}|va"], z[f"{NOMS[det]}|te"][mv]
            else:
                s = C.split(mat, seed=seed)
                va, te = scores_detecteur(det, s, seed, c["k"], c["max_samples"], mv)
            rows.append(C.metrics_ext(va, te, y[mv]))
            C.log(
                f"{det} (k={c['k']}, ms={c['max_samples']}) graine {seed}: mer→ven PR-AUC "
                f"{rows[-1]['pr_auc']:.3f} ({time.time() - t0:.0f} s)"
            )
        ev[det] = {
            "reglage": c,
            "reglage_article": defaut,
            **{
                k: C.summarize([r[k] for r in rows])
                for k in ("pr_auc", "pr_auc_norm", "rappel_fpr_1", "rappel_fpr_01", "fpr", "tpr")
            },
        }
        json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
