"""Classical unsupervised detectors under the reference protocol.

kNN (mean distance to the 5 nearest neighbours), LOF (20 neighbours, novelty mode) and One-Class
SVM (RBF kernel, nu = 0.01), fitted on a sample of the benign training flows (20,000 flows,
10,000 for the One-Class SVM). Same scaling, same threshold, 10 seeds.

Outputs: reports/experiences/p11_references.json, data/scores/p11_ref_s<seed>.npz
"""

import json
import os
import sys
import time
from importlib import import_module

import numpy as np
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

N_VOISINS = 20_000
N_OCSVM = 10_000
REFS = ["kNN (k = 5)", "LOF (20 voisins)", "One-Class SVM"]
KEYS = ["pr_auc", "pr_auc_norm", "rappel_fpr_1", "rappel_fpr_01", "roc_auc", "fpr", "tpr"]
OUT = os.path.join(C.REPORT_DIR, "p11_references.json")


def par_blocs(f, X, n=200_000):
    return np.concatenate([f(X[i : i + n]) for i in range(0, len(X), n)]).astype(np.float32)


def ecrire(rows):
    json.dump(
        {
            "n_reference_knn_lof": N_VOISINS,
            "n_reference_ocsvm": N_OCSVM,
            "graines_faites": len(rows),
            "resultats": C.summarize_rows(rows, REFS, KEYS),
        },
        open(OUT, "w"),
        indent=2,
        ensure_ascii=False,
    )


def main():
    _, final_drop, final_cfg = import_module("12_ablation_fuite").final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    y = meta["y"]
    rows = []
    for seed in C.SEEDS:
        f = os.path.join(C.SCORE_DIR, f"p11_ref_s{seed}.npz")
        if os.path.exists(f):
            z = np.load(f)
            rows.append({m: C.metrics_ext(z[f"{m}|va"], z[f"{m}|te"], y) for m in REFS})
            continue
        s = C.split(mat, seed=seed)
        assert np.array_equal(s["yte"], y)
        rng = np.random.default_rng(seed)
        ref = s["Xtr"][rng.choice(len(s["Xtr"]), N_VOISINS, replace=False)]
        ref_svm = s["Xtr"][rng.choice(len(s["Xtr"]), N_OCSVM, replace=False)]
        sc = {}

        t0 = time.time()
        nn = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(ref)

        def knn(X):
            return nn.kneighbors(X)[0].mean(axis=1)

        sc["kNN (k = 5)"] = (par_blocs(knn, s["Xva"]), par_blocs(knn, s["Xte"]))
        t1 = time.time()
        lof = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1).fit(ref)

        def neg(X):
            return -lof.score_samples(X)

        sc["LOF (20 voisins)"] = (par_blocs(neg, s["Xva"]), par_blocs(neg, s["Xte"]))
        t2 = time.time()
        svm = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01).fit(ref_svm)

        def dec(X):
            return -svm.decision_function(X)

        sc["One-Class SVM"] = (par_blocs(dec, s["Xva"]), par_blocs(dec, s["Xte"]))
        t3 = time.time()

        np.savez(f, **{f"{m}|{k}": v for m, (va, te) in sc.items() for k, v in (("va", va), ("te", te))})
        rows.append({m: C.metrics_ext(va, te, y) for m, (va, te) in sc.items()})
        C.log(
            f"graine {seed}: "
            + "  ".join(f"{m.split()[0]}={rows[-1][m]['pr_auc']:.3f}" for m in REFS)
            + f"  (kNN {t1 - t0:.0f} s, LOF {t2 - t1:.0f} s, OCSVM {t3 - t2:.0f} s)"
        )
        ecrire(rows)
    ecrire(rows)
    C.log("terminé")


if __name__ == "__main__":
    main()
