"""Intermediate protocol and supervised baseline.

A. Protocol (c'): same test set as (c) (random 20 % of the week), but training and validation
   drawn from Monday's benign flows only. From (c) to (c') we measure the effect of less varied
   benign training traffic; from (c') to (d), the effect of the change of test set.
B. Random forest (100 trees, max_samples = 0.3) under (a), (b) and (c), trained on the remaining
   labelled 80 %; then trained on Tuesday and Wednesday and tested on Thursday and Friday
   (unseen attack families), compared with the unsupervised detectors on the same test set.

Output: reports/experiences/p10_intermediaire_supervise.json
"""

import json
import os
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

M12 = import_module("12_ablation_fuite")
METHODS = M12.METHODS
OUT = os.path.join(C.REPORT_DIR, "p10_intermediaire_supervise.json")
KEYS = ["pr_auc", "pr_auc_norm", "rappel_fpr_1", "rappel_fpr_01", "prevalence"]
KEYS_U = KEYS + ["roc_auc", "fpr", "tpr"]
RF = dict(n_estimators=100, max_samples=0.3, n_jobs=-1, min_samples_leaf=1)


def normaliser(X, itr, iva, ite):
    lo = X[itr].min(axis=0)
    span = X[itr].max(axis=0) - lo
    span = np.where(span == 0, 1.0, span)

    def tf(i):
        return np.clip((X[i] - lo) / span, 0.0, 1.0).astype(np.float32)

    return {"Xtr": tf(itr), "Xva": tf(iva), "Xte": tf(ite)}


def rf_metrics(Xtr, ytr, Xte, yte, seed, feat=None):
    t0 = time.time()
    rf = RandomForestClassifier(random_state=seed, **RF).fit(Xtr, ytr)
    p = rf.predict_proba(Xte)[:, 1]
    ap = float(average_precision_score(yte, p))
    prev = float(yte.mean())
    out = {
        "pr_auc": ap,
        "pr_auc_norm": C.ap_norm(ap, prev),
        "prevalence": prev,
        "rappel_fpr_1": C.recall_at_fpr(p, yte, 0.01),
        "rappel_fpr_01": C.recall_at_fpr(p, yte, 0.001),
        "secondes": round(time.time() - t0),
    }
    if feat is not None:
        imp = np.argsort(-rf.feature_importances_)[:8]
        out["importances"] = [[feat[i], round(float(rf.feature_importances_[i]), 4)] for i in imp]
    return out


def save(R):
    json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False)


def main():
    p1, final_drop, final_cfg = M12.final_config()
    eff = p1["configs"][final_cfg]["effectifs"]
    cap = (eff["train"], eff["val"])
    df = C.load_flows()
    R = json.load(open(OUT)) if os.path.exists(OUT) else {}
    R.update({"rf": RF, "tailles_train_val_c": cap})

    # A. protocol (c')
    if "c_prime" not in R:
        mat = C.build_matrix(df, drop=final_drop, dedup=True)
        is_mon = pd.DatetimeIndex(mat["ts"]).date == C.TRAIN_DAY
        rows, tailles = [], None
        for seed in C.SEEDS:
            t0 = time.time()
            s_c = C.split(mat, mode="random", seed=seed, cap=cap)
            ite = s_c["ite"]
            dispo = np.setdiff1d(np.flatnonzero(is_mon & (mat["y"] == 0)), ite)
            rng = np.random.default_rng(seed)
            rng.shuffle(dispo)
            n_va = int(round(C.VAL_FRACTION * len(dispo)))
            iva, itr = dispo[:n_va], dispo[n_va:]
            s = normaliser(mat["X"], itr, iva, ite)
            yte = mat["y"][ite]
            sc = M12.scores_one(s, seed)
            rows.append({m: C.metrics_ext(v, t, yte) for m, (v, t) in sc.items()})
            tailles = {
                "train": int(len(itr)),
                "val": int(len(iva)),
                "test": int(len(ite)),
                "lundi_dans_test": int(is_mon[ite].sum()),
            }
            C.log(
                f"(c') graine {seed}: "
                + "  ".join(f"{m[:10]}={rows[-1][m]['pr_auc']:.3f}" for m in METHODS)
                + f" ({time.time() - t0:.0f} s)"
            )
        R["c_prime"] = {"tailles": tailles, "resultats": C.summarize_rows(rows, METHODS, KEYS_U)}
        save(R)
        del mat

    # B. random forest
    R.setdefault("supervise", {})
    for name, opt in M12.PROTOCOLS.items():
        if name in R["supervise"]:
            continue
        mat = C.build_matrix(
            df, drop=() if opt["keep_ids"] else final_drop, keep_ids=opt["keep_ids"], dedup=opt["dedup"]
        )
        X, y = mat["X"], mat["y"]
        rows = []
        for seed in C.SEEDS:
            s = C.split(mat, mode="random", seed=seed, cap=cap)  # same test set as 12_*.py
            ite = s["ite"]
            del s
            itr = np.setdiff1d(np.arange(len(y)), ite)
            r = rf_metrics(
                X[itr], y[itr], X[ite], y[ite], seed, feat=mat["feat"] if seed == C.SEEDS[0] else None
            )
            rows.append(r)
            C.log(f"RF [{name}] graine {seed}: PR-AUC={r['pr_auc']:.4f} ({r['secondes']} s)")
        R["supervise"][name] = {k: C.summarize([r[k] for r in rows]) for k in KEYS}
        R["supervise"][name]["importances_graine42"] = rows[0]["importances"]
        save(R)
        del mat, X

    if "d_sup_jeudi_vendredi" not in R["supervise"]:
        mat = C.build_matrix(df, drop=final_drop, dedup=True)
        jour = pd.DatetimeIndex(mat["ts"]).date
        itr = np.flatnonzero((jour == C.DAYS["mardi"]) | (jour == C.DAYS["mercredi"]))
        ite = np.flatnonzero((jour == C.DAYS["jeudi"]) | (jour == C.DAYS["vendredi"]))

        def fam(idx):
            return sorted({C.FAMILY.get(l, l) for l in mat["lab"][idx] if l != "BENIGN"})

        rows = []
        for seed in C.SEEDS:
            r = rf_metrics(
                mat["X"][itr],
                mat["y"][itr],
                mat["X"][ite],
                mat["y"][ite],
                seed,
                feat=mat["feat"] if seed == C.SEEDS[0] else None,
            )
            rows.append(r)
            C.log(f"RF [d_sup] graine {seed}: PR-AUC={r['pr_auc']:.4f} ({r['secondes']} s)")
        R["supervise"]["d_sup_jeudi_vendredi"] = {
            "familles_apprentissage": fam(itr),
            "familles_test": fam(ite),
            **{k: C.summarize([r[k] for r in rows]) for k in KEYS},
            "importances_graine42": rows[0]["importances"],
        }
        # unsupervised detectors (trained on Monday) on the same Thursday + Friday test set
        meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
        jt = pd.DatetimeIndex(meta["ts"]).date
        jv = (jt == C.DAYS["jeudi"]) | (jt == C.DAYS["vendredi"])
        assert jv.sum() == len(ite), (jv.sum(), len(ite))
        rows_u = []
        for seed in C.SEEDS:
            z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
            rows_u.append({m: C.metrics_ext(z[f"{m}|va"], z[f"{m}|te"][jv], meta["y"][jv]) for m in METHODS})
        R["non_supervise_jeudi_vendredi"] = C.summarize_rows(rows_u, METHODS, KEYS_U)
        save(R)
    C.log("terminé")


if __name__ == "__main__":
    main()
