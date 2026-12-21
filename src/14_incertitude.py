"""Uncertainty and equivalence between detectors.

1. Paired TOST equivalence test over the 10 seeds, with a margin of 0.02 PR-AUC, for every pair
   of detectors.
2. Temporal block bootstrap of the test set (10-minute blocks, 60-minute check): a 95 % interval
   that reflects both the choice of test periods and the initialisation.

Output: reports/experiences/p3_incertitude.json
"""

import json
import os
import sys
from itertools import combinations

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

DELTA = 0.02
BLOCKS = {"10min": (10, 1000), "60min": (60, 500)}


def load_scores(final_cfg):
    S = {}
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        for m in ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]:
            S.setdefault(m, []).append(z[f"{m}|te"])
        a = np.load(os.path.join(C.SCORE_DIR, f"p3_acprecon32_s{seed}.npz"))
        S.setdefault("ACP reconstruction(32)", []).append(a["te"])
        d = np.load(os.path.join(C.SCORE_DIR, f"p3_deep_s{seed}.npz"))
        S.setdefault("IF latent AE profond", []).append(d["if_te"])
        S.setdefault("AE profond reconstruction", []).append(d["rec_te"])
    return S


def tost(a, b, delta=DELTA):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    p_low = stats.t.sf((d.mean() + delta) / se, n - 1)
    p_up = stats.t.cdf((d.mean() - delta) / se, n - 1)
    ci90 = stats.t.interval(0.90, n - 1, d.mean(), se)
    ci95 = stats.t.interval(0.95, n - 1, d.mean(), se)
    return {
        "delta_moyen": round(float(d.mean()), 4),
        "ic90": [round(float(x), 4) for x in ci90],
        "ic95": [round(float(x), 4) for x in ci95],
        "p_tost": float(max(p_low, p_up)),
        "equivalent": bool(max(p_low, p_up) < 0.05),
    }


def main():
    _, _, final_cfg = import_module("12_ablation_fuite").final_config()
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    y, ts = meta["y"].astype(np.float64), meta["ts"]
    S = load_scores(final_cfg)
    methods = list(S)
    from sklearn.metrics import average_precision_score

    pr = {m: [float(average_precision_score(y, s)) for s in S[m]] for m in methods}

    R = {"marge_equivalence": DELTA, "pr_auc_par_graine": pr, "tost": [], "bootstrap": {}}
    for a, b in combinations(methods, 2):
        R["tost"].append({"a": a, "b": b, **tost(pr[a], pr[b])})

    # sort once and for all
    order = {m: [np.argsort(-s, kind="stable") for s in S[m]] for m in methods}
    for name, (minutes, B) in BLOCKS.items():
        blk = ((ts - ts.min()) // (minutes * 60 * 10**9)).astype(np.int64)
        _, blk = np.unique(blk, return_inverse=True)
        nb = blk.max() + 1
        sy = {m: [y[o] for o in order[m]] for m in methods}
        sb = {m: [blk[o] for o in order[m]] for m in methods}
        rng = np.random.default_rng(0)
        boot = {m: np.empty(B) for m in methods}
        for b in range(B):
            counts = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(np.float64)
            for m in methods:
                boot[m][b] = np.mean([C.weighted_ap(sy[m][i], counts[sb[m][i]]) for i in range(len(C.SEEDS))])
            if b % 100 == 0:
                C.log(f"bootstrap {name} {b}/{B}")
        res = {"n_blocs": int(nb), "B": B, "ic95_pr_auc": {}, "ic95_differences": []}
        for m in methods:
            res["ic95_pr_auc"][m] = [round(float(np.percentile(boot[m], q)), 4) for q in (2.5, 97.5)]
        for a, b2 in combinations(methods, 2):
            d = boot[a] - boot[b2]
            res["ic95_differences"].append(
                {
                    "a": a,
                    "b": b2,
                    "delta_point": round(float(np.mean(pr[a]) - np.mean(pr[b2])), 4),
                    "ic95": [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)],
                    "ic90": [round(float(np.percentile(d, q)), 4) for q in (5, 95)],
                    "part_replications_a_sup_b": round(float((d > 0).mean()), 3),
                }
            )
        R["bootstrap"][name] = res
        json.dump(
            R, open(os.path.join(C.REPORT_DIR, "p3_incertitude.json"), "w"), indent=2, ensure_ascii=False
        )
    C.log("terminé")


if __name__ == "__main__":
    main()
