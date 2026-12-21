"""Drift of benign traffic between Monday and the test days.

Reference: scores of Monday's benign validation flows. Per day, 10 seeds: PSI (Monday deciles,
check with 20 bins), Kolmogorov-Smirnov D statistic, actual false positive rate at the
alpha = 1 % threshold, daily PR-AUC and error quantiles. Additional analyses: values outside
[0, 1] after scaling, per-feature decomposition of the error, robust scaling (median and
interquartile range), and location of the error inside or outside attack windows and on the
172.16.0.1 gateway.

Output: reports/experiences/p4_derive.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

METHODS = ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]
SEEDS5 = C.SEEDS[:5]
NAT_IP = "172.16.0.1"


def psi(ref, cur, bins):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def drift_stats(ref, cur):
    ks = stats.ks_2samp(ref, cur)
    q = np.quantile(cur, [0.5, 0.9, 0.99, 0.999])
    top = cur >= np.quantile(cur, 0.99)
    return {
        "psi10": psi(ref, cur, 10),
        "psi20": psi(ref, cur, 20),
        "ks_D": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "moyenne": float(cur.mean()),
        "mediane": float(q[0]),
        "q90": float(q[1]),
        "q99": float(q[2]),
        "q999": float(q[3]),
        "moyenne_tronquee_99": float(cur[~top].mean()),
        "part_erreur_top1pct": float(cur[top].sum() / cur.sum()),
    }


def agg(list_of_dicts):
    keys = list_of_dicts[0].keys()
    return {k: C.summarize([d[k] for d in list_of_dicts]) for k in keys}


def residuals(ae, X):
    res = np.empty_like(X)
    for i in range(0, len(X), 8192):
        res[i : i + 8192] = (X[i : i + 8192] - C.predict(ae, X[i : i + 8192])) ** 2
    return res


def main():
    _, final_drop, final_cfg = import_module("12_ablation_fuite").final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    # allow_pickle: file produced locally by 11_*.py (labels stored as an object array),
    # never an external source.
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"), allow_pickle=True)
    yte, labte = meta["y"], meta["lab"]
    days = pd.to_datetime(meta["ts"]).date.astype(str)
    D = sorted(set(days))
    ben = yte == 0
    R = {
        "configuration_finale": final_cfg,
        "jours": D,
        "psi_definition": "classes = quantiles de la distribution bénigne du lundi (validation), "
        "10 classes (déciles) et 20 classes en contrôle, ε = 1e-6",
    }
    out = os.path.join(C.REPORT_DIR, "p4_derive.json")

    # A. 10 seeds, existing scores
    A = {d: [] for d in D}
    fpr = {m: {d: [] for d in D} for m in METHODS}
    prd = {m: {d: [] for d in D} for m in METHODS}
    ref_stats = []
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        va = z["AE reconstruction|va"]
        ref_stats.append({"moyenne": float(va.mean()), "mediane": float(np.median(va))})
        for m in METHODS:
            thr = np.quantile(z[f"{m}|va"], 1 - C.ALPHA)
            te = z[f"{m}|te"]
            for d in D:
                md = days == d
                fpr[m][d].append(float((te[md & ben] >= thr).mean()))
                prd[m][d].append(float(average_precision_score(yte[md], te[md])))
        te = z["AE reconstruction|te"]
        for d in D:
            A[d].append(drift_stats(va, te[(days == d) & ben]))
        C.log(f"A graine {seed}")
    R["A_reference_lundi"] = agg(ref_stats)
    R["A_par_jour"] = {
        d: {
            "n_benin": int(((days == d) & ben).sum()),
            "n_attaques": int(((days == d) & ~ben).sum()),
            "ae_reconstruction": agg(A[d]),
            "fpr_alpha1": {m: C.summarize(fpr[m][d]) for m in METHODS},
            "pr_auc_jour": {m: C.summarize(prd[m][d]) for m in METHODS},
        }
        for d in D
    }
    json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)

    # B. values outside [0, 1]
    s = C.split(mat, seed=42, clip=False)
    assert np.array_equal(s["yte"], yte)
    feat = mat["feat"]
    oor_va = (s["Xva"] < 0) | (s["Xva"] > 1)
    B = {
        "lundi_validation": {
            "part_cases": float(oor_va.mean()),
            "part_flux": float(oor_va.any(axis=1).mean()),
        }
    }
    for d in D:
        m = (days == d) & ben
        o = (s["Xte"][m] < 0) | (s["Xte"][m] > 1)
        top = np.argsort(o.mean(axis=0))[::-1][:5]
        B[d] = {
            "part_cases": float(o.mean()),
            "part_flux": float(o.any(axis=1).mean()),
            "variables_les_plus_hors_plage": {feat[j]: round(float(o[:, j].mean()), 4) for j in top},
        }
    R["B_hors_plage_benin"] = B
    json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)
    oor_te = (s["Xte"] < 0) | (s["Xte"] > 1)
    del s

    # C. decomposition (5 seeds)
    keys = ["lundi_validation"] + D
    Cres = {d: [] for d in keys}
    contrib = {d: np.zeros(len(feat)) for d in keys}
    corr = []
    for seed in SEEDS5:
        s = C.split(mat, seed=seed)
        s_raw_va = C.split(mat, seed=seed, clip=False)["Xva"]
        oor_va_s = (s_raw_va < 0) | (s_raw_va > 1)
        ae, _, _ = C.train_ae(s["Xtr"], s["Xva"], seed)
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        for d in keys:
            if d == "lundi_validation":
                X, o = s["Xva"], oor_va_s
            else:
                m = (days == d) & ben
                X, o = s["Xte"][m], oor_te[m]
            res = residuals(ae, X)
            tot = res.sum()
            Cres[d].append(
                {
                    "erreur_moyenne": float(res.mean(axis=1).mean()),
                    "part_erreur_cases_tronquees": float(res[o].sum() / tot),
                    "part_cases_tronquees": float(o.mean()),
                }
            )
            contrib[d] += res.mean(axis=0) / len(SEEDS5)
            if d == D[0]:
                corr.append(
                    float(np.corrcoef(res.mean(axis=1), z["AE reconstruction|te"][(days == d) & ben])[0, 1])
                )
        C.log(f"C graine {seed}")
    R["C_decomposition"] = {d: agg(v) for d, v in Cres.items()}
    R["C_correlation_avec_scores_11"] = corr
    R["C_variables_hausse"] = {}
    for d in D:
        hausse = contrib[d] - contrib["lundi_validation"]
        top = np.argsort(hausse)[::-1][:6]
        R["C_variables_hausse"][d] = {
            "hausse_totale": float(hausse.sum()),
            "variables": {
                feat[j]: {
                    "contribution_lundi": float(contrib["lundi_validation"][j]),
                    "contribution_jour": float(contrib[d][j]),
                    "part_de_la_hausse": float(hausse[j] / hausse.sum()),
                }
                for j in top
            },
        }
    json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)

    # D. robust scaling
    Dres = {d: [] for d in D}
    pr_glob, fpr_glob = [], []
    for seed in SEEDS5:
        s = C.split(mat, seed=seed, scaler="robust")
        ae, _, _ = C.train_ae(s["Xtr"], s["Xva"], seed, out_act="linear")
        va, te = C.recon_error(ae, s["Xva"]), C.recon_error(ae, s["Xte"])
        thr = np.quantile(va, 1 - C.ALPHA)
        mt = C.metrics(va, te, yte)
        pr_glob.append(mt["pr_auc"])
        fpr_glob.append(mt["fpr"])
        for d in D:
            md = (days == d) & ben
            st = drift_stats(va, te[md])
            st["ratio_moyenne_vs_lundi"] = st["moyenne"] / float(va.mean())
            st["ratio_mediane_vs_lundi"] = st["mediane"] / float(np.median(va))
            st["fpr_alpha1"] = float((te[md] >= thr).mean())
            Dres[d].append(st)
        C.log(f"D graine {seed}: PR-AUC={mt['pr_auc']:.3f}")
    R["D_normalisation_robuste"] = {
        "pr_auc_global": C.summarize(pr_glob),
        "fpr_global_alpha1": C.summarize(fpr_glob),
        "par_jour": {d: agg(v) for d, v in Dres.items()},
    }
    json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)

    # E. location and construction
    z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s42.npz"))
    e = z["AE reconstruction|te"]
    ts = pd.to_datetime(meta["ts"])
    ite = C.split(mat, seed=42)["ite"]
    src, dst = mat["src_ip"][ite], mat["dst_ip"][ite]
    E = {}
    for d in D:
        md = days == d
        win = np.zeros(len(e), bool)
        for lab in set(labte[md & ~ben]):
            tl = ts[md & (labte == lab)]
            win |= md & (ts >= tl.min()) & (ts <= tl.max())
        b = md & ben
        topb = b & (e >= np.quantile(e[b], 0.99))
        nat = b & ((src == NAT_IP) | (dst == NAT_IP))
        E[d] = {
            "part_benin_dans_fenetres_attaque": float(win[b].mean()),
            "erreur_moy_benin_dans_fenetres": float(e[b & win].mean()) if (b & win).any() else None,
            "erreur_moy_benin_hors_fenetres": float(e[b & ~win].mean()) if (b & ~win).any() else None,
            "part_top1pct_dans_fenetres": float(win[topb].mean()),
            "part_benin_impliquant_nat": float(nat[b].mean()),
            "erreur_moy_benin_nat": float(e[nat].mean()) if nat.any() else None,
            "erreur_moy_benin_hors_nat": float(e[b & ~nat].mean()),
            "part_top1pct_impliquant_nat": float(nat[topb].mean()),
        }
        hours = ts[b].hour
        E[d]["erreur_moy_par_heure"] = {
            int(h): round(float(e[b][hours == h].mean()), 6) for h in sorted(set(hours))
        }
    R["E_localisation_graine42"] = E
    json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
