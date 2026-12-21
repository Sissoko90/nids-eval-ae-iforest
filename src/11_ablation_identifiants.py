"""Effect of the Destination Port and Protocol columns.

Flow ID, Source IP, Destination IP, Source Port and Timestamp are always removed. This script
measures the effect of Destination Port and Protocol on four detectors (IF on the original
features, IF on PCA(32), IF on the AE(32) latent space, reconstruction error), 10 seeds.

Configurations: base, sans_port, sans_proto, sans_les_deux, and sans_port_memes_flux (port
removed after deduplication: removing it before raises the duplicate count from 330,766 to
629,313 and changes the test set).

Decision rule, fixed before running: a column is removed if removing it changes the mean PR-AUC
of any detector by at least 0.02 with p < 0.05 (paired Wilcoxon test, Holm correction over the
16 comparisons).

Usage: python src/11_ablation_identifiants.py --config base   (then the other configurations)
       python src/11_ablation_identifiants.py --aggregate
Outputs: reports/experiences/p1_identifiants.json, data/scores/p1_<config>_s<seed>.npz
"""

import json
import os
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

CONFIGS = {
    "base": (),
    "sans_port": ("Destination Port",),
    "sans_proto": ("Protocol",),
    "sans_les_deux": ("Destination Port", "Protocol"),
    "sans_port_memes_flux": ("Destination Port",),  # removed AFTER deduplication
}
AFTER_DEDUP = {"sans_port_memes_flux"}
METHODS = ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]
MARGE = 0.02


def run_seed(s, seed, cfg_name, save=True):
    t0 = time.time()
    ae, enc, ep = C.train_ae(s["Xtr"], s["Xva"], seed)
    sc = {}
    va, te = C.if_scores(s["Xtr"], [s["Xva"], s["Xte"]], seed)
    sc["IF origine"] = (va, te)
    pca = C.pca_fit(s["Xtr"], 32)
    P = [pca.transform(X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
    sc["IF ACP(32)"] = tuple(C.if_scores(P[0], P[1:], seed))
    Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
    sc["IF latent AE(32)"] = tuple(C.if_scores(Z[0], Z[1:], seed))
    sc["AE reconstruction"] = (C.recon_error(ae, s["Xva"]), C.recon_error(ae, s["Xte"]))
    res = {m: C.metrics(v, t, s["yte"]) for m, (v, t) in sc.items()}
    res["_meta"] = {
        "epoques": ep,
        "duree_s": round(time.time() - t0, 1),
        "mse_val": float(sc["AE reconstruction"][0].mean()),
        "latent_unites_mortes": int((Z[0].max(axis=0) <= 0).sum()),
    }
    if save:
        np.savez(
            os.path.join(C.SCORE_DIR, f"p1_{cfg_name}_s{seed}.npz"),
            **{f"{m}|va": v for m, (v, t) in sc.items()},
            **{f"{m}|te": t for m, (v, t) in sc.items()},
        )
    return res


def run_config(name):
    df = C.load_flows()
    drop = CONFIGS[name]
    if name in AFTER_DEDUP:
        mat = C.build_matrix(df, drop_after_dedup=drop)
    else:
        mat = C.build_matrix(df, drop=drop)
    del df
    C.log(
        f"[{name}] {mat['info']['n_variables_entree']} variables, "
        f"{mat['info']['doublons_supprimes']:,} doublons, {mat['info']['n_flux']:,} flux"
    )
    R = {"retirees_en_plus": list(drop), **mat["info"], "variables": mat["feat"]}
    rows = []
    for seed in C.SEEDS:
        s = C.split(mat, seed=seed)
        if seed == C.SEEDS[0]:
            np.savez(
                os.path.join(C.SCORE_DIR, f"p1_{name}_test_meta.npz"),
                y=s["yte"],
                lab=s["labte"].astype(str),
                ts=s["tste"].astype("int64"),
            )
            R["effectifs"] = {
                "train": len(s["itr"]),
                "val": len(s["iva"]),
                "test": len(s["ite"]),
                "attaques_test": int(s["yte"].sum()),
            }
        r = run_seed(s, seed, name)
        rows.append(r)
        C.log(
            f"   [{name}] graine {seed}: "
            + "  ".join(f"{m.split()[1][:6]}={r[m]['pr_auc']:.3f}" for m in METHODS)
            + f"  ({r['_meta']['duree_s']} s)"
        )
    R["par_graine"] = rows
    json.dump(R, open(os.path.join(C.REPORT_DIR, f"p1_part_{name}.json"), "w"), indent=2, ensure_ascii=False)


def aggregate():
    R = {
        "regle": f"supprimer si |ΔPR-AUC| >= {MARGE} et p_Holm < 0,05 pour au moins une méthode",
        "graines": C.SEEDS,
        "if_cfg": C.IF_CFG,
        "configs": {},
    }
    per = {}
    for name in CONFIGS:
        part = json.load(open(os.path.join(C.REPORT_DIR, f"p1_part_{name}.json")))
        per[name] = part.pop("par_graine")
        part["resultats"] = {
            m: {
                "pr_auc": C.summarize([r[m]["pr_auc"] for r in per[name]]),
                "roc_auc": C.summarize([r[m]["roc_auc"] for r in per[name]]),
                "f1_alpha1": C.summarize([r[m]["f1"] for r in per[name]]),
                "fpr_alpha1": C.summarize([r[m]["fpr"] for r in per[name]]),
            }
            for m in METHODS
        }
        part["meta"] = [r["_meta"] for r in per[name]]
        R["configs"][name] = part
    # paired comparisons, base vs variants
    comps = []
    for name in ["sans_port", "sans_proto", "sans_les_deux", "sans_port_memes_flux"]:
        for m in METHODS:
            a = np.array([r[m]["pr_auc"] for r in per["base"]])
            b = np.array([r[m]["pr_auc"] for r in per[name]])
            d = b - a
            p = stats.wilcoxon(b, a).pvalue if np.any(d != 0) else 1.0
            comps.append(
                {
                    "variante": name,
                    "methode": m,
                    "delta_pr_auc": round(float(d.mean()), 4),
                    "ic95_delta": [
                        round(float(v), 4)
                        for v in stats.t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
                    ],
                    "delta_roc_auc": round(
                        float(
                            np.mean([r[m]["roc_auc"] for r in per[name]])
                            - np.mean([r[m]["roc_auc"] for r in per["base"]])
                        ),
                        4,
                    ),
                    "p_brut": float(p),
                }
            )
    adj = C.holm([c["p_brut"] for c in comps])
    for c, pa in zip(comps, adj):
        c["p_holm"] = round(float(pa), 4)
        c["critere_atteint"] = bool(abs(c["delta_pr_auc"]) >= MARGE and pa < 0.05)
    R["comparaisons"] = comps

    dec = {}
    for col, var in (
        ("Destination Port", "sans_port_memes_flux"),
        ("Destination Port (pipeline complet)", "sans_port"),
        ("Protocol", "sans_proto"),
    ):
        hit = [c for c in comps if c["variante"] == var and c["critere_atteint"]]
        dec[col] = {"supprimer": bool(hit), "methodes_concernees": [c["methode"] for c in hit]}
    R["decision"] = dec
    json.dump(R, open(os.path.join(C.REPORT_DIR, "p1_identifiants.json"), "w"), indent=2, ensure_ascii=False)
    C.log(f"décision : {dec}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=list(CONFIGS))
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate()
    else:
        run_config(a.config)
