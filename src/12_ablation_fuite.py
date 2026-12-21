"""Cumulative ablation of the evaluation protocol.

Same pipeline everywhere (AE 66-48-32-48-66, IF with 300 trees and max_samples = 0.5, PCA with
32 components), 10 seeds, four cumulative protocols:
  (a) random split, identifiers kept, no deduplication;
  (b) (a) without identifiers;
  (c) (b) with deduplication before the split;
  (d) (c) with a temporal split (reference protocol, scores from 11_*.py).

In (a) to (c), a stratified 20 % of the flows forms the test set; training and validation sets
are drawn from the remaining benign flows, with the same sizes as in (d). The threshold is
always the 0.99 quantile of the benign validation scores. Also reported: F1 and accuracy at the
oracle threshold (an unattainable bound) and a trivial supervised rule (source IP = 172.16.0.1).

Output: reports/experiences/p2_fuite.json
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

METHODS = ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]
PROTOCOLS = {
    "a_aleatoire_ids_sans_dedup": dict(keep_ids=True, dedup=False, mode="random"),
    "b_aleatoire_sans_ids_sans_dedup": dict(keep_ids=False, dedup=False, mode="random"),
    "c_aleatoire_sans_ids_dedup": dict(keep_ids=False, dedup=True, mode="random"),
}
CFG_NAMES = {
    (): "base",
    ("Destination Port",): "sans_port",
    ("Protocol",): "sans_proto",
    ("Destination Port", "Protocol"): "sans_les_deux",
}


def final_config():
    p1 = json.load(open(os.path.join(C.REPORT_DIR, "p1_identifiants.json")))
    drop = tuple(c for c in ("Destination Port", "Protocol") if p1["decision"][c]["supprimer"])
    return p1, drop, CFG_NAMES[drop]


def scores_one(s, seed):
    sc = {}
    sc["IF origine"] = tuple(C.if_scores(s["Xtr"], [s["Xva"], s["Xte"]], seed))
    pca = C.pca_fit(s["Xtr"], 32)
    P = [pca.transform(X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
    sc["IF ACP(32)"] = tuple(C.if_scores(P[0], P[1:], seed))
    ae, enc, _ = C.train_ae(s["Xtr"], s["Xva"], seed)
    Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
    sc["IF latent AE(32)"] = tuple(C.if_scores(Z[0], Z[1:], seed))
    sc["AE reconstruction"] = (C.recon_error(ae, s["Xva"]), C.recon_error(ae, s["Xte"]))
    return sc


def agg(rows):
    keys = [
        "pr_auc",
        "roc_auc",
        "f1",
        "exactitude",
        "f1_oracle",
        "exactitude_oracle",
        "tpr",
        "fpr",
        "precision",
    ]
    return {m: {k: C.summarize([r[m][k] for r in rows]) for k in keys} for m in METHODS}


def ip_rule(src_ip, y, ip):
    pred = src_ip == ip
    yt = y == 1
    tp = int((pred & yt).sum())
    fp = int((pred & ~yt).sum())
    fn = int((~pred & yt).sum())
    pr = tp / (tp + fp)
    rc = tp / (tp + fn)
    return {
        "ip": ip,
        "precision": round(pr, 4),
        "rappel": round(rc, 4),
        "f1": round(2 * pr * rc / (pr + rc), 4),
        "exactitude": round(float((pred == yt).mean()), 4),
    }


def main():
    p1, final_drop, final_cfg = final_config()
    eff = p1["configs"][final_cfg]["effectifs"]
    cap = (eff["train"], eff["val"])
    C.log(f"configuration finale = {final_cfg} ; tailles train/val imposées {cap}")

    df = C.load_flows()
    top_ip = str(df.loc[df.Label != "BENIGN", "Source IP"].value_counts().index[0])
    R = {
        "configuration_finale": final_cfg,
        "variables_retirees_finales": list(final_drop),
        "tailles_train_val": cap,
        "alpha": C.ALPHA,
        "protocoles": {},
    }

    for name, opt in PROTOCOLS.items():
        drop = () if opt["keep_ids"] else final_drop
        mat = C.build_matrix(df, drop=drop, keep_ids=opt["keep_ids"], dedup=opt["dedup"])
        rows = []
        for seed in C.SEEDS:
            t0 = time.time()
            s = C.split(mat, mode=opt["mode"], seed=seed, cap=cap)
            sc = scores_one(s, seed)
            r = {m: C.metrics(v, t, s["yte"], oracle=True) for m, (v, t) in sc.items()}
            rows.append(r)
            if seed == C.SEEDS[0]:
                prev = float(s["yte"].mean())
                info = {
                    **mat["info"],
                    "n_test": int(len(s["yte"])),
                    "prevalence_test": round(prev, 4),
                    "ref_aleatoire_pr_auc": round(prev, 4),
                    "ref_toujours_benin_exactitude": round(1 - prev, 4),
                    "regle_ip_source": ip_rule(mat["src_ip"][s["ite"]], s["yte"], top_ip),
                    "variables": mat["feat"],
                }
            C.log(
                f"[{name}] graine {seed}: "
                + "  ".join(
                    f"{m.split()[1][:6]} PR={r[m]['pr_auc']:.3f} acc={r[m]['exactitude']:.3f}"
                    for m in METHODS
                )
                + f" ({time.time() - t0:.0f} s)"
            )
        R["protocoles"][name] = {"info": info, "resultats": agg(rows)}
        json.dump(R, open(os.path.join(C.REPORT_DIR, "p2_fuite.json"), "w"), indent=2, ensure_ascii=False)
        del mat

    # (d) final protocol: scores already produced by 11_ablation_identifiants.py
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    yte = meta["y"]
    rows = []
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        rows.append({m: C.metrics(z[f"{m}|va"], z[f"{m}|te"], yte, oracle=True) for m in METHODS})
    mat = C.build_matrix(df, drop=final_drop)
    s = C.split(mat, seed=C.SEEDS[0])
    prev = float(yte.mean())
    R["protocoles"]["d_temporel_sans_ids_dedup"] = {
        "info": {
            **mat["info"],
            "n_test": int(len(yte)),
            "prevalence_test": round(prev, 4),
            "ref_aleatoire_pr_auc": round(prev, 4),
            "ref_toujours_benin_exactitude": round(1 - prev, 4),
            "regle_ip_source": ip_rule(mat["src_ip"][s["ite"]], s["yte"], top_ip),
        },
        "resultats": agg(rows),
    }
    json.dump(R, open(os.path.join(C.REPORT_DIR, "p2_fuite.json"), "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
