"""Representations for the Isolation Forest: dimension, depth and settings.

  A. PR-AUC for k in {8, 16, 24, 32, 48} for the IF on the latent space, the IF on PCA and the
     AE and PCA reconstruction errors (k = 32: 10 seeds; other values: 5 seeds).
  B. Deeper AE (66-128-64-32-64-128-66, linear latent layer), 10 seeds.
  C. Grid max_samples in {256, 4096, 0.1, 0.5, 1.0} for the three representations, 3 seeds:
     the ranking does not depend on max_samples = 0.5.

Outputs: reports/experiences/p3_representations.json,
         data/scores/p3_acprecon32_s<seed>.npz, data/scores/p3_deep_s<seed>.npz
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

K_GRID = [8, 16, 24, 32, 48]
MS_GRID = [256, 4096, 0.1, 0.5, 1.0]
GRID_SEEDS = [42, 43, 44]
K_SEEDS = C.SEEDS[:5]  # k != 32: 5 seeds (computational cost); k = 32: 10


def main():
    p1, final_drop, final_cfg = import_module("12_ablation_fuite").final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    yte = meta["y"]
    R = {
        "configuration_finale": final_cfg,
        "graines": C.SEEDS,
        "if_cfg": C.IF_CFG,
        "k": {},
        "ae_profond": {},
        "grille_if": {},
    }
    out = os.path.join(C.REPORT_DIR, "p3_representations.json")

    rows = {k: [] for k in K_GRID}
    deep = []
    for seed in C.SEEDS:
        s = C.split(mat, seed=seed)
        assert np.array_equal(s["yte"], yte)
        for k in K_GRID:
            if k != 32 and seed not in K_SEEDS:
                continue
            t0 = time.time()
            pca = C.pca_fit(s["Xtr"], k)
            r = {"acp_variance_expliquee": float(pca.explained_variance_ratio_.sum())}
            pr_va, pr_te = C.pca_recon_error(pca, s["Xva"]), C.pca_recon_error(pca, s["Xte"])
            r["ACP reconstruction"] = C.metrics(pr_va, pr_te, yte)
            r["mse_val_acp"] = float(pr_va.mean())
            if k == 32:
                np.savez(os.path.join(C.SCORE_DIR, f"p3_acprecon32_s{seed}.npz"), va=pr_va, te=pr_te)
                z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
                r["IF ACP"] = C.metrics(z["IF ACP(32)|va"], z["IF ACP(32)|te"], yte)
                r["IF latent AE"] = C.metrics(z["IF latent AE(32)|va"], z["IF latent AE(32)|te"], yte)
                r["AE reconstruction"] = C.metrics(z["AE reconstruction|va"], z["AE reconstruction|te"], yte)
                r["mse_val_ae"] = float(z["AE reconstruction|va"].mean())
            else:
                P = [pca.transform(X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
                r["IF ACP"] = C.metrics(*C.if_scores(P[0], P[1:], seed), yte)
                ae, enc, _ = C.train_ae(s["Xtr"], s["Xva"], seed, k=k)
                Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
                r["IF latent AE"] = C.metrics(*C.if_scores(Z[0], Z[1:], seed), yte)
                e_va, e_te = C.recon_error(ae, s["Xva"]), C.recon_error(ae, s["Xte"])
                r["AE reconstruction"] = C.metrics(e_va, e_te, yte)
                r["mse_val_ae"] = float(e_va.mean())
                r["latent_unites_mortes"] = int((Z[0].max(axis=0) <= 0).sum())
            rows[k].append(r)
            C.log(
                f"graine {seed} k={k}: IF-ACP={r['IF ACP']['pr_auc']:.3f} "
                f"IF-lat={r['IF latent AE']['pr_auc']:.3f} "
                f"recAE={r['AE reconstruction']['pr_auc']:.3f} "
                f"recACP={r['ACP reconstruction']['pr_auc']:.3f} ({time.time() - t0:.0f} s)"
            )

        # B. more expressive AE
        t0 = time.time()
        ae, enc, ep = C.train_ae(s["Xtr"], s["Xva"], seed, k=32, arch="deep")
        Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
        if_va, if_te = C.if_scores(Z[0], Z[1:], seed)
        e_va, e_te = C.recon_error(ae, s["Xva"]), C.recon_error(ae, s["Xte"])
        np.savez(
            os.path.join(C.SCORE_DIR, f"p3_deep_s{seed}.npz"),
            if_va=if_va,
            if_te=if_te,
            rec_va=e_va,
            rec_te=e_te,
        )
        deep.append(
            {
                "IF latent AE profond": C.metrics(if_va, if_te, yte),
                "AE profond reconstruction": C.metrics(e_va, e_te, yte),
                "mse_val": float(e_va.mean()),
                "parametres": int(ae.count_params()),
                "epoques": ep,
            }
        )
        C.log(
            f"graine {seed} AE profond: IF-lat={deep[-1]['IF latent AE profond']['pr_auc']:.3f}"
            f" rec={deep[-1]['AE profond reconstruction']['pr_auc']:.3f} ({time.time() - t0:.0f} s)"
        )

        # C. IF grid (3 seeds)
        if seed in GRID_SEEDS:
            pca = C.pca_fit(s["Xtr"], 32)
            P = [pca.transform(X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
            ae, enc, _ = C.train_ae(s["Xtr"], s["Xva"], seed, k=32)
            Z = [C.predict(enc, X) for X in (s["Xtr"], s["Xva"], s["Xte"])]
            reps = {"origine": (s["Xtr"], s["Xva"], s["Xte"]), "ACP(32)": P, "latent AE(32)": Z}
            for ms in MS_GRID:
                for rep, (a, b, c) in reps.items():
                    cfg = dict(n_estimators=300, max_samples=ms)
                    m = C.metrics(*C.if_scores(a, [b, c], seed, cfg), yte)
                    R["grille_if"].setdefault(str(ms), {}).setdefault(rep, []).append(round(m["pr_auc"], 4))
                C.log(f"   grille ms={ms}: " + str({r: R["grille_if"][str(ms)][r][-1] for r in reps}))

        # intermediate save
        for k in K_GRID:
            if rows[k]:
                R["k"][str(k)] = {
                    **{
                        m: {
                            "pr_auc": C.summarize([r[m]["pr_auc"] for r in rows[k]]),
                            "roc_auc": C.summarize([r[m]["roc_auc"] for r in rows[k]]),
                        }
                        for m in ("IF latent AE", "IF ACP", "AE reconstruction", "ACP reconstruction")
                    },
                    "mse_val_ae": C.summarize([r["mse_val_ae"] for r in rows[k]]),
                    "mse_val_acp": C.summarize([r["mse_val_acp"] for r in rows[k]]),
                    "acp_variance_expliquee": round(rows[k][0]["acp_variance_expliquee"], 4),
                }
        R["ae_profond"] = {
            **{
                m: {
                    "pr_auc": C.summarize([r[m]["pr_auc"] for r in deep]),
                    "roc_auc": C.summarize([r[m]["roc_auc"] for r in deep]),
                }
                for m in ("IF latent AE profond", "AE profond reconstruction")
            },
            "mse_val": C.summarize([r["mse_val"] for r in deep]),
            "parametres": deep[0]["parametres"],
        }
        json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
