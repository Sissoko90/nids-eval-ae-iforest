"""Tables and figures of the paper, computed from the outputs of scripts 11 to 16.

Usage: python src/17_tableaux_figures.py [--detecteur "AE reconstruction"]

Tables (reports/experiences/tableaux.json): effect of alpha on threshold, recall and alerts per
day; recall per attack family; explanation of two real alerts.
Figures (reports/experiences/figures/): architecture, mutual information, ablation,
representations, effect of k, drift, recalibration.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import vizstyle as vs  # noqa: E402
from importlib import import_module  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

vs.apply_style()
FIG = os.path.join(C.BASE_DIR, "reports", "experiences", "figures")
os.makedirs(FIG, exist_ok=True)
METHODS = ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]
LABELS = {
    "IF origine": "IF – variables d'origine",
    "IF ACP(32)": "IF – ACP (k = 32)",
    "IF latent AE(32)": "IF – latent AE (k = 32)",
    "AE reconstruction": "Erreur de reconstruction AE",
    "ACP reconstruction(32)": "Erreur de reconstruction ACP",
    "IF latent AE profond": "IF – latent AE profond",
    "AE profond reconstruction": "Reconstruction AE profond",
}


def J(name):
    return json.load(open(os.path.join(C.REPORT_DIR, name)))


# Tables
def tables(det, final_cfg, final_drop):
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    y, lab = meta["y"], meta["lab"]
    days = pd.to_datetime(meta["ts"]).date.astype(str)
    ndays = len(set(days))
    fam = np.array([C.FAMILY.get(l, "Bénin") for l in lab])
    T = {"detecteur": det, "calibration": {}, "familles": {}}
    cal = {a: [] for a in (0.05, 0.01, 0.005)}
    famr = {m: {} for m in METHODS}
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        for a in cal:
            r = C.metrics(z[f"{det}|va"], z[f"{det}|te"], y, alpha=a)
            pred = z[f"{det}|te"] >= r["seuil"]
            r["alertes_par_jour"] = float(pred.sum() / ndays)
            r["faux_positifs_par_jour"] = float((pred & (y == 0)).sum() / ndays)
            for pi in (0.01, 0.001):
                r[f"precision_pi_{pi}"] = r["tpr"] * pi / (r["tpr"] * pi + r["fpr"] * (1 - pi))
            cal[a].append(r)
        for m in METHODS:
            thr = np.quantile(z[f"{m}|va"], 1 - C.ALPHA)
            pred = z[f"{m}|te"] >= thr
            for f in sorted(set(fam) - {"Bénin"}):
                famr[m].setdefault(f, []).append(float(pred[fam == f].mean()))
    for a, rows in cal.items():
        T["calibration"][str(a)] = {k: C.summarize([r[k] for r in rows]) for k in rows[0]}
    for m in METHODS:
        T["familles"][m] = {
            f: {"flux": int((fam == f).sum()), "rappel": C.summarize(v)} for f, v in famr[m].items()
        }

    # explainability: AE seed 42, final configuration
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    s = C.split(mat, seed=42)
    ae, _, _ = C.train_ae(s["Xtr"], s["Xva"], 42)
    e_va, e_te = C.recon_error(ae, s["Xva"]), C.recon_error(ae, s["Xte"])
    thr = np.quantile(e_va, 1 - C.ALPHA)
    feat, lo, span, logc = mat["feat"], s["lo"], s["span"], set(mat["log_cols"])

    def inv(v, j):
        raw = v * span[j] + lo[j]
        return float(np.expm1(raw)) if feat[j] in logc else float(raw)

    rng = np.random.default_rng(42)
    ex = []
    for label in ("DoS Hulk", "DDoS"):
        cand = np.flatnonzero((e_te >= thr) & (s["labte"] == label))
        i = int(rng.choice(cand))
        rec = C.predict(ae, s["Xte"][i : i + 1])[0]
        res = (s["Xte"][i] - rec) ** 2
        top = np.argsort(res)[::-1][:3]
        ex.append(
            {
                "attaque": label,
                "erreur": float(e_te[i]),
                "variables": [
                    {
                        "variable": feat[j],
                        "observe": round(inv(s["Xte"][i, j], j), 3),
                        "reconstruit": round(inv(rec[j], j), 3),
                        "part_erreur": round(float(res[j] / res.sum()), 3),
                    }
                    for j in top
                ],
            }
        )
    det_att = np.flatnonzero((e_te >= thr) & (y == 1))
    contrib = np.zeros(len(feat))
    for k0 in range(0, len(det_att), 50000):
        idx = det_att[k0 : k0 + 50000]
        contrib += ((s["Xte"][idx] - C.predict(ae, s["Xte"][idx])) ** 2).sum(axis=0)
    contrib /= max(len(det_att), 1)
    top = np.argsort(contrib)[::-1][:5]
    T["explicabilite"] = {
        "exemples": ex,
        "variables_globales": [
            {"variable": feat[j], "part": round(float(contrib[j] / contrib.sum()), 3)} for j in top
        ],
    }
    json.dump(T, open(os.path.join(C.REPORT_DIR, "tableaux.json"), "w"), indent=2, ensure_ascii=False)
    return T


# Figures
def fig_mi(p1):
    mi = pd.read_csv(
        os.path.join(C.BASE_DIR, "reports", "eda", "tables", "D1_information_mutuelle.csv"), index_col=0
    )
    removed = set(C.ID_ALWAYS) | {
        c for c in ("Destination Port", "Protocol") if p1["decision"][c]["supprimer"]
    }
    kept_ids = set(C.ID_SERVICE) - removed
    top = mi.head(20).iloc[::-1]
    cat = ["sup" if i in removed else "keep" if i in kept_ids else "feat" for i in top.index]
    col = {"sup": vs.CRIT, "keep": vs.CAT[3], "feat": vs.BLUE}
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.barh(top.index, top.mi, color=[col[c] for c in cat], height=0.62)
    ax.set_xlabel("Information mutuelle avec l'étiquette (bénin / attaque)")
    ax.set_title(
        "Information mutuelle des 20 variables les plus informatives\n(données brutes, avant nettoyage)"
    )
    ax.grid(axis="y", visible=False)
    keys = ["sup", "keep", "feat"] if kept_ids else ["sup", "feat"]
    names = {
        "sup": "Identifiant supprimé",
        "keep": "Colonne de service conservée (Destination Port)",
        "feat": "Caractéristique comportementale",
    }
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=col[k]) for k in keys],
        [names[k] for k in keys],
        loc="lower right",
        fontsize=7.5,
    )
    ax.set_xlim(0, 0.66)
    fig.savefig(os.path.join(FIG, "fig2_information_mutuelle.png"))
    plt.close(fig)


def fig_fuite(p2):
    order = [
        ("a_aleatoire_ids_sans_dedup", "(a) aléatoire\n+ identifiants\nsans dédup."),
        ("b_aleatoire_sans_ids_sans_dedup", "(b) aléatoire\nsans identifiants\nsans dédup."),
        ("c_aleatoire_sans_ids_dedup", "(c) aléatoire\nsans identifiants\n+ dédup."),
        ("d_temporel_sans_ids_dedup", "(d) temporel\nsans identifiants\n+ dédup."),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
    w = 0.2
    x = np.arange(len(order))
    for ax, key, ttl in (
        (axes[0], "pr_auc", "PR-AUC"),
        (axes[1], "exactitude", "Exactitude (seuil α = 1 %)"),
    ):
        for i, m in enumerate(METHODS):
            v = [p2["protocoles"][o]["resultats"][m][key] for o, _ in order]
            ax.bar(
                x + (i - 1.5) * w,
                [a["moy"] for a in v],
                w,
                yerr=[a["std"] for a in v],
                color=vs.CAT[i],
                label=LABELS[m],
                error_kw=dict(lw=0.8, capsize=2),
            )
        ref = [
            p2["protocoles"][o]["info"][
                "ref_aleatoire_pr_auc" if key == "pr_auc" else "ref_toujours_benin_exactitude"
            ]
            for o, _ in order
        ]
        ax.scatter(
            x,
            ref,
            marker="_",
            s=600,
            color=vs.INK,
            zorder=3,
            label="Référence aléatoire" if key == "pr_auc" else "« Toujours bénin »",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in order], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(ttl)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=6.5, loc="lower left")
    fig.savefig(os.path.join(FIG, "fig_fuite.png"))
    plt.close(fig)


def fig_representations(p3u):
    pr = p3u["pr_auc_par_graine"]
    meths = sorted(pr, key=lambda m: -np.mean(pr[m]))
    boot = p3u["bootstrap"]["10min"]["ic95_pr_auc"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    yv = np.arange(len(meths))[::-1]
    for yi, m in zip(yv, meths):
        v = np.array(pr[m])
        ax.plot(boot[m], [yi, yi], color=vs.GRID, lw=6, solid_capstyle="butt")
        ax.scatter(v, np.full(len(v), yi), s=10, color=vs.CAT[0], alpha=0.6, zorder=3)
        ax.scatter([v.mean()], [yi], s=60, marker="|", color=vs.INK, zorder=4)
        ax.text(0.99, yi, f"{v.mean():.3f}".replace(".", ","), va="center", ha="right", fontsize=8)
    ax.set_yticks(yv)
    ax.set_yticklabels([LABELS.get(m, m) for m in meths])
    ax.set_xlabel(
        "PR-AUC (test). Points : 10 graines ; trait : moyenne ;\n"
        "bande grise : IC 95 % du bootstrap par blocs temporels de 10 min"
    )
    ax.set_xlim(0.40, 1.0)
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(FIG, "fig_representations.png"))
    plt.close(fig)


def fig_k(p3):
    ks = sorted(int(k) for k in p3["k"])
    names = {
        "IF latent AE": "IF – latent AE",
        "IF ACP": "IF – ACP",
        "AE reconstruction": "Reconstruction AE",
        "ACP reconstruction": "Reconstruction ACP",
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for i, m in enumerate(names):
        mu = [p3["k"][str(k)][m]["pr_auc"]["moy"] for k in ks]
        sd = [p3["k"][str(k)][m]["pr_auc"]["std"] for k in ks]
        ax.errorbar(ks, mu, yerr=sd, marker="o", capsize=3, color=vs.CAT[i], label=names[m])
    ax.set_xticks(ks)
    ax.set_xlabel("Dimension k (latent AE / composantes ACP)")
    ax.set_ylabel("PR-AUC (test)")
    ax.legend(fontsize=7.5)
    ax.set_title("Détection en fonction de la dimension réduite")
    fig.savefig(os.path.join(FIG, "fig_k.png"))
    plt.close(fig)


def fig_derive(p4):
    D = p4["jours"]
    A = p4["A_par_jour"]
    # Full-precision ratios (p4_derive.json rounds errors of the order of 1e-4 to
    # 4 decimals): 15b_derive_precision.py --ratios.
    Rr = J("p4_precision.json")["ratios"]["rapports"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    x = np.arange(len(D))
    axes[0].bar(
        x - 0.18, [Rr[f"{d}/lundi"]["moyenne"]["moy"] for d in D], 0.36, color=vs.CAT[0], label="moyenne"
    )
    axes[0].bar(
        x + 0.18, [Rr[f"{d}/lundi"]["mediane"]["moy"] for d in D], 0.36, color=vs.CAT[3], label="médiane"
    )
    axes[0].axhline(1, ls="--", color=vs.INK_2, lw=1)
    axes[0].set_title("Erreur bénigne rapportée au lundi")
    axes[0].legend(fontsize=7)
    axes[1].plot(
        x,
        [A[d]["ae_reconstruction"]["psi10"]["moy"] for d in D],
        "o-",
        color=vs.CAT[5],
        label="PSI (10 déciles du lundi)",
    )
    axes[1].plot(
        x,
        [A[d]["ae_reconstruction"]["ks_D"]["moy"] for d in D],
        "s-",
        color=vs.CAT[6],
        label="Statistique KS D",
    )
    axes[1].axhline(0.1, ls=":", color=vs.CRIT, lw=1)
    axes[1].set_title("Écart de distribution au lundi")
    axes[1].legend(fontsize=7)
    for i, m in enumerate(METHODS):
        axes[2].plot(
            x, [100 * A[d]["fpr_alpha1"][m]["moy"] for d in D], "o-", color=vs.CAT[i], label=LABELS[m]
        )
    axes[2].axhline(1, ls="--", color=vs.INK_2, lw=1)
    axes[2].set_title("Faux positifs réels (%), cible 1 %")
    axes[2].legend(fontsize=6)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([d[5:] for d in D])
        ax.grid(axis="x", visible=False)
    fig.savefig(os.path.join(FIG, "fig_derive.png"))
    plt.close(fig)


def fig_calibration(T):
    """Figure 3: recall and F1 as a function of alpha, annotated with alerts per day."""
    al = sorted(T["calibration"], key=float)
    x = [100 * float(a) for a in al]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, [T["calibration"][a]["tpr"]["moy"] for a in al], "o-", color=vs.CAT[0], label="Rappel")
    ax.plot(x, [T["calibration"][a]["f1"]["moy"] for a in al], "s-", color=vs.CAT[3], label="F1")
    for xi, a in zip(x, al):
        n = T["calibration"][a]["alertes_par_jour"]["moy"]
        f = T["calibration"][a]["fpr"]["moy"]
        ax.annotate(
            f"{n:,.0f}/j".replace(",", "\u202f") + f"\nFPR réel {100 * f:.1f} %".replace(".", ","),
            (xi, T["calibration"][a]["tpr"]["moy"]),
            textcoords="offset points",
            xytext=(6, -26),
            fontsize=7.5,
            color=vs.INK_2,
        )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Taux de faux positifs visé α (%)")
    ax.set_ylabel("Rappel / F1 sur le test")
    ax.legend(loc="center right")
    ax.set_title("Le seuil règle le compromis rappel / alertes")
    fig.savefig(os.path.join(FIG, "fig3_calibration.png"))
    plt.close(fig)


def fig_recal(p5, det):
    D = p5["jours"]
    P = p5["politiques"][det]
    names = {
        "S0_statique": "statique (lundi)",
        "S1_glissante_validee_N50000": "glissante, 50 000 bénins validés",
        "S2_glissante_brute_N50000": "glissante, 50 000 flux non validés",
        "S3_quotidienne_validee_n5000": "quotidienne, 5 000 bénins de la veille",
        "R_reentrainement_declencheur_psi": "réentraînement si PSI > 0,1 (jamais déclenché)",
    }
    keep = [k for k in names if k in P]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    x = np.arange(len(D))
    for i, k in enumerate(keep):
        axes[0].plot(x, [100 * P[k][d]["fpr"]["moy"] for d in D], "o-", color=vs.CAT[i], label=names[k])
        axes[1].plot(x, [P[k][d]["rappel"]["moy"] for d in D], "o-", color=vs.CAT[i])
    axes[0].axhline(1, ls="--", color=vs.INK_2, lw=1)
    axes[0].set_title("Faux positifs réels (%), cible 1 %")
    axes[1].set_title("Rappel")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([d[5:] for d in D])
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=6.5)
    fig.savefig(os.path.join(FIG, "fig_recalibration.png"))
    plt.close(fig)


def fig_architecture(det):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def box(x, y, w, h, title, body, color, ls="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec=vs.INK_2, lw=1, ls=ls
            )
        )
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.5, fontweight="bold")
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=7, color=vs.INK_2)

    def arrow(x0, y0, x1, y1, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=vs.INK_2, lw=1, ls=ls))

    pale, grey, warn = "#e8f0fb", "#f0efec", "#fdf1d6"
    box(
        1,
        22,
        15,
        17,
        "1. Préparation",
        "identifiants supprimés,\ndéduplication,\nséparation temporelle,\nMin-Max (train bénin)",
        pale,
    )
    box(20, 22, 15, 17, "2. Auto-encodeur", "66→48→32→48→66\nentraîné sur le\nbénin du lundi", pale)
    box(39, 22, 17, 17, "3. Score d'anomalie", f"retenu :\n{LABELS.get(det, det)}", pale)
    box(
        39,
        1,
        17,
        15,
        "IF sur le latent",
        "architecture de la\nlittérature, évaluée\net non retenue",
        grey,
        ls="--",
    )
    box(60, 22, 16, 17, "4. Seuil", "τ = quantile (1−α)\ndu bénin de validation", pale)
    box(80, 22, 18, 17, "5. Explication", "résidus de\nreconstruction\npar variable", pale)
    box(
        60,
        1,
        38,
        15,
        "6. Surveillance de la dérive",
        "PSI / KS et faux positifs du score bénin ;\nrecalibration sur fenêtre glissante (§3.6) ;\n"
        "réentraînement si PSI > 0,1 : évalué, jamais déclenché",
        warn,
        ls="--",
    )
    arrow(16.8, 30.5, 19.2, 30.5)
    arrow(35.8, 30.5, 38.2, 30.5)
    arrow(56.8, 30.5, 59.2, 30.5)
    arrow(76.8, 30.5, 79.2, 30.5)
    arrow(27.5, 21.2, 41, 16.8, ls="--")
    arrow(68, 21.2, 68, 16.8)
    arrow(78, 16.8, 78, 21.2)
    fig.savefig(os.path.join(FIG, "fig1_architecture.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detecteur", default="AE reconstruction", choices=METHODS)
    ap.add_argument("--sans-tableaux", action="store_true")
    a = ap.parse_args()
    p1, final_drop, final_cfg = import_module("12_ablation_fuite").final_config()
    fig_mi(p1)
    fig_architecture(a.detecteur)
    for name, fn in (
        ("p2_fuite.json", fig_fuite),
        ("p3_incertitude.json", fig_representations),
        ("p3_representations.json", fig_k),
        ("p4_derive.json", fig_derive),
    ):
        if os.path.exists(os.path.join(C.REPORT_DIR, name)):
            fn(J(name))
    if os.path.exists(os.path.join(C.REPORT_DIR, "p5_recalibration.json")):
        fig_recal(J("p5_recalibration.json"), a.detecteur)
    if not a.sans_tableaux:
        tables(a.detecteur, final_cfg, final_drop)
    fig_calibration(J("tableaux.json"))
    C.log("terminé")


if __name__ == "__main__":
    main()
