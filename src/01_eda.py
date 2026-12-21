"""Exploratory analysis of CICIDS2017.

Produces the figures and statistics that describe the data and backs each cleaning decision with
numbers (empty rows, invalid values, identifiers, duplicates, correlations).

Outputs: reports/eda/*.png, reports/eda/tables/*.csv, reports/eda/eda_results.json
"""

import json
import os
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vizstyle as vs  # noqa: E402

warnings.filterwarnings("ignore")
vs.apply_style()
RNG = np.random.default_rng(42)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(BASE_DIR, "data", "interim", "flows.parquet")
OUT = os.path.join(BASE_DIR, "reports", "eda")
TAB = os.path.join(OUT, "tables")
os.makedirs(TAB, exist_ok=True)

# Identifier and service columns, analysed separately (mutual information).
# Only Flow ID, Source IP, Source Port, Destination IP and Timestamp are removed from
# the model inputs; Destination Port and Protocol are kept
# (see src/02_prepare.py and src/18_tableau_colonnes.py).
ID_COLS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
]
META_COLS = ["Label", "source_file", "day"]

# The 14 attack families grouped into analytical categories
FAMILY = {
    "BENIGN": "BENIGN",
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Bot": "Bot",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    "Infiltration": "Infiltration",
}

R = {}  # aggregated results


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print(f"    figure -> {name}")


def dump_table(df, name):
    df.to_csv(os.path.join(TAB, name))
    print(f"    table  -> tables/{name}")


# A. Volume and structure
def section_a(df):
    print("\n[A] Volumétrie et structure")
    feat = [c for c in df.columns if c not in ID_COLS + META_COLS]

    per_file = (
        df.groupby("source_file", observed=True)
        .agg(
            flux=("Label", "size"),
            debut=("Timestamp", "min"),
            fin=("Timestamp", "max"),
            benin=("Label", lambda s: int((s == "BENIGN").sum())),
        )
        .assign(attaques=lambda d: d.flux - d.benin)
    )
    per_file["pct_attaques"] = (100 * per_file.attaques / per_file.flux).round(2)
    dump_table(per_file, "A1_par_fichier.csv")
    print(per_file[["flux", "benin", "attaques", "pct_attaques"]].to_string())

    R["structure"] = {
        "n_flux": int(len(df)),
        "n_colonnes_brutes": 85,
        "n_identifiants": len(ID_COLS),
        "n_features_numeriques_brutes": len(feat),
        "periode": [str(df.Timestamp.min()), str(df.Timestamp.max())],
        "n_jours": int(df.Timestamp.dt.date.nunique()),
    }

    # Strictly identical columns. Duplicates between informative columns (redundant
    # measurements) are separated from fully constant columns, which are handled in
    # section C.
    nunique = df[feat].nunique()
    dupes, dupes_const, seen = [], [], {}
    for c in feat:
        key = hash(df[c].values.tobytes())
        if key in seen:
            (dupes_const if nunique[c] <= 1 else dupes).append((seen[key], c))
        else:
            seen[key] = c
    R["colonnes_dupliquees"] = dupes
    R["colonnes_dupliquees_constantes"] = dupes_const
    print(f"  {len(dupes)} paires de colonnes strictement identiques (informatives) :")
    for a, b in dupes:
        print(f"      {a:<32} == {b}")
    return feat


# B. Class distribution
def section_b(df):
    print("\n[B] Distribution des classes")
    vc = df["Label"].value_counts()
    dist = pd.DataFrame({"flux": vc, "pct": (100 * vc / len(df)).round(4)})
    dist["famille"] = [FAMILY.get(i, "?") for i in dist.index]
    dump_table(dist, "B1_distribution_classes.csv")
    print(dist.to_string())

    n_ben = int(vc.get("BENIGN", 0))
    n_att = int(len(df) - n_ben)
    R["classes"] = {
        "n_classes": int(vc.size),
        "benin": n_ben,
        "attaques": n_att,
        "pct_benin": round(100 * n_ben / len(df), 2),
        "pct_attaques": round(100 * n_att / len(df), 2),
        "ratio_desequilibre": round(n_ben / n_att, 2),
        "classe_min": [str(vc.index[-1]), int(vc.iloc[-1])],
        "ratio_max_min": int(n_ben / vc.iloc[-1]),
        "detail": {str(k): int(v) for k, v in vc.items()},
    }

    # Figure 1: class distribution (log scale)
    d = dist.drop(index="BENIGN").sort_values("flux")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.barh(d.index, d.flux, color=vs.BLUE, height=0.62)
    for y, (lab, v) in enumerate(d.flux.items()):
        ax.text(v * 1.12, y, f"{v:,}".replace(",", " "), va="center", fontsize=8, color=vs.INK_2)
    ax.set_xscale("log")
    ax.set_xlim(1, d.flux.max() * 6)
    ax.set_xlabel("Nombre de flux (échelle logarithmique)")
    ax.set_title(
        "Distribution des 14 familles d'attaques\n"
        f"référence : {n_ben:,} flux BENIGN ({100 * n_ben / len(df):.1f} %)".replace(",", " ")
    )
    ax.grid(axis="y", visible=False)
    save(fig, "fig01_distribution_classes.png")

    # Cross table day x family
    df["famille"] = df["Label"].map(FAMILY).astype("category")
    ct = pd.crosstab(df["Timestamp"].dt.date, df["famille"])
    dump_table(ct, "B2_jour_x_famille.csv")
    print("\n  Répartition par jour :")
    print(ct.to_string())
    return ct


# C. Data quality
def section_c(df, feat):
    print("\n[C] Qualité des données")
    X = df[feat]

    q = pd.DataFrame(
        {
            "nan": X.isna().sum(),
            "inf": np.isinf(X.to_numpy(dtype="float32")).sum(axis=0),
            "negatifs": (X < 0).sum(),
            "zeros": (X == 0).sum(),
            "n_uniques": X.nunique(),
        }
    )
    q["pct_nan"] = (100 * q.nan / len(df)).round(4)
    q["pct_zeros"] = (100 * q.zeros / len(df)).round(2)
    dump_table(q.sort_values("nan", ascending=False), "C1_qualite_colonnes.csv")

    prob = q[(q.nan > 0) | (q.inf > 0) | (q.negatifs > 0)]
    print("  Colonnes présentant NaN / Inf / valeurs négatives :")
    print(prob[["nan", "inf", "negatifs", "pct_nan"]].to_string())

    constantes = q.index[q.n_uniques <= 1].tolist()
    quasi = q.index[(q.n_uniques > 1) & (q.pct_zeros > 99.9)].tolist()
    print(f"\n  colonnes constantes ({len(constantes)}) : {constantes}")
    print(f"  colonnes quasi-constantes >99.9% de zéros ({len(quasi)}) : {quasi}")

    # affected rows
    mask_bad = X.isna().any(axis=1) | np.isinf(X.to_numpy("float32")).any(axis=1)
    n_bad = int(mask_bad.sum())

    # exact duplicates on features + label
    h = pd.util.hash_pandas_object(X, index=False)
    n_dup_feat = int(len(h) - h.nunique())
    hl = pd.util.hash_pandas_object(pd.concat([h.rename("h"), df["Label"].astype(str)], axis=1), index=False)
    n_dup_full = int(len(hl) - hl.nunique())
    # same feature vector, conflicting labels
    g = pd.DataFrame({"h": h, "y": (df["Label"] != "BENIGN").astype(np.int8)})
    conflit = g.groupby("h", sort=False)["y"].nunique()
    n_conflit_grp = int((conflit > 1).sum())
    n_conflit_lignes = int(g["h"].isin(conflit.index[conflit > 1]).sum())

    R["qualite"] = {
        "lignes_nan_ou_inf": n_bad,
        "pct_lignes_nan_ou_inf": round(100 * n_bad / len(df), 3),
        "nan_total": int(q.nan.sum()),
        "inf_total": int(q.inf.sum()),
        "colonnes_constantes": constantes,
        "colonnes_quasi_constantes": quasi,
        "doublons_features_seules": n_dup_feat,
        "doublons_features_et_label": n_dup_full,
        "groupes_labels_contradictoires": n_conflit_grp,
        "lignes_labels_contradictoires": n_conflit_lignes,
        "colonnes_avec_negatifs": q.index[q.negatifs > 0].tolist(),
    }
    print(f"\n  lignes contenant NaN ou Inf : {n_bad:,} ({100 * n_bad / len(df):.3f} %)")
    print(f"  doublons (features seules)      : {n_dup_feat:,}")
    print(f"  doublons (features + label)     : {n_dup_full:,}")
    print(f"  vecteurs à labels contradictoires : {n_conflit_grp:,} groupes, {n_conflit_lignes:,} lignes")

    # Figure 3: data quality (three panels)
    def hbar(ax, s, color, title, fmt="{:,}"):
        s = s.sort_values()
        ax.barh(s.index, s.values, color=color, height=0.6)
        for y, v in enumerate(s.values):
            ax.text(v * 1.04, y, fmt.format(v).replace(",", " "), va="center", fontsize=7.5, color=vs.INK_2)
        ax.set_xlim(0, s.values.max() * 1.42)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.tick_params(labelsize=7.5)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    bad = pd.concat([q.nan[q.nan > 0].rename("v"), q.inf[q.inf > 0].rename("v")])
    bad.index = [f"{i} (NaN)" for i in q.index[q.nan > 0]] + [f"{i} (Inf)" for i in q.index[q.inf > 0]]
    hbar(axes[0], bad, vs.CRIT, "Valeurs manquantes et infinies")
    axes[0].set_xlabel("Flux affectés")

    neg = q.negatifs[q.negatifs > 0].sort_values(ascending=False).head(6)
    hbar(axes[1], neg, vs.WARN, "Valeurs négatives (sentinelles $-1$)")
    axes[1].set_xlabel("Flux affectés")

    a = axes[2]
    cats = ["Doublons\n(features)", "Doublons\n(+ label)", "Labels\ncontradict.", "NaN / Inf"]
    vals = [n_dup_feat, n_dup_full, n_conflit_lignes, n_bad]
    a.bar(cats, vals, color=[vs.BLUE, vs.BLUE, vs.CRIT, vs.WARN], width=0.58)
    for x, v in enumerate(vals):
        a.text(x, v * 1.03, f"{v:,}".replace(",", " "), ha="center", va="bottom", fontsize=8, color=vs.INK_2)
    a.set_ylim(0, max(vals) * 1.22)
    a.set_ylabel("Nombre de flux")
    a.set_title("Redondance et incohérences", fontsize=9)
    a.grid(axis="x", visible=False)
    a.tick_params(labelsize=7.5)

    fig.suptitle(
        "Qualité des données brutes CICIDS2017 (2 830 743 flux)",
        x=0.006,
        y=1.04,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig03_qualite_donnees.png")
    return q, constantes, quasi


# D. Leakage through identifiers
def section_d(df, feat):
    print("\n[D] Risque de fuite par les identifiants")
    y = (df["Label"] != "BENIGN").astype(np.int8)

    card = {c: int(df[c].nunique()) for c in ID_COLS if c != "Timestamp"}
    print(f"  cardinalités : {card}")

    # concentration: share of attacks coming from the main source IPs
    att_ip = df.loc[y == 1, "Source IP"].value_counts()
    top1 = float(att_ip.iloc[0] / att_ip.sum())
    top3 = float(att_ip.iloc[:3].sum() / att_ip.sum())
    ben_ip = df.loc[y == 0, "Source IP"].value_counts()
    exclusives = set(att_ip.index[att_ip > 0]) - set(ben_ip.index[ben_ip > 0])
    n_excl = int(att_ip[list(exclusives)].sum()) if exclusives else 0

    # trivial rule: Destination Port + Source IP
    dport = df.groupby("Destination Port", observed=True).agg(
        n=("Label", "size"), att=(("Label"), lambda s: int((s != "BENIGN").sum()))
    )
    dport["purete"] = dport.att / dport.n
    pur = dport[(dport.n >= 1000) & ((dport.purete > 0.99) | (dport.purete < 0.01))]

    R["fuite"] = {
        "cardinalites": card,
        "pct_attaques_top1_ip": round(100 * top1, 2),
        "pct_attaques_top3_ip": round(100 * top3, 2),
        "ip_sources_exclusivement_malveillantes": len(exclusives),
        "flux_attaque_couverts_par_ip_exclusives": n_excl,
        "pct_attaques_ip_exclusives": round(100 * n_excl / int(y.sum()), 2),
        "ports_dst_purs_>1000_flux": int(len(pur)),
    }
    print(f"  {100 * top1:.1f} % des attaques proviennent d'une seule IP source")
    print(f"  {100 * top3:.1f} % proviennent des 3 principales IP sources")
    print(
        f"  {len(exclusives)} IP sources n'apparaissent QUE dans du trafic malveillant "
        f"({100 * n_excl / int(y.sum()):.1f} % des attaques)"
    )

    # mutual information: identifiers vs legitimate features
    idx = RNG.choice(len(df), size=min(200_000, len(df)), replace=False)
    sub = df.iloc[idx]
    ys = y.iloc[idx].to_numpy()

    id_num = pd.DataFrame(
        {
            "Source IP": sub["Source IP"].cat.codes
            if hasattr(sub["Source IP"], "cat")
            else pd.factorize(sub["Source IP"])[0],
            "Destination IP": pd.factorize(sub["Destination IP"])[0],
            "Flow ID": pd.factorize(sub["Flow ID"])[0],
            "Source Port": sub["Source Port"].to_numpy(),
            "Destination Port": sub["Destination Port"].to_numpy(),
            "Protocol": sub["Protocol"].to_numpy(),
            "Timestamp": sub["Timestamp"].astype("int64").to_numpy(),
        }
    ).fillna(-1)

    Xf = sub[feat].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy("float32")
    mi_id = mutual_info_classif(id_num.to_numpy("float64"), ys, discrete_features=False, random_state=42)
    mi_f = mutual_info_classif(Xf, ys, discrete_features=False, random_state=42)

    mi = pd.concat(
        [
            pd.Series(mi_id, index=id_num.columns).to_frame("mi").assign(type="Identifiant"),
            pd.Series(mi_f, index=feat).to_frame("mi").assign(type="Caractéristique"),
        ]
    ).sort_values("mi", ascending=False)
    dump_table(mi, "D1_information_mutuelle.csv")
    R["fuite"]["mi_max_identifiant"] = round(float(mi[mi.type == "Identifiant"].mi.max()), 4)
    R["fuite"]["mi_max_feature"] = round(float(mi[mi.type == "Caractéristique"].mi.max()), 4)
    R["top_features_mi"] = {
        k: round(float(v), 4) for k, v in mi[mi.type == "Caractéristique"].mi.head(15).items()
    }

    # Figure 4: mutual information
    top = mi.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    colors = [vs.CRIT if t == "Identifiant" else vs.BLUE for t in top.type]
    ax.barh(top.index, top.mi, color=colors, height=0.62)
    ax.set_xlabel("Information mutuelle avec l'étiquette (bénin / attaque)")
    ax.set_title(
        "Les identifiants de flux dominent le signal disponible\n"
        "20 variables les plus informatives, avant nettoyage"
    )
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=vs.CRIT), plt.Rectangle((0, 0), 1, 1, color=vs.BLUE)]
    ax.legend(handles, ["Identifiant (à supprimer)", "Caractéristique comportementale"], loc="lower right")
    save(fig, "fig04_fuite_identifiants.png")
    return mi


# E. Temporal analysis
def section_e(df, ct):
    print("\n[E] Structure temporelle")
    fams = [f for f in ct.columns if f != "BENIGN"]
    order = ct[fams].sum().sort_values(ascending=False).index.tolist()

    days = sorted(df["Timestamp"].dt.date.unique())
    binned = (
        df.assign(t=df["Timestamp"].dt.floor("5min"))
        .groupby(["t", "famille"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    cmap = {f: vs.CAT[i % len(vs.CAT)] for i, f in enumerate(order)}
    jours_fr = {0: "Lundi", 1: "Mardi", 2: "Mercredi", 3: "Jeudi", 4: "Vendredi"}

    fig, axes = plt.subplots(
        2,
        len(days),
        figsize=(12.6, 4.8),
        sharey="row",
        sharex="col",
        gridspec_kw={"height_ratios": [1, 1.25]},
    )
    for j, d in enumerate(days):
        sub = binned[binned.index.date == d]
        # top row: benign volume (context)
        ax = axes[0, j]
        ax.fill_between(sub.index, sub.get("BENIGN", pd.Series(0, index=sub.index)), color="#d9d8d3", lw=0)
        ax.plot(sub.index, sub.get("BENIGN", pd.Series(0, index=sub.index)), color=vs.INK_2, lw=1.0)
        ts = pd.Timestamp(d)
        ax.set_title(f"{jours_fr[ts.weekday()]} {ts.strftime('%d/%m')}", fontsize=9)
        ax.grid(axis="x", visible=False)

        # bottom row: attacks, log scale
        ax = axes[1, j]
        for f in order:
            if f in sub.columns and sub[f].sum() > 0:
                ax.plot(sub.index, sub[f].replace(0, np.nan), color=cmap[f], lw=1.6, label=f)
        ax.set_yscale("log")
        ax.set_ylim(1, 1e5)
        ax.set_xticks([pd.Timestamp(f"{d} 09:00"), pd.Timestamp(f"{d} 13:00"), pd.Timestamp(f"{d} 17:00")])
        ax.set_xticklabels(["09h", "13h", "17h"])
        ax.grid(axis="x", visible=False)

    axes[0, 0].set_ylabel("Trafic bénin\n(flux / 5 min)", fontsize=8)
    axes[1, 0].set_ylabel("Attaques\n(flux / 5 min, éch. log)", fontsize=8)
    handles, labels = [], []
    for ax in axes[1]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=len(labels))
    fig.suptitle(
        "Chaque famille d'attaques occupe une fenêtre temporelle distincte\n"
        "le lundi ne contient que du trafic bénin",
        x=0.006,
        y=1.06,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig02_chronologie.png")

    R["temporel"] = {
        "jours": [str(d) for d in days],
        "lundi_100pct_benin": bool(ct.loc[days[0], [c for c in ct.columns if c != "BENIGN"]].sum() == 0),
    }


# F. Feature statistics
def section_f(df, feat, exclure):
    print("\n[F] Statistiques des caractéristiques")
    keep = [c for c in feat if c not in exclure]
    X = df[keep].replace([np.inf, -np.inf], np.nan)

    d = pd.DataFrame(
        {
            "min": X.min(),
            "max": X.max(),
            "moyenne": X.mean(),
            "ecart_type": X.std(),
            "mediane": X.median(),
            "p99": X.quantile(0.99),
        }
    )
    d["dynamique_log10"] = np.log10(d["max"].abs().clip(lower=1) + 1).round(2)
    d["asymetrie"] = X.skew()
    dump_table(d.sort_values("asymetrie", ascending=False), "F1_stats_features.csv")

    R["features"] = {
        "n_retenues": len(keep),
        "dynamique_min_log10": float(d.dynamique_log10.min()),
        "dynamique_max_log10": float(d.dynamique_log10.max()),
        "n_asymetrie_sup_10": int((d.asymetrie.abs() > 10).sum()),
        "asymetrie_max": round(float(d.asymetrie.max()), 1),
        "top_asymetrie": d.asymetrie.sort_values(ascending=False).head(8).round(1).to_dict(),
    }
    print(f"  {len(keep)} caractéristiques retenues")
    print(f"  amplitude des échelles : 10^{d.dynamique_log10.min():.0f} à 10^{d.dynamique_log10.max():.0f}")
    print(f"  {int((d.asymetrie.abs() > 10).sum())} variables d'asymétrie |g1| > 10")
    return keep


# G. Redundancy and intrinsic dimension
def section_g(df, keep):
    print("\n[G] Redondance et dimension intrinsèque")
    idx = RNG.choice(len(df), size=min(300_000, len(df)), replace=False)
    Xs = df.iloc[idx][keep].replace([np.inf, -np.inf], np.nan).fillna(0)
    ys = (df.iloc[idx]["Label"] != "BENIGN").to_numpy()

    corr = Xs.corr().fillna(0)
    tri = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
    pairs = tri.stack().rename("r").reset_index().rename(columns={"level_0": "a", "level_1": "b"})
    strong = pairs[pairs.r.abs() > 0.95].sort_values("r", key=abs, ascending=False)
    dump_table(strong, "G1_paires_correlees.csv")
    print(f"  {len(strong)} paires de |r| > 0.95 ({len(pairs[pairs.r.abs() > 0.99])} paires de |r| > 0.99)")

    # Figure 5: correlation heatmap
    o = corr.abs().sum().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(corr.loc[o, o], cmap=vs.DIV, vmin=-1, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Coefficient de Pearson", fontsize=8)
    cb.outline.set_visible(False)
    ax.set_title(
        f"Forte redondance entre caractéristiques\n"
        f"{len(strong)} paires de |r| > 0.95 sur {len(keep)} variables"
    )
    save(fig, "fig05_correlation.png")

    # PCA
    Z = StandardScaler().fit_transform(Xs.to_numpy("float64"))
    Z = np.nan_to_num(Z)
    p = PCA(random_state=42).fit(Z)
    cum = np.cumsum(p.explained_variance_ratio_)
    k90, k95, k99 = [int(np.argmax(cum >= t) + 1) for t in (0.90, 0.95, 0.99)]
    R["dimension"] = {
        "paires_r_sup_095": int(len(strong)),
        "paires_r_sup_099": int(len(pairs[pairs.r.abs() > 0.99])),
        "composantes_90pct": k90,
        "composantes_95pct": k95,
        "composantes_99pct": k99,
        "variance_a_k32": round(float(cum[min(31, len(cum) - 1)]), 4),
    }
    print(
        f"  ACP : {k90} composantes pour 90 % de variance, {k95} pour 95 %, "
        f"{k99} pour 99 %  |  k=32 -> {100 * cum[31]:.1f} %"
    )

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(1, len(cum) + 1)
    ax.plot(x, 100 * cum, color=vs.BLUE)
    for k, lab, off in [
        (k90, "90 % de variance", (10, -34)),
        (k95, "95 %", (12, -14)),
        (32, f"k = 32 ({100 * cum[31]:.1f} %)", (46, -74)),
    ]:
        ax.plot([k], [100 * cum[k - 1]], "o", color=vs.BLUE, ms=6, mec=vs.SURFACE, mew=2)
        ax.annotate(
            f"{lab}\n{k} composantes",
            (k, 100 * cum[k - 1]),
            textcoords="offset points",
            xytext=off,
            fontsize=8,
            color=vs.INK_2,
            arrowprops=dict(arrowstyle="-", color=vs.GRID, lw=0.8, shrinkA=0, shrinkB=4),
        )
    ax.set_xlabel("Nombre de composantes principales")
    ax.set_ylabel("Variance cumulée expliquée (%)")
    ax.set_ylim(0, 103)
    ax.set_title("La dimension intrinsèque est très inférieure au nombre de variables")
    save(fig, "fig06_acp_variance.png")

    # Figure 7: 2D projection
    proj = p.transform(Z)[:, :2]
    s = RNG.choice(len(proj), size=min(40_000, len(proj)), replace=False)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    for m, lab, c in [(~ys[s], "BENIGN", vs.CAT[0]), (ys[s], "Attaque", vs.CAT[3])]:
        ax.scatter(proj[s][m, 0], proj[s][m, 1], s=3, alpha=0.25, lw=0, color=c, label=lab)
    lo, hi = np.percentile(proj[s], [0.5, 99.5], axis=0)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel(f"CP1 ({100 * p.explained_variance_ratio_[0]:.1f} %)")
    ax.set_ylabel(f"CP2 ({100 * p.explained_variance_ratio_[1]:.1f} %)")
    leg = ax.legend(loc="upper right", markerscale=4)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ax.set_title(
        "Recouvrement partiel des classes en projection linéaire\n"
        "motivation d'une réduction non linéaire (Auto-Encodeur)"
    )
    save(fig, "fig07_acp_projection.png")

    return Xs, ys


# H. Per-feature separability
def section_h(Xs, ys, mi):
    print("\n[H] Séparabilité bénin / attaque")
    # Greedy selection: walk down the mutual-information ranking and skip any feature
    # too correlated (|r| > 0.95) with a feature already selected, so that the same
    # distribution is not shown six times.
    ranked = [c for c in mi[mi.type == "Caractéristique"].index if c in Xs.columns]
    top = []
    for c in ranked:
        if len(top) == 6:
            break
        if all(abs(Xs[c].corr(Xs[t])) <= 0.95 for t in top):
            top.append(c)

    ks = {}
    for c in top:
        a = Xs.loc[~ys, c].to_numpy()
        b = Xs.loc[ys, c].to_numpy()
        ks[c] = round(float(sps.ks_2samp(a[:20000], b[:20000]).statistic), 3)
    R["ks_top_features"] = ks
    print(f"  statistique de Kolmogorov-Smirnov : {ks}")

    # Features are highly skewed (|g1| up to 800): without a log1p scale the whole mass
    # falls into the first bin.
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8))
    for ax, c in zip(axes.ravel(), top):
        a = np.log1p(Xs.loc[~ys, c].clip(lower=0))
        b = np.log1p(Xs.loc[ys, c].clip(lower=0))
        hi = float(np.percentile(np.concatenate([a, b]), 99.9)) or 1.0
        bins = np.linspace(0, hi, 70)
        ax.hist(a, bins=bins, color=vs.CAT[0], alpha=0.8, density=True, label="BENIGN", lw=0)
        ax.hist(b, bins=bins, color=vs.CAT[3], alpha=0.65, density=True, label="Attaque", lw=0)
        ax.set_title(f"{c}   KS = {ks[c]}", fontsize=8.5, fontweight="normal")
        ax.set_xlabel("log(1 + x)", fontsize=7.5)
        ax.set_yticks([])
        ax.tick_params(labelsize=7.5)
    axes[0, 0].legend(loc="upper right")
    fig.suptitle(
        "Les attaques forment des modes discrets, mais une part notable "
        "recouvre le trafic bénin\n6 caractéristiques les plus "
        "informatives et mutuellement décorrélées, échelle log(1+x)",
        x=0.006,
        y=1.05,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "fig08_distributions_classes.png")


# I. Cleaning and split plan
def section_i(df, feat, constantes, quasi, dupes):
    print("\n[I] Plan de nettoyage et séparation temporelle proposée")
    a_supprimer = {
        "identifiants": ["Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp"],
        "constantes": constantes,
        "dupliquees": sorted({b for _, b in dupes} | {b for _, b in R["colonnes_dupliquees_constantes"]}),
    }
    drop = set(sum(a_supprimer.values(), []))
    retenues = [c for c in feat if c not in drop]
    R["nettoyage"] = {
        "a_supprimer": a_supprimer,
        "n_supprimees_dans_features": len([c for c in feat if c in drop]),
        "n_features_comportementales": len(retenues),
        "quasi_constantes_conservees": quasi,
        "variante_avec_protocol": len(retenues) + 1,
        "variante_avec_protocol_et_port_dst": len(retenues) + 2,
        "features_finales": retenues,
    }
    print(f"  {len(retenues)} caractéristiques comportementales retenues")
    print(f"    + Protocol                      -> {len(retenues) + 1}")
    print(f"    + Protocol et Destination Port  -> {len(retenues) + 2}")

    # Temporal split: Monday + Tuesday morning -> benign train/val, rest -> test
    days = df["Timestamp"].dt.date
    y_att = df["Label"] != "BENIGN"
    cut_train = pd.Timestamp("2017-07-04 08:00").date()
    m_train = days < cut_train  # whole Monday (100 % benign)
    m_rest = ~m_train

    n_ben_lundi = int((m_train & ~y_att).sum())
    plan = {
        "train_val_source": "Lundi 03/07 (bénin uniquement)",
        "n_benin_lundi": n_ben_lundi,
        "train_80pct": int(0.8 * n_ben_lundi),
        "val_20pct": n_ben_lundi - int(0.8 * n_ben_lundi),
        "test_source": "Mardi 04/07 -> Vendredi 07/07",
        "test_total": int(m_rest.sum()),
        "test_benin": int((m_rest & ~y_att).sum()),
        "test_attaques": int((m_rest & y_att).sum()),
    }
    plan["test_pct_attaques"] = round(100 * plan["test_attaques"] / plan["test_total"], 2)
    R["plan_separation"] = plan
    for k, v in plan.items():
        print(f"    {k:<22} {v}")


def main():
    print(f"Chargement de {PARQUET} ...")
    df = pd.read_parquet(PARQUET)
    print(f"  {len(df):,} lignes x {df.shape[1]} colonnes ({df.memory_usage(deep=True).sum() / 1e6:.0f} Mo)")

    feat = section_a(df)
    ct = section_b(df)
    q, constantes, quasi = section_c(df, feat)
    mi = section_d(df, feat)
    section_e(df, ct)
    keep = section_f(df, feat, set(constantes) | {b for _, b in R["colonnes_dupliquees"]})
    Xs, ys = section_g(df, keep)
    section_h(Xs, ys, mi)
    section_i(df, feat, constantes, quasi, R["colonnes_dupliquees"])

    with open(os.path.join(OUT, "eda_results.json"), "w") as f:
        json.dump(R, f, indent=2, ensure_ascii=False, default=str)
    print("\nRésultats consolidés -> reports/eda/eda_results.json")


if __name__ == "__main__":
    main()
