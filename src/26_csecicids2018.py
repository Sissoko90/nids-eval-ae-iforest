"""Second dataset: CSE-CIC-IDS2018, corrected version (Liu et al., CNS 2022).

No day is fully benign. By default, training and validation use flows of the first day that
precede its first attack (a sample of at most 500,000). With --apprentissage multi, they use
benign flows drawn from all days instead (labels select the benign flows: an upper bound that
measures the effect of a less varied training set). The test set, identical in both cases and
too large for memory, is a sample stratified by day and label (about 2 million benign flows, at
most 50,000 flows per attack and per day); every metric is weighted by the inverse sampling
rate, which restores the true prevalence. No deduplication (incompatible with weighting). The
archive is read without being unzipped.

Usage: python src/26_csecicids2018.py [--apprentissage multi]
Outputs: reports/experiences/p14_cse2018.json, reports/experiences/p15_cse2018_multi.json
"""

import json
import os
import sys
import time
import zipfile
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

M12 = import_module("12_ablation_fuite")
METHODS = M12.METHODS
ZIP = os.path.join(C.BASE_DIR, "data", "csecicids2018_corrige", "CSECICIDS2018_improved.zip")
MULTI = "--apprentissage" in sys.argv and sys.argv[sys.argv.index("--apprentissage") + 1] == "multi"
OUT = os.path.join(C.REPORT_DIR, "p15_cse2018_multi.json" if MULTI else "p14_cse2018.json")
RENOMMER = {
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Src Port": "Source Port",
    "Dst Port": "Destination Port",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
}
N_TEST_BENIN = 2_000_000  # benign flows sampled in the test set (all days)
MAX_ATTAQUE = 50_000  # per (day, label)
MAX_APP = 500_000  # training + validation
N_APP_GARDE = 600_000  # flows before the first attack kept (sample)
CHUNK = 500_000


def fichiers(z):
    return sorted(n for n in z.namelist() if n.lower().endswith(".csv"))


def lire(z, nom, usecols=None):
    with z.open(nom) as f:
        yield from pd.read_csv(f, chunksize=CHUNK, usecols=usecols, low_memory=False)


def reclasser(df):
    att = df["Attempted Category"] != -1
    df.loc[att, "Label"] = "BENIGN"
    return df, int(att.sum())


def main():
    t0 = time.time()
    z = zipfile.ZipFile(ZIP)
    noms = fichiers(z)
    C.log(f"{len(noms)} fichiers : {noms}")

    # pass 1: counts
    comptes, debut, ts_j1 = {}, {}, []
    for nom in noms:
        for ch in lire(z, nom, usecols=["Timestamp", "Label", "Attempted Category"]):
            ch, _ = reclasser(ch)
            ts = pd.to_datetime(ch["Timestamp"], format="mixed")
            jour = ts.dt.date
            for (d, l), n in ch.groupby([jour, ch["Label"]]).size().items():
                comptes[(d, l)] = comptes.get((d, l), 0) + int(n)
            ts_j1.append(ts[jour == min(jour)].to_numpy(dtype="datetime64[ns]"))
            att = (ch["Label"] != "BENIGN").to_numpy()
            if att.any():
                for d, t in ts[att].groupby(jour[att]).min().items():
                    debut[d] = min(debut.get(d, t), t)
        C.log(f"comptage {nom} ({time.time() - t0:.0f} s)")
    jours = sorted({d for d, _ in comptes})
    premier = jours[0]
    t_att = debut[premier]
    test_jours = jours[1:]
    n_benin_test = sum(n for (d, l), n in comptes.items() if l == "BENIGN" and d in test_jours)
    taux_b = min(1.0, N_TEST_BENIN / n_benin_test)
    tj = np.concatenate(ts_j1)
    n_app = int(((pd.DatetimeIndex(tj).date == premier) & (tj < np.datetime64(t_att))).sum())
    taux_app = min(1.0, N_APP_GARDE / max(n_app, 1))
    n_benin_total = sum(n for (d, l), n in comptes.items() if l == "BENIGN")
    taux_multi = min(1.0, N_APP_GARDE / n_benin_total)
    del ts_j1, tj
    taux = {
        (d, l): (taux_b if l == "BENIGN" else min(1.0, MAX_ATTAQUE / n))
        for (d, l), n in comptes.items()
        if d in test_jours
    }
    C.log(
        f"jours {jours} ; apprentissage : {premier} avant {t_att} ({n_app} flux, taux {taux_app:.3f}) ; "
        f"taux bénin test {taux_b:.4f}"
    )

    # pass 2: sample
    rng = np.random.default_rng(0)
    parts, n_att_total = [], 0
    for nom in noms:
        for ch in lire(z, nom):
            ch, n_att = reclasser(ch)
            n_att_total += n_att
            ch["Timestamp"] = pd.to_datetime(ch["Timestamp"], format="mixed")
            jour = ch["Timestamp"].dt.date
            u_app = rng.random(len(ch))
            r = np.array([taux.get((d, l), 0.0) for d, l in zip(jour, ch["Label"])])
            garde_test = rng.random(len(ch)) < r
            if MULTI:
                # benign flows of all days, outside the test sample (labels are used
                # to select benign flows: an upper bound, clean benign training)
                app = ((ch["Label"] == "BENIGN").to_numpy() & ~garde_test) & (u_app < taux_multi)
            else:
                app = ((jour == premier) & (ch["Timestamp"] < t_att)).to_numpy() & (u_app < taux_app)
            ch["poids"] = np.where(app, 1.0, np.where(garde_test, 1.0 / np.maximum(r, 1e-12), 0.0))
            ch["role"] = np.where(app, "app", np.where(garde_test, "test", ""))
            parts.append(ch[ch["role"] != ""])
        C.log(f"échantillon {nom} : {sum(len(p) for p in parts)} flux gardés ({time.time() - t0:.0f} s)")
    df = pd.concat(parts, ignore_index=True)
    del parts
    df = df.drop(columns=[c for c in ("id", "Attempted Category") if c in df.columns]).rename(
        columns=RENOMMER
    )

    # invalid flows removed here (same criteria as build_matrix) to keep weights aligned
    feat = [c for c in df.columns if c not in C.ID_ALL + C.META + ["poids", "role"]]
    X = df[feat]
    bad = X.isna().any(axis=1) | np.isinf(X.to_numpy("float32")).any(axis=1) | (df["Flow Duration"] < 0)
    df = df.loc[~bad.to_numpy()].reset_index(drop=True)
    df["source_file"] = ""
    df["day"] = df["Timestamp"].dt.date
    df["famille"] = df["Label"]
    poids, role = df.pop("poids").to_numpy(), df.pop("role").to_numpy()
    _, final_drop, _ = M12.final_config()
    mat = C.build_matrix(df, drop=final_drop, dedup=False)
    assert mat["info"]["flux_invalides"] == 0 and len(mat["y"]) == len(poids)
    del df
    y, ts = mat["y"], pd.DatetimeIndex(mat["ts"])
    i_app = np.flatnonzero(role == "app")
    assert y[i_app].sum() == 0
    i_te = np.flatnonzero(role == "test")
    w = poids[i_te]
    yt = y[i_te]
    jt = ts[i_te].date
    R = {
        "source": "CSECICIDS2018_improved.zip (Liu et al., CNS 2022)",
        "fichiers": noms,
        "apprentissage": "bénin de toutes les journées"
        if MULTI
        else "première journée avant la première attaque",
        "journee_apprentissage": str(premier),
        "debut_premiere_attaque": str(t_att),
        "journees_test": [str(d) for d in test_jours],
        "flux_attempted_reclasses_benins": n_att_total,
        "taux_benin_test": taux_b,
        "flux_avant_premiere_attaque": n_app,
        "taux_apprentissage": taux_app,
        "flux_invalides_retires": int(bad.sum()),
        "comptes_reels": {f"{d}|{l}": n for (d, l), n in sorted(comptes.items())},
        "n_app_disponibles": int(len(i_app)),
        "n_test_echantillon": int(len(i_te)),
        "prevalence_ponderee": float((w * yt).sum() / w.sum()),
        "info": mat["info"],
    }
    C.log(
        f"apprentissage disponible {len(i_app)} ; test {len(i_te)} ; "
        f"π pondérée {R['prevalence_ponderee']:.4f}"
    )

    Xs = mat["X"]
    rows, jours_rows = [], []
    for seed in C.SEEDS:
        t1 = time.time()
        idx = np.random.default_rng(seed).permutation(i_app)[:MAX_APP]
        n_va = int(round(C.VAL_FRACTION * len(idx)))
        iva, itr = idx[:n_va], idx[n_va:]
        lo = Xs[itr].min(axis=0)
        span = Xs[itr].max(axis=0) - lo
        span = np.where(span == 0, 1.0, span)

        def tf(i):
            return np.clip((Xs[i] - lo) / span, 0, 1).astype(np.float32)

        s = {"Xtr": tf(itr), "Xva": tf(iva), "Xte": tf(i_te)}
        sc = M12.scores_one(s, seed)
        del s
        r, pj = {}, {}
        b, a = yt == 0, yt == 1
        prev = R["prevalence_ponderee"]
        for m, (va, te) in sc.items():
            thr = float(np.quantile(va, 0.99))
            ap = float(average_precision_score(yt, te, sample_weight=w))
            thr1 = float(np.quantile(te[b], 0.99))
            thr01 = float(np.quantile(te[b], 0.999))
            r[m] = {
                "pr_auc": ap,
                "pr_auc_norm": C.ap_norm(ap, prev),
                "fpr": float((te[b] >= thr).mean()),
                "tpr": float((w[a] * (te[a] >= thr)).sum() / w[a].sum()),
                "rappel_fpr_1": float((w[a] * (te[a] > thr1)).sum() / w[a].sum()),
                "rappel_fpr_01": float((w[a] * (te[a] > thr01)).sum() / w[a].sum()),
            }
            pj[m] = {}
            for d in test_jours:
                md = jt == d
                if yt[md].any():
                    pdj = float((w[md] * yt[md]).sum() / w[md].sum())
                    apd = float(average_precision_score(yt[md], te[md], sample_weight=w[md]))
                else:
                    pdj, apd = 0.0, float("nan")
                pj[m][str(d)] = {
                    "prevalence": pdj,
                    "pr_auc": apd,
                    "tfp": float((te[md & b] >= thr).mean()) if (md & b).any() else float("nan"),
                }
        rows.append(r)
        jours_rows.append(pj)
        C.log(
            f"graine {seed}: "
            + "  ".join(f"{m[:10]}={r[m]['pr_auc']:.3f}" for m in METHODS)
            + f"  TFP AE={r['AE reconstruction']['fpr']:.3f} ({time.time() - t1:.0f} s)"
        )
        R["resultats"] = C.summarize_rows(rows, METHODS, list(rows[0][METHODS[0]]))
        R["par_jour"] = {
            m: {
                d: {k: C.summarize([j[m][d][k] for j in jours_rows]) for k in jours_rows[0][m][d]}
                for d in jours_rows[0][m]
            }
            for m in METHODS
        }
        json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False, default=str)
    C.log("terminé")


if __name__ == "__main__":
    main()
