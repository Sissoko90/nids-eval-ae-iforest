"""Reference protocol on the corrected version of CICIDS2017.

Re-extracted and relabelled version by Engelen et al. (WTMC 2021) and Liu et al. (CNS 2022).
Columns are renamed to the original naming so that the same preparation is reused. The false
positive rate inside and outside attack windows is measured per day, here and on the original
data.

"Attempted" flows (attacks launched without effect) are relabelled benign by default, as
recommended by the authors; --attempted exclure removes them instead.

Usage: python src/24_cicids2017_corrige.py [--attempted exclure]
Outputs: reports/experiences/p12_corrige[_sans_attempted].json,
         data/scores/p12_corrige[_sans_attempted]_s<seed>.npz
"""

import json
import os
import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

M12 = import_module("12_ablation_fuite")
METHODS = M12.METHODS
DIR = os.path.join(C.BASE_DIR, "data", "cicids2017_corrige")
JOURS = ["monday", "tuesday", "wednesday", "thursday", "friday"]
RENOMMER = {
    "Src IP": "Source IP",
    "Dst IP": "Destination IP",
    "Src Port": "Source Port",
    "Dst Port": "Destination Port",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
}
FAMILLE = {
    "Portscan": "PortScan",
    "Infiltration - Portscan": "Infiltration (balayage)",
    "Botnet": "Bot",
    "DoS Slowloris": "DoS",
    "Web Attack - SQL Injection": "Attaque Web",
    **C.FAMILY,
}
KEYS = ["pr_auc", "pr_auc_norm", "rappel_fpr_1", "rappel_fpr_01", "roc_auc", "fpr", "tpr", "prevalence"]
ATTEMPTED = (
    "exclure"
    if "--attempted" in sys.argv and sys.argv[sys.argv.index("--attempted") + 1] == "exclure"
    else "benin"
)
SUFFIXE = "_sans_attempted" if ATTEMPTED == "exclure" else ""
OUT = os.path.join(C.REPORT_DIR, f"p12_corrige{SUFFIXE}.json")


def charger():
    parts = []
    for j in JOURS:
        df = pd.read_csv(os.path.join(DIR, f"{j}.csv"))
        df["source_file"] = j
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    attempted = df["Attempted Category"] != -1
    if ATTEMPTED == "exclure":
        df = df.loc[~attempted].reset_index(drop=True)
    else:
        df.loc[attempted, "Label"] = "BENIGN"
    df = df.drop(columns=["id", "Attempted Category"]).rename(columns=RENOMMER)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df["day"] = df["Timestamp"].dt.date
    df["famille"] = df["Label"].map(lambda l: FAMILLE.get(l, l))
    return df, int(attempted.sum())


def fenetres(ts, lab, y, jour, d):
    """Flows of day d between the first and the last flow of one of that day's attacks."""
    md = jour == d
    win = np.zeros(len(ts), bool)
    for l in set(lab[md & (y == 1)]):
        tl = ts[md & (lab == l)]
        win |= md & (ts >= tl.min()) & (ts <= tl.max())
    return md, win


def par_jour(va, te, y, lab, ts):
    thr = float(np.quantile(va, 0.99))
    jour = pd.DatetimeIndex(ts).date
    out = {}
    for n, d in C.DAYS.items():
        md, win = fenetres(ts, lab, y, jour, d)
        b = md & (y == 0)
        prev = float(y[md].mean())
        ap = float(average_precision_score(y[md], te[md])) if y[md].any() else float("nan")
        out[n] = {
            "prevalence": prev,
            "pr_auc": ap,
            "pr_auc_norm": C.ap_norm(ap, prev),
            "tfp": float((te[b] >= thr).mean()),
            "tfp_dans_fenetres": float((te[b & win] >= thr).mean()) if (b & win).any() else float("nan"),
            "tfp_hors_fenetres": float((te[b & ~win] >= thr).mean()) if (b & ~win).any() else float("nan"),
            "part_benin_dans_fenetres": float(win[b].mean()),
        }
    return out


def agg_jours(rows):
    return {
        m: {n: {k: C.summarize([r[m][n][k] for r in rows]) for k in rows[0][m][n]} for n in C.DAYS}
        for m in rows[0]
    }


def main():
    t0 = time.time()
    df, n_att = charger()
    _, final_drop, final_cfg = M12.final_config()
    mat = C.build_matrix(df, drop=final_drop)
    familles = df["famille"].value_counts().to_dict()
    del df
    R = {
        "source": "CICIDS2017_improved.zip (Engelen et al. / Liu et al.)",
        "flux_attempted": ATTEMPTED,
        "flux_attempted_reclasses_benins": n_att,
        "info": mat["info"],
        "familles_avant_dedup": {k: int(v) for k, v in familles.items()},
    }
    C.log(
        f"chargé en {time.time() - t0:.0f} s : {mat['info']['n_flux']} flux, "
        f"{mat['info']['n_variables_entree']} variables"
    )

    rows, jours = [], []
    for seed in C.SEEDS:
        t1 = time.time()
        s = C.split(mat, seed=seed)
        f = os.path.join(C.SCORE_DIR, f"p12_corrige{SUFFIXE}_s{seed}.npz")
        if os.path.exists(f):
            z = np.load(f)
            sc = {m: (z[f"{m}|va"], z[f"{m}|te"]) for m in METHODS}
        else:
            sc = M12.scores_one(s, seed)
            np.savez(f, **{f"{m}|{k}": v for m, (va, te) in sc.items() for k, v in (("va", va), ("te", te))})
        y, lab, ts = s["yte"], s["labte"], s["tste"]
        rows.append({m: C.metrics_ext(va, te, y) for m, (va, te) in sc.items()})
        jours.append({m: par_jour(va, te, y, lab, ts) for m, (va, te) in sc.items()})
        if seed == C.SEEDS[0]:
            R["effectifs"] = {
                "train": int(len(s["itr"])),
                "val": int(len(s["iva"])),
                "test": int(len(y)),
                "prevalence_test": round(float(y.mean()), 4),
            }
        C.log(
            f"graine {seed}: "
            + "  ".join(f"{m[:10]}={rows[-1][m]['pr_auc']:.3f}" for m in METHODS)
            + f"  TFP AE={rows[-1]['AE reconstruction']['fpr']:.3f} ({time.time() - t1:.0f} s)"
        )
        R["resultats"] = C.summarize_rows(rows, METHODS, KEYS)
        R["par_jour"] = agg_jours(jours)
        json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False)

    if ATTEMPTED == "exclure":
        C.log("terminé")
        return
    # same daily measures on the original data (scores of the paper)
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    jours0 = []
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        jours0.append(
            {m: par_jour(z[f"{m}|va"], z[f"{m}|te"], meta["y"], meta["lab"], meta["ts"]) for m in METHODS}
        )
    R["par_jour_origine"] = agg_jours(jours0)
    json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
