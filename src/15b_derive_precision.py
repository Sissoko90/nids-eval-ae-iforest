"""Complements to 15_derive.py.

--ratios      full-precision day / Monday ratios, per seed, from the saved scores (mean,
              median, trimmed mean, 99 % quantile);
--fenetres    error and false positive rate inside and outside attack windows;
--saturation  share of inputs at the [0, 1] bounds and of saturated sigmoid outputs
              (retrained AE, 5 seeds).

Output: reports/experiences/p4_precision.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

OUT = os.path.join(C.REPORT_DIR, "p4_precision.json")


def s6(vals):
    a = np.asarray(vals, float)

    def f(v):
        return float(f"{v:.6g}")

    return {
        "moy": f(a.mean()),
        "std": f(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "min": f(a.min()),
        "max": f(a.max()),
        "valeurs": [f(v) for v in a],
    }


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def ratios():
    _, _, cfg = import_module("12_ablation_fuite").final_config()
    # allow_pickle: file produced locally by 11_*.py, never an external source.
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{cfg}_test_meta.npz"), allow_pickle=True)
    y = meta["y"]
    days = pd.to_datetime(meta["ts"]).date.astype(str)
    D = sorted(set(days))
    ben = y == 0
    rows = {k: [] for k in ["lundi"] + D}
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{cfg}_s{seed}.npz"))
        va, te = z["AE reconstruction|va"], z["AE reconstruction|te"]
        thr = np.quantile(va, 1 - C.ALPHA)
        for k in rows:
            e = va if k == "lundi" else te[(days == k) & ben]
            top = e >= np.quantile(e, 0.99)
            rows[k].append(
                {
                    "moyenne": e.mean(),
                    "mediane": np.median(e),
                    "moyenne_tronquee_99": e[~top].mean(),
                    "q99": np.quantile(e, 0.99),
                    "fpr_alpha1": (e >= thr).mean(),
                }
            )
    R = {"configuration_finale": cfg, "par_jour": {}, "rapports": {}}
    for k, v in rows.items():
        R["par_jour"][k] = {m: s6([r[m] for r in v]) for m in v[0]}
    for k in D:
        R["rapports"][f"{k}/lundi"] = {
            m: s6([a[m] / b[m] for a, b in zip(rows[k], rows["lundi"])])
            for m in ["moyenne", "mediane", "moyenne_tronquee_99", "q99"]
        }
    R["rapports"][f"{D[-1]}/{D[0]}"] = {
        m: s6([a[m] / b[m] for a, b in zip(rows[D[-1]], rows[D[0]])])
        for m in ["moyenne", "mediane", "moyenne_tronquee_99", "q99"]
    }
    out = load()
    out["ratios"] = R
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)
    C.log("ratios écrits")


def fenetres():
    """--fenetres: 10 seeds, 4 detectors. The attack window of a day is the union, over the
    day's attack labels, of [first flow, last flow]. For benign flows inside and outside
    the windows: actual false positive rate at Monday's alpha threshold and, for the AE,
    mean error relative to Monday. (NAT share: see 15_derive.py, part E, seed 42.)
    """
    _, _, cfg = import_module("12_ablation_fuite").final_config()
    # allow_pickle: file produced locally by 11_*.py, never an external source.
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{cfg}_test_meta.npz"), allow_pickle=True)
    y, lab, ts = meta["y"], meta["lab"].astype(str), meta["ts"]
    days = pd.to_datetime(ts).date.astype(str)
    D = sorted(set(days))
    ben = y == 0
    win = np.zeros(len(y), bool)
    for d in D:
        md = days == d
        for l in set(lab[md & ~ben]):
            tl = ts[md & (lab == l)]
            win |= md & (ts >= tl.min()) & (ts <= tl.max())
    meths = ["IF origine", "IF ACP(32)", "IF latent AE(32)", "AE reconstruction"]
    rows = {d: [] for d in D}
    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{cfg}_s{seed}.npz"))
        ref = z["AE reconstruction|va"].mean()
        for d in D:
            r = {}
            for m in meths:
                thr = np.quantile(z[f"{m}|va"], 1 - C.ALPHA)
                te = z[f"{m}|te"]
                for nom, sel in (("dans", (days == d) & ben & win), ("hors", (days == d) & ben & ~win)):
                    r[f"fpr_{nom}|{m}"] = (te[sel] >= thr).mean() if sel.any() else np.nan
            e = z["AE reconstruction|te"]
            for nom, sel in (("dans", (days == d) & ben & win), ("hors", (days == d) & ben & ~win)):
                r[f"rapport_erreur_{nom}_vs_lundi"] = e[sel].mean() / ref if sel.any() else np.nan
            rows[d].append(r)
    R = {
        d: {
            "part_benin_dans_fenetres": float(win[(days == d) & ben].mean()),
            **{k: s6([r[k] for r in v]) for k in v[0]},
        }
        for d, v in rows.items()
    }
    out = load()
    out["fenetres"] = R
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)
    C.log("fenêtres écrites")


def saturation():
    _, drop, cfg = import_module("12_ablation_fuite").final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=drop)
    del df
    S = {}
    for seed in C.SEEDS[:5]:
        s = C.split(mat, seed=seed)
        days = pd.to_datetime(s["tste"]).date.astype(str)
        ae, _, _ = C.train_ae(s["Xtr"], s["Xva"], seed)
        sets = {"lundi_validation": s["Xva"]}
        for d in sorted(set(days)):
            sets[d] = s["Xte"][(days == d) & (s["yte"] == 0)]
        for k, X in sets.items():
            res_b, res_i, n_b, sat = 0.0, 0.0, 0, 0
            for i in range(0, len(X), 8192):
                x = X[i : i + 8192]
                p = C.predict(ae, x)
                r = (x - p) ** 2
                b = (x <= 0.0) | (x >= 1.0)
                res_b += float(r[b].sum())
                res_i += float(r[~b].sum())
                n_b += int(b.sum())
                sat += int(((p < 1e-3) | (p > 1 - 1e-3)).sum())
            n = X.size
            S.setdefault(k, []).append(
                {
                    "part_cases_aux_bornes": n_b / n,
                    "erreur_moy_cases_bornes": res_b / max(n_b, 1),
                    "erreur_moy_cases_interieures": res_i / max(n - n_b, 1),
                    "part_erreur_cases_bornes": res_b / (res_b + res_i),
                    "part_sorties_saturees": sat / n,
                }
            )
        C.log(f"saturation graine {seed}")
    out = load()
    out["saturation"] = {k: {m: s6([r[m] for r in v]) for m in v[0]} for k, v in S.items()}
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)
    C.log("saturation écrite")


if __name__ == "__main__":
    if "--ratios" in sys.argv:
        ratios()
    if "--fenetres" in sys.argv:
        fenetres()
    if "--saturation" in sys.argv:
        saturation()
