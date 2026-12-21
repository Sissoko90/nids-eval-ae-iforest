"""Exact duplicates per attack family.

Same preparation as the reference protocol, without deduplication: share of flows that exactly
copy an earlier flow, per label and per family, and identical feature vectors carrying opposite
labels.

Output: reports/experiences/p8_doublons.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402


def main():
    _, final_drop, _ = import_module("12_ablation_fuite").final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop, dedup=False)
    del df
    keys = pd.util.hash_pandas_object(pd.DataFrame(mat["X"]), index=False).to_numpy()
    lab = mat["lab"]
    fam = np.array([C.FAMILY.get(l, "Bénin" if l == "BENIGN" else l) for l in lab])
    dup = pd.Series(keys).duplicated(keep="first").to_numpy()

    t = pd.DataFrame({"famille": fam, "label": lab, "dup": dup, "key": keys})
    par_fam = t.groupby("famille").agg(flux=("dup", "size"), doublons=("dup", "sum"))
    par_fam["part_doublons"] = (par_fam["doublons"] / par_fam["flux"]).round(4)
    par_lab = t.groupby("label").agg(flux=("dup", "size"), doublons=("dup", "sum"))
    par_lab["part_doublons"] = (par_lab["doublons"] / par_lab["flux"]).round(4)

    # identical vectors, different binary labels
    yb = (lab != "BENIGN").astype(np.int8)
    g = pd.DataFrame({"key": keys, "y": yb}).groupby("key")["y"].agg(["min", "max", "size"])
    conflits = g[g["min"] != g["max"]]
    n_conflit_flux = int(conflits["size"].sum())
    gl = t.groupby("key")["label"].nunique()
    n_conflit_fin = int(t["key"].isin(gl[gl > 1].index).sum())

    tot = len(t)
    prev_avant = float(yb.mean())
    prev_apres = float(yb[~dup].mean())

    def propre(records):
        return [
            {
                k: (
                    int(v)
                    if isinstance(v, (np.integer, np.bool_))
                    else float(v)
                    if isinstance(v, np.floating)
                    else v
                )
                for k, v in r.items()
            }
            for r in records
        ]

    R = {
        "flux_avant": tot,
        "doublons": int(dup.sum()),
        "part_doublons": round(float(dup.mean()), 4),
        "prevalence_avant": round(prev_avant, 4),
        "prevalence_apres": round(prev_apres, 4),
        "vecteurs_en_conflit_binaire": {"vecteurs": int(len(conflits)), "flux": n_conflit_flux},
        "flux_en_conflit_etiquette_fine": n_conflit_fin,
        "par_famille": propre(
            par_fam.sort_values("doublons", ascending=False).reset_index().to_dict("records")
        ),
        "par_etiquette": propre(
            par_lab.sort_values("doublons", ascending=False).reset_index().to_dict("records")
        ),
    }
    json.dump(R, open(os.path.join(C.REPORT_DIR, "p8_doublons.json"), "w"), indent=2, ensure_ascii=False)
    C.log(
        f"doublons {R['doublons']} ({R['part_doublons']:.1%}) ; "
        f"prévalence {prev_avant:.3f} → {prev_apres:.3f}"
    )
    C.log("\n" + par_fam.sort_values("doublons", ascending=False).to_string())
    C.log(f"conflits binaires : {R['vecteurs_en_conflit_binaire']} ; étiquette fine : {n_conflit_fin}")


if __name__ == "__main__":
    main()
