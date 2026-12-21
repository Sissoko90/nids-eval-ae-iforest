"""Alerts grouped into incidents.

IP addresses are not input features: they are only used, after detection, to group alerts. An
incident gathers the flows of a (source IP, destination IP) pair within a 10-minute window
(variants: 5 minutes, destination only). An incident is alerted if it contains a flow above the
threshold, and malicious if it contains an attack flow. Measures: alerted incidents per day,
incident-level precision and recall.

Output: reports/experiences/p13_soc.json
"""

import json
import os
import sys
from importlib import import_module

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

M12 = import_module("12_ablation_fuite")
DETECTEURS = ["AE reconstruction", "IF ACP(32)"]
VARIANTES = {
    "paire_10min": (["src", "dst"], "10min"),
    "paire_5min": (["src", "dst"], "5min"),
    "destination_10min": (["dst"], "10min"),
}
OUT = os.path.join(C.REPORT_DIR, "p13_soc.json")


def main():
    _, final_drop, final_cfg = M12.final_config()
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    s = C.split(mat, seed=C.SEEDS[0])
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    y = meta["y"]
    assert np.array_equal(s["yte"], y)
    ts = pd.to_datetime(meta["ts"])
    base = pd.DataFrame(
        {"src": mat["src_ip"][s["ite"]], "dst": mat["dst_ip"][s["ite"]], "jour": ts.date, "y": y}
    )
    fen = {f: ts.floor(f) for f in ("10min", "5min")}
    noms = {d: n for n, d in C.DAYS.items()}
    R = {
        "definition": "incident = flux de même clé dans une même fenêtre ; alerté si ≥ 1 flux au-dessus "
        "du seuil α = 1 % ; malveillant si ≥ 1 flux d'attaque",
        "flux_test_par_jour": {noms[d]: int(n) for d, n in base["jour"].value_counts().items()},
        "resultats": {},
    }
    for det in DETECTEURS:
        rows = []
        for seed in C.SEEDS:
            z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
            thr = float(np.quantile(z[f"{det}|va"], 0.99))
            alerte = z[f"{det}|te"] >= thr
            r = {}
            for v, (cles, f) in VARIANTES.items():
                t = base.assign(alerte=alerte, fen=fen[f])
                g = (
                    t.groupby(["jour", "fen", *cles], sort=False)
                    .agg(alerte=("alerte", "max"), mal=("y", "max"))
                    .reset_index()
                )
                par_j = {}
                for d, gd in g.groupby("jour"):
                    al, mal = gd["alerte"].astype(bool), gd["mal"].astype(bool)
                    vp = int((al & mal).sum())
                    par_j[noms[d]] = {
                        "groupes": int(len(gd)),
                        "groupes_alertes": int(al.sum()),
                        "groupes_malveillants": int(mal.sum()),
                        "vrais_positifs": vp,
                        "precision_incident": vp / int(al.sum()) if al.any() else 0.0,
                        "rappel_incident": vp / int(mal.sum()) if mal.any() else float("nan"),
                    }
                tot = {
                    k: sum(p[k] for p in par_j.values())
                    for k in ("groupes", "groupes_alertes", "groupes_malveillants", "vrais_positifs")
                }
                tot["precision_incident"] = tot["vrais_positifs"] / tot["groupes_alertes"]
                tot["rappel_incident"] = tot["vrais_positifs"] / tot["groupes_malveillants"]
                tot["groupes_alertes_par_jour"] = tot["groupes_alertes"] / len(par_j)
                r[v] = {"semaine": tot, "par_jour": par_j}
            r["flux_alertes_par_jour"] = float(alerte.sum() / 4)
            rows.append(r)
            w = r["paire_10min"]["semaine"]
            C.log(
                f"{det} graine {seed}: flux alertés/jour {r['flux_alertes_par_jour']:.0f} ; incidents "
                f"(paire, 10 min)/jour {w['groupes_alertes_par_jour']:.0f}, précision "
                f"{w['precision_incident']:.3f}, rappel {w['rappel_incident']:.3f}"
            )
        out = {"flux_alertes_par_jour": C.summarize([r["flux_alertes_par_jour"] for r in rows])}
        for v in VARIANTES:
            out[v] = {
                "semaine": {
                    k: C.summarize([r[v]["semaine"][k] for r in rows]) for k in rows[0][v]["semaine"]
                },
                "par_jour": {
                    j: {
                        k: C.summarize([r[v]["par_jour"][j][k] for r in rows])
                        for k in rows[0][v]["par_jour"][j]
                    }
                    for j in rows[0][v]["par_jour"]
                },
            }
        R["resultats"][det] = out
        json.dump(R, open(OUT, "w"), indent=2, ensure_ascii=False)
    C.log("terminé")


if __name__ == "__main__":
    main()
