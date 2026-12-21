"""Fate of each of the 87 columns of the raw files.

Reproduces, column by column, steps 1 to 3 of common.build_matrix (invalid flows, constant
columns, duplicated columns) and checks that the resulting number of input features matches
p1_identifiants.json.

Outputs: reports/experiences/p1_colonnes.csv, reports/experiences/p1_colonnes.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

RAISON_ID = {
    "Flow ID": "identifiant de flux (concaténation IP/ports/protocole) : propre à la capture",
    "Source IP": "adresse propre au banc d'essai (IM la plus élevée avec l'étiquette)",
    "Destination IP": "adresse propre au banc d'essai",
    "Source Port": "port éphémère choisi par le système, sans signification de service",
    "Timestamp": "date du flux : encode le calendrier des attaques (sert à la séparation temporelle)",
}
META_RAISON = "métadonnée de la chaîne (étiquette, fichier source, jour), pas une variable d'entrée"


def main():
    p1 = json.load(open(os.path.join(C.REPORT_DIR, "p1_identifiants.json")))
    dec = p1["decision"]
    pf = pq.ParquetFile(C.PARQUET)
    names = pf.schema_arrow.names
    col = lambda c: pf.read(columns=[c]).column(0).to_pandas()  # noqa: E731

    base = C.ID_SERVICE + [c for c in names if c not in C.ID_ALL + C.META]
    bad = np.zeros(pf.metadata.num_rows, bool)
    for c in base:
        v = col(c).to_numpy("float64")
        bad |= ~np.isfinite(v)
    bad |= col("Flow Duration").to_numpy() < 0
    ok = ~bad

    constantes, dup_de, seen = [], {}, {}
    for c in base:
        v = col(c).to_numpy()[ok]
        if pd.Series(v).nunique() <= 1:
            constantes.append(c)
            continue
        key = hash(np.ascontiguousarray(v).tobytes())
        if key in seen:
            dup_de[c] = seen[key]
        else:
            seen[key] = c

    mi = pd.read_csv(
        os.path.join(C.BASE_DIR, "reports", "eda", "tables", "D1_information_mutuelle.csv"), index_col=0
    )["mi"]
    rang = mi.rank(ascending=False).astype(int)

    rows = []
    for c in names:
        r = {
            "colonne": c,
            "im_etiquette": round(float(mi[c]), 4) if c in mi else None,
            "rang_im": int(rang[c]) if c in rang else None,
        }
        if c in C.META:
            r.update(supprimee="oui", categorie="métadonnée", raison=META_RAISON)
        elif c in C.ID_ALWAYS:
            r.update(supprimee="oui", categorie="identifiant", raison=RAISON_ID[c])
        elif c in C.ID_SERVICE:
            r.update(
                supprimee="non",
                categorie="service",
                raison="conservée : son retrait ne modifie le PR-AUC d'aucune méthode "
                "d'au moins 0,02 avec p_Holm < 0,05 (ablation 10 graines, "
                "p1_identifiants.json)",
            )
            assert not dec[c]["supprimer"], c
        elif c in constantes:
            r.update(supprimee="oui", categorie="constante", raison="valeur unique sur les flux valides")
        elif c in dup_de:
            r.update(
                supprimee="oui", categorie="dupliquée", raison=f"strictement identique à « {dup_de[c]} »"
            )
        else:
            r.update(
                supprimee="non",
                categorie="comportementale",
                raison="variable de flux calculée par CICFlowMeter",
            )
        rows.append(r)
    for c in C.SENTINEL_COLS:
        rows.append(
            {
                "colonne": f"{c}_dispo",
                "im_etiquette": None,
                "rang_im": None,
                "supprimee": "non",
                "categorie": "ajoutée",
                "raison": f"indicateur (0/1) de la sentinelle −1 de « {c} »",
            }
        )

    entree = [r["colonne"] for r in rows if r["supprimee"] == "non"]
    attendu = p1["configs"]["base"]["n_variables_entree"]
    assert len(entree) == attendu, (len(entree), attendu)
    assert set(entree) == set(p1["configs"]["base"]["variables"])

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(C.REPORT_DIR, "p1_colonnes.csv"), index=False)
    resume = {
        "colonnes_brutes": len(names),
        "flux_invalides": int(bad.sum()),
        "par_categorie": out.groupby(["categorie", "supprimee"])
        .size()
        .reset_index()
        .rename(columns={0: "n"})
        .to_dict("records"),
        "n_variables_entree": len(entree),
        "variables_entree": entree,
        "dupliquees": dup_de,
        "constantes": constantes,
    }
    json.dump(resume, open(os.path.join(C.REPORT_DIR, "p1_colonnes.json"), "w"), indent=2, ensure_ascii=False)
    C.log(f"{len(names)} colonnes brutes -> {len(entree)} variables d'entrée (contrôle OK)")
    print(out.groupby(["categorie", "supprimee"]).size())


if __name__ == "__main__":
    main()
