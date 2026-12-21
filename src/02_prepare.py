"""Cleaning, temporal split and normalisation.

Steps, in order:
  1. drop flows with missing, infinite or negative-duration values;
  2. drop flow identifiers;
  3. drop constant and strictly duplicated columns;
  4. recode the -1 sentinels of the Init_Win_bytes features;
  5. apply log(1 + x) to volume, duration and rate features;
  6. exact deduplication, before any split;
  7. temporal split: Monday (benign only) for training and validation, Tuesday to Friday for
     testing;
  8. Min-Max scaling fitted on the training set only.

Outputs: data/processed/{train,val,test}.parquet, models/scaler.joblib,
         reports/prepare_report.json
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(BASE_DIR, "data", "interim", "flows.parquet")
OUT_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
for d in (OUT_DIR, MODEL_DIR, REPORT_DIR):
    os.makedirs(d, exist_ok=True)

SEED = 42
VAL_FRACTION = 0.20
TRAIN_DAY = pd.Timestamp("2017-07-03").date()  # Monday: 100 % benign

# Identifiers removed: Flow ID, Source IP, Destination IP, Source Port
# (+ Timestamp, kept in META: only used for the temporal split).
# Destination Port and Protocol are KEPT as input features: removing them does not
# change the PR-AUC of any method by at least 0.02 with p_Holm < 0.05
# (10-seed ablation, src/11_ablation_identifiants.py -> p1_identifiants.json).
# Full column / removed / reason list: src/18_tableau_colonnes.py.
ID_DROP = ["Flow ID", "Source IP", "Destination IP", "Source Port"]
META = ["Label", "source_file", "day", "famille", "Timestamp"]

SENTINEL_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]

# Highly skewed features (volumes, durations, rates): log(1 + x) before scaling,
# otherwise 99 % of the observations are squashed near 0.
LOG_PATTERNS = (
    "Length",
    "Bytes",
    "Packets",
    "Duration",
    "IAT",
    "Active",
    "Idle",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Segment Size",
    "Header Length",
    "Init_Win",
    "Subflow",
)

R = {}


def log(msg):
    print(msg, flush=True)


def main():
    log(f"Chargement de {os.path.relpath(PARQUET, BASE_DIR)} ...")
    df = pd.read_parquet(PARQUET)
    n0 = len(df)
    log(f"  {n0:,} flux x {df.shape[1]} colonnes")
    R["flux_initiaux"] = n0

    feat = [c for c in df.columns if c not in ID_DROP + META and c not in ("Destination Port", "Protocol")]
    feat = ["Destination Port", "Protocol"] + feat

    # 1. invalid values
    X = df[feat]
    bad = X.isna().any(axis=1) | np.isinf(X.to_numpy("float32")).any(axis=1)
    if "Flow Duration" in df.columns:
        bad |= df["Flow Duration"] < 0
    n_bad = int(bad.sum())
    df = df.loc[~bad].reset_index(drop=True)
    log(f"\n[1] {n_bad:,} flux invalides supprimés (NaN, Inf, durée négative)")
    R["flux_invalides"] = n_bad

    # 2 and 3. removed columns
    nunique = df[feat].nunique()
    constantes = nunique.index[nunique <= 1].tolist()

    dupes, seen = [], {}
    for c in feat:
        if c in constantes:
            continue
        key = hash(df[c].values.tobytes())
        if key in seen:
            dupes.append(c)
        else:
            seen[key] = c

    feat = [c for c in feat if c not in constantes and c not in dupes]
    log(
        f"[2] {len(ID_DROP) + 1} colonnes d'identification écartées "
        f"(dont Timestamp, conservé hors matrice pour la séparation)"
    )
    log(
        f"[3] {len(constantes)} colonnes constantes et {len(dupes)} colonnes "
        f"dupliquées supprimées -> {len(feat)} caractéristiques"
    )
    R["colonnes_constantes"] = constantes
    R["colonnes_dupliquees"] = dupes
    R["n_caracteristiques"] = len(feat)

    # 4. -1 sentinels
    n_sent = {}
    for c in SENTINEL_COLS:
        if c not in df.columns:
            continue
        missing = df[c] < 0
        n_sent[c] = int(missing.sum())
        df[f"{c}_dispo"] = (~missing).astype("float32")
        df.loc[missing, c] = 0.0
        feat.append(f"{c}_dispo")
    log("[4] sentinelles -1 recodées : " + ", ".join(f"{k} ({v:,})" for k, v in n_sent.items()))
    R["sentinelles"] = n_sent
    R["n_variables_entree"] = len(feat)

    # 5. log transform
    log_cols = [c for c in feat if not c.endswith("_dispo") and any(p in c for p in LOG_PATTERNS)]
    df[log_cols] = np.log1p(df[log_cols].clip(lower=0))
    log(f"[5] log(1 + x) appliqué à {len(log_cols)} variables sur {len(feat)}")
    R["n_variables_log"] = len(log_cols)

    # 6. exact deduplication, BEFORE the split
    before = len(df)
    keys = pd.util.hash_pandas_object(df[feat], index=False)
    keep = ~keys.duplicated(keep="first")
    df = df.loc[keep].reset_index(drop=True)
    n_dup = before - len(df)
    log(f"[6] {n_dup:,} doublons exacts supprimés ({100 * n_dup / before:.2f} %) -> {len(df):,} flux")
    R["doublons_supprimes"] = n_dup
    R["flux_apres_dedup"] = int(len(df))

    y = (df["Label"] != "BENIGN").astype(np.int8)
    R["apres_dedup_benin"] = int((y == 0).sum())
    R["apres_dedup_attaques"] = int((y == 1).sum())

    # 7. temporal split
    day = df["Timestamp"].dt.date
    is_train_day = day == TRAIN_DAY

    # Monday is benign by construction; this is checked rather than filtered.
    n_att_lundi = int(y[is_train_day].sum())
    assert n_att_lundi == 0, f"le lundi contient {n_att_lundi} attaques"

    idx_lundi = np.flatnonzero(is_train_day)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx_lundi)
    n_val = int(round(VAL_FRACTION * len(idx_lundi)))
    idx_val, idx_train = idx_lundi[:n_val], idx_lundi[n_val:]
    idx_test = np.flatnonzero(~is_train_day)

    log(
        f"[7] séparation temporelle "
        f"(train {len(idx_train):,} | val {len(idx_val):,} | test {len(idx_test):,})"
    )

    # 8. Min-Max scaling fitted on the benign training set only
    Xtr = df.iloc[idx_train][feat].to_numpy("float32")
    lo, hi = Xtr.min(axis=0), Xtr.max(axis=0)
    span = np.where(hi - lo == 0, 1.0, hi - lo).astype("float32")

    def transform(idx):
        Z = (df.iloc[idx][feat].to_numpy("float32") - lo) / span
        return np.clip(Z, 0.0, 1.0)  # clip values outside the training range

    splits = {}
    for name, idx in (("train", idx_train), ("val", idx_val), ("test", idx_test)):
        Z = transform(idx)
        out = pd.DataFrame(Z, columns=feat)
        out["is_attack"] = y.iloc[idx].to_numpy()
        out["Label"] = df.iloc[idx]["Label"].astype(str).to_numpy()
        # time metadata (outside the feature matrix) for the drift analysis of
        # Module 6; never used as an input feature.
        out["jour"] = df.iloc[idx]["Timestamp"].dt.date.astype(str).to_numpy()
        path = os.path.join(OUT_DIR, f"{name}.parquet")
        out.to_parquet(path, index=False, compression="zstd")
        n_att = int(out.is_attack.sum())
        splits[name] = {
            "flux": len(out),
            "benin": len(out) - n_att,
            "attaques": n_att,
            "pct_attaques": round(100 * n_att / len(out), 2),
            "fichier": os.path.relpath(path, BASE_DIR),
            "taille_mo": round(os.path.getsize(path) / 1e6, 1),
        }
        log(
            f"    {name:<6} {len(out):>9,} flux | {n_att:>7,} attaques "
            f"({splits[name]['pct_attaques']:>5.2f} %) -> {splits[name]['taille_mo']} Mo"
        )

    log(
        f"[8] Min-Max ajusté sur le seul train bénin "
        f"({len(idx_train):,} flux), appliqué tel quel à val et test"
    )

    joblib.dump(
        {"features": feat, "min": lo, "span": span, "log_cols": log_cols, "seed": SEED},
        os.path.join(MODEL_DIR, "scaler.joblib"),
    )

    R["splits"] = splits
    R["features"] = feat
    with open(os.path.join(REPORT_DIR, "prepare_report.json"), "w") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)

    log("\nScaler -> models/scaler.joblib | rapport -> reports/prepare_report.json")


if __name__ == "__main__":
    main()
