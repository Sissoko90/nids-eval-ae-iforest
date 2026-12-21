"""Ingest the eight CICIDS2017 CSV files into a single Parquet file.

All columns are kept, identifiers included, so that the exploratory analysis can measure data
issues before any cleaning. Transformations: column names cleaned, latin-1 decoding and removal
of carriage returns, timestamps parsed (afternoon hours are written on a 12-hour clock without
AM/PM), numeric features cast to float32.

Outputs: data/interim/flows.parquet, reports/eda/00_ingest_stats.json
"""

import json
import os
import re
import warnings
from glob import glob

import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data")
INTERIM_DIR = os.path.join(BASE_DIR, "data", "interim")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "eda")
os.makedirs(INTERIM_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

CHUNK = 200_000

ID_COLS = [
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Protocol",
    "Timestamp",
]

# CICIDS2017 traffic was captured from 08:00 to 17:00. Afternoon files store the time on
# a 12-hour clock without AM/PM: "7/7/2017 3:30" means 15:30. Any parsed hour in [0, 7]
# is therefore shifted by +12 h.
CAPTURE_START_HOUR = 8


def clean_label(s: pd.Series) -> pd.Series:
    """Clean column labels: mis-decoded latin-1, carriage returns, spaces, dashes."""
    out = (
        s.astype(str)
        .str.replace("\r", "", regex=False)
        .str.replace("�", "-", regex=False)  # unicode replacement character
        .str.replace("\x96", "-", regex=False)  # latin-1 em dash
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    return out


def parse_timestamps(s: pd.Series) -> pd.Series:
    ts = pd.to_datetime(s.astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")
    afternoon = ts.dt.hour < CAPTURE_START_HOUR
    ts = ts.where(~afternoon, ts + pd.Timedelta(hours=12))
    return ts


def main():
    files = sorted(glob(os.path.join(RAW_DIR, "*.csv")))
    print(f"{len(files)} fichiers bruts détectés\n")

    stats = {"files": {}, "chunk_size": CHUNK}
    parts = []

    for path in files:
        name = os.path.basename(path)
        n_rows, n_bad_ts = 0, 0
        label_counts = {}
        frames = []

        for chunk in pd.read_csv(
            path, chunksize=CHUNK, encoding="latin-1", low_memory=False, skipinitialspace=True
        ):
            chunk.columns = [re.sub(r"\s+", " ", c).strip() for c in chunk.columns]
            chunk["Label"] = clean_label(chunk["Label"])
            ts = parse_timestamps(chunk["Timestamp"])
            n_bad_ts += int(ts.isna().sum())
            chunk["Timestamp"] = ts

            for k, v in chunk["Label"].value_counts().items():
                if k in ("nan", "NaN", ""):
                    continue
                label_counts[k] = label_counts.get(k, 0) + int(v)
            n_rows += len(chunk)

            # dtypes: numeric features as float32, identifiers as category
            for c in chunk.columns:
                if c in ("Label", "Timestamp"):
                    continue
                if c in ("Flow ID", "Source IP", "Destination IP"):
                    chunk[c] = chunk[c].astype(str).str.replace("\r", "", regex=False)
                    continue
                chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")

            chunk["source_file"] = name
            frames.append(chunk)

        df = pd.concat(frames, ignore_index=True)
        del frames

        # The WebAttacks file of the official distribution contains a block of fully empty
        # rows (",,,,,") appended after the real flows. They are removed here and counted
        # in the ingestion report.
        feat_cols = [c for c in df.columns if c not in ID_COLS + ["Label", "source_file"]]
        empty = df[feat_cols].isna().all(axis=1) & df["Timestamp"].isna()
        n_empty = int(empty.sum())
        if n_empty:
            df = df.loc[~empty].reset_index(drop=True)
            print(f"    -> {n_empty:,} lignes entièrement vides supprimées")
        parts.append(df)

        stats["files"][name] = {
            "rows_fichier": n_rows,
            "lignes_vides_supprimees": n_empty,
            "rows": int(len(df)),
            "size_mb": round(os.path.getsize(path) / 1e6, 1),
            "labels": label_counts,
            "timestamps_non_parses": n_bad_ts,
            "ts_min": str(df["Timestamp"].min()),
            "ts_max": str(df["Timestamp"].max()),
        }
        print(f"  {name:<55} {n_rows:>9,} lignes  [{df['Timestamp'].min()} -> {df['Timestamp'].max()}]")

    full = pd.concat(parts, ignore_index=True)
    del parts

    for c in ("Flow ID", "Source IP", "Destination IP", "Label", "source_file"):
        full[c] = full[c].astype("category")
    full["day"] = full["Timestamp"].dt.day_name().astype("category")

    out = os.path.join(INTERIM_DIR, "flows.parquet")
    full.to_parquet(out, index=False, compression="zstd")

    stats["total_rows"] = int(len(full))
    stats["n_columns"] = int(full.shape[1])
    stats["parquet_mb"] = round(os.path.getsize(out) / 1e6, 1)
    stats["raw_mb"] = round(sum(os.path.getsize(f) for f in files) / 1e6, 1)
    stats["memory_mb"] = round(full.memory_usage(deep=True).sum() / 1e6, 1)

    with open(os.path.join(REPORT_DIR, "00_ingest_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nTotal : {len(full):,} flux x {full.shape[1]} colonnes")
    print(f"Parquet : {out}  ({stats['parquet_mb']} Mo, vs {stats['raw_mb']} Mo en CSV)")
    print(f"Empreinte mémoire : {stats['memory_mb']} Mo")


if __name__ == "__main__":
    main()
