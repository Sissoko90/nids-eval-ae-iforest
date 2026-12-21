# Data (not included)

Place the files as follows, then run `scripts/run_all.sh`:

```
data/
├── Monday-WorkingHours.pcap_ISCX.csv            original CICIDS2017 (8 CSV files)
├── Tuesday-WorkingHours.pcap_ISCX.csv
├── ... (Wednesday, Thursday x2, Friday x3)
├── cicids2017_corrige/                         corrected CICIDS2017 (optional, §3.5)
│   └── monday.csv ... friday.csv
└── csecicids2018_corrige/                      corrected CSE-CIC-IDS2018 (optional)
    └── CSECICIDS2018_improved.zip              (read directly, no need to unzip)
```

| Dataset | Source | Size |
|---|---|---|
| CICIDS2017 ("MachineLearningCSV", 8 files) | Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/ids-2017.html | about 1.1 GB |
| Corrected CICIDS2017 | Engelen et al. (WTMC 2021), Liu et al. (CNS 2022): https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip | 328 MB (zip) |
| Corrected CSE-CIC-IDS2018 | Liu et al. (CNS 2022): https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CSECICIDS2018_improved.zip | 9.7 GB (zip) |

Defects of the original distribution fixed by `src/00_ingest.py`: 288,602 empty rows in the
WebAttacks file, latin-1 encoding, CRLF line endings, afternoon times written on a 12-hour clock
without AM/PM. In the corrected versions, "Attempted" flows are relabelled benign, as
recommended by their authors.

Intermediate files (`data/interim/`, `data/processed/`) and per-flow scores (`data/scores/`) are
produced by the scripts.
