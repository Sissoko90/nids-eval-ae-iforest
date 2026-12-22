# What global metrics hide: unsupervised Autoencoder + Isolation Forest intrusion detection on CICIDS2017

[![CI](https://github.com/Sissoko90/nids-eval-ae-iforest/actions/workflows/ci.yml/badge.svg)](https://github.com/Sissoko90/nids-eval-ae-iforest/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25486921.svg)](https://doi.org/10.5281/zenodo.25486921)

Code and results of the paper *« Ce que les métriques globales cachent : évaluation opérationnelle
d'un détecteur non supervisé Auto-Encodeur + Isolation Forest sur CICIDS2017 »* (in French).

Many intrusion detectors evaluated on CICIDS2017 report F1 scores above 0.98. This repository
evaluates an unsupervised Autoencoder + Isolation Forest detector, trained on benign traffic
only, under near-operational conditions (identifiers removed, deduplication, temporal split,
threshold calibrated without attack labels, 10 seeds), and measures what global metrics hide.

One command reproduces every number, table and figure of the paper from public data; a second
one checks the outcome against the published values.

```bash
scripts/run_all.sh          # recompute everything (about 24 h on a recent laptop, no GPU)
python scripts/verifier.py  # compare reports/ with resultats_reference/
```

## Key findings (10 seeds, see `resultats_reference/`)

- **Near-perfect published scores come from supervised learning under a random split**: a random
  forest reaches a PR-AUC of 0.999 even without identifiers, and 0.812 against unseen attack
  families. The unsupervised detectors peak between 0.68 and 0.74 (random baseline: 0.21).
- **Negative result**: for the Isolation Forest, the autoencoder latent space never outperforms
  a PCA of the same dimension; a plain kNN (0.716) nearly matches the reconstruction error
  (0.722).
- **What global metrics hide**: at a 1 % actual false positive rate, the reconstruction error
  detects only 10.5 % of attacks; grouped into incidents, 99 % of the alerts are still false.
- **Corrected labels**: the threshold targeting 1 % false alarms yields 5.4 % on the original
  CICIDS2017, but 1.5 % on its corrected version (1.4 % when "Attempted" flows are excluded): the
  excess came mostly from labelling errors, not from traffic drift.
- **Second dataset (corrected CSE-CIC-IDS2018)**: the label-free threshold still holds its target
  (1.3 % actual false positives) and the conclusions on representations still hold, but detection
  collapses (PR-AUC 0.335 for the reconstruction error, recall 3.3 % at the threshold). Training
  on benign traffic from all days does not help (0.336): results on CICIDS2017 do not transfer to
  another network.

## Installation

Python 3.11 to 3.13. Tested on macOS (Apple M4, 10 cores, 16 GB RAM), no GPU. The reference
results were produced with Python 3.10 and Keras 3.12.3; the dependencies are now pinned to
Keras 3.15.0, which fixes known vulnerabilities. Expect at most small numerical differences.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Datasets are not included: see [data/README.md](data/README.md).

## Reproducing the results

`scripts/run_all.sh` runs every step in order and skips any step whose output already exists,
so it can be resumed after an interruption. Computations run one at a time: an Isolation Forest
with 300 trees and `max_samples = 0.5` needs about 5 GB of memory. All experiments use seeds 42
to 51. Per-flow scores are written to `data/scores/` (about 3 GB).

`scripts/verifier.py` compares every numeric value of the recomputed JSON files with the
reference (1 % relative tolerance by default). Small differences may come from the hardware
(multi-threaded floating-point arithmetic in TensorFlow).

## Paper to code to results

| Paper | Script | Result (`reports/...`) |
|---|---|---|
| §2.2 data, Table 1, Figure 2 | `00_ingest.py`, `01_eda.py`, `11_ablation_identifiants.py`, `18_tableau_colonnes.py` | `eda/`, `experiences/p1_*.json` |
| §2.2 duplicates per family | `20_doublons_familles.py` | `experiences/p8_doublons.json` |
| §2.3 autoencoder hyperparameters | `03_train.py` | `train_report.json` |
| §2.4 Table 2, recall at fixed false positive rate | `17_tableaux_figures.py`, `19_metriques_operationnelles.py` | `experiences/tableaux.json`, `experiences/p7_metriques.json` |
| §3.1 Table 3 (ablation, protocol (c'), random forest) | `12_ablation_fuite.py`, `22_intermediaire_supervise.py` | `experiences/p2_fuite.json`, `experiences/p10_intermediaire_supervise.json` |
| §3.2 Table 4, k, max_samples, uncertainty | `13_representations.py`, `14_incertitude.py`, `23_references_classiques.py` | `experiences/p3_*.json`, `experiences/p11_references.json` |
| §3.2 settings chosen on Tuesday | `21_selection_mardi.py` | `experiences/p9_selection_mardi.json` |
| §3.3 Table 5, day-by-day results | `17_tableaux_figures.py`, `19_metriques_operationnelles.py` | `experiences/tableaux.json`, `experiences/p7_metriques.json` |
| §3.4 explainability | `17_tableaux_figures.py` | `experiences/tableaux.json` |
| §3.5 Tables 6 and 7, drift, corrected labels | `15_derive.py`, `15b_derive_precision.py`, `24_cicids2017_corrige.py` | `experiences/p4_*.json`, `experiences/p12_corrige*.json` |
| §3.6 recalibration, incidents | `16_recalibration.py`, `16b_frontiere_statique.py`, `25_agregation_soc.py` | `experiences/p5_*.json`, `experiences/p13_soc.json` |
| §3.5 operational measures on corrected labels | `27_operationnel_corrige.py` | `experiences/p16_operationnel_corrige.json` |
| §3.2 per-family recall at 1 % false positives, corrected labels | `28_balayages_corrige.py` | `experiences/p17_familles_corrige.json` |
| §3.7 Table 8, second dataset (corrected CSE-CIC-IDS2018) | `26_csecicids2018.py` | `experiences/p14_cse2018.json`, `experiences/p15_cse2018_multi.json` |
| Figures 1 and 2 | `17_tableaux_figures.py`, `01_eda.py` | `experiences/figures/` |

`common.py` holds data preparation (identical to `02_prepare.py`), models and metrics;
`vizstyle.py` sets the plot style. File names and result keys are in French, the language of the
paper.

## Tests and continuous integration

```bash
pip install pytest==8.3.4 ruff
ruff check . && pytest -q
```

The CI (GitHub Actions) checks style, byte-compilation, unit tests of `common.py` on synthetic
data (Python 3.11 and 3.13), and the consistency of the reference results with the checker.
Separate workflows run CodeQL, pip-audit, Bandit and a dependency review on pull requests.

## Citation

See [CITATION.cff](CITATION.cff). Archived on Zenodo: [10.5281/zenodo.25486921](https://doi.org/10.5281/zenodo.25486921).

## Security

Dependencies are scanned on every push and every week (pip-audit, Dependabot), the code with
CodeQL and Bandit. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## License

Code released under the MIT License (see [LICENSE](LICENSE)). The datasets remain subject to the
terms of their authors (Canadian Institute for Cybersecurity; Engelen et al.; Liu et al.).
