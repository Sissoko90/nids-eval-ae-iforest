#!/usr/bin/env bash
# Reproduces every result of the paper, in order. A step is skipped when its output already
# exists, so the script can be restarted after an interruption.
# Usage: scripts/run_all.sh            (set PYTHON=... to choose the interpreter)
# Indicative run time: about 24 h on an Apple M4 (10 cores, 16 GB), no GPU.
# One computation at a time: an Isolation Forest (300 trees, max_samples = 0.5) uses about 5 GB.
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
L=reports/experiences/logs
mkdir -p "$L"

step() {   # step <expected output> <script> [arguments...]
  local output=$1; shift
  if [ -e "$output" ]; then echo "= $output exists: skipped"; return 0; fi
  local name; name=$(basename "$1" .py)${2:+_${2//-/}}${3:+_$3}
  echo "> $(date +%H:%M:%S) $*"
  "$PY" -u "$@" > "$L/$name.log" 2>&1 || { echo "FAILED: $* (log: $L/$name.log)"; exit 1; }
}

R=reports/experiences
step data/interim/flows.parquet          src/00_ingest.py
step reports/eda/eda_results.json        src/01_eda.py
step reports/prepare_report.json         src/02_prepare.py
step reports/train_report.json           src/03_train.py
for c in base sans_port_memes_flux sans_proto sans_port sans_les_deux; do
  step $R/p1_part_$c.json                src/11_ablation_identifiants.py --config $c
done
step $R/p1_identifiants.json             src/11_ablation_identifiants.py --aggregate
step $R/p1_colonnes.json                 src/18_tableau_colonnes.py
step $R/p2_fuite.json                    src/12_ablation_fuite.py
step $R/p3_representations.json          src/13_representations.py
step $R/p3_incertitude.json              src/14_incertitude.py
step $R/p4_derive.json                   src/15_derive.py
step $R/p4_precision.json                src/15b_derive_precision.py --ratios --fenetres --saturation
step $R/p5_recalibration.json            src/16_recalibration.py
step $R/p5_frontiere_statique.json       src/16b_frontiere_statique.py
step $R/tableaux.json                    src/17_tableaux_figures.py
step $R/p7_metriques.json                src/19_metriques_operationnelles.py
step $R/p8_doublons.json                 src/20_doublons_familles.py
step $R/p9_selection_mardi.json          src/21_selection_mardi.py
step $R/p10_intermediaire_supervise.json src/22_intermediaire_supervise.py
step $R/p11_references.json              src/23_references_classiques.py
if [ -f data/cicids2017_corrige/monday.csv ]; then
  step $R/p12_corrige.json               src/24_cicids2017_corrige.py
  step $R/p12_corrige_sans_attempted.json src/24_cicids2017_corrige.py --attempted exclure
else echo "! data/cicids2017_corrige/ missing: corrected CICIDS2017 skipped (see data/README.md)"; fi
step $R/p13_soc.json                     src/25_agregation_soc.py
if [ -f data/cicids2017_corrige/monday.csv ]; then
  step $R/p16_operationnel_corrige.json  src/27_operationnel_corrige.py
  step $R/p17_familles_corrige.json     src/28_balayages_corrige.py
fi
if [ -f data/csecicids2018_corrige/CSECICIDS2018_improved.zip ]; then
  step $R/p14_cse2018.json               src/26_csecicids2018.py
  step $R/p15_cse2018_multi.json         src/26_csecicids2018.py --apprentissage multi
else echo "! CSE-CIC-IDS2018 archive missing: second dataset skipped (see data/README.md)"; fi
echo "Done. Check the results with: $PY scripts/verifier.py"
