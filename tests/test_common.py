"""Tests of the preparation and metric functions of src/common.py, on synthetic data."""

import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import common as C  # noqa: E402


def synthetic_flows(n_par_jour=200, seed=0):
    rng = np.random.default_rng(seed)
    jours = pd.date_range("2017-07-03 09:00", periods=5, freq="D")
    lignes = []
    for j, debut in enumerate(jours):
        for i in range(n_par_jour):
            attaque = j > 0 and i % 10 == 0
            lignes.append(
                {
                    "Flow ID": f"f{j}-{i}",
                    "Source IP": "172.16.0.1" if attaque else f"192.168.10.{i % 50}",
                    "Destination IP": "192.168.10.50",
                    "Source Port": int(rng.integers(1024, 65535)),
                    "Destination Port": 80,
                    "Protocol": 6,
                    "Timestamp": debut + pd.Timedelta(seconds=i),
                    "Flow Duration": float(rng.integers(1, 10_000)),
                    "Total Fwd Packets": float(rng.integers(1, 50) * (20 if attaque else 1)),
                    "Total Length of Fwd Packets": float(rng.integers(1, 5_000)),
                    "Init_Win_bytes_forward": -1.0 if i % 7 == 0 else float(rng.integers(0, 65535)),
                    "Init_Win_bytes_backward": float(rng.integers(0, 65535)),
                    "Constante": 1.0,
                    "Label": "DoS Hulk" if attaque else "BENIGN",
                    "source_file": "synthetique",
                    "day": debut.date(),
                    "famille": "DoS" if attaque else "Bénin",
                }
            )
    df = pd.DataFrame(lignes)
    doublon = df.iloc[[5]].copy()
    return pd.concat([df, doublon], ignore_index=True)


def test_build_matrix_removes_identifiers_constants_and_duplicates():
    mat = C.build_matrix(synthetic_flows())
    for col in ("Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp", "Constante"):
        assert col not in mat["feat"]
    assert "Init_Win_bytes_forward_dispo" in mat["feat"]
    assert mat["info"]["doublons_supprimes"] >= 1
    assert len(mat["y"]) == mat["X"].shape[0] == mat["info"]["n_flux"]


def test_temporal_split_trains_on_monday_only():
    mat = C.build_matrix(synthetic_flows())
    s = C.split(mat, seed=42)
    jours = pd.DatetimeIndex(mat["ts"]).date
    assert set(jours[s["itr"]]) == {C.TRAIN_DAY} and set(jours[s["iva"]]) == {C.TRAIN_DAY}
    assert C.TRAIN_DAY not in set(jours[s["ite"]])
    assert mat["y"][s["itr"]].sum() == 0
    assert s["Xtr"].min() >= 0 and s["Xtr"].max() <= 1
    assert abs(len(s["iva"]) / (len(s["itr"]) + len(s["iva"])) - C.VAL_FRACTION) < 0.01


def test_ap_norm_bounds():
    assert C.ap_norm(0.2, 0.2) == pytest.approx(0.0)
    assert C.ap_norm(1.0, 0.2) == pytest.approx(1.0)


def test_recall_at_fixed_false_positive_rate():
    y = np.r_[np.zeros(1000, int), np.ones(100, int)]
    scores = np.r_[np.linspace(0, 1, 1000), np.full(50, 2.0), np.full(50, 0.5)]
    assert C.recall_at_fpr(scores, y, 0.01) == pytest.approx(0.5)


def test_weighted_ap_matches_sklearn_with_zero_weights():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = rng.random(500) + y * 0.3
    w = rng.integers(0, 3, 500).astype(float)
    ordre = np.argsort(-s, kind="stable")
    attendu = average_precision_score(y, s, sample_weight=w)
    assert C.weighted_ap(y[ordre], w[ordre]) == pytest.approx(attendu, rel=1e-9)


def test_metrics_threshold_calibrated_on_validation():
    sva = np.linspace(0, 1, 1001)
    y = np.r_[np.zeros(100, int), np.ones(10, int)]
    ste = np.r_[np.linspace(0, 0.98, 100), np.full(10, 2.0)]
    m = C.metrics(sva, ste, y)
    assert m["seuil"] == pytest.approx(0.99)
    assert m["tpr"] == 1.0 and m["fpr"] == 0.0


def test_json_round_trip(tmp_path):
    chemin = tmp_path / "resultat.json"
    obj = {"pr_auc": 0.722, "détecteur": "AE reconstruction", "valeurs": [1, 2.5]}
    C.ecrire_json(obj, chemin, indent=2, ensure_ascii=False)
    assert C.lire_json(chemin) == obj
