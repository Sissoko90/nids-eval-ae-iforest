"""Train the autoencoders on Monday's benign traffic.

Architecture d -> 48 -> k -> 48 -> d with dropout, L1/L2 regularisation and batch normalisation,
Adam (learning rate 1e-3), at most 50 epochs, early stopping with patience 5. Three runs: latent
size k in {8, 16, 24, 32, 48}, dropout rate in {0.4, 0.1}, stability over 5 seeds at k = 32.
No malicious flow is ever seen during training.

Outputs: models/ae_<tag>.keras, reports/train_report.json
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers, regularizers  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORT_DIR = os.path.join(BASE_DIR, "reports")
for d in (MODEL_DIR, REPORT_DIR):
    os.makedirs(d, exist_ok=True)

# hyperparameters of the paper
HIDDEN = 48  # hidden layer of encoder and decoder
K_MAIN = 32  # reference latent size
K_GRID = [8, 16, 24, 32, 48]
DROPOUT_ARTICLE = 0.4
DROPOUT_ALT = 0.1
L1 = 1e-6
L2 = 1e-5
LR = 1e-3
MAX_EPOCHS = 50
PATIENCE = 5
BATCH = 1024
SEEDS = [42, 43, 44, 45, 46]


def load_split(name):
    df = pd.read_parquet(os.path.join(PROC_DIR, f"{name}.parquet"))
    y = df.pop("is_attack").to_numpy(np.int8)
    df.pop("Label")
    if "jour" in df.columns:
        df.pop("jour")
    return df.to_numpy(np.float32), y


def build_ae(d, k, dropout, seed):
    """d -> 48 -> k -> 48 -> d, with the encoder exposed separately."""
    keras.utils.set_random_seed(seed)
    reg = regularizers.l1_l2(l1=L1, l2=L2)

    inp = layers.Input(shape=(d,), name="entree")
    x = layers.Dense(HIDDEN, activation="relu", kernel_regularizer=reg)(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    z = layers.Dense(k, activation="relu", kernel_regularizer=reg, name="latent")(x)

    y = layers.Dense(HIDDEN, activation="relu", kernel_regularizer=reg)(z)
    y = layers.BatchNormalization()(y)
    y = layers.Dropout(dropout)(y)
    out = layers.Dense(d, activation="sigmoid", name="sortie")(y)

    ae = keras.Model(inp, out, name=f"ae_k{k}")
    encoder = keras.Model(inp, z, name=f"encoder_k{k}")
    ae.compile(optimizer=keras.optimizers.Adam(learning_rate=LR), loss="mse")
    return ae, encoder


def recon_error(model, X, batch=8192):
    """Mean squared error per observation."""
    err = np.empty(len(X), dtype=np.float32)
    for i in range(0, len(X), batch):
        chunk = X[i : i + batch]
        rec = model.predict(chunk, verbose=0)
        err[i : i + batch] = np.mean((chunk - rec) ** 2, axis=1)
    return err


def train_one(Xtr, Xva, k, dropout, seed, tag, epochs):
    d = Xtr.shape[1]
    ae, encoder = build_ae(d, k, dropout, seed)
    n_params = ae.count_params()

    t0 = time.time()
    hist = ae.fit(
        Xtr,
        Xtr,
        validation_data=(Xva, Xva),
        epochs=epochs,
        batch_size=BATCH,
        shuffle=True,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0
            ),
        ],
    )
    dt = time.time() - t0

    ae.save(os.path.join(MODEL_DIR, f"ae_{tag}.keras"))
    encoder.save(os.path.join(MODEL_DIR, f"encoder_{tag}.keras"))

    # Reconstruction error on benign validation traffic: the quantity that measures
    # the quality of the compression.
    err_va = recon_error(ae, Xva)
    res = {
        "tag": tag,
        "k": k,
        "dropout": dropout,
        "seed": seed,
        "parametres": int(n_params),
        "epoques_effectuees": len(hist.history["loss"]),
        "duree_s": round(dt, 1),
        "perte_train_finale": float(hist.history["loss"][-1]),
        "perte_val_meilleure": float(min(hist.history["val_loss"])),
        "erreur_recon_val_moyenne": float(err_va.mean()),
        "erreur_recon_val_p95": float(np.percentile(err_va, 95)),
        "erreur_recon_val_p99": float(np.percentile(err_va, 99)),
        "historique_val": [float(v) for v in hist.history["val_loss"]],
    }
    print(
        f"    {tag:<22} k={k:<3} p={dropout:<4} seed={seed}  "
        f"{res['epoques_effectuees']:>2} ép. en {dt:>5.1f}s  "
        f"MSE(val)={res['erreur_recon_val_moyenne']:.3e}"
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="essai rapide : 1 configuration, 2 époques")
    args = ap.parse_args()

    print("Chargement des ensembles préparés…")
    Xtr, ytr = load_split("train")
    Xva, yva = load_split("val")
    assert ytr.sum() == 0 and yva.sum() == 0, "train/val doivent être 100 % bénins"
    print(f"  train {Xtr.shape} | val {Xva.shape} | 100 % bénin (vérifié)")

    epochs = 2 if args.smoke else MAX_EPOCHS
    R = {
        "config": {
            "hidden": HIDDEN,
            "l1": L1,
            "l2": L2,
            "lr": LR,
            "batch": BATCH,
            "max_epochs": epochs,
            "patience": PATIENCE,
            "n_train": int(len(Xtr)),
            "n_val": int(len(Xva)),
            "d_entree": int(Xtr.shape[1]),
        },
        "campagne_k": [],
        "campagne_dropout": [],
        "campagne_seeds": [],
    }

    if args.smoke:
        print("\n[essai] une seule configuration, 2 époques")
        R["campagne_k"].append(train_one(Xtr, Xva, K_MAIN, DROPOUT_ARTICLE, 42, "smoke", epochs))
        print("\nEssai terminé : les modèles sauvegardés sont à ignorer.")
        return

    # A. sensitivity to the latent size
    print(f"\n[A] Sensibilité à la dimension latente, Dropout = {DROPOUT_ARTICLE}")
    for k in K_GRID:
        R["campagne_k"].append(train_one(Xtr, Xva, k, DROPOUT_ARTICLE, 42, f"k{k}_p40_s42", epochs))

    # B. sensitivity to dropout
    print(f"\n[B] Sensibilité au Dropout à k = {K_MAIN}")
    ref = next(r for r in R["campagne_k"] if r["k"] == K_MAIN)
    R["campagne_dropout"].append(ref)
    R["campagne_dropout"].append(train_one(Xtr, Xva, K_MAIN, DROPOUT_ALT, 42, f"k{K_MAIN}_p10_s42", epochs))

    best_p = min(R["campagne_dropout"], key=lambda r: r["erreur_recon_val_moyenne"])["dropout"]
    print(f"    -> Dropout retenu pour la suite : {best_p}")
    R["dropout_retenu"] = best_p

    # C. stability across runs
    print(f"\n[C] Stabilité inter-exécutions, k = {K_MAIN}, Dropout = {best_p}")
    for s in SEEDS:
        tag = f"k{K_MAIN}_p{int(best_p * 100):02d}_s{s}"
        done = [r for r in R["campagne_k"] + R["campagne_dropout"] if r["tag"] == tag]
        R["campagne_seeds"].append(done[0] if done else train_one(Xtr, Xva, K_MAIN, best_p, s, tag, epochs))

    errs = [r["erreur_recon_val_moyenne"] for r in R["campagne_seeds"]]
    R["stabilite_recon_val"] = {"moyenne": float(np.mean(errs)), "ecart_type": float(np.std(errs))}
    print(f"    MSE(val) sur {len(SEEDS)} exécutions : {np.mean(errs):.3e} ± {np.std(errs):.1e}")

    with open(os.path.join(REPORT_DIR, "train_report.json"), "w") as f:
        json.dump(R, f, indent=2, ensure_ascii=False)
    print("\nRapport -> reports/train_report.json | modèles -> models/")


if __name__ == "__main__":
    main()
