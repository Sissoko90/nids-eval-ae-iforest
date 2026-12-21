"""Shared code: data preparation, models and metrics.

With default options, build_matrix and split reproduce 02_prepare.py; their options degrade the
protocol (identifiers kept, no deduplication, random split) or remove features. The autoencoder,
PCA, Isolation Forest and scaler only ever see benign traffic; the threshold is the 1 - alpha
quantile of the benign validation scores. Test labels are only used for evaluation.
"""

import json
import os
import time

import numpy as np
import pandas as pd

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import warnings  # noqa: E402

warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET = os.path.join(BASE_DIR, "data", "interim", "flows.parquet")
REPORT_DIR = os.path.join(BASE_DIR, "reports", "experiences")
SCORE_DIR = os.path.join(BASE_DIR, "data", "scores")
for _d in (REPORT_DIR, SCORE_DIR):
    os.makedirs(_d, exist_ok=True)

SEEDS = list(range(42, 52))  # 10 seeds
TRAIN_DAY = pd.Timestamp("2017-07-03").date()  # Monday, 100 % benign
VAL_FRACTION = 0.20
ALPHA = 0.01  # reference operating point

# Identifier columns of the CICIDS2017 distribution (7)
ID_ALWAYS = ["Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp"]
ID_SERVICE = ["Destination Port", "Protocol"]
ID_ALL = ID_ALWAYS + ID_SERVICE
META = ["Label", "source_file", "day", "famille"]

SENTINEL_COLS = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]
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

IF_CFG = dict(n_estimators=300, max_samples=0.5)
AE_CFG = dict(hidden=48, k=32, dropout=0.1, l1=1e-6, l2=1e-5, lr=1e-3, batch=1024, max_epochs=50, patience=5)

FAMILY = {
    "DoS Hulk": "DoS",
    "DoS GoldenEye": "DoS",
    "DoS slowloris": "DoS",
    "DoS Slowhttptest": "DoS",
    "Heartbleed": "Heartbleed",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Bot": "Bot",
    "FTP-Patator": "Force brute",
    "SSH-Patator": "Force brute",
    "Web Attack - Brute Force": "Attaque Web",
    "Web Attack - XSS": "Attaque Web",
    "Web Attack - Sql Injection": "Attaque Web",
    "Infiltration": "Infiltration",
}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_flows():
    return pd.read_parquet(PARQUET)


# Preparation
def build_matrix(df, drop=(), keep_ids=False, dedup=True, drop_after_dedup=()):
    """Steps 1 to 6 of 02_prepare.py. Returns a dict with the transformed matrix (before
    scaling), the labels and the metadata.

    drop             : extra features to remove (e.g. "Destination Port")
    keep_ids         : keep Flow ID, Source IP, Destination IP, Source Port and Timestamp,
                       ordinally encoded as in the literature
    dedup            : exact deduplication before any split
    drop_after_dedup : features removed AFTER deduplication (same flows as the base
                       configuration: isolates the effect of the column itself)
    """
    base = [c for c in df.columns if c not in ID_ALL + META]
    base = ID_SERVICE + base

    # 1. invalid flows: same criterion whatever the configuration
    X = df[base]
    bad = X.isna().any(axis=1) | np.isinf(X.to_numpy("float32")).any(axis=1)
    bad |= df["Flow Duration"] < 0
    df = df.loc[~bad].reset_index(drop=True)
    info = {"flux_invalides": int(bad.sum())}

    feat = [c for c in base if c not in drop]

    # 2-3. constant and strictly duplicated columns (behavioural features)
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
    info.update(colonnes_constantes=constantes, colonnes_dupliquees=dupes)

    M = df[feat].copy()

    # 4. -1 sentinels
    for c in SENTINEL_COLS:
        if c in M.columns:
            missing = M[c] < 0
            M[f"{c}_dispo"] = (~missing).astype("float32")
            M.loc[missing, c] = 0.0

    # 5. log(1 + x)
    log_cols = [
        c
        for c in M.columns
        if not c.endswith("_dispo") and c not in ID_ALL and any(p in c for p in LOG_PATTERNS)
    ]
    M[log_cols] = np.log1p(M[log_cols].clip(lower=0))

    # identifiers kept (flawed protocol): ordinal encoding
    if keep_ids:
        M.insert(0, "Flow ID", pd.factorize(df["Flow ID"])[0].astype("float32"))
        M.insert(1, "Source IP", pd.factorize(df["Source IP"])[0].astype("float32"))
        M.insert(2, "Destination IP", pd.factorize(df["Destination IP"])[0].astype("float32"))
        M.insert(3, "Source Port", df["Source Port"].astype("float32"))
        M.insert(4, "Timestamp", (df["Timestamp"].astype("int64") // 10**9).astype("float64"))

    y = (df["Label"] != "BENIGN").to_numpy(np.int8)
    lab = df["Label"].astype(str).to_numpy()
    ts = df["Timestamp"].to_numpy()
    src = df["Source IP"].astype(str).to_numpy()
    dst = df["Destination IP"].astype(str).to_numpy()

    # 6. exact deduplication (on input features), before the split
    if dedup:
        keys = pd.util.hash_pandas_object(M, index=False)
        keep = ~keys.duplicated(keep="first").to_numpy()
        info["doublons_supprimes"] = int((~keep).sum())
        M, y, lab, ts, src, dst = (
            M.loc[keep].reset_index(drop=True),
            y[keep],
            lab[keep],
            ts[keep],
            src[keep],
            dst[keep],
        )
    else:
        info["doublons_supprimes"] = 0

    if drop_after_dedup:
        M = M.drop(columns=list(drop_after_dedup))
    info["n_variables_entree"] = M.shape[1]
    info["n_flux"] = int(len(M))
    return {
        "X": M.to_numpy(np.float64 if keep_ids else np.float32),
        "feat": list(M.columns),
        "y": y,
        "lab": lab,
        "ts": ts,
        "src_ip": src,
        "dst_ip": dst,
        "log_cols": log_cols,
        "info": info,
    }


def split(mat, mode="temporal", seed=42, cap=None, clip=True, scaler="minmax"):
    """Split, then Min-Max scaling fitted on the benign training set only.

    temporal : Monday -> train (80 %) / val (20 %) (partition drawn with `seed`),
               Tuesday..Friday -> test.
    random   : stratified 20 % of the data -> test; train and val drawn from the remaining
               BENIGN flows, with the sizes given by `cap` = (n_train, n_val).
    """
    X, y, ts = mat["X"], mat["y"], mat["ts"]
    rng = np.random.default_rng(seed)
    if mode == "temporal":
        day = pd.DatetimeIndex(ts).date
        is_mon = day == TRAIN_DAY
        assert y[is_mon].sum() == 0
        idx = np.flatnonzero(is_mon)
        rng.shuffle(idx)
        n_val = int(round(VAL_FRACTION * len(idx)))
        iva, itr = idx[:n_val], idx[n_val:]
        ite = np.flatnonzero(~is_mon)
    else:
        ite = []
        for cls in (0, 1):
            ic = np.flatnonzero(y == cls)
            rng.shuffle(ic)
            ite.append(ic[: int(round(0.2 * len(ic)))])
        ite = np.sort(np.concatenate(ite))
        rest = np.setdiff1d(np.flatnonzero(y == 0), ite)
        rng.shuffle(rest)
        n_tr, n_va = cap
        itr, iva = rest[:n_tr], rest[n_tr : n_tr + n_va]

    if scaler == "robust":  # median / interquartile range, no clipping
        lo = np.median(X[itr], axis=0)
        q1, q3 = np.percentile(X[itr], [25, 75], axis=0)
        span = q3 - q1
        fallback = X[itr].std(axis=0)
        span = np.where(span == 0, np.where(fallback == 0, 1.0, fallback), span)
        clip = False
    else:  # Min-Max (paper)
        lo = X[itr].min(axis=0)
        span = X[itr].max(axis=0) - lo
        span = np.where(span == 0, 1.0, span)

    def tf(i):
        Z = (X[i] - lo) / span
        return (np.clip(Z, 0.0, 1.0) if clip else Z).astype(np.float32)

    return {
        "Xtr": tf(itr),
        "Xva": tf(iva),
        "Xte": tf(ite),
        "yte": y[ite],
        "labte": mat["lab"][ite],
        "tste": ts[ite],
        "itr": itr,
        "iva": iva,
        "ite": ite,
        "lo": lo,
        "span": span,
    }


# Models
def build_ae(d, seed, k=32, dropout=0.1, arch="base", out_act="sigmoid"):
    import tensorflow as tf  # noqa: F401
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    keras.utils.set_random_seed(seed)
    reg = regularizers.l1_l2(l1=AE_CFG["l1"], l2=AE_CFG["l2"])
    if arch == "base":  # 66 -> 48 -> k -> 48 -> 66 (paper)
        enc_units, lat_act = [48], "relu"
    elif arch == "deep":  # wider, deeper, linear latent layer
        enc_units, lat_act = [128, 64], "linear"
    else:
        raise ValueError(arch)
    inp = layers.Input(shape=(d,))
    x = inp
    for u in enc_units:
        x = layers.Dense(u, activation="relu", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
    z = layers.Dense(k, activation=lat_act, kernel_regularizer=reg, name="latent")(x)
    x = z
    for u in reversed(enc_units):
        x = layers.Dense(u, activation="relu", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
    out = layers.Dense(d, activation=out_act)(x)
    ae = keras.Model(inp, out)
    enc = keras.Model(inp, z)
    ae.compile(optimizer=keras.optimizers.Adam(learning_rate=AE_CFG["lr"]), loss="mse")
    return ae, enc


def train_ae(Xtr, Xva, seed, k=32, dropout=0.1, arch="base", epochs=None, out_act="sigmoid"):
    from tensorflow import keras

    ae, enc = build_ae(Xtr.shape[1], seed, k, dropout, arch, out_act)
    h = ae.fit(
        Xtr,
        Xtr,
        validation_data=(Xva, Xva),
        epochs=epochs or AE_CFG["max_epochs"],
        batch_size=AE_CFG["batch"],
        shuffle=True,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=AE_CFG["patience"], restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0
            ),
        ],
    )
    return ae, enc, len(h.history["loss"])


def predict(model, X, batch=8192):
    return model.predict(X, batch_size=batch, verbose=0)


def recon_error(ae, X, batch=8192):
    e = np.empty(len(X), np.float32)
    for i in range(0, len(X), batch):
        c = X[i : i + batch]
        e[i : i + batch] = np.mean((c - ae.predict(c, verbose=0)) ** 2, axis=1)
    return e


def if_scores(Ztr, Zs, seed, cfg=None):
    """Anomaly scores (-decision_function). Scoring is split into blocks over 10 threads (tree
    traversal releases the GIL): the result is identical to sequential scoring, about 2.5x
    faster.
    """
    from concurrent.futures import ThreadPoolExecutor

    iso = IsolationForest(random_state=seed, n_jobs=-1, **(cfg or IF_CFG)).fit(Ztr)
    out = []
    with ThreadPoolExecutor(10) as ex:
        for Z in Zs:
            parts = list(ex.map(iso.decision_function, np.array_split(Z, 10)))
            out.append((-np.concatenate(parts)).astype(np.float32))
    del iso
    return out


def pca_fit(Xtr, k, seed=42):
    """PCA fitted in float64. In float32 the covariance matrix (covariance_eigh solver) is
    numerically unstable: depending on the memory layout of the array, projected
    coordinates vary by up to about 1, which made the IF on PCA non-reproducible.
    """
    return PCA(n_components=k, random_state=seed).fit(np.asarray(Xtr, dtype=np.float64))


def pca_recon_error(pca, X):
    R = pca.inverse_transform(pca.transform(X))
    return np.mean((X - R) ** 2, axis=1).astype(np.float32)


# Metrics
def metrics(sva, ste, yte, alpha=ALPHA, oracle=False):
    """PR-AUC, ROC-AUC and metrics at the threshold calibrated on benign validation flows."""
    thr = float(np.quantile(sva, 1 - alpha))
    pred = ste >= thr
    pos = yte == 1
    tp = int((pred & pos).sum())
    fp = int((pred & ~pos).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & ~pos).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "pr_auc": float(average_precision_score(yte, ste)),
        "roc_auc": float(roc_auc_score(yte, ste)),
        "seuil": thr,
        "tpr": rec,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "precision": prec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "exactitude": (tp + tn) / len(yte),
    }
    if oracle:  # threshold chosen on test labels: NOT achievable
        order = np.argsort(-ste, kind="stable")
        ys = yte[order]
        tp_c = np.cumsum(ys)
        fp_c = np.cumsum(1 - ys)
        P = ys.sum()
        N = len(ys) - P
        f1c = 2 * tp_c / (tp_c + fp_c + P)
        acc = (tp_c + (N - fp_c)) / len(ys)
        out["f1_oracle"] = float(f1c.max())
        out["exactitude_oracle"] = float(max(acc.max(), N / len(ys)))
    return out


def weighted_ap(sorted_y, w):
    """Weighted average precision, scores already sorted in decreasing order (ties ignored:
    continuous scores).
    """
    tp = np.cumsum(w * sorted_y)
    tot = np.cumsum(w)
    P = tp[-1]
    if P == 0:
        return np.nan
    # zero weights first (blocks not drawn by the bootstrap): 0/0 -> 0 rather than NaN,
    # otherwise NaN * 0 contaminates the whole sum
    prec = np.divide(tp, tot, out=np.zeros_like(tp, dtype=np.float64), where=tot > 0)
    return float(np.sum(prec * w * sorted_y) / P)


def summarize(vals):
    a = np.asarray(vals, float)
    return {
        "moy": round(float(a.mean()), 4),
        "std": round(float(a.std(ddof=1)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "valeurs": [round(float(v), 4) for v in a],
    }


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for r, i in enumerate(order):
        running = max(running, (m - r) * pvals[i])
        adj[i] = min(running, 1.0)
    return adj


# Prevalence-independent metrics
DAYS = {
    "mardi": pd.Timestamp("2017-07-04").date(),
    "mercredi": pd.Timestamp("2017-07-05").date(),
    "jeudi": pd.Timestamp("2017-07-06").date(),
    "vendredi": pd.Timestamp("2017-07-07").date(),
}


def ap_norm(ap, prev):
    """Normalised PR-AUC: (PR-AUC - pi) / (1 - pi); 0 = random, 1 = perfect."""
    return (ap - prev) / (1 - prev)


def recall_at_fpr(ste, yte, fpr):
    """Recall at the threshold that yields exactly `fpr` false positives on benign TEST flows.
    The threshold uses test labels: a measure of capacity, not achievable in operation,
    but independent of prevalence (unlike PR-AUC).
    """
    thr = float(np.quantile(ste[yte == 0], 1 - fpr))
    return float((ste[yte == 1] > thr).mean())


def metrics_ext(sva, ste, yte):
    """metrics() plus normalised PR-AUC and recall at 1 % and 0.1 % false positives."""
    m = metrics(sva, ste, yte)
    prev = float(yte.mean())
    m["prevalence"] = prev
    m["pr_auc_norm"] = ap_norm(m["pr_auc"], prev)
    m["rappel_fpr_1"] = recall_at_fpr(ste, yte, 0.01)
    m["rappel_fpr_01"] = recall_at_fpr(ste, yte, 0.001)
    return m


def summarize_rows(rows, methods, keys):
    return {m: {k: summarize([r[m][k] for r in rows]) for k in keys} for m in methods}


def lire_json(chemin):
    """Read a JSON file (UTF-8)."""
    with open(chemin, encoding="utf-8") as f:
        return json.load(f)


def ecrire_json(obj, chemin, **kw):
    """Write a JSON file (UTF-8); keyword arguments are passed to json.dump."""
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)
