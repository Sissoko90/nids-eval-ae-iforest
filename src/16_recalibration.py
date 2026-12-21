"""Threshold recalibration and retraining, Tuesday to Friday.

Target: 1 % false positives. Detectors: reconstruction error and IF on PCA(32), 10 seeds.
No policy uses attack labels:
  S0  static threshold, 0.99 quantile of Monday's benign validation flows;
  S1  sliding window over the last N validated benign flows, updated every 10 minutes;
  S2  same window without validation (attacks included);
  S3  daily recalibration on n benign flows from the previous day.
AE retraining (fine-tuning on Monday plus 50,000 benign flows from the previous day), triggered
when the PSI exceeds 0.1, or every day.

Measures: actual false positive rate, recall, alerts per day, observed precision and precision at
a prevalence of 1 % and 0.1 %.

Output: reports/experiences/p5_recalibration.json
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from importlib import import_module  # noqa: E402

TARGET = 1 - C.ALPHA
STEP_NS = 10 * 60 * 10**9
PIS = [0.01, 0.001]
DETS = ["AE reconstruction", "IF ACP(32)"]


def psi10(ref, cur):
    edges = np.quantile(ref, np.linspace(0, 1, 11))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def evaluate(pred, y, days, D):
    out = {}
    for d in D + ["semaine"]:
        m = np.ones(len(y), bool) if d == "semaine" else days == d
        yy, pp = y[m], pred[m]
        tp = int((pp & (yy == 1)).sum())
        fp = int((pp & (yy == 0)).sum())
        P = int((yy == 1).sum())
        N = int((yy == 0).sum())
        tpr, fpr = tp / P, fp / N
        r = {
            "fpr": fpr,
            "rappel": tpr,
            "precision_observee": tp / (tp + fp) if tp + fp else 0.0,
            "alertes": tp + fp,
            "faux_positifs": fp,
        }
        for pi in PIS:
            den = tpr * pi + fpr * (1 - pi)
            r[f"precision_pi_{pi}"] = tpr * pi / den if den else 0.0
        out[d] = r
    out["semaine"]["alertes_par_jour"] = out["semaine"]["alertes"] / len(D)
    out["semaine"]["faux_positifs_par_jour"] = out["semaine"]["faux_positifs"] / len(D)
    out["semaine"]["ecart_abs_fpr_cible_moyen"] = float(np.mean([abs(out[d]["fpr"] - C.ALPHA) for d in D]))
    return out


def sliding(score_va, score_te, ts, y, N, validated):
    """Threshold = quantile of the last N flows (benign only if validated); 10-minute step."""
    order = np.argsort(ts, kind="stable")
    hist_mask = (y[order] == 0) if validated else np.ones(len(order), bool)
    hist = np.concatenate([score_va, score_te[order][hist_mask]])
    ts_hist = ts[order][hist_mask]
    pred = np.zeros(len(score_te), bool)
    for a in np.arange(ts.min(), ts.max() + STEP_NS, STEP_NS):
        sel = (ts >= a) & (ts < a + STEP_NS)
        if not sel.any():
            continue
        p = len(score_va) + np.searchsorted(ts_hist, a, side="left")
        window = hist[max(0, p - N) : p]
        pred[sel] = score_te[sel] >= np.quantile(window, TARGET)
    return pred


def main():
    _, final_drop, final_cfg = import_module("12_ablation_fuite").final_config()
    meta = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_test_meta.npz"))
    y, ts = meta["y"], meta["ts"]
    days = pd.to_datetime(ts).date.astype(str)
    D = sorted(set(days))
    R = {"configuration_finale": final_cfg, "alpha_cible": C.ALPHA, "jours": D, "politiques": {}}
    out = os.path.join(C.REPORT_DIR, "p5_recalibration.json")
    acc = {}

    def add(name, det, res):
        acc.setdefault(det, {}).setdefault(name, []).append(res)

    def dump(trig_log):
        for det, pols in acc.items():
            R["politiques"][det] = {
                name: {
                    d: {k: C.summarize([r[d][k] for r in rows]) for k in rows[0][d]} for d in D + ["semaine"]
                }
                for name, rows in pols.items()
            }
        R["declenchements"] = trig_log
        json.dump(R, open(out, "w"), indent=2, ensure_ascii=False)

    for seed in C.SEEDS:
        z = np.load(os.path.join(C.SCORE_DIR, f"p1_{final_cfg}_s{seed}.npz"))
        rng = np.random.default_rng(seed)
        for det in DETS:
            va, te = z[f"{det}|va"], z[f"{det}|te"]
            add("S0_statique", det, evaluate(te >= np.quantile(va, TARGET), y, days, D))
            for N in (5000, 50000):
                add(f"S1_glissante_validee_N{N}", det, evaluate(sliding(va, te, ts, y, N, True), y, days, D))
                add(f"S2_glissante_brute_N{N}", det, evaluate(sliding(va, te, ts, y, N, False), y, days, D))
            for n in (1000, 5000, 20000):
                pred = np.zeros(len(te), bool)
                prev = va
                for d in D:
                    m = days == d
                    ref = prev if len(prev) <= n else rng.choice(prev, n, replace=False)
                    pred[m] = te[m] >= np.quantile(ref, TARGET)
                    prev = te[m & (y == 0)]
                add(f"S3_quotidienne_validee_n{n}", det, evaluate(pred, y, days, D))
        C.log(f"seuils graine {seed}")
    dump([])

    # AE retraining
    df = C.load_flows()
    mat = C.build_matrix(df, drop=final_drop)
    del df
    from tensorflow import keras

    trig_log = []
    for seed in C.SEEDS:
        s = C.split(mat, seed=seed)
        assert np.array_equal(s["yte"], y)
        for policy in ("declencheur_psi", "toujours"):
            rng = np.random.default_rng(seed)
            ae, _, _ = C.train_ae(s["Xtr"], s["Xva"], seed)
            cal = C.recon_error(ae, s["Xva"])
            pred = np.zeros(len(y), bool)
            trace = []
            for i, d in enumerate(D):
                m = days == d
                if i > 0:
                    prev_ben = np.flatnonzero((days == D[i - 1]) & (y == 0))
                    p = psi10(cal, C.recon_error(ae, s["Xte"][prev_ben]))
                    fire = policy == "toujours" or p > 0.1
                    trace.append({"jour": d, "psi_veille": round(p, 4), "reentraine": bool(fire)})
                    pick = rng.permutation(prev_ben)
                    if fire:
                        Xft = np.concatenate([s["Xtr"], s["Xte"][pick[:50000]]])
                        Xho = s["Xte"][pick[50000:70000]]
                        ae.compile(optimizer=keras.optimizers.Adam(1e-4), loss="mse")
                        ae.fit(
                            Xft,
                            Xft,
                            validation_data=(Xho, Xho),
                            epochs=10,
                            batch_size=C.AE_CFG["batch"],
                            verbose=0,
                            callbacks=[keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)],
                        )
                        cal = C.recon_error(ae, Xho)
                    else:
                        cal = C.recon_error(ae, s["Xte"][pick[:20000]])
                pred[m] = C.recon_error(ae, s["Xte"][m]) >= np.quantile(cal, TARGET)
            add(f"R_reentrainement_{policy}", "AE reconstruction", evaluate(pred, y, days, D))
            trig_log.append({"graine": seed, "politique": policy, "trace": trace})
        C.log(f"réentraînement graine {seed}")
        dump(trig_log)
    C.log("terminé")


if __name__ == "__main__":
    main()
