"""Official PhysioNet / Computing in Cardiology Challenge 2017 evaluation metrics,
nested F1_3 prior-adjusted decoding, paired bootstrap significance tests, and
Mondrian Conformal Stroke-Triage calibration.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import confusion_matrix, f1_score, log_loss, roc_auc_score

CLASSES = ("N", "A", "O", "~")
N_CLASSES = 4


def compute_cinc2017_metrics(y_true: np.ndarray, y_pred: np.ndarray, probs: np.ndarray | None = None) -> Dict[str, float]:
    """Exact official PhysioNet CinC 2017 scoring metric:
        F1_3 = (F1_N + F1_A + F1_O) / 3
    computed from the full 4x4 confusion matrix including Noisy ('~').
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])

    f1s = {}
    for idx, cname in enumerate(CLASSES):
        tp = float(cm[idx, idx])
        row_sum = float(cm[idx, :].sum())
        col_sum = float(cm[:, idx].sum())
        f1s[cname] = (2.0 * tp / (row_sum + col_sum)) if (row_sum + col_sum) > 0 else 0.0

    f1_3 = (f1s["N"] + f1s["A"] + f1s["O"]) / 3.0
    f1_4 = (f1s["N"] + f1s["A"] + f1s["O"] + f1s["~"]) / 4.0

    # AFib binary clinical operating metrics (class 1 = 'A' vs all others)
    af_tp = float(cm[1, 1])
    af_fn = float(cm[1, :].sum() - af_tp)
    af_fp = float(cm[:, 1].sum() - af_tp)
    af_tn = float(cm.sum() - af_tp - af_fn - af_fp)
    af_se = af_tp / (af_tp + af_fn) if (af_tp + af_fn) > 0 else 0.0
    af_sp = af_tn / (af_tn + af_fp) if (af_tn + af_fp) > 0 else 0.0
    af_ppv = af_tp / (af_tp + af_fp) if (af_tp + af_fp) > 0 else 0.0

    out = {
        "official_f1_3": float(f1_3),
        "macro_f1_4": float(f1_4),
        "f1_N": float(f1s["N"]),
        "f1_A": float(f1s["A"]),
        "f1_O": float(f1s["O"]),
        "f1_noisy": float(f1s["~"]),
        "accuracy": float(np.mean(y_true == y_pred)),
        "afib_sensitivity": float(af_se),
        "afib_specificity": float(af_sp),
        "afib_ppv": float(af_ppv),
    }

    if probs is not None:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        p = p / np.sum(p, axis=1, keepdims=True)
        out["afib_auroc"] = float(roc_auc_score((y_true == 1).astype(np.int64), p[:, 1]))
        out["macro_ovr_auroc"] = float(roc_auc_score(y_true, p, multi_class="ovr", average="macro"))
        out["multiclass_logloss"] = float(log_loss(y_true, p, labels=[0, 1, 2, 3]))
        # Multiclass Brier score
        y_oh = np.eye(N_CLASSES, dtype=np.float64)[y_true]
        out["multiclass_brier"] = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    return out


def optimize_f1_3_multipliers(y_tr: np.ndarray, p_tr: np.ndarray, seed: int = 42) -> np.ndarray:
    """Coordinate-ascent + Nelder-Mead optimization of class multipliers c = [1.0, c_A, c_O, c_~]
    maximizing exact official CinC-2017 F1_3 STRICTLY on training fold OOF probabilities.
    """
    y_tr = np.asarray(y_tr, dtype=np.int64)
    p_tr = np.asarray(p_tr, dtype=np.float64)

    def _score(mult: np.ndarray) -> float:
        pred = np.argmax(p_tr * mult[None, :], axis=1)
        return compute_cinc2017_metrics(y_tr, pred)["official_f1_3"]

    best_m = np.ones(4, dtype=np.float64)
    best_s = _score(best_m)

    # Coordinate sweep (fast, deterministic, avoids local traps)
    grid = np.linspace(0.55, 1.85, 27)
    for _ in range(3):
        for c in (1, 2, 3):
            cur_best = best_m[c]
            for g in grid:
                cand = best_m.copy()
                cand[c] = g
                sc = _score(cand)
                if sc > best_s + 1e-9:
                    best_s = sc
                    cur_best = g
            best_m[c] = cur_best

    # Fine local polish
    for _ in range(2):
        for c in (1, 2, 3):
            cur_best = best_m[c]
            for g in np.linspace(max(0.4, cur_best - 0.12), cur_best + 0.12, 25):
                cand = best_m.copy()
                cand[c] = g
                sc = _score(cand)
                if sc > best_s + 1e-9:
                    best_s = sc
                    cur_best = g
            best_m[c] = cur_best
    return best_m


def fit_multiclass_simplex_stack(
    y_tr: np.ndarray,
    probs_list: list[np.ndarray],
    l2_reg: float = 0.002,
) -> Tuple[np.ndarray, float]:
    """Fit non-negative simplex weights over K model families + temperature T strictly on training OOF."""
    k = len(probs_list)
    y_tr = np.asarray(y_tr, dtype=np.int64)
    log_ps = [np.log(np.clip(p, 1e-6, 1.0)) for p in probs_list]

    def _obj(params: np.ndarray) -> float:
        w = params[:k]
        temp = params[k]
        logits = np.zeros_like(log_ps[0])
        for i in range(k):
            logits += w[i] * log_ps[i]
        logits = logits / max(temp, 0.2)
        logits -= np.max(logits, axis=1, keepdims=True)
        ex = np.exp(logits)
        q = ex / np.sum(ex, axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(q[np.arange(len(y_tr)), y_tr], 1e-7, 1.0))))
        reg = l2_reg * float(np.sum((w - 1.0 / k) ** 2))
        return nll + reg

    x0 = np.concatenate([np.ones(k) / k, [1.0]])
    bounds = [(0.0, 1.0)] * k + [(0.3, 3.0)]
    cons = {"type": "eq", "fun": lambda p: np.sum(p[:k]) - 1.0}
    res = minimize(_obj, x0=x0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 300, "ftol": 1e-9})
    w_opt = np.clip(res.x[:k], 0.0, 1.0)
    w_opt = w_opt / np.sum(w_opt)
    return w_opt, float(res.x[k])


def apply_multiclass_simplex_stack(probs_list: list[np.ndarray], weights: np.ndarray, temp: float) -> np.ndarray:
    logits = np.zeros_like(probs_list[0], dtype=np.float64)
    for w, p in zip(weights, probs_list):
        logits += w * np.log(np.clip(p, 1e-6, 1.0))
    logits = logits / max(temp, 0.2)
    logits -= np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits)
    return ex / np.sum(ex, axis=1, keepdims=True)


def paired_bootstrap_cinc2017(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 20261226,
) -> Dict[str, Dict[str, float]]:
    """Stratified paired bootstrap comparing Model A vs Model B on official F1_3, Macro-F1_4, AFib AUROC."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    qa = np.asarray(prob_a, dtype=np.float64)
    qb = np.asarray(prob_b, dtype=np.float64)
    cls_idx = [np.where(y == c)[0] for c in range(N_CLASSES)]

    d_f13, d_f14, d_af_auc = [], [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in cls_idx])
        yb = y[idx]
        ma = compute_cinc2017_metrics(yb, pa[idx])
        mb = compute_cinc2017_metrics(yb, pb[idx])
        d_f13.append(ma["official_f1_3"] - mb["official_f1_3"])
        d_f14.append(ma["macro_f1_4"] - mb["macro_f1_4"])
        d_af_auc.append(
            roc_auc_score((yb == 1).astype(np.int64), qa[idx, 1])
            - roc_auc_score((yb == 1).astype(np.int64), qb[idx, 1])
        )

    def _summ(arr: list) -> Dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        p_neg = float(np.mean(a <= 0.0))
        return {
            "mean_diff": float(a.mean()),
            "ci95_lo": float(np.percentile(a, 2.5)),
            "ci95_hi": float(np.percentile(a, 97.5)),
            "p_two_sided": float(min(1.0, 2.0 * min(p_neg, 1.0 - p_neg))),
        }

    return {
        "delta_official_f1_3": _summ(d_f13),
        "delta_macro_f1_4": _summ(d_f14),
        "delta_afib_auroc": _summ(d_af_auc),
    }


def mondrian_conformal_oof_triage(
    y_true: np.ndarray,
    probs_oof: np.ndarray,
    fold_ids: np.ndarray,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """Strictly out-of-fold 4-class Mondrian Conformal Prediction for wearable ECG stroke triage.
    For each outer fold f, class-conditional quantiles q_c are calibrated strictly on folds != f,
    then applied to fold f. Guarantees class-conditional coverage (especially AFib class 'A'!).
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(probs_oof, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    n = len(y)
    in_set = np.zeros((n, N_CLASSES), dtype=bool)

    for f in np.unique(fold_ids):
        cal_m = fold_ids != f
        tst_m = fold_ids == f
        for c in range(N_CLASSES):
            s_cal = 1.0 - p[cal_m & (y == c), c]
            nc = len(s_cal)
            lvl = min(1.0, math.ceil((nc + 1) * (1.0 - alpha)) / max(nc, 1))
            qc = float(np.quantile(s_cal, lvl, method="higher"))
            in_set[tst_m, c] = (1.0 - p[tst_m, c]) <= qc

    set_sizes = in_set.sum(axis=1)
    cov_per_class = {
        CLASSES[c]: float(np.mean(in_set[y == c, c])) for c in range(N_CLASSES)
    }
    cov_overall = float(np.mean(in_set[np.arange(n), y]))
    afib_contained_rate = float(np.mean(in_set[:, 1]))
    singleton_normal = (set_sizes == 1) & in_set[:, 0]
    singleton_afib = (set_sizes == 1) & in_set[:, 1]

    return {
        "alpha": float(alpha),
        "target_coverage": float(1.0 - alpha),
        "cov_overall": cov_overall,
        "cov_N": cov_per_class["N"],
        "cov_A_afib": cov_per_class["A"],
        "cov_O_other": cov_per_class["O"],
        "cov_noisy": cov_per_class["~"],
        "avg_set_size": float(np.mean(set_sizes)),
        "rate_singleton": float(np.mean(set_sizes == 1)),
        "rate_empty": float(np.mean(set_sizes == 0)),
        "rate_singleton_normal": float(np.mean(singleton_normal)),
        "singleton_normal_afib_miss_rate": float(np.mean(y[singleton_normal] == 1)) if singleton_normal.any() else 0.0,
        "rate_singleton_afib": float(np.mean(singleton_afib)),
        "singleton_afib_precision": float(np.mean(y[singleton_afib] == 1)) if singleton_afib.any() else 0.0,
        "rate_afib_flagged_in_set": afib_contained_rate,
    }
