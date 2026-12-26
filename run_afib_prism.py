"""Master BW-AFIB-PRISM Pipeline on Official PhysioNet / Computing in Cardiology Challenge 2017
(Single-Lead 300 Hz AliveCor ECG Atrial Fibrillation Detection, N = 8,528 Recordings).

Strict 5-Fold Stratified Recording-Disjoint CV with Nested Stacking, Nested Prior-Adjusted
F1_3 Decoding, Causal Feature-Block + Waveform Ablations, Shuffled-Target Null Control,
and Out-of-Fold Mondrian Conformal Stroke-Triage Calibration.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from afib_features import CLASS_TO_IDX, CLASSES, extract_recording_features_and_waveform
from afib_metrics import (
    apply_multiclass_simplex_stack,
    compute_cinc2017_metrics,
    fit_multiclass_simplex_stack,
    mondrian_conformal_oof_triage,
    optimize_f1_3_multipliers,
    paired_bootstrap_cinc2017,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RES_DIR = ROOT / "results"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def _worker_extract(args: Tuple[str, str]) -> Tuple[str, Dict[str, float], np.ndarray]:
    rec_id, fpath = args
    feats, wf = extract_recording_features_and_waveform(fpath, target_len=9000)
    return rec_id, feats, wf


def load_or_extract_dataset() -> dict:
    feat_p = CACHE_DIR / "afib2017_features.parquet"
    wf_p = CACHE_DIR / "afib2017_waveforms.npz"
    if feat_p.exists() and wf_p.exists():
        print("[CACHE] Loading cached PhysioNet 2017 physiological features & 300 Hz waveforms...")
        df = pd.read_parquet(feat_p)
        npz = np.load(wf_p, allow_pickle=False)
        return {
            "df": df,
            "y": npz["y"],
            "rec_ids": npz["rec_ids"],
            "W": npz["W"],
        }

    t0 = time.time()
    ref = pd.read_csv(DATA_DIR / "REFERENCE-v3.csv", header=None, names=["rec_id", "label"])
    rec_ids = ref["rec_id"].astype(str).to_numpy()
    y = np.array([CLASS_TO_IDX[lbl.strip()] for lbl in ref["label"]], dtype=np.int64)
    train_dir = DATA_DIR / "training2017"

    tasks = [(rid, str(train_dir / f"{rid}.mat")) for rid in rec_ids]
    print(f"[EXTRACT] Extracting beat-synchronous ECG features + 30s waveforms for {len(tasks)} recordings across CPU cores...")

    rows: List[Dict[str, float]] = [None] * len(tasks)  # type: ignore
    wfs: List[np.ndarray] = [None] * len(tasks)         # type: ignore
    id_to_pos = {rid: i for i, rid in enumerate(rec_ids)}

    n_workers = min(12, max(4, (os.cpu_count() or 8) // 2))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for done_cnt, (rid, fdict, wf) in enumerate(ex.map(_worker_extract, tasks), 1):
            pos = id_to_pos[rid]
            rows[pos] = fdict
            wfs[pos] = wf
            if done_cnt % 2000 == 0 or done_cnt == len(tasks):
                print(f"  Extracted {done_cnt}/{len(tasks)} ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(rows)
    df = df.reindex(sorted(df.columns), axis=1)
    W = np.stack(wfs, axis=0).astype(np.float32)  # (8528, 9000)

    df.to_parquet(feat_p, index=False)
    np.savez_compressed(wf_p, y=y, rec_ids=rec_ids, W=W)
    print(f"[EXTRACT] Done: features={df.shape}, waveforms={W.shape} in {time.time() - t0:.1f}s")
    return {"df": df, "y": y, "rec_ids": rec_ids, "W": W}


def nested_decode_oof(
    y: np.ndarray,
    probs_oof: np.ndarray,
    fold_ids: np.ndarray,
) -> Tuple[np.ndarray, List[List[float]]]:
    """Strictly nested prior-adjusted F1_3 decoding: for each outer fold f, class multipliers
    are fit STRICTLY on outer-training folds (!= f) and applied frozen to outer fold f.
    """
    preds = np.zeros(len(y), dtype=np.int64)
    mults: List[List[float]] = []
    for f in range(5):
        tr = fold_ids != f
        va = fold_ids == f
        m_f = optimize_f1_3_multipliers(y[tr], probs_oof[tr])
        preds[va] = np.argmax(probs_oof[va] * m_f[None, :], axis=1)
        mults.append([float(x) for x in m_f])
    return preds, mults


def fit_oof_lgbm(X: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]], seeds: Tuple[int, ...] = (42, 137)) -> np.ndarray:
    oof = np.zeros((len(y), 4), dtype=np.float64)
    for s in seeds:
        oof_s = np.zeros((len(y), 4), dtype=np.float64)
        for fi, (tr, va) in enumerate(folds):
            # Inner 10% split of outer train for early stopping (ZERO outer-fold peek!)
            skf_in = StratifiedKFold(n_splits=10, shuffle=True, random_state=s + fi)
            in_tr, in_es = next(skf_in.split(X[tr], y[tr]))
            tr_idx, es_idx = tr[in_tr], tr[in_es]
            m = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=4,
                n_estimators=1800,
                learning_rate=0.025,
                num_leaves=31,
                max_depth=7,
                min_child_samples=25,
                subsample=0.80,
                subsample_freq=1,
                colsample_bytree=0.55,
                reg_alpha=0.8,
                reg_lambda=3.0,
                random_state=s + fi,
                n_jobs=-1,
                verbose=-1,
            )
            m.fit(
                X[tr_idx], y[tr_idx],
                eval_set=[(X[es_idx], y[es_idx])],
                callbacks=[lgb.early_stopping(70, verbose=False)],
            )
            oof_s[va] = m.predict_proba(X[va])
        oof += oof_s / len(seeds)
    return oof


def fit_oof_catboost(X: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]], seeds: Tuple[int, ...] = (42, 137)) -> np.ndarray:
    oof = np.zeros((len(y), 4), dtype=np.float64)
    for s in seeds:
        oof_s = np.zeros((len(y), 4), dtype=np.float64)
        for fi, (tr, va) in enumerate(folds):
            skf_in = StratifiedKFold(n_splits=10, shuffle=True, random_state=s + fi)
            in_tr, in_es = next(skf_in.split(X[tr], y[tr]))
            tr_idx, es_idx = tr[in_tr], tr[in_es]
            m = CatBoostClassifier(
                loss_function="MultiClass",
                iterations=2400,
                learning_rate=0.035,
                depth=6,
                l2_leaf_reg=5.0,
                rsm=0.60,
                random_seed=s + fi,
                early_stopping_rounds=90,
                thread_count=-1,
                verbose=False,
            )
            m.fit(X[tr_idx], y[tr_idx], eval_set=(X[es_idx], y[es_idx]), use_best_model=True)
            oof_s[va] = m.predict_proba(X[va])
        oof += oof_s / len(seeds)
    return oof


def fit_oof_xgboost(X: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]], seeds: Tuple[int, ...] = (42, 137)) -> np.ndarray:
    oof = np.zeros((len(y), 4), dtype=np.float64)
    for s in seeds:
        oof_s = np.zeros((len(y), 4), dtype=np.float64)
        for fi, (tr, va) in enumerate(folds):
            skf_in = StratifiedKFold(n_splits=10, shuffle=True, random_state=s + fi)
            in_tr, in_es = next(skf_in.split(X[tr], y[tr]))
            tr_idx, es_idx = tr[in_tr], tr[in_es]
            m = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=4,
                n_estimators=1800,
                learning_rate=0.025,
                max_depth=6,
                min_child_weight=6.0,
                subsample=0.80,
                colsample_bytree=0.50,
                reg_alpha=0.8,
                reg_lambda=4.0,
                tree_method="hist",
                eval_metric="mlogloss",
                early_stopping_rounds=70,
                random_state=s + fi,
                n_jobs=-1,
            )
            m.fit(X[tr_idx], y[tr_idx], eval_set=[(X[es_idx], y[es_idx])], verbose=False)
            oof_s[va] = m.predict_proba(X[va])
        oof += oof_s / len(seeds)
    return oof


def fit_oof_extratrees(X: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    oof = np.zeros((len(y), 4), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("et", ExtraTreesClassifier(
                n_estimators=600,
                max_features="sqrt",
                min_samples_leaf=2,
                random_state=42 + fi,
                n_jobs=-1,
            )),
        ])
        pipe.fit(X[tr], y[tr])
        oof[va] = pipe.predict_proba(X[va])
    return oof


def fit_oof_logreg(X: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    oof = np.zeros((len(y), 4), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("lr", LogisticRegression(C=0.3, max_iter=1000)),
        ])
        pipe.fit(X[tr], y[tr])
        oof[va] = pipe.predict_proba(X[va])
    return oof


def main() -> None:
    t_start = time.time()
    ds = load_or_extract_dataset()
    df, y, rec_ids, W = ds["df"], ds["y"], ds["rec_ids"], ds["W"]
    assert len(rec_ids) == len(set(rec_ids)) == 8528

    cols_all = list(df.columns)
    cols_rr = [c for c in cols_all if c.startswith("rr_")]
    cols_freq = [c for c in cols_all if c.startswith("freq_")]
    cols_morph = [c for c in cols_all if c.startswith("morph_")]
    cols_sqi = [c for c in cols_all if c.startswith("sqi_")]
    print(f"[DATA] N={len(y)} | Classes: { {CLASSES[c]: int(np.sum(y==c)) for c in range(4)} }")
    print(f"[FEATS] Total={len(cols_all)} | rr={len(cols_rr)}, freq={len(cols_freq)}, morph={len(cols_morph)}, sqi={len(cols_sqi)}")

    X = df.to_numpy(dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    folds = list(skf.split(X, y))
    fold_ids = np.zeros(len(y), dtype=np.int64)
    for fi, (_, va) in enumerate(folds):
        fold_ids[va] = fi

    oof_probs: Dict[str, np.ndarray] = {}
    oof_preds_raw: Dict[str, np.ndarray] = {}
    oof_preds_dec: Dict[str, np.ndarray] = {}
    metrics_raw: Dict[str, dict] = {}
    metrics_dec: Dict[str, dict] = {}

    def _register(name: str, probs: np.ndarray) -> None:
        oof_probs[name] = probs
        p_raw = np.argmax(probs, axis=1)
        p_dec, _ = nested_decode_oof(y, probs, fold_ids)
        oof_preds_raw[name] = p_raw
        oof_preds_dec[name] = p_dec
        metrics_raw[name] = compute_cinc2017_metrics(y, p_raw, probs)
        metrics_dec[name] = compute_cinc2017_metrics(y, p_dec, probs)
        md = metrics_dec[name]
        mr = metrics_raw[name]
        print(
            f"  {name:24s} | Raw F1_3={mr['official_f1_3']:.4f} | Nested-Dec F1_3={md['official_f1_3']:.4f} "
            f"(N={md['f1_N']:.3f}, A={md['f1_A']:.3f}, O={md['f1_O']:.3f}, ~={md['f1_noisy']:.3f}) | "
            f"Macro4={md['macro_f1_4']:.4f} | AF-AUC={md['afib_auroc']:.4f}"
        )

    # --- Stage 1: Baselines & Causal Feature-Block Ablations ---
    print("\n[STAGE 1] Training Linear Baseline & Causal Feature-Block Ablations (5-fold recording-disjoint CV)...")
    _register("B0_LogReg_L2", fit_oof_logreg(X, y, folds))

    ablation_blocks = {
        "Abl_RR_Only": cols_rr,
        "Abl_RR_Plus_Freq": cols_rr + cols_freq,
        "Abl_RR_Freq_Morph": cols_rr + cols_freq + cols_morph,
    }
    ablation_probs: Dict[str, np.ndarray] = {}
    ablation_metrics: Dict[str, dict] = {}
    for aname, acols in ablation_blocks.items():
        p_ab = fit_oof_lgbm(df[acols].to_numpy(dtype=np.float32), y, folds, seeds=(42,))
        ablation_probs[aname] = p_ab
        p_dec, _ = nested_decode_oof(y, p_ab, fold_ids)
        ablation_metrics[aname] = compute_cinc2017_metrics(y, p_dec, p_ab)
        m = ablation_metrics[aname]
        print(f"  {aname:24s} ({len(acols):3d} feats) | Nested F1_3={m['official_f1_3']:.4f} | Macro4={m['macro_f1_4']:.4f} | AF-AUC={m['afib_auroc']:.4f}")

    # --- Stage 2: Four Tabular Physiological Families ---
    print("\n[STAGE 2] Training Orthogonal Tabular Families (ExtraTrees, LightGBM, CatBoost, XGBoost)...")
    t1 = time.time()
    _register("F1_ExtraTrees", fit_oof_extratrees(X, y, folds))
    print(f"    ExtraTrees done in {time.time()-t1:.1f}s")
    t1 = time.time()
    _register("F2_LightGBM", fit_oof_lgbm(X, y, folds, seeds=(42, 137)))
    print(f"    LightGBM done in {time.time()-t1:.1f}s")
    t1 = time.time()
    _register("F3_CatBoost", fit_oof_catboost(X, y, folds, seeds=(42, 137)))
    print(f"    CatBoost done in {time.time()-t1:.1f}s")
    t1 = time.time()
    _register("F4_XGBoost", fit_oof_xgboost(X, y, folds, seeds=(42, 137)))
    print(f"    XGBoost done in {time.time()-t1:.1f}s")

    # --- Stage 3: Deep Multi-Scale SE-ResNet1D Directly on Raw 300 Hz ECG Waveforms ---
    from afib_resnet1d import select_safe_device, train_eval_seresnet_fold
    dev = select_safe_device(min_free_mb=2200)
    print(f"\n[STAGE 3] Training Multi-Scale SE-ResNet1D on 300 Hz ECG Waveforms (device={dev})...")
    # Compact 24 physiological + SQI scalars for auxiliary conditioning (standardized strictly per train fold)
    aux_cols = [
        "rr_nrmssd", "rr_cv", "rr_sd1_sd2", "rr_cosen", "rr_lorenz_2d_entropy", "rr_drr_acf1",
        "rr_pnn50", "rr_hr_mean", "rr_hr_std", "rr_valid_frac", "rr_beats_per_sec", "rr_duration_sec",
        "freq_atrial_4_10_ratio", "freq_p_4_10_fwave", "freq_spec_entropy",
        "morph_tmpl_corr_mean", "morph_tmpl_corr_q10", "morph_p_coherence_mean", "morph_p_amp_ratio", "morph_qrs_fwhm_ms",
        "sqi_bsqi", "sqi_emg_hf_ratio", "sqi_baseline_wander_ratio", "sqi_win_std_max_med",
    ]
    A_aux = df[aux_cols].to_numpy(dtype=np.float32)

    # First: pure waveform SE-ResNet1D (zero tabular aux features: clean waveform ablation!)
    t1 = time.time()
    n_ep_gpu = 26 if dev.type == "cuda" else 14
    bs_gpu = 64 if dev.type == "cuda" else 96
    oof_res_pure = np.zeros((len(y), 4), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        f_t0 = time.time()
        oof_res_pure[va] = train_eval_seresnet_fold(
            W[tr], None, y[tr], W[va], None,
            seed=2026 + fi * 13, epochs=n_ep_gpu, swa_last=4, batch_size=bs_gpu, lr=2.0e-3, device=dev,
        )
        f_m = compute_cinc2017_metrics(y[va], np.argmax(oof_res_pure[va], axis=1), oof_res_pure[va])
        print(f"    [F5_SE_ResNet1D Pure-WF] Fold {fi+1}/5 F1_3={f_m['official_f1_3']:.4f} | AF-AUC={f_m['afib_auroc']:.4f} ({time.time()-f_t0:.1f}s)")
    _register("F5_SE_ResNet1D_PureWF", oof_res_pure)
    print(f"    SE-ResNet1D Pure-WF done in {time.time()-t1:.1f}s")

    # Second: physiology-conditioned SE-ResNet1D (waveform + 24 Beat/SQI scalars)
    t1 = time.time()
    oof_res_hyb = np.zeros((len(y), 4), dtype=np.float64)
    for fi, (tr, va) in enumerate(folds):
        f_t0 = time.time()
        oof_res_hyb[va] = train_eval_seresnet_fold(
            W[tr], A_aux[tr], y[tr], W[va], A_aux[va],
            seed=3026 + fi * 19, epochs=n_ep_gpu, swa_last=4, batch_size=bs_gpu, lr=2.0e-3, device=dev,
        )
        f_m = compute_cinc2017_metrics(y[va], np.argmax(oof_res_hyb[va], axis=1), oof_res_hyb[va])
        print(f"    [F6_SE_ResNet1D+Phys]    Fold {fi+1}/5 F1_3={f_m['official_f1_3']:.4f} | AF-AUC={f_m['afib_auroc']:.4f} ({time.time()-f_t0:.1f}s)")
    _register("F6_SE_ResNet1D_Phys", oof_res_hyb)
    print(f"    SE-ResNet1D+Phys done in {time.time()-t1:.1f}s")

    # --- Stage 4: Strictly Nested Multi-Family Simplex Stack + Prior-Adjusted F1_3 Decoding ---
    print("\n[STAGE 4] Strictly Nested Out-of-Fold Simplex Stacking & F1_3 Decoding (BW-AFIB-PRISM)...")
    stack_families = [
        "F1_ExtraTrees", "F2_LightGBM", "F3_CatBoost", "F4_XGBoost",
        "F5_SE_ResNet1D_PureWF", "F6_SE_ResNet1D_Phys",
    ]
    oof_prism = np.zeros((len(y), 4), dtype=np.float64)
    oof_prism_dec = np.zeros(len(y), dtype=np.int64)
    fold_weights = []
    fold_temps = []
    fold_mults = []

    for fi in range(5):
        tr = fold_ids != fi
        va = fold_ids == fi
        tr_list = [oof_probs[k][tr] for k in stack_families]
        va_list = [oof_probs[k][va] for k in stack_families]
        w_f, t_f = fit_multiclass_simplex_stack(y[tr], tr_list, l2_reg=0.002)
        p_tr_mix = apply_multiclass_simplex_stack(tr_list, w_f, t_f)
        p_va_mix = apply_multiclass_simplex_stack(va_list, w_f, t_f)
        m_f = optimize_f1_3_multipliers(y[tr], p_tr_mix)
        oof_prism[va] = p_va_mix
        oof_prism_dec[va] = np.argmax(p_va_mix * m_f[None, :], axis=1)
        fold_weights.append([float(x) for x in w_f])
        fold_temps.append(float(t_f))
        fold_mults.append([float(x) for x in m_f])

    mean_weights = {stack_families[i]: float(np.mean([fw[i] for fw in fold_weights])) for i in range(len(stack_families))}
    print(f"  Mean nested simplex weights: { {k: round(v, 4) for k, v in mean_weights.items()} }")
    oof_probs["BW_AFIB_PRISM"] = oof_prism
    oof_preds_raw["BW_AFIB_PRISM"] = np.argmax(oof_prism, axis=1)
    oof_preds_dec["BW_AFIB_PRISM"] = oof_prism_dec
    metrics_raw["BW_AFIB_PRISM"] = compute_cinc2017_metrics(y, oof_preds_raw["BW_AFIB_PRISM"], oof_prism)
    metrics_dec["BW_AFIB_PRISM"] = compute_cinc2017_metrics(y, oof_prism_dec, oof_prism)
    md = metrics_dec["BW_AFIB_PRISM"]
    mr = metrics_raw["BW_AFIB_PRISM"]
    print(
        f"  {'BW_AFIB_PRISM':24s} | Raw F1_3={mr['official_f1_3']:.4f} | Nested-Dec F1_3={md['official_f1_3']:.4f} "
        f"(N={md['f1_N']:.4f}, A={md['f1_A']:.4f}, O={md['f1_O']:.4f}, ~={md['f1_noisy']:.4f}) | "
        f"Macro4={md['macro_f1_4']:.4f} | AF-Se={md['afib_sensitivity']:.4f} | AF-Sp={md['afib_specificity']:.4f} | AF-AUC={md['afib_auroc']:.4f}"
    )

    # Tabular-only 4-family stack ablation (isolates exact deep waveform SE-ResNet1D contribution!)
    tab_families = ["F1_ExtraTrees", "F2_LightGBM", "F3_CatBoost", "F4_XGBoost"]
    oof_tab_stack = np.zeros((len(y), 4), dtype=np.float64)
    oof_tab_dec = np.zeros(len(y), dtype=np.int64)
    for fi in range(5):
        tr, va = fold_ids != fi, fold_ids == fi
        w_f, t_f = fit_multiclass_simplex_stack(y[tr], [oof_probs[k][tr] for k in tab_families], l2_reg=0.002)
        p_tr_m = apply_multiclass_simplex_stack([oof_probs[k][tr] for k in tab_families], w_f, t_f)
        p_va_m = apply_multiclass_simplex_stack([oof_probs[k][va] for k in tab_families], w_f, t_f)
        m_f = optimize_f1_3_multipliers(y[tr], p_tr_m)
        oof_tab_stack[va] = p_va_m
        oof_tab_dec[va] = np.argmax(p_va_m * m_f[None, :], axis=1)
    oof_probs["Abl_Tabular4_Stack"] = oof_tab_stack
    oof_preds_dec["Abl_Tabular4_Stack"] = oof_tab_dec
    metrics_dec["Abl_Tabular4_Stack"] = compute_cinc2017_metrics(y, oof_tab_dec, oof_tab_stack)
    mt = metrics_dec["Abl_Tabular4_Stack"]
    print(f"  {'Abl_Tabular4_Stack':24s} | Nested-Dec F1_3={mt['official_f1_3']:.4f} | Macro4={mt['macro_f1_4']:.4f} | AF-AUC={mt['afib_auroc']:.4f}")

    # --- Stage 5: Paired Stratified Bootstrap Significance Tests (B=1,000) ---
    print("\n[STAGE 5] Paired Stratified Bootstrap (B=1,000) BW-AFIB-PRISM vs All Baselines & Families...")
    comparisons = {}
    targets = [
        "B0_LogReg_L2", "F1_ExtraTrees", "F2_LightGBM", "F3_CatBoost",
        "F4_XGBoost", "F5_SE_ResNet1D_PureWF", "F6_SE_ResNet1D_Phys", "Abl_Tabular4_Stack",
    ]
    for tgt in targets:
        bs = paired_bootstrap_cinc2017(
            y, oof_preds_dec["BW_AFIB_PRISM"], oof_preds_dec[tgt],
            oof_probs["BW_AFIB_PRISM"], oof_probs[tgt],
            n_boot=1000, seed=20261226,
        )
        comparisons[tgt] = bs
        print(
            f"  BW_AFIB_PRISM vs {tgt:22s} | dF1_3={bs['delta_official_f1_3']['mean_diff']:+.4f} "
            f"(p={bs['delta_official_f1_3']['p_two_sided']:.3e}) | "
            f"dMacro4={bs['delta_macro_f1_4']['mean_diff']:+.4f} | "
            f"dAF-AUC={bs['delta_afib_auroc']['mean_diff']:+.4f} (p={bs['delta_afib_auroc']['p_two_sided']:.3e})"
        )

    # --- Stage 6: Out-of-Fold Mondrian Conformal Stroke-Triage Sets ---
    print("\n[STAGE 6] Strictly Out-of-Fold Mondrian Conformal Stroke-Triage Calibration...")
    conformal = {}
    for alpha in (0.10, 0.05):
        cr = mondrian_conformal_oof_triage(y, oof_probs["BW_AFIB_PRISM"], fold_ids, alpha=alpha)
        conformal[f"alpha_{alpha:.2f}"] = cr
        print(
            f"  alpha={alpha:.2f} (target {1-alpha:.0%}) | Cov_all={cr['cov_overall']*100:.2f}% | "
            f"Cov(N)={cr['cov_N']*100:.2f}%, Cov(A/AFib)={cr['cov_A_afib']*100:.2f}%, "
            f"Cov(O)={cr['cov_O_other']*100:.2f}%, Cov(~)={cr['cov_noisy']*100:.2f}% | "
            f"Singleton={cr['rate_singleton']*100:.2f}% | Auto-Normal AFib-miss={cr['singleton_normal_afib_miss_rate']*100:.3f}%"
        )

    # --- Stage 7: 5-Permutation Shuffled-Target Null Control (OP-16) ---
    print("\n[STAGE 7] Running 5-Permutation Shuffled-Target Null Control...")
    null_aucs = {}
    null_f13s = {}
    for ns in range(100, 105):
        rng_n = np.random.default_rng(ns)
        y_perm = rng_n.permutation(y)
        # Fit on shuffled labels inside same 5 folds, score against TRUE y
        oof_n = np.zeros((len(y), 4), dtype=np.float64)
        for fi, (tr, va) in enumerate(folds):
            m = lgb.LGBMClassifier(
                objective="multiclass", num_class=4, n_estimators=80, learning_rate=0.05,
                num_leaves=15, min_child_samples=40, colsample_bytree=0.5, random_state=ns + fi,
                n_jobs=-1, verbose=-1,
            )
            m.fit(X[tr], y_perm[tr])
            oof_n[va] = m.predict_proba(X[va])
        mn = compute_cinc2017_metrics(y, np.argmax(oof_n, axis=1), oof_n)
        null_aucs[f"seed_{ns}"] = mn["afib_auroc"]
        null_f13s[f"seed_{ns}"] = mn["official_f1_3"]
    print(f"  5-Perm Null AFib AUROC = {np.mean(list(null_aucs.values())):.4f} +/- {np.std(list(null_aucs.values())):.4f} | Mean F1_3 = {np.mean(list(null_f13s.values())):.4f}")

    # --- Save Full Out-of-Fold Predictions CSV & Summary JSON ---
    pred_df = pd.DataFrame({"rec_id": rec_ids, "y_true": y, "fold": fold_ids})
    for name, pr in oof_probs.items():
        for ci, cname in enumerate(("N", "A", "O", "Noisy")):
            pred_df[f"prob_{name}_{cname}"] = pr[:, ci]
        pred_df[f"pred_{name}_dec"] = oof_preds_dec[name]
    pred_csv = RES_DIR / "oof_predictions_cinc2017.csv"
    pred_df.to_csv(pred_csv, index=False)

    summary = {
        "benchmark": "Official PhysioNet / Computing in Cardiology Challenge 2017 (Single-Lead ECG AFib Detection)",
        "method": "BW-AFIB-PRISM",
        "date": "2026-12-26",
        "dataset": {
            "n_recordings": int(len(y)),
            "unique_recordings": int(len(set(rec_ids))),
            "n_folds": 5,
            "class_counts": {CLASSES[c]: int(np.sum(y == c)) for c in range(4)},
            "device_resnet1d": str(dev),
        },
        "feature_counts": {
            "total": len(cols_all),
            "rr": len(cols_rr),
            "freq": len(cols_freq),
            "morph": len(cols_morph),
            "sqi": len(cols_sqi),
        },
        "nested_stacking": {
            "families": stack_families,
            "mean_simplex_weights": mean_weights,
            "per_fold_weights": fold_weights,
            "per_fold_temperatures": fold_temps,
            "per_fold_f1_3_multipliers": fold_mults,
        },
        "oof_metrics_raw_argmax": metrics_raw,
        "oof_metrics_nested_f1_3_decoded": metrics_dec,
        "oof_feature_block_ablations": ablation_metrics,
        "paired_bootstrap_1000_vs_prism": comparisons,
        "mondrian_conformal_stroke_triage": conformal,
        "null_shuffled_target_5perm": {
            "per_seed_afib_auroc": null_aucs,
            "mean_afib_auroc": float(np.mean(list(null_aucs.values()))),
            "std_afib_auroc": float(np.std(list(null_aucs.values()))),
            "per_seed_f1_3": null_f13s,
            "mean_f1_3": float(np.mean(list(null_f13s.values()))),
        },
        "published_reference_context": {
            "cinc2017_winning_official_f1_3_approx": 0.83,
            "notes": "2017 CinC Challenge winners scored ~0.83 on hidden test; our 5-fold recording-disjoint CV uses the exact official 8,528-recording training2017 corpus and REFERENCE-v3.csv labels.",
        },
        "artifacts": {
            "oof_predictions_csv": {
                "path": str(pred_csv),
                "bytes": pred_csv.stat().st_size,
                "sha256": hashlib.sha256(pred_csv.read_bytes()).hexdigest(),
            },
        },
        "runtime_sec": round(time.time() - t_start, 2),
    }

    sum_path = RES_DIR / "bw_afib_prism_summary.json"
    s_txt = json.dumps(summary, indent=2) + "\n"
    assert "\u2014" not in s_txt
    sum_path.write_text(s_txt, encoding="utf-8")
    print(f"\n[DONE] Saved BW-AFIB-PRISM summary -> {sum_path} ({time.time() - t_start:.1f}s total)")


if __name__ == "__main__":
    main()
