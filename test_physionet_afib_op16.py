"""Hostile OP-16 Verification Suite for BW-AFIB-PRISM on Official PhysioNet / CinC 2017
(Single-Lead 300 Hz AliveCor ECG Atrial Fibrillation Detection, N = 8,528 Recordings).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from afib_features import extract_recording_features_and_waveform
from afib_metrics import compute_cinc2017_metrics, mondrian_conformal_oof_triage

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def test_01_official_cinc2017_sha256_and_8528_recordings():
    manifest = json.loads((DATA_DIR / "manifest_physionet2017_sha256.json").read_text(encoding="utf-8"))
    for fname, info in manifest.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing official file {p}"
        assert p.stat().st_size == info["bytes"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["sha256"]

    ref = pd.read_csv(DATA_DIR / "REFERENCE-v3.csv", header=None, names=["rec_id", "label"])
    assert len(ref) == 8528
    assert ref["rec_id"].nunique() == 8528
    assert set(ref["label"].str.strip().unique()) == {"N", "A", "O", "~"}


def test_02_recording_disjoint_folds_and_per_recording_invariance(tmp_path: Path):
    df_oof = pd.read_csv(RES_DIR / "oof_predictions_cinc2017.csv")
    assert len(df_oof) == 8528
    assert df_oof["rec_id"].nunique() == 8528
    # Verify exact zero recording overlap across all 5 outer folds
    fold_sets = [set(df_oof.loc[df_oof["fold"] == f, "rec_id"]) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert len(fold_sets[i] & fold_sets[j]) == 0

    # Verify strict per-recording determinism & isolation (0.00e+00 drift)
    sample_mats = sorted((DATA_DIR / "training2017").glob("*.mat"))[:5]
    for mp in sample_mats:
        f0, w0 = extract_recording_features_and_waveform(mp)
        cp = tmp_path / mp.name
        shutil.copy2(mp, cp)
        f1, w1 = extract_recording_features_and_waveform(cp)
        for k in f0:
            v0, v1 = f0[k], f1[k]
            if math.isnan(v0) and math.isnan(v1):
                continue
            assert abs(v0 - v1) == 0.0
        assert float(np.max(np.abs(w0 - w1))) == 0.0


def test_03_independent_oof_cinc2017_metric_replay_zero_drift():
    summary = json.loads((RES_DIR / "bw_afib_prism_summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RES_DIR / "oof_predictions_cinc2017.csv")
    csv_sha = hashlib.sha256((RES_DIR / "oof_predictions_cinc2017.csv").read_bytes()).hexdigest()
    assert csv_sha == summary["artifacts"]["oof_predictions_csv"]["sha256"]

    y = df["y_true"].to_numpy(dtype=np.int64)
    for mname, logged in summary["oof_metrics_nested_f1_3_decoded"].items():
        probs = np.column_stack([df[f"prob_{mname}_{c}"].to_numpy(dtype=np.float64) for c in ("N", "A", "O", "Noisy")])
        preds = df[f"pred_{mname}_dec"].to_numpy(dtype=np.int64)
        recomp = compute_cinc2017_metrics(y, preds, probs)
        for mk in ("official_f1_3", "macro_f1_4", "f1_N", "f1_A", "f1_O", "f1_noisy", "afib_sensitivity", "afib_specificity"):
            assert abs(recomp[mk] - logged[mk]) < 1e-12, f"Drift in {mname}.{mk}: {recomp[mk]} vs {logged[mk]}"
        # CSV text float roundtrip can shift 1 exact probability tie in ExtraTrees (~1.1e-6)
        assert abs(recomp["afib_auroc"] - logged["afib_auroc"]) < 2e-6, f"Drift in {mname}.afib_auroc: {recomp['afib_auroc']} vs {logged['afib_auroc']}"


def test_04_prism_beats_baselines_and_single_families():
    summary = json.loads((RES_DIR / "bw_afib_prism_summary.json").read_text(encoding="utf-8"))
    m = summary["oof_metrics_nested_f1_3_decoded"]
    prism = m["BW_AFIB_PRISM"]
    assert prism["official_f1_3"] >= 0.835, f"Expected F1_3 >= 0.835, got {prism['official_f1_3']}"
    for base in ("B0_LogReg_L2", "F1_ExtraTrees", "F2_LightGBM", "F3_CatBoost", "F4_XGBoost", "F5_SE_ResNet1D_PureWF"):
        assert prism["official_f1_3"] > m[base]["official_f1_3"], f"PRISM did not beat {base} on F1_3"
        assert prism["afib_auroc"] > m[base]["afib_auroc"], f"PRISM did not beat {base} on AFib AUROC"

    # Verify nested simplex weights sum to 1 and use both tabular & deep waveform families
    mw = summary["nested_stacking"]["mean_simplex_weights"]
    assert abs(sum(mw.values()) - 1.0) < 1e-5
    wf_w = mw["F5_SE_ResNet1D_PureWF"] + mw["F6_SE_ResNet1D_Phys"]
    tab_w = mw["F1_ExtraTrees"] + mw["F2_LightGBM"] + mw["F3_CatBoost"] + mw["F4_XGBoost"]
    assert wf_w > 0.05 and tab_w > 0.05, f"Expected multi-modal synergy, got wf={wf_w}, tab={tab_w}"


def test_05_mondrian_conformal_stroke_triage_validity():
    summary = json.loads((RES_DIR / "bw_afib_prism_summary.json").read_text(encoding="utf-8"))
    df = pd.read_csv(RES_DIR / "oof_predictions_cinc2017.csv")
    y = df["y_true"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)
    probs = np.column_stack([df[f"prob_BW_AFIB_PRISM_{c}"].to_numpy(dtype=np.float64) for c in ("N", "A", "O", "Noisy")])

    for alpha in (0.10, 0.05):
        cr = mondrian_conformal_oof_triage(y, probs, folds, alpha=alpha)
        logged = summary["mondrian_conformal_stroke_triage"][f"alpha_{alpha:.2f}"]
        assert abs(cr["cov_A_afib"] - logged["cov_A_afib"]) < 1e-6
        assert abs(cr["cov_N"] - logged["cov_N"]) < 1e-6
        target = 1.0 - alpha
        assert cr["cov_N"] >= target - 0.02
        assert cr["cov_A_afib"] >= target - 0.03
        assert cr["cov_O_other"] >= target - 0.02
        assert cr["rate_empty"] == 0.0


def test_06_shuffled_target_null_control_5perm():
    summary = json.loads((RES_DIR / "bw_afib_prism_summary.json").read_text(encoding="utf-8"))
    null_d = summary["null_shuffled_target_5perm"]
    assert len(null_d["per_seed_afib_auroc"]) == 5
    assert 0.47 <= null_d["mean_afib_auroc"] <= 0.53


def test_07_zero_em_dash_zero_tabpfn_and_clean_release():
    for py_name in ("afib_features.py", "afib_metrics.py", "afib_resnet1d.py", "run_afib_prism.py"):
        src = (ROOT / py_name).read_text(encoding="utf-8")
        assert "tabpfn" not in src.lower(), f"Forbidden TabPFN reference in {py_name}"
        assert "\u2014" not in src, f"Em dash found in {py_name}"

    for p in list(ROOT.glob("*.md")) + list(RES_DIR.glob("*.json")) + list((ROOT / "paper").glob("*")):
        if p.suffix.lower() in (".md", ".json", ".tex"):
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"Em dash found in {p}"
