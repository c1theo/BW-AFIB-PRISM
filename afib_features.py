"""Strictly per-recording physiological beat-synchronous feature extractor and waveform
preprocessor for the Official PhysioNet / Computing in Cardiology Challenge 2017
(Single-Lead AliveCor 300 Hz ECG Atrial Fibrillation Detection, N = 8,528).

Zero cross-recording leakage: every recording is processed completely independently.
Feature prefixes enable clean causal feature-block ablations:
  - rr_*    : Pan-Tompkins R-peak detection, Poincare/Lorenz 2D dispersion, Sample/Perm Entropy, CosEn
  - freq_*  : Welch PSD bands + QRS-blanked residual TQ-segment atrial f-wave (4-10 Hz) energy
  - morph_* : Beat-aligned median template, P-wave absence & PR-segment inter-beat coherence, QRS/T morphology
  - sqi_*   : Multi-criterion Signal Quality Index (EMG/baseline/powerline/clipping/flatline/bSQI)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, filtfilt, find_peaks, hilbert, welch

FS = 300.0
CLASSES = ("N", "A", "O", "~")
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_ecg_mat(filepath: str | Path) -> np.ndarray:
    mat = loadmat(str(filepath))
    sig = np.asarray(mat["val"], dtype=np.float64).squeeze()
    if sig.ndim != 1:
        sig = sig.reshape(-1)
    return sig


def _bandpass(sig: np.ndarray, lo: float, hi: float, fs: float = FS, order: int = 3) -> np.ndarray:
    nyq = 0.5 * fs
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    padlen = min(len(sig) - 1, 3 * max(len(a), len(b)))
    if padlen < 1:
        return sig.copy()
    return filtfilt(b, a, sig, padlen=padlen)


def _orient_polarity(bp_sig: np.ndarray) -> Tuple[np.ndarray, float]:
    """Detect inverted AliveCor handheld lead polarity and orient dominant QRS peaks upward."""
    p99 = float(np.percentile(bp_sig, 99.2))
    p01 = float(np.percentile(bp_sig, 0.8))
    med = float(np.median(bp_sig))
    pos_exc = abs(p99 - med)
    neg_exc = abs(med - p01)
    is_inv = 1.0 if neg_exc > 1.25 * pos_exc else 0.0
    if is_inv > 0.5:
        return -bp_sig, 1.0
    return bp_sig, 0.0


def detect_r_peaks_pan_tompkins(bp_oriented: np.ndarray, fs: float = FS) -> np.ndarray:
    """Neurokit-free exact Pan-Tompkins R-peak detector with local R-peak refinement."""
    n = len(bp_oriented)
    if n < int(fs * 2.0):
        return np.array([], dtype=np.int64)
    qrs = _bandpass(bp_oriented, 5.0, 18.0, fs=fs, order=2)
    diff = np.diff(qrs, prepend=qrs[0])
    sq = diff * diff
    win = max(3, int(round(0.150 * fs)))
    kernel = np.ones(win, dtype=np.float64) / win
    mwi = np.convolve(sq, kernel, mode="same")

    # Robust adaptive threshold using trimmed percentiles (resists brief noise spikes)
    p95 = float(np.percentile(mwi, 95))
    p25 = float(np.percentile(mwi, 25))
    thr_h = p25 + 0.18 * max(p95 - p25, 1e-9)
    min_dist = int(round(0.220 * fs))  # Max 272 BPM refractory period
    peaks, _ = find_peaks(mwi, distance=min_dist, height=thr_h, prominence=0.08 * max(p95 - p25, 1e-9))

    # Refine each peak to exact local maximum in bp_oriented within +/- 75 ms
    rad = int(round(0.075 * fs))
    refined = []
    for pk in peaks:
        lo = max(0, pk - rad)
        hi = min(n, pk + rad + 1)
        r_idx = lo + int(np.argmax(bp_oriented[lo:hi]))
        if not refined or (r_idx - refined[-1]) >= min_dist:
            refined.append(r_idx)
        elif bp_oriented[r_idx] > bp_oriented[refined[-1]]:
            refined[-1] = r_idx
    return np.asarray(refined, dtype=np.int64)


def _detect_r_peaks_hilbert(bp_oriented: np.ndarray, fs: float = FS) -> np.ndarray:
    """Independent Hilbert-envelope R-peak detector for bSQI signal quality verification."""
    qrs = _bandpass(bp_oriented, 8.0, 22.0, fs=fs, order=2)
    env = np.abs(hilbert(qrs))
    p95 = float(np.percentile(env, 95))
    p25 = float(np.percentile(env, 25))
    peaks, _ = find_peaks(env, distance=int(round(0.220 * fs)), height=p25 + 0.30 * max(p95 - p25, 1e-9))
    return peaks.astype(np.int64)


def _sample_entropy(x: np.ndarray, m: int = 2, r_abs: float = 0.030) -> float:
    """Fast exact Sample Entropy (with fixed physiological tolerance r_abs=30ms for CosEn)."""
    n = len(x)
    if n < m + 3:
        return float("nan")
    # Limit to 120 beats for O(N^2) speed
    if n > 120:
        x = x[:120]
        n = 120
    xm = np.array([x[i:i + m] for i in range(n - m)], dtype=np.float64)
    xm1 = np.array([x[i:i + m + 1] for i in range(n - m)], dtype=np.float64)
    d_m = np.max(np.abs(xm[:, None, :] - xm[None, :, :]), axis=2)
    d_m1 = np.max(np.abs(xm1[:, None, :] - xm1[None, :, :]), axis=2)
    # Exclude self-matches
    b_cnt = int(np.sum(d_m <= r_abs)) - (n - m)
    a_cnt = int(np.sum(d_m1 <= r_abs)) - (n - m)
    if b_cnt <= 0:
        return float("nan")
    # Smooth Laplace correction avoids inf when a_cnt == 0
    return float(-math.log((a_cnt + 0.5) / (b_cnt + 0.5)))


def _permutation_entropy(x: np.ndarray, order: int = 3) -> float:
    n = len(x)
    if n < order + 2:
        return float("nan")
    counts: Dict[Tuple[int, ...], int] = {}
    for i in range(n - order + 1):
        pat = tuple(np.argsort(x[i:i + order], kind="mergesort"))
        counts[pat] = counts.get(pat, 0) + 1
    probs = np.array(list(counts.values()), dtype=np.float64)
    probs /= probs.sum()
    h = float(-np.sum(probs * np.log2(probs + 1e-12)))
    return h / math.log2(math.factorial(order))


def _autocorr(x: np.ndarray, lag: int) -> float:
    if len(x) <= lag + 2:
        return float("nan")
    x0 = x[:-lag] - np.mean(x[:-lag])
    x1 = x[lag:] - np.mean(x[lag:])
    denom = float(np.sqrt(np.dot(x0, x0) * np.dot(x1, x1)))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(x0, x1) / denom)


def _skew_kurt(x: np.ndarray) -> Tuple[float, float]:
    if len(x) < 4:
        return float("nan"), float("nan")
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < 1e-12:
        return 0.0, 0.0
    z = (x - mu) / sd
    return float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)


def extract_recording_features_and_waveform(
    filepath: str | Path,
    target_len: int = 9000,
) -> Tuple[Dict[str, float], np.ndarray]:
    """Extract strictly per-recording physiological features + cleaned 30s (9000,) 300Hz waveform."""
    raw = load_ecg_mat(filepath)
    n = len(raw)
    dur_s = n / FS

    # Bandpass 0.5-45 Hz for clinical ECG analysis + polarity normalization
    bp = _bandpass(raw, 0.5, 45.0, fs=FS, order=3)
    bp_ori, is_inv = _orient_polarity(bp)
    bp_std = float(np.std(bp_ori))
    bp_norm = (bp_ori - float(np.median(bp_ori))) / max(bp_std, 1e-6)

    # Prepared fixed-length waveform for SE-ResNet1D (center-cropped or zero-padded to 30s = 9000)
    # Note: we also clip extreme >12 sigma motion artifacts so neural gradients stay clean
    wf_clean = np.clip(bp_norm, -12.0, 12.0).astype(np.float32)
    if len(wf_clean) >= target_len:
        start = (len(wf_clean) - target_len) // 2
        wf_fixed = wf_clean[start:start + target_len]
    else:
        wf_fixed = np.zeros(target_len, dtype=np.float32)
        wf_fixed[:len(wf_clean)] = wf_clean

    feats: Dict[str, float] = {}

    # --- 1. Pan-Tompkins R-Peak Detection & Beat-Synchronous Rhythm Geometry (`rr_*`) ---
    r_peaks = detect_r_peaks_pan_tompkins(bp_ori, fs=FS)
    h_peaks = _detect_r_peaks_hilbert(bp_ori, fs=FS)

    feats["rr_duration_sec"] = dur_s
    feats["rr_n_beats"] = float(len(r_peaks))
    feats["rr_beats_per_sec"] = float(len(r_peaks)) / max(dur_s, 1.0)
    feats["rr_is_inverted"] = is_inv

    rr_all = np.diff(r_peaks) / FS if len(r_peaks) >= 2 else np.empty(0, dtype=np.float64)
    valid_mask = (rr_all >= 0.25) & (rr_all <= 2.20)
    rr = rr_all[valid_mask]
    feats["rr_valid_frac"] = float(np.mean(valid_mask)) if len(rr_all) > 0 else 0.0

    if len(rr) >= 4:
        drr = np.diff(rr)
        rr_mean = float(np.mean(rr))
        rr_med = float(np.median(rr))
        rr_std = float(np.std(rr))
        q10, q25, q75, q90 = np.percentile(rr, [10, 25, 75, 90])
        mad_rr = float(np.median(np.abs(rr - rr_med)))
        rmssd = float(np.sqrt(np.mean(drr * drr)))
        sd1 = float(np.std(drr) / math.sqrt(2.0))
        sd2_sq = max(1e-12, 2.0 * (rr_std ** 2) - 0.5 * (np.std(drr) ** 2))
        sd2 = float(math.sqrt(sd2_sq))

        hr = 60.0 / np.maximum(rr, 0.20)
        feats["rr_mean"] = rr_mean
        feats["rr_median"] = rr_med
        feats["rr_std"] = rr_std
        feats["rr_min"] = float(rr.min())
        feats["rr_max"] = float(rr.max())
        feats["rr_iqr"] = float(q75 - q25)
        feats["rr_p90_p10"] = float(q90 - q10)
        feats["rr_cv"] = rr_std / max(rr_mean, 1e-6)
        feats["rr_mad_norm"] = mad_rr / max(rr_med, 1e-6)
        feats["rr_hr_mean"] = float(np.mean(hr))
        feats["rr_hr_median"] = float(np.median(hr))
        feats["rr_hr_std"] = float(np.std(hr))
        feats["rr_hr_max"] = float(np.max(hr))
        feats["rr_hr_min"] = float(np.min(hr))
        feats["rr_hr_tachy_frac"] = float(np.mean(hr > 100.0))
        feats["rr_hr_brady_frac"] = float(np.mean(hr < 55.0))
        feats["rr_rmssd"] = rmssd
        feats["rr_nrmssd"] = rmssd / max(rr_mean, 1e-6)
        feats["rr_nrmssd_med"] = rmssd / max(rr_med, 1e-6)
        feats["rr_sd1"] = sd1
        feats["rr_sd2"] = sd2
        feats["rr_sd1_sd2"] = sd1 / max(sd2, 1e-6)
        feats["rr_poincare_area"] = math.pi * sd1 * sd2
        feats["rr_pnn20"] = float(np.mean(np.abs(drr) > 0.020))
        feats["rr_pnn50"] = float(np.mean(np.abs(drr) > 0.050))
        feats["rr_pnn80"] = float(np.mean(np.abs(drr) > 0.080))
        feats["rr_pnn120"] = float(np.mean(np.abs(drr) > 0.120))
        feats["rr_drr_std"] = float(np.std(drr))
        feats["rr_drr_iqr"] = float(np.percentile(drr, 75) - np.percentile(drr, 25))
        feats["rr_drr_abs_med"] = float(np.median(np.abs(drr)))
        feats["rr_drr_abs_q90"] = float(np.percentile(np.abs(drr), 90))
        sk_rr, ku_rr = _skew_kurt(rr)
        sk_drr, ku_drr = _skew_kurt(drr)
        feats["rr_skew"] = sk_rr
        feats["rr_kurt"] = ku_rr
        feats["rr_drr_skew"] = sk_drr
        feats["rr_drr_kurt"] = ku_drr
        feats["rr_acf1"] = _autocorr(rr, 1)
        feats["rr_acf2"] = _autocorr(rr, 2)
        feats["rr_drr_acf1"] = _autocorr(drr, 1)  # Strongly negative in PVC/PAC bigeminy, near 0 in AFib!
        feats["rr_drr_acf2"] = _autocorr(drr, 2)

        # Turning-point ratio & sign-change rate (distinguishes AFib chaos from periodic ectopy)
        if len(drr) >= 2:
            sign_chg = np.mean((drr[:-1] * drr[1:]) < 0)
            feats["rr_drr_sign_chg"] = float(sign_chg)
            # 2D Lorenz plot (dRR_i, dRR_{i+1}) quadrant & 2D grid entropy
            x_l, y_l = drr[:-1], drr[1:]
            r_l = np.sqrt(x_l * x_l + y_l * y_l)
            feats["rr_lorenz_origin_frac"] = float(np.mean(r_l < 0.025))
            feats["rr_lorenz_q24_frac"] = float(np.mean(((x_l < -0.025) & (y_l > 0.025)) | ((x_l > 0.025) & (y_l < -0.025))))
            feats["rr_lorenz_q13_frac"] = float(np.mean(((x_l > 0.025) & (y_l > 0.025)) | ((x_l < -0.025) & (y_l < -0.025))))
            # 2D histogram Shannon entropy on [-0.6, 0.6]^2
            hist2d, _, _ = np.histogram2d(np.clip(x_l, -0.6, 0.6), np.clip(y_l, -0.6, 0.6), bins=12, range=[[-0.6, 0.6], [-0.6, 0.6]])
            p2d = hist2d.ravel()
            p2d = p2d[p2d > 0] / max(p2d.sum(), 1.0)
            feats["rr_lorenz_2d_entropy"] = float(-np.sum(p2d * np.log2(p2d)))
            feats["rr_lorenz_nonempty_bins"] = float(len(p2d)) / 144.0
        else:
            for k in ("rr_drr_sign_chg", "rr_lorenz_origin_frac", "rr_lorenz_q24_frac", "rr_lorenz_q13_frac", "rr_lorenz_2d_entropy", "rr_lorenz_nonempty_bins"):
                feats[k] = float("nan")

        # Lake & Moorman Coefficient of Sample Entropy (CosEn) + Permutation Entropy
        se30 = _sample_entropy(rr, m=2, r_abs=0.030)
        se_rel = _sample_entropy(rr, m=2, r_abs=max(0.015, 0.20 * rr_std))
        feats["rr_sampen_30ms"] = se30
        feats["rr_cosen"] = (se30 - math.log(2.0 * 0.030) - math.log(max(rr_mean, 0.20))) if math.isfinite(se30) else float("nan")
        feats["rr_sampen_rel"] = se_rel
        feats["rr_permen_3"] = _permutation_entropy(rr, order=3)
        feats["rr_drr_permen_3"] = _permutation_entropy(drr, order=3)

        # Ratio of consecutive RR intervals (AFib vs premature beat detector)
        rr_ratio = rr[1:] / np.maximum(rr[:-1], 0.1)
        feats["rr_ratio_std"] = float(np.std(rr_ratio))
        feats["rr_ratio_p95_p05"] = float(np.percentile(rr_ratio, 95) - np.percentile(rr_ratio, 5))
        feats["rr_ectopic_jump_frac"] = float(np.mean((rr_ratio < 0.80) | (rr_ratio > 1.25)))

        # Multi-segment stability (paroxysmal AFib / transient arrhythmia detector)
        mid = len(rr) // 2
        if mid >= 3:
            rm1 = float(np.sqrt(np.mean(np.diff(rr[:mid]) ** 2))) / max(float(np.mean(rr[:mid])), 0.1)
            rm2 = float(np.sqrt(np.mean(np.diff(rr[mid:]) ** 2))) / max(float(np.mean(rr[mid:])), 0.1)
            feats["rr_half_nrmssd_min"] = min(rm1, rm2)
            feats["rr_half_nrmssd_max"] = max(rm1, rm2)
            feats["rr_half_nrmssd_diff"] = abs(rm2 - rm1)
            feats["rr_half_hr_drift"] = abs(60.0 / max(float(np.mean(rr[mid:])), 0.2) - 60.0 / max(float(np.mean(rr[:mid])), 0.2))
        else:
            feats["rr_half_nrmssd_min"] = feats["rr_half_nrmssd_max"] = feats["rr_half_nrmssd_diff"] = feats["rr_half_hr_drift"] = float("nan")
    else:
        for k in (
            "rr_mean", "rr_median", "rr_std", "rr_min", "rr_max", "rr_iqr", "rr_p90_p10",
            "rr_cv", "rr_mad_norm", "rr_hr_mean", "rr_hr_median", "rr_hr_std", "rr_hr_max",
            "rr_hr_min", "rr_hr_tachy_frac", "rr_hr_brady_frac", "rr_rmssd", "rr_nrmssd",
            "rr_nrmssd_med", "rr_sd1", "rr_sd2", "rr_sd1_sd2", "rr_poincare_area",
            "rr_pnn20", "rr_pnn50", "rr_pnn80", "rr_pnn120", "rr_drr_std", "rr_drr_iqr",
            "rr_drr_abs_med", "rr_drr_abs_q90", "rr_skew", "rr_kurt", "rr_drr_skew",
            "rr_drr_kurt", "rr_acf1", "rr_acf2", "rr_drr_acf1", "rr_drr_acf2",
            "rr_drr_sign_chg", "rr_lorenz_origin_frac", "rr_lorenz_q24_frac",
            "rr_lorenz_q13_frac", "rr_lorenz_2d_entropy", "rr_lorenz_nonempty_bins",
            "rr_sampen_30ms", "rr_cosen", "rr_sampen_rel", "rr_permen_3", "rr_drr_permen_3",
            "rr_ratio_std", "rr_ratio_p95_p05", "rr_ectopic_jump_frac",
            "rr_half_nrmssd_min", "rr_half_nrmssd_max", "rr_half_nrmssd_diff", "rr_half_hr_drift",
        ):
            feats[k] = float("nan")

    # --- 2. Spectral & QRS-Blanked Atrial Fibrillatory (4-10 Hz) Band Features (`freq_*`) ---
    nperseg = min(1024, max(64, n // 2))
    freqs, psd = welch(bp_norm, fs=FS, nperseg=nperseg)
    tot_p = float(np.trapezoid(psd[(freqs >= 0.5) & (freqs <= 45.0)], freqs[(freqs >= 0.5) & (freqs <= 45.0)])) + 1e-12

    def _band_ratio(f_arr: np.ndarray, p_arr: np.ndarray, lo: float, hi: float, denom: float) -> float:
        m = (f_arr >= lo) & (f_arr <= hi)
        if not np.any(m):
            return 0.0
        return float(np.trapezoid(p_arr[m], f_arr[m]) / denom)

    feats["freq_p_05_4"] = _band_ratio(freqs, psd, 0.5, 4.0, tot_p)
    feats["freq_p_4_7"] = _band_ratio(freqs, psd, 4.0, 7.0, tot_p)
    feats["freq_p_7_10"] = _band_ratio(freqs, psd, 7.0, 10.0, tot_p)
    feats["freq_p_4_10_fwave"] = _band_ratio(freqs, psd, 4.0, 10.0, tot_p)
    feats["freq_p_10_20"] = _band_ratio(freqs, psd, 10.0, 20.0, tot_p)
    feats["freq_p_20_40"] = _band_ratio(freqs, psd, 20.0, 40.0, tot_p)
    m_all = (freqs >= 0.5) & (freqs <= 45.0)
    psd_n = psd[m_all] / (np.sum(psd[m_all]) + 1e-12)
    feats["freq_spec_entropy"] = float(-np.sum(psd_n * np.log2(psd_n + 1e-12)) / math.log2(max(len(psd_n), 2)))
    feats["freq_dom_hz"] = float(freqs[m_all][int(np.argmax(psd[m_all]))])

    # QRS-Blanked Atrial Residual Signal (mask [-75ms, +95ms] around every R-peak -> isolates 4-10 Hz f-waves!)
    atrial = bp_norm.copy()
    pre_q = int(round(0.075 * FS))
    post_q = int(round(0.095 * FS))
    for pk in r_peaks:
        lo = max(0, pk - pre_q)
        hi = min(n - 1, pk + post_q)
        if hi > lo:
            atrial[lo:hi + 1] = np.linspace(atrial[lo], atrial[hi], hi - lo + 1)
    f_at, p_at = welch(atrial, fs=FS, nperseg=nperseg)
    tot_at = float(np.trapezoid(p_at[(f_at >= 0.5) & (f_at <= 30.0)], f_at[(f_at >= 0.5) & (f_at <= 30.0)])) + 1e-12
    feats["freq_atrial_4_10_ratio"] = _band_ratio(f_at, p_at, 4.0, 10.0, tot_at)
    feats["freq_atrial_4_7_ratio"] = _band_ratio(f_at, p_at, 4.0, 7.0, tot_at)
    feats["freq_atrial_7_10_ratio"] = _band_ratio(f_at, p_at, 7.0, 10.0, tot_at)
    feats["freq_atrial_05_4_ratio"] = _band_ratio(f_at, p_at, 0.5, 4.0, tot_at)
    feats["freq_atrial_rms"] = float(np.sqrt(np.mean(atrial * atrial)))
    m_fw = (f_at >= 3.5) & (f_at <= 11.0)
    feats["freq_atrial_peak_hz"] = float(f_at[m_fw][int(np.argmax(p_at[m_fw]))]) if np.any(m_fw) else float("nan")
    p_at_n = p_at[(f_at >= 0.5) & (f_at <= 30.0)]
    p_at_n = p_at_n / (np.sum(p_at_n) + 1e-12)
    feats["freq_atrial_spec_entropy"] = float(-np.sum(p_at_n * np.log2(p_at_n + 1e-12)) / math.log2(max(len(p_at_n), 2)))

    # --- 3. Beat-Synchronous P-Wave Absence & QRS/T Morphology (`morph_*`) ---
    pre_w = int(round(0.240 * FS))   # 72 samples before R
    post_w = int(round(0.360 * FS))  # 108 samples after R
    beats = []
    for pk in r_peaks:
        if pk - pre_w >= 0 and pk + post_w < n:
            beats.append(bp_norm[pk - pre_w:pk + post_w + 1])
    if len(beats) >= 3:
        B = np.asarray(beats, dtype=np.float64)  # (K, 181), R-peak at index pre_w=72
        tmpl = np.median(B, axis=0)
        # Beat-to-beat correlation with median template
        t_c = tmpl - tmpl.mean()
        t_norm = float(np.linalg.norm(t_c)) + 1e-9
        corrs = []
        for row in B:
            rc = row - row.mean()
            rn = float(np.linalg.norm(rc)) + 1e-9
            corrs.append(float(np.dot(rc, t_c) / (rn * t_norm)))
        corrs_a = np.asarray(corrs, dtype=np.float64)
        feats["morph_tmpl_corr_mean"] = float(np.mean(corrs_a))
        feats["morph_tmpl_corr_std"] = float(np.std(corrs_a))
        feats["morph_tmpl_corr_q10"] = float(np.percentile(corrs_a, 10))
        feats["morph_tmpl_corr_q25"] = float(np.percentile(corrs_a, 25))
        feats["morph_tmpl_corr_min"] = float(np.min(corrs_a))
        feats["morph_outlier_beat_frac"] = float(np.mean(corrs_a < 0.75))

        # R-peak amplitude variability across beats
        r_amps = B[:, pre_w]
        r_med = float(np.median(r_amps))
        feats["morph_r_amp_med"] = r_med
        feats["morph_r_amp_cv"] = float(np.std(r_amps) / max(abs(r_med), 0.1))
        feats["morph_r_amp_iqr_norm"] = float((np.percentile(r_amps, 75) - np.percentile(r_amps, 25)) / max(abs(r_med), 0.1))

        # P-wave window [-200ms, -60ms] -> indices [12..54] (relative to pre_w=72)
        p_lo, p_hi = pre_w - int(round(0.200 * FS)), pre_w - int(round(0.060 * FS))
        p_tmpl = tmpl[p_lo:p_hi]
        p_base = float(np.median(tmpl[max(0, p_lo - 10):p_lo + 4]))
        p_amp = float(np.max(p_tmpl) - p_base)
        feats["morph_p_amp_ratio"] = p_amp / max(abs(r_med), 0.1)
        feats["morph_p_energy_ratio"] = float(np.mean((p_tmpl - p_base) ** 2)) / max(r_med ** 2, 0.05)

        # PR-segment inter-beat coherence (high in sinus rhythm with crisp P-wave, low in AFib!)
        P_mat = B[:, p_lo:p_hi]
        pt_c = p_tmpl - p_tmpl.mean()
        pt_n = float(np.linalg.norm(pt_c)) + 1e-9
        p_corrs = []
        for row in P_mat:
            rc = row - row.mean()
            rn = float(np.linalg.norm(rc)) + 1e-9
            p_corrs.append(float(np.dot(rc, pt_c) / (rn * pt_n)))
        feats["morph_p_coherence_mean"] = float(np.mean(p_corrs))
        feats["morph_p_coherence_med"] = float(np.median(p_corrs))
        feats["morph_p_snr"] = float(np.var(p_tmpl) / (np.mean(np.var(P_mat - p_tmpl[None, :], axis=0)) + 1e-6))

        # QRS width (FWHM around R-peak) & Q/S troughs
        qrs_seg = tmpl[pre_w - 24:pre_w + 25]
        half_h = 0.5 * tmpl[pre_w]
        above = np.where(qrs_seg >= half_h)[0]
        feats["morph_qrs_fwhm_ms"] = float((above[-1] - above[0] + 1) * (1000.0 / FS)) if len(above) > 0 else float("nan")
        q_min = float(np.min(tmpl[pre_w - 18:pre_w]))
        s_min = float(np.min(tmpl[pre_w:pre_w + 20]))
        feats["morph_q_ratio"] = q_min / max(abs(r_med), 0.1)
        feats["morph_s_ratio"] = s_min / max(abs(r_med), 0.1)

        # T-wave window [+110ms, +330ms]
        t_lo, t_hi = pre_w + int(round(0.110 * FS)), pre_w + int(round(0.330 * FS))
        t_tmpl = tmpl[t_lo:t_hi]
        feats["morph_t_max_ratio"] = float(np.max(t_tmpl)) / max(abs(r_med), 0.1)
        feats["morph_t_min_ratio"] = float(np.min(t_tmpl)) / max(abs(r_med), 0.1)
        feats["morph_t_energy_ratio"] = float(np.mean(t_tmpl ** 2)) / max(r_med ** 2, 0.05)
        feats["morph_qrs_skew"], feats["morph_qrs_kurt"] = _skew_kurt(qrs_seg)
    else:
        for k in (
            "morph_tmpl_corr_mean", "morph_tmpl_corr_std", "morph_tmpl_corr_q10",
            "morph_tmpl_corr_q25", "morph_tmpl_corr_min", "morph_outlier_beat_frac",
            "morph_r_amp_med", "morph_r_amp_cv", "morph_r_amp_iqr_norm",
            "morph_p_amp_ratio", "morph_p_energy_ratio", "morph_p_coherence_mean",
            "morph_p_coherence_med", "morph_p_snr", "morph_qrs_fwhm_ms",
            "morph_q_ratio", "morph_s_ratio", "morph_t_max_ratio", "morph_t_min_ratio",
            "morph_t_energy_ratio", "morph_qrs_skew", "morph_qrs_kurt",
        ):
            feats[k] = float("nan")

    # --- 4. Multi-Criterion Signal Quality Index (`sqi_*`) ---
    f_raw, p_raw = welch(raw - np.mean(raw), fs=FS, nperseg=nperseg)
    tot_raw = float(np.trapezoid(p_raw, f_raw)) + 1e-12
    feats["sqi_baseline_wander_ratio"] = _band_ratio(f_raw, p_raw, 0.0, 0.5, tot_raw)
    feats["sqi_emg_hf_ratio"] = _band_ratio(f_raw, p_raw, 40.0, 145.0, tot_raw)
    feats["sqi_powerline_ratio"] = _band_ratio(f_raw, p_raw, 48.0, 62.0, tot_raw)
    feats["sqi_qrs_band_ratio"] = _band_ratio(f_raw, p_raw, 5.0, 20.0, tot_raw)

    raw_skew, raw_kurt = _skew_kurt(raw)
    bp_skew, bp_kurt = _skew_kurt(bp_norm)
    feats["sqi_raw_std"] = float(np.std(raw))
    feats["sqi_raw_skew"] = raw_skew
    feats["sqi_raw_kurt"] = raw_kurt
    feats["sqi_bp_skew"] = bp_skew
    feats["sqi_bp_kurt"] = bp_kurt
    feats["sqi_crest_factor"] = float(np.max(np.abs(bp_norm)) / (np.sqrt(np.mean(bp_norm ** 2)) + 1e-6))
    feats["sqi_zero_cross_rate"] = float(np.mean((bp_norm[:-1] * bp_norm[1:]) < 0))
    raw_abs_max = float(np.max(np.abs(raw))) + 1e-9
    feats["sqi_clip_frac"] = float(np.mean(np.abs(raw) >= 0.98 * raw_abs_max))
    feats["sqi_flatline_frac"] = float(np.mean(np.abs(np.diff(raw)) < 1e-4 * max(float(np.std(raw)), 1.0)))

    # Windowed energy burst ratio (catches transient electrode detachment / motion bursts)
    win2s = int(2.0 * FS)
    n_wins = n // win2s
    if n_wins >= 2:
        w_stds = np.array([float(np.std(bp_norm[i * win2s:(i + 1) * win2s])) for i in range(n_wins)])
        feats["sqi_win_std_max_med"] = float(np.max(w_stds) / (np.median(w_stds) + 1e-6))
        feats["sqi_win_std_min_med"] = float(np.min(w_stds) / (np.median(w_stds) + 1e-6))
        feats["sqi_win_std_cv"] = float(np.std(w_stds) / (np.mean(w_stds) + 1e-6))
    else:
        feats["sqi_win_std_max_med"] = feats["sqi_win_std_min_med"] = feats["sqi_win_std_cv"] = float("nan")

    # bSQI: F1 agreement between Pan-Tompkins and Hilbert R-peak detectors within +/- 50 ms
    tol = int(round(0.050 * FS))
    if len(r_peaks) > 0 and len(h_peaks) > 0:
        matched = 0
        for pk in r_peaks:
            if np.min(np.abs(h_peaks - pk)) <= tol:
                matched += 1
        feats["sqi_bsqi"] = float(2.0 * matched / (len(r_peaks) + len(h_peaks)))
    else:
        feats["sqi_bsqi"] = 0.0

    return feats, wf_fixed
