"""Generate 300-DPI 4-panel clinical ECG & Poincare dashboard for BW-AFIB-PRISM
on Official PhysioNet / Computing in Cardiology Challenge 2017 (N = 8,528 AliveCor ECGs).
Zero em dashes.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from afib_features import detect_r_peaks_pan_tompkins, load_ecg_mat, _bandpass, _orient_polarity, FS

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"


def build_dashboard() -> Path:
    summary = json.loads((RES_DIR / "bw_afib_prism_summary.json").read_text(encoding="utf-8"))
    df_oof = pd.read_csv(RES_DIR / "oof_predictions_cinc2017.csv")
    ref = pd.read_csv(DATA_DIR / "REFERENCE-v3.csv", header=None, names=["rec_id", "label"])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.9), dpi=300)
    fig.patch.set_facecolor("white")

    # --- Panel A: Official CinC-2017 F1_3 & Macro-F1_4 Comparison across All Models ---
    ax = axes[0, 0]
    m_dec = summary["oof_metrics_nested_f1_3_decoded"]
    order = [
        ("B0_LogReg_L2", "L2 LogReg"),
        ("F1_ExtraTrees", "ExtraTrees"),
        ("F5_SE_ResNet1D_PureWF", "SE-ResNet1D (Pure WF)"),
        ("F2_LightGBM", "LightGBM"),
        ("F4_XGBoost", "XGBoost"),
        ("F3_CatBoost", "CatBoost"),
        ("F6_SE_ResNet1D_Phys", "SE-ResNet1D + Phys"),
        ("Abl_Tabular4_Stack", "Tabular 4-Fam Stack"),
        ("BW_AFIB_PRISM", "BW-AFIB-PRISM (Full)"),
    ]
    y_pos = np.arange(len(order))
    f13 = [m_dec[k]["official_f1_3"] for k, _ in order]
    f14 = [m_dec[k]["macro_f1_4"] for k, _ in order]
    h = 0.37
    cols_1 = ["#94A3B8", "#3B82F6", "#6366F1", "#3B82F6", "#3B82F6", "#3B82F6", "#8B5CF6", "#0EA5E9", "#059669"]
    cols_2 = ["#CBD5E1", "#93C5FD", "#A5B4FC", "#93C5FD", "#93C5FD", "#93C5FD", "#C4B5FD", "#7DD3FC", "#34D399"]

    b1 = ax.barh(y_pos + h / 2, f13, height=h, color=cols_1, label="Official CinC-2017 F1_3")
    b2 = ax.barh(y_pos - h / 2, f14, height=h, color=cols_2, label="4-Class Macro-F1")
    ax.axvline(0.83, color="#DC2626", linestyle=":", linewidth=1.3, label="2017 Winner Ref (~0.83)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=7.8)
    ax.set_xlim(0.55, 0.95)
    ax.set_ylim(-0.6, 9.6)
    ax.set_xlabel("5-Fold Recording-Disjoint Out-of-Fold Score (N = 8,528)")
    ax.set_title("A. Official CinC-2017 F1_3 & Macro-F1: All Families vs BW-AFIB-PRISM")
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(b1, f13):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=7.1, fontweight="bold", color="#0F172A")
    for b, v in zip(b2, f14):
        ax.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", ha="left", fontsize=6.7, color="#475569")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=6.7)

    # --- Panel B: Causal Physiological Feature-Block & Multi-Modal Ablation ---
    ax = axes[0, 1]
    abl = summary["oof_feature_block_ablations"]
    abl_order = [
        ("Abl_RR_Only", "R-R / Poincare\nOnly"),
        ("Abl_RR_Plus_Freq", "+ Atrial 4-10Hz\nSpectral"),
        ("Abl_RR_Freq_Morph", "+ P-Wave &\nQRS Morph"),
        ("F2_LightGBM", "+ SQI\n(Full Tabular)"),
        ("F5_SE_ResNet1D_PureWF", "Pure 300Hz\nSE-ResNet1D"),
        ("BW_AFIB_PRISM", "BW-AFIB-PRISM\n(Multi-Modal)"),
    ]
    x_pos = np.arange(len(abl_order))
    v_f13 = [abl[k]["official_f1_3"] if k in abl else m_dec[k]["official_f1_3"] for k, _ in abl_order]
    v_afa = [abl[k]["f1_A"] if k in abl else m_dec[k]["f1_A"] for k, _ in abl_order]
    w = 0.36
    ba = ax.bar(x_pos - w / 2, v_f13, width=w, color=["#64748B", "#3B82F6", "#2563EB", "#1D4ED8", "#6366F1", "#059669"], label="Official F1_3")
    bb = ax.bar(x_pos + w / 2, v_afa, width=w, color=["#94A3B8", "#93C5FD", "#60A5FA", "#3B82F6", "#A5B4FC", "#34D399"], label="AFib Class F1 (A)")
    ax.axhline(0.83, color="#DC2626", linestyle=":", linewidth=1.2, label="2017 Winner Ref (~0.83)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in abl_order], fontsize=7.4)
    ax.set_ylim(0.58, 0.99)
    ax.set_ylabel("5-Fold Out-of-Fold Score")
    ax.set_title("B. Causal Electrophysiological & Deep Waveform Synergy Ablations")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(ba, v_f13):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.007, f"{v:.4f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0F172A")
    for b, v in zip(bb, v_afa):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.007, f"{v:.4f}", ha="center", va="bottom", fontsize=6.6, color="#334155")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)

    # --- Panel C: Real AliveCor ECG Poincare Plot (Normal Sinus vs Atrial Fibrillation) ---
    ax = axes[1, 0]
    norm_ids = ref.loc[ref["label"].str.strip() == "N", "rec_id"].tolist()[:12]
    af_ids = ref.loc[ref["label"].str.strip() == "A", "rec_id"].tolist()[:12]
    rr_n_x, rr_n_y, rr_a_x, rr_a_y = [], [], [], []
    for rid in norm_ids:
        sig = load_ecg_mat(DATA_DIR / "training2017" / f"{rid}.mat")
        bp, _ = _orient_polarity(_bandpass(sig, 0.5, 45.0))
        rpk = detect_r_peaks_pan_tompkins(bp)
        rr = np.diff(rpk) / FS
        rr = rr[(rr >= 0.3) & (rr <= 1.8)]
        if len(rr) >= 5:
            rr_n_x.extend(rr[:-1] * 1000.0)
            rr_n_y.extend(rr[1:] * 1000.0)
    for rid in af_ids:
        sig = load_ecg_mat(DATA_DIR / "training2017" / f"{rid}.mat")
        bp, _ = _orient_polarity(_bandpass(sig, 0.5, 45.0))
        rpk = detect_r_peaks_pan_tompkins(bp)
        rr = np.diff(rpk) / FS
        rr = rr[(rr >= 0.3) & (rr <= 1.8)]
        if len(rr) >= 5:
            rr_a_x.extend(rr[:-1] * 1000.0)
            rr_a_y.extend(rr[1:] * 1000.0)
    ax.scatter(rr_a_x, rr_a_y, s=11, alpha=0.45, color="#EF4444", label="Atrial Fibrillation (AF, dispersed chaos)")
    ax.scatter(rr_n_x, rr_n_y, s=11, alpha=0.55, color="#059669", label="Normal Sinus Rhythm (N, tight ellipse)")
    ax.plot([300, 1500], [300, 1500], linestyle="--", color="#64748B", linewidth=0.9)
    ax.set_xlim(300, 1500)
    ax.set_ylim(300, 1500)
    ax.set_xlabel("RR_n (ms)")
    ax.set_ylabel("RR_{n+1} (ms)")
    ax.set_title("C. Real AliveCor 300 Hz R-R Poincare Geometry (Normal vs AFib)")
    ax.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.5)

    # --- Panel D: Out-of-Fold Mondrian Conformal Stroke-Triage Coverage & Efficiency ---
    ax = axes[1, 1]
    conf = summary["mondrian_conformal_stroke_triage"]
    c90, c95 = conf["alpha_0.10"], conf["alpha_0.05"]
    cls_labels = ["Normal (N)", "AFib (A)", "Other (O)", "Noisy (~)"]
    cov90 = [c90["cov_N"] * 100, c90["cov_A_afib"] * 100, c90["cov_O_other"] * 100, c90["cov_noisy"] * 100]
    cov95 = [c95["cov_N"] * 100, c95["cov_A_afib"] * 100, c95["cov_O_other"] * 100, c95["cov_noisy"] * 100]
    xc = np.arange(4)
    w = 0.35
    b90 = ax.bar(xc - w / 2, cov90, width=w, color="#10B981", label=f"90% Target (Singleton={c90['rate_singleton']*100:.1f}%, AF-Miss={c90['singleton_normal_afib_miss_rate']*100:.2f}%)")
    b95 = ax.bar(xc + w / 2, cov95, width=w, color="#2563EB", label=f"95% Target (Singleton={c95['rate_singleton']*100:.1f}%, AF-Miss={c95['singleton_normal_afib_miss_rate']*100:.2f}%)")
    ax.axhline(90.0, color="#059669", linestyle="--", linewidth=1.0)
    ax.axhline(95.0, color="#1D4ED8", linestyle="--", linewidth=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(cls_labels, fontsize=8.0)
    ax.set_ylim(75, 108)
    ax.set_ylabel("Empirical Out-of-Fold Coverage (%)")
    ax.set_title("D. Mondrian Conformal Class-Conditional Stroke-Triage Guarantees")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for b, v in zip(b90, cov90):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065F46")
    for b, v in zip(b95, cov95):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1E3A8A")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.0)

    fig.suptitle(
        "BespokeWorks BW-AFIB-PRISM: Official PhysioNet / CinC Challenge 2017 (N = 8,528 Single-Lead 300 Hz ECGs)",
        fontsize=11.6, fontweight="bold", color="#0F172A", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = RES_DIR / "fig1_bw_afib_prism_dashboard.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI AFib dashboard -> {out_p} ({out_p.stat().st_size:,} B)")
    return out_p


if __name__ == "__main__":
    build_dashboard()
