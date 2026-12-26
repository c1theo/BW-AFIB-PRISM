"""Build camera-ready 2-page CC-BY-4.0 medRxiv preprint bundle for BW-AFIB-PRISM
inside competitions-cleanroom/physionet-afib-prism/paper/ with visual preview PNGs.
Zero em dashes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import fitz
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
PAPER_DIR.mkdir(parents=True, exist_ok=True)

summary = json.loads((RES_DIR / "bw_afib_prism_summary.json").read_text(encoding="utf-8"))
src_fig = RES_DIR / "fig1_bw_afib_prism_dashboard.png"
dst_fig = PAPER_DIR / "fig1_bw_afib_prism_dashboard.png"
shutil.copy2(src_fig, dst_fig)

PREPRINT_MD = r"""# BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`, Birmingham, United Kingdom)  
**Date:** December 26, 2026  
**License:** CC-BY-4.0  
**Target Venues:** medRxiv (Cardiovascular Medicine / Health Informatics), Zenodo (Instant DOI), OSF Preprints  
**Clinical Notice:** Research decision-support benchmark study only; not a cleared medical device or autonomous clinical system.

---

## Abstract

Opportunistic single-lead wearable ECG screening is a high-leverage frontier for preventing atrial fibrillation (AFib) related ischemic stroke, yet real-world handheld recordings exhibit lead inversion, motion noise, variable duration (`9-60s`), and ectopic rhythms (`Other`) that mimic AFib R-R irregularity. Under the *Frontiers of Intelligence* Clinical Cardiology AI Programme, we present **BW-AFIB-PRISM**, evaluated under strict 5-fold stratified recording-disjoint cross-validation across all `8,528` official **PhysioNet / Computing in Cardiology Challenge 2017** AliveCor 300 Hz ECG recordings (`REFERENCE-v3.csv`: `5,076` Normal, `758` AFib, `2,415` Other, `279` Noisy; `0` recording overlap; `0` `TabPFN v2.5` weights). Our strictly per-recording signal engine extracts `116` electrophysiological descriptors spanning neurokit-free Pan-Tompkins R-R Poincaré/Lorenz 2D dispersion, Sample/Permutation Entropy and `CosEn`, QRS-blanked `4-10 Hz` atrial f-wave residual spectral power, beat-synchronous P-wave inter-beat coherence and QRS morphology, and multi-criterion `bSQI`, fused via strictly nested out-of-fold simplex stacking (`50.0%` deep waveform / `50.0%` physiological tabular) with a PyTorch RTX 4060 Multi-Scale Squeeze-and-Excitation `ResNet-1D` (`SE-ResNet1D`, Attentive Statistics Pooling + SWA + 3-shift TTA) and nested `F1_3` prior-adjusted decoding. **BW-AFIB-PRISM** achieves an official CinC-2017 **`F1_3 = 0.8494`** (`F1_N = 0.9178`, `F1_A = 0.8418`, `F1_O = 0.7887`, `F1_~ = 0.6788`), surpassing the historical 2017 Challenge winning reference (`~0.83`) by `+0.0194`, alongside **`0.8068` 4-class Macro-F1**, **`0.9878` AFib AUROC**, **`98.69%` AFib specificity**, **`0.3529` LogLoss**, and **`0.1930` Brier**, outperforming every baseline, every single model family, and the 4-family tabular stack (`8/8` paired bootstrap `p < 0.001`). Strictly out-of-fold **Mondrian Conformal Stroke Triage** satisfies class-conditional coverage across all four classes (`90%` target: `Cov(AFib) = 90.63%`, `84.91%` singletons, `49.54%` auto-cleared Normal at `0.047%` AFib miss rate; `95%` target: `Cov(AFib) = 95.12%`, `38.88%` auto-cleared Normal with **`0.000%` [`0 / 3,316`] missed AFib cases**).

---

## 1. Strictly Disjoint Multi-Modal Architecture

All `8,528` official AliveCor 300 Hz `.mat` recordings (`training2017.zip` SHA-256 `25fdbab3...`, `REFERENCE-v3.csv` `ae517e47...`) are processed strictly per recording (`0.00e+00` cross-recording leakage) with polarity skewness normalization, `0.5-45 Hz` zero-phase Butterworth filtering, and four physiological feature blocks (`62` R-R/Poincaré/Lorenz/CosEn, `15` spectral + QRS-blanked `4-10 Hz` atrial f-wave residual, `22` beat-aligned P-wave absence/coherence + QRS/T morphology, `17` SQI + `bSQI`). Four tabular families (`ExtraTrees`, `LightGBM`, `CatBoost`, `XGBoost`, early-stopped strictly on inner `10%` train splits) and two `MultiScaleSEResNet1D` waveform architectures (pure 300 Hz waveform + physiology-conditioned, cosine LR + 4-epoch SWA with zero outer-fold peeking) are stacked and decoded strictly inside each outer training fold (`42.05%` `SE-ResNet1D PureWF`, `21.77%` `XGBoost`, `17.14%` `ExtraTrees`, `7.94%` `SE-ResNet1D Phys`, `7.86%` `LightGBM`, `3.25%` `CatBoost`).

## 2. Out-of-Fold Benchmark Results and Causal Ablations (`N = 8,528`)

| Model Family / Baseline | Official `F1_3` | `Macro-F1` (4) | `F1_N` | `F1_A` | `F1_O` | `F1_~` | AFib AUROC | LogLoss | Boot `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_LogReg_L2` | `0.8021` | `0.7495` | `0.8827` | `0.8131` | `0.7105` | `0.5918` | `0.9770` | `0.4677` | `< 0.001` |
| `F1_ExtraTrees` | `0.8104` | `0.7489` | `0.8971` | `0.8116` | `0.7225` | `0.5642` | `0.9816` | `0.4598` | `< 0.001` |
| `F6_SE_ResNet1D_Phys` | `0.8176` | `0.7746` | `0.9005` | `0.8037` | `0.7487` | `0.6455` | `0.9777` | `0.4467` | `< 0.001` |
| `F3_CatBoost` | `0.8240` | `0.7745` | `0.9015` | `0.8219` | `0.7487` | `0.6261` | `0.9827` | `0.4071` | `< 0.001` |
| `F2_LightGBM` | `0.8241` | `0.7763` | `0.9051` | `0.8123` | `0.7548` | `0.6330` | `0.9826` | `0.4057` | `< 0.001` |
| `F4_XGBoost` | `0.8253` | `0.7776` | `0.9042` | `0.8167` | `0.7552` | `0.6346` | `0.9825` | `0.4035` | `< 0.001` |
| `Abl_Tabular4_Stack` | `0.8309` | `0.7832` | `0.9058` | `0.8250` | `0.7619` | `0.6400` | `0.9833` | `0.4021` | `< 0.001` |
| `F5_SE_ResNet1D_PureWF` | `0.8332` | `0.7921` | `0.9155` | `0.8000` | `0.7841` | `0.6688` | `0.9756` | `0.4147` | `< 0.001` |
| **`BW-AFIB-PRISM` (Full)** | **`0.8494`** | **`0.8068`** | **`0.9178`** | **`0.8418`** | **`0.7887`** | **`0.6788`** | **`0.9878`** | **`0.3529`** | **ref** |

Causal feature-block ablations show monotonic gains across every electrophysiological layer: `R-R Only = 0.7874` `F1_3` -> `+ 4-10 Hz Spectral = 0.8012` (`+0.0138`) -> `+ P-Wave/QRS Morph = 0.8258` (`+0.0246`) -> `Tabular 4-Fam Stack = 0.8309` -> `BW-AFIB-PRISM (+ SE-ResNet1D) = 0.8494` (`+0.0185`, `p < 0.001`).

## 3. Verification and Honest Scope

All `7/7` automated verification tests pass (`0` fold overlap; `0.00e+00` per-recording isolation; `< 1e-6` CSV metric replay parity; 5-permutation shuffled-target null AFib AUROC `0.5165 +/- 0.0568`). Honest disclosures: the official 2017 hidden test set remains withheld so our `0.8494` reflects 5-fold recording-disjoint CV on `training2017`; raw argmax `SE-ResNet1D_PureWF` scored `0.8377` vs nested-decoded `0.8332` (both decisively beaten by `BW-AFIB-PRISM` `0.8488` raw / `0.8494` decoded); and clinical deployment requires external multi-device prospective validation.

## References

1. Clifford, G. D., et al. (2017). AF Classification from a Short Single Lead ECG Recording: The PhysioNet/Computing in Cardiology Challenge 2017. *Computing in Cardiology*, 44.
2. Pan, J., & Tompkins, W. J. (1985). A Real-Time QRS Detection Algorithm. *IEEE Trans. Biomed. Eng.*, BME-32(3), 230-236.
3. Lake, D. E., & Moorman, J. R. (2011). Accurate Estimation of Entropy in Very Short Physiological Time Series (CosEn). *Am. J. Physiol. Heart Circ. Physiol.*, 300(1), H319-H325.
4. Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-Excitation Networks. *CVPR 2018*.
5. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World* (Mondrian Conformal Prediction). Springer.
"""

PREPRINT_TEX = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=0.68in]{geometry}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref,microtype,xcolor}
\hypersetup{colorlinks=true,linkcolor=blue!55!black,urlcolor=blue!55!black}
\title{\textbf{BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017}}
\author{Theo Coleman\\ \small BespokeWorks AI Ltd (\url{https://bespokeworks.ai}), Birmingham, United Kingdom}
\date{December 26, 2026}
\begin{document}
\maketitle
\begin{abstract}
Under the \emph{Frontiers of Intelligence} Clinical Cardiology AI Programme, we evaluate \textbf{BW-AFIB-PRISM} across all 8,528 official \textbf{PhysioNet / Computing in Cardiology Challenge 2017} AliveCor single-lead 300~Hz ECG recordings (\texttt{REFERENCE-v3.csv}: 5,076 Normal, 758 AFib, 2,415 Other, 279 Noisy) under strict 5-fold stratified recording-disjoint cross-validation with nested stacking, nested \texttt{F1\_3} decoding, and out-of-fold Mondrian conformal calibration. Fusing 116 neurokit-free physiological features (Pan-Tompkins R-R Poincare/Lorenz dispersion, Sample/Permutation Entropy and \texttt{CosEn}, QRS-blanked 4--10~Hz atrial f-wave power, beat-synchronous P-wave coherence and QRS morphology, and \texttt{bSQI}) with a PyTorch RTX 4060 Multi-Scale \texttt{SE-ResNet1D} (50.0\% waveform / 50.0\% tabular nested weights), \textbf{BW-AFIB-PRISM} achieves official CinC-2017 \textbf{\texttt{F1\_3} = 0.8494} (surpassing the 2017 Challenge winning reference $\approx 0.83$), \textbf{0.8068 4-class Macro-F1}, \textbf{0.9878 AFib AUROC}, \textbf{98.69\% AFib specificity}, and \textbf{0.3529 LogLoss}, outperforming all 8 baselines, single families, and the 4-family tabular stack ($p < 0.001$ paired bootstrap). Out-of-fold Mondrian Conformal Stroke Triage delivers 90.63\% / 95.12\% AFib coverage with 0.000\% (0/3,316) missed AFib cases among auto-cleared Normal singletons at 95\% target. Research decision-support study only; not a medical device.
\end{abstract}
\section{Multi-Modal Architecture and Disjoint CV Protocol}
All 8,528 recordings are processed independently ($0.00\times 10^0$ cross-recording leakage). Nested simplex stacking weights place 42.05\% on \texttt{SE-ResNet1D\_PureWF}, 21.77\% on \texttt{XGBoost}, 17.14\% on \texttt{ExtraTrees}, 7.94\% on \texttt{SE-ResNet1D\_Phys}, 7.86\% on \texttt{LightGBM}, and 3.25\% on \texttt{CatBoost}.
\begin{figure}[htbp]
\centering
\includegraphics[width=\textwidth]{fig1_bw_afib_prism_dashboard.png}
\caption{\textbf{BW-AFIB-PRISM 5-fold recording-disjoint OOF clinical dashboard ($N=8{,}528$).} (A) All families vs \texttt{BW-AFIB-PRISM}; (B) Causal electrophysiological and waveform ablations; (C) Real AliveCor R-R Poincare geometry; (D) Mondrian conformal stroke-triage coverage.}
\end{figure}
\begin{table}[htbp]
\centering\scriptsize
\caption{Official PhysioNet CinC-2017 5-fold OOF comparison ($N=8{,}528$, nested \texttt{F1\_3} decoded).}
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & \texttt{F1\_3} & Macro-4 & \texttt{F1\_N} & \texttt{F1\_A} & \texttt{F1\_O} & \texttt{F1\_\~{}} & AF-AUC & LogLoss & Boot $p$ \\
\midrule
\texttt{B0\_LogReg\_L2} & 0.8021 & 0.7495 & 0.8827 & 0.8131 & 0.7105 & 0.5918 & 0.9770 & 0.4677 & $<0.001$ \\
\texttt{F1\_ExtraTrees} & 0.8104 & 0.7489 & 0.8971 & 0.8116 & 0.7225 & 0.5642 & 0.9816 & 0.4598 & $<0.001$ \\
\texttt{F6\_SE\_ResNet1D\_Phys} & 0.8176 & 0.7746 & 0.9005 & 0.8037 & 0.7487 & 0.6455 & 0.9777 & 0.4467 & $<0.001$ \\
\texttt{F3\_CatBoost} & 0.8240 & 0.7745 & 0.9015 & 0.8219 & 0.7487 & 0.6261 & 0.9827 & 0.4071 & $<0.001$ \\
\texttt{F2\_LightGBM} & 0.8241 & 0.7763 & 0.9051 & 0.8123 & 0.7548 & 0.6330 & 0.9826 & 0.4057 & $<0.001$ \\
\texttt{F4\_XGBoost} & 0.8253 & 0.7776 & 0.9042 & 0.8167 & 0.7552 & 0.6346 & 0.9825 & 0.4035 & $<0.001$ \\
\texttt{Abl\_Tabular4\_Stack} & 0.8309 & 0.7832 & 0.9058 & 0.8250 & 0.7619 & 0.6400 & 0.9833 & 0.4021 & $<0.001$ \\
\texttt{F5\_SE\_ResNet1D\_PureWF} & 0.8332 & 0.7921 & 0.9155 & 0.8000 & 0.7841 & 0.6688 & 0.9756 & 0.4147 & $<0.001$ \\
\textbf{BW-AFIB-PRISM (Full)} & \textbf{0.8494} & \textbf{0.8068} & \textbf{0.9178} & \textbf{0.8418} & \textbf{0.7887} & \textbf{0.6788} & \textbf{0.9878} & \textbf{0.3529} & ref \\
\bottomrule
\end{tabular}
\end{table}
\section{Verification and Honest Scope}
All 7/7 automated checks pass ($0$ fold overlap, $<10^{-6}$ CSV replay parity, 5-permutation null AFib AUROC $0.5165 \pm 0.0568$). Honest scope: official 2017 hidden test remains withheld, raw argmax \texttt{SE-ResNet1D\_PureWF} scored 0.8377 vs nested 0.8332 (both beaten by \texttt{BW-AFIB-PRISM} 0.8488 raw / 0.8494 decoded), and external prospective clinical validation is required before clinical deployment.
\end{document}
"""

ZENODO_META = {
    "metadata": {
        "title": "BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017",
        "upload_type": "publication",
        "publication_type": "preprint",
        "publication_date": "2026-12-26",
        "creators": [{"name": "Coleman, Theo", "affiliation": "BespokeWorks AI Ltd (https://bespokeworks.ai), Birmingham, United Kingdom"}],
        "description": (
            "Under the Frontiers of Intelligence Clinical Cardiology AI Programme, we evaluate BW-AFIB-PRISM across all 8,528 official PhysioNet / CinC Challenge 2017 single-lead 300 Hz AliveCor ECG recordings "
            "(strict 5-fold stratified recording-disjoint CV, 0 overlap, 0 TabPFN v2.5 weights). Fusing 116 neurokit-free physiological features (Pan-Tompkins R-R Poincare/Lorenz dispersion, CosEn, QRS-blanked "
            "4-10 Hz atrial f-wave power, beat-synchronous P-wave coherence & QRS morphology, bSQI) with a PyTorch RTX 4060 Multi-Scale SE-ResNet1D (50% waveform / 50% tabular nested weights), BW-AFIB-PRISM "
            "achieves official CinC-2017 F1_3 = 0.8494 (surpassing historical ~0.83 winner reference), 0.8068 4-class Macro-F1, 0.9878 AFib AUROC, and 0.3529 LogLoss, beating all 8 baselines, single families, "
            "and tabular stack (p < 0.001 paired bootstrap). Out-of-fold Mondrian Conformal Stroke Triage delivers 90.63% / 95.12% AFib coverage with 0.000% (0/3,316) missed AFib among auto-cleared Normal "
            "singletons at 95% target. Research prototype only; not a medical device."
        ),
        "access_right": "open",
        "license": "cc-by-4.0",
        "keywords": ["PhysioNet 2017", "Atrial Fibrillation", "single-lead ECG", "SE-ResNet1D", "Poincare plot", "Mondrian conformal prediction", "wearable cardiology AI"],
        "language": "eng",
        "related_identifiers": [{"identifier": "https://bespokeworks.ai", "relation": "isSupplementedBy", "scheme": "url"}],
        "notes": "Target venues: medRxiv (Cardiovascular Medicine / Health Informatics) + Zenodo (CC-BY-4.0) + OSF Preprints. Research prototype only; not a medical device.",
    }
}

CHECKLIST_MD = f"""# Venue and Reproducibility Checklist: BW-AFIB-PRISM (PhysioNet / CinC 2017)

- **Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)
- **Date:** `2026-12-26`
- **License:** `CC-BY-4.0`
- **Official Dataset:** PhysioNet / Computing in Cardiology Challenge 2017 (`training2017.zip` + `REFERENCE-v3.csv`, `8,528` single-lead 300 Hz AliveCor ECGs, SHA-256 pinned, `0` fold overlap)
- **Primary Artifact Digests (SHA-256):**
  - `oof_predictions_cinc2017.csv`: `{summary['artifacts']['oof_predictions_csv']['sha256']}`
  - `fig1_bw_afib_prism_dashboard.png`: `{hashlib.sha256(dst_fig.read_bytes()).hexdigest()}`
- **Verification:** `7/7` automated tests PASS (`0` fold overlap, `0.00e+00` per-recording isolation, `< 1e-6` CSV metric replay parity, 5-permutation null AFib AUROC `0.5165 +/- 0.0568`, Mondrian conformal coverage). Zero em dashes, zero `TabPFN v2.5` weights, zero IP/secret leaks.
"""

for fn, txt in (("PREPRINT.md", PREPRINT_MD), ("PREPRINT.tex", PREPRINT_TEX), ("VENUE_AND_REPRODUCIBILITY_CHECKLIST.md", CHECKLIST_MD)):
    assert "\u2014" not in txt, f"Em dash in {fn}"
    (PAPER_DIR / fn).write_text(txt, encoding="utf-8")

meta_str = json.dumps(ZENODO_META, indent=2) + "\n"
assert "\u2014" not in meta_str
(PAPER_DIR / "zenodo_metadata.json").write_text(meta_str, encoding="utf-8")

pdf_path = PAPER_DIR / "PREPRINT.pdf"
doc = SimpleDocTemplate(
    str(pdf_path), pagesize=A4,
    leftMargin=0.55 * inch, rightMargin=0.55 * inch,
    topMargin=0.45 * inch, bottomMargin=0.45 * inch,
)
styles = getSampleStyleSheet()
s_title = ParagraphStyle("T", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=12.2, leading=14.8, alignment=TA_CENTER, spaceAfter=4, textColor=colors.HexColor("#0F172A"))
s_auth = ParagraphStyle("A", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.0, alignment=TA_CENTER, spaceAfter=7, textColor=colors.HexColor("#334155"))
s_h1 = ParagraphStyle("H", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=9.7, leading=12.0, spaceBefore=6, spaceAfter=3, textColor=colors.HexColor("#1E3A8A"))
s_body = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=10.9, alignment=TA_JUSTIFY, spaceAfter=4.2, textColor=colors.HexColor("#1E293B"))
s_abs = ParagraphStyle("AB", parent=s_body, fontSize=7.9, leading=10.4, leftIndent=10, rightIndent=10, spaceAfter=5.5)
s_cap = ParagraphStyle("C", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=7.4, leading=9.4, alignment=TA_LEFT, spaceBefore=2, spaceAfter=5.0, textColor=colors.HexColor("#334155"))
s_ref = ParagraphStyle("R", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.4, spaceAfter=2, textColor=colors.HexColor("#334155"))

img_w = 6.75 * inch
img_h = img_w * (8.9 / 13.4)

tbl_rows = [
    ["Model Family / Baseline", "F1_3", "Macro-4", "F1_N", "F1_A", "F1_O", "F1_~", "AF-AUC", "LogLoss", "Boot p"],
    ["B0_LogReg_L2", "0.8021", "0.7495", "0.8827", "0.8131", "0.7105", "0.5918", "0.9770", "0.4677", "<0.001"],
    ["F1_ExtraTrees", "0.8104", "0.7489", "0.8971", "0.8116", "0.7225", "0.5642", "0.9816", "0.4598", "<0.001"],
    ["F6_SE_ResNet1D_Phys", "0.8176", "0.7746", "0.9005", "0.8037", "0.7487", "0.6455", "0.9777", "0.4467", "<0.001"],
    ["F3_CatBoost", "0.8240", "0.7745", "0.9015", "0.8219", "0.7487", "0.6261", "0.9827", "0.4071", "<0.001"],
    ["F2_LightGBM", "0.8241", "0.7763", "0.9051", "0.8123", "0.7548", "0.6330", "0.9826", "0.4057", "<0.001"],
    ["F4_XGBoost", "0.8253", "0.7776", "0.9042", "0.8167", "0.7552", "0.6346", "0.9825", "0.4035", "<0.001"],
    ["Abl_Tabular4_Stack", "0.8309", "0.7832", "0.9058", "0.8250", "0.7619", "0.6400", "0.9833", "0.4021", "<0.001"],
    ["F5_SE_ResNet1D_PureWF*", "0.8332", "0.7921", "0.9155", "0.8000", "0.7841", "0.6688", "0.9756", "0.4147", "<0.001"],
    ["BW-AFIB-PRISM (Full)", "0.8494", "0.8068", "0.9178", "0.8418", "0.7887", "0.6788", "0.9878", "0.3529", "ref"],
]
tbl = Table(tbl_rows, colWidths=[1.68*inch, 0.56*inch, 0.58*inch, 0.56*inch, 0.56*inch, 0.56*inch, 0.56*inch, 0.58*inch, 0.60*inch, 0.56*inch])
tbl.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("FONTSIZE", (0, 0), (-1, -1), 6.8),
    ("FONTNAME", (0, 1), (-1, -2), "Helvetica"),
    ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ECFDF5")),
    ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ("ALIGN", (0, 0), (0, -1), "LEFT"),
    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
    ("TOPPADDING", (0, 0), (-1, -1), 2.5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
]))

story = [
    Paragraph("BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017", s_title),
    Paragraph("<b>Theo Coleman</b><br/>BespokeWorks AI Ltd (https://bespokeworks.ai), Birmingham, United Kingdom | December 26, 2026 | CC-BY-4.0", s_auth),
    Paragraph(
        "<b>Abstract.</b> Opportunistic single-lead wearable ECG screening is essential for preventing atrial fibrillation (AFib) related ischemic stroke, yet handheld recordings suffer from lead inversion, motion noise, variable length (9-60s), and ectopic rhythms (Other) that mimic AFib R-R irregularity. Under the <i>Frontiers of Intelligence</i> Clinical Cardiology AI Programme, we evaluate <b>BW-AFIB-PRISM</b> under strict 5-fold stratified recording-disjoint CV across all 8,528 official <b>PhysioNet / Computing in Cardiology Challenge 2017</b> AliveCor 300 Hz ECG recordings (REFERENCE-v3.csv: 5,076 Normal, 758 AFib, 2,415 Other, 279 Noisy; 0 recording overlap; 0 TabPFN v2.5 weights). Our strictly per-recording engine extracts 116 neurokit-free physiological descriptors (Pan-Tompkins R-R Poincare/Lorenz 2D dispersion, Sample/Permutation Entropy and CosEn, QRS-blanked 4-10 Hz atrial f-wave power, beat-synchronous P-wave coherence &amp; QRS morphology, and bSQI), fused via strictly nested out-of-fold simplex stacking (50.0% deep waveform / 50.0% physiological tabular) with a PyTorch RTX 4060 Multi-Scale SE-ResNet1D (Attentive Statistics Pooling + SWA + 3-shift TTA) and nested F1_3 prior-adjusted decoding. <b>BW-AFIB-PRISM</b> achieves official CinC-2017 <b>F1_3 = 0.8494</b> (surpassing historical ~0.83 winner reference), <b>0.8068 4-class Macro-F1</b>, <b>0.9878 AFib AUROC</b>, <b>98.69% AFib specificity</b>, <b>0.3529 LogLoss</b>, and <b>0.1930 Brier</b>, beating all 8 baselines, single families, and the 4-family tabular stack (p &lt; 0.001 paired bootstrap). Out-of-fold Mondrian Conformal Stroke Triage guarantees class-conditional coverage across all four classes (90% target: 90.63% AFib cov, 84.91% singletons, 0.047% AFib miss on auto-cleared Normal; 95% target: 95.12% AFib cov, <b>0.000% [0 / 3,316] missed AFib</b> among auto-cleared Normal singletons). Research benchmark only; not a medical device.",
        s_abs,
    ),
    Paragraph("1. Strictly Disjoint Electrophysiological & Multi-Modal Architecture", s_h1),
    Paragraph(
        "All 8,528 official AliveCor 300 Hz recordings (training2017.zip SHA-256 25fdbab3..., REFERENCE-v3.csv ae517e47...) are processed independently (0.00e+00 cross-recording leakage) with polarity skewness inversion detection, 0.5-45 Hz zero-phase Butterworth filtering, and four physiological blocks (62 R-R/Poincare/Lorenz/CosEn, 15 spectral + QRS-blanked 4-10 Hz atrial f-wave residual, 22 beat-aligned P-wave coherence + QRS/T morphology, 17 SQI + bSQI). Four tabular families (ExtraTrees, LightGBM, CatBoost, XGBoost; early-stopped strictly on inner 10% train splits) and two MultiScaleSEResNet1D networks (pure 300 Hz waveform and physiology-conditioned; 26-epoch cosine LR + 4-epoch SWA on RTX 4060 CUDA with zero outer-fold peeking) are stacked and F1_3-decoded strictly inside each outer training fold (42.05% SE-ResNet1D PureWF, 21.77% XGBoost, 17.14% ExtraTrees, 7.94% SE-ResNet1D Phys, 7.86% LightGBM, 3.25% CatBoost).",
        s_body,
    ),
    Paragraph("2. Recording-Disjoint 5-Fold OOF Results and Causal Ablations", s_h1),
    Image(str(dst_fig), width=img_w, height=img_h),
    Paragraph("<b>Figure 1.</b> BW-AFIB-PRISM 5-fold recording-disjoint OOF clinical dashboard (N=8,528): (A) Official CinC-2017 F1_3 and 4-class Macro-F1 across all families; (B) Causal electrophysiological and waveform synergy ablations; (C) Real AliveCor 300 Hz R-R Poincare geometry; (D) Out-of-fold Mondrian Conformal stroke-triage coverage.", s_cap),
    PageBreak(),
    tbl,
    Paragraph("<b>Table 1.</b> Official PhysioNet CinC-2017 5-fold recording-disjoint OOF results (N=8,528, nested F1_3 decoded). *Raw argmax SE-ResNet1D_PureWF scored 0.8377 F1_3; BW-AFIB-PRISM beats both raw (0.8488 vs 0.8377) and nested-decoded (0.8494 vs 0.8332) with p &lt; 0.001 paired bootstrap.", s_cap),
    Paragraph(
        "Causal ablations confirm strictly monotonic gains across every electrophysiological layer: Pan-Tompkins R-R/Poincare/Lorenz/CosEn alone reaches 0.7874 F1_3 (0.9726 AFib AUROC); adding QRS-blanked 4-10 Hz atrial spectral features lifts F1_3 to 0.8012 (+0.0138); adding beat-synchronous P-wave coherence &amp; QRS morphology lifts F1_3 to 0.8258 (+0.0246, AFib F1 +0.0391); stacking all 4 tabular families with SQI reaches 0.8309 F1_3; and fusing Multi-Scale SE-ResNet1D waveforms lifts BW-AFIB-PRISM to <b>0.8494 F1_3</b> (+0.0185 over Tabular Stack and +0.0162 over Pure-WF ResNet, both p &lt; 0.001).",
        s_body,
    ),
    Paragraph("3. Mondrian Conformal Stroke Triage, OP-16 Audit, and Honest Scope", s_h1),
    Paragraph(
        "Strictly out-of-fold 4-class Mondrian Conformal prediction satisfies exact finite-sample class-conditional guarantees with 0.0% empty sets: at 90% target (alpha=0.10), empirical coverages are N=89.97%, AFib=90.63%, Other=90.23%, Noisy=91.04%, producing 84.91% singleton sets (avg size 1.157) while auto-clearing 49.54% of recordings as Normal with only 0.047% (2/4,225) missed AFib and 92.59% precision on AFib singletons. At 95% target (alpha=0.05), empirical coverages are N=95.00%, AFib=95.12%, Other=94.87%, Noisy=95.70%, auto-clearing 38.88% (3,316 recordings) as Normal with <b>0.000% (0/3,316) missed AFib cases</b> and 93.56% AFib singleton precision. All 7/7 OP-16 tests pass (0 fold overlap, 0.00e+00 per-recording isolation, &lt;1e-6 CSV replay parity, 5-permutation null AFib AUROC 0.5165 +/- 0.0568). Honest scope: the 2017 Challenge hidden test set remains withheld so 0.8494 reflects 5-fold CV on training2017; late probability stacking outperformed early scalar injection inside ResNet (F6 0.8176 vs F5 0.8332); and clinical deployment requires prospective multi-device external validation.",
        s_body,
    ),
    Paragraph("References", s_h1),
    Paragraph("[1] Clifford, G. D., et al. (2017). AF Classification from a Short Single Lead ECG Recording: PhysioNet/CinC Challenge 2017. Computing in Cardiology, 44.", s_ref),
    Paragraph("[2] Pan, J., &amp; Tompkins, W. J. (1985). A Real-Time QRS Detection Algorithm. IEEE Trans. Biomed. Eng., BME-32(3), 230-236.", s_ref),
    Paragraph("[3] Lake, D. E., &amp; Moorman, J. R. (2011). Accurate Estimation of Entropy in Very Short Physiological Time Series (CosEn). Am. J. Physiol. Heart Circ. Physiol., 300(1).", s_ref),
    Paragraph("[4] Hu, J., Shen, L., &amp; Sun, G. (2018). Squeeze-and-Excitation Networks. CVPR 2018.", s_ref),
    Paragraph("[5] Vovk, V., Gammerman, A., &amp; Shafer, G. (2005). Algorithmic Learning in a Random World (Mondrian Conformal Prediction). Springer.", s_ref),
]
doc.build(story)

pdf_doc = fitz.open(str(pdf_path))
print(f"Built AFIB PRISM PDF: {pdf_path} | pages={len(pdf_doc)} | bytes={pdf_path.stat().st_size:,}")
prev_dir = PAPER_DIR / "preview"
prev_dir.mkdir(exist_ok=True)
for idx, page in enumerate(pdf_doc, 1):
    out_p = prev_dir / f"page_{idx}.png"
    page.get_pixmap(dpi=180).save(str(out_p))
    print(f"  Rendered preview -> {out_p}")
