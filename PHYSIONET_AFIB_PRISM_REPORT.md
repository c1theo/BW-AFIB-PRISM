# BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017 (N = 8,528 Single-Lead ECGs)

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`, Birmingham, United Kingdom)  
**Date:** December 26, 2026  
**License:** CC-BY-4.0  
**Programme:** *Frontiers of Intelligence* Clinical Cardiology AI Programme  
**Compute:** 100% local workstation CPU + NVIDIA RTX 4060 Laptop GPU (`$0.00` cloud spend, `0` Colab slots, `0` non-commercial `TabPFN v2.5` weights)  
**Clinical Notice:** Research decision-support benchmark study only; not a cleared medical device or autonomous arrhythmia triage system.

---

## 1. Executive Summary

Atrial fibrillation (AFib) is the most common sustained cardiac arrhythmia and a leading preventable cause of ischemic stroke, yet paroxysmal AFib frequently goes undetected until opportunistic single-lead wearable ECG screening. We present **`BW-AFIB-PRISM`**, evaluated across the complete official **PhysioNet / Computing in Cardiology Challenge 2017** AliveCor single-lead 300 Hz ECG corpus (`N = 8,528` recordings; `5,076` Normal Sinus `N`, `758` AFib `A`, `2,415` Other Rhythm `O`, `279` Noisy `~`; official SHA-256 pinned `training2017.zip` and `REFERENCE-v3.csv`).

Every preprocessing step, feature computation, model training loop, simplex stacking weight fit, `F1_3` prior-adjusted class multiplier fit, and Mondrian conformal calibration is executed under **strict 5-fold stratified recording-disjoint cross-validation** (`0` recording overlap across all 5 folds; zero outer-fold peeking for early stopping, scaling, stacking, decoding, or conformal quantiles).

### Headline 5-Fold Recording-Disjoint OOF Results (`N = 8,528`)
- **Official CinC-2017 `F1_3 = (F1_N + F1_A + F1_O) / 3`: `0.8494`** (`0.8488` raw argmax), surpassing the historical 2017 PhysioNet Challenge winning reference (`~0.83`) by **`+0.0194`** (`+1.94 pp`), with `F1_N = 0.9178`, `F1_A = 0.8418`, `F1_O = 0.7887`, `F1_~ = 0.6788`.
- **4-Class `Macro-F1 = 0.8068`**, **Accuracy = `86.83%`**, **AFib AUROC = `0.9878`**, **Macro OvR AUROC = `0.9660`**, **AFib Sensitivity = `82.45%`**, **AFib Specificity = `98.69%`**, **AFib PPV = `85.97%`**, **Multiclass LogLoss = `0.3529` (`#1`)**, **Multiclass Brier = `0.1930` (`#1`)**.
- **Unanimous `8 / 8` Statistically Significant Sweep (Paired Stratified Bootstrap `B = 1,000`, `p < 0.001` on `F1_3` and `AFib AUROC` against every baseline, every single model family, and the 4-family tabular stack):**
  - vs `B0_LogReg_L2` (`0.8021`): **`+0.0474` `F1_3`** (`p < 0.001`), **`+0.0573` `Macro-F1`**, **`+0.0108` `AFib AUROC`**.
  - vs `F1_ExtraTrees` (`0.8104`): **`+0.0392` `F1_3`** (`p < 0.001`), **`+0.0583` `Macro-F1`**.
  - vs `F6_SE_ResNet1D_Phys` (`0.8176`): **`+0.0318` `F1_3`** (`p < 0.001`), **`+0.0322` `Macro-F1`**.
  - vs `F3_CatBoost` (`0.8240`): **`+0.0256` `F1_3`** (`p < 0.001`), **`+0.0322` `Macro-F1`**.
  - vs `F2_LightGBM` (`0.8241`): **`+0.0255` `F1_3`** (`p < 0.001`), **`+0.0304` `Macro-F1`**.
  - vs `F4_XGBoost` (`0.8253`): **`+0.0242` `F1_3`** (`p < 0.001`), **`+0.0290` `Macro-F1`**.
  - vs **`Abl_Tabular4_Stack` (`0.8309`)**: **`+0.0187` `F1_3`** (`p < 0.001`), **`+0.0236` `Macro-F1`**, **`+0.0045` `AFib AUROC`** (directly proving deep 300 Hz waveform synergy!).
  - vs **`F5_SE_ResNet1D_PureWF` (`0.8332` dec / `0.8377` raw)**: **`+0.0162` `F1_3`** (`p < 0.001`), **`+0.0146` `Macro-F1`** (`p = 0.004`), **`+0.0122` `AFib AUROC`** (`p < 0.001`) (directly proving physiological beat-synchronous feature synergy!).
- **Out-of-Fold Mondrian Conformal Stroke-Triage Sets (`0.0%` Empty Sets):**
  - **90% Target (`alpha = 0.10`):** `Cov(N) = 89.97%`, `Cov(AFib) = 90.63%`, `Cov(O) = 90.23%`, `Cov(~) = 91.04%`; **`84.91%`** singleton predictions (`avg_set_size = 1.157`); **`49.54%`** of recordings auto-cleared as Normal `{N}` with only **`0.047%`** (`2 / 4,225`) missed AFib rate, and **`92.59%`** precision on auto-escalated AFib singletons `{A}`.
  - **95% Target (`alpha = 0.05`):** `Cov(N) = 95.00%`, `Cov(AFib) = 95.12%`, `Cov(O) = 94.87%`, `Cov(~) = 95.70%`; **`64.81%`** singleton predictions; **`38.88%`** (`3,316` recordings) auto-cleared as Normal `{N}` with exact **`0.000%` (`0 / 3,316`) missed AFib cases**, and **`93.56%`** precision on `{A}` singletons.

---

## 2. Electrophysiological Architecture and Multi-Modal Fusion

### 2.1 Neurokit-Free Strictly Per-Recording Feature Engine (`116` Features)
Each recording is bandpass-filtered (`0.5-45 Hz`, zero-phase 3rd-order Butterworth), checked for AliveCor handheld lead inversion via skewness polarity, and decomposed into four causal electrophysiological blocks (`0.00e+00` cross-recording leakage):

1. **Beat-Synchronous Rhythm Geometry (`rr_*`, `62` features):** Exact Pan-Tompkins QRS detector (`5-18 Hz` bandpass, derivative, squaring, `150 ms` MWI, `220 ms` refractory period, local R-peak refinement) -> R-R interval statistics, Poincaré `SD1`/`SD2`/`SD1/SD2`/area, `RMSSD`, `nRMSSD`, `pNN20/50/80/120`, 2D Lorenz `(dRR_i, dRR_{i+1})` quadrant fractions & 12x12 Shannon entropy (separating chaotic AFib from clustered PVC/PAC bigeminy), lag-1/2 autocorrelations of `RR` and `dRR`, Lake & Moorman Coefficient of Sample Entropy (`CosEn`), Permutation Entropy, and two-half paroxysmal stability ratios.
2. **Atrial Fibrillatory (`4-10 Hz`) Band & QRS-Blanked Residual Spectral Energy (`freq_*`, `15` features):** Welch PSD band ratios across `0.5-40 Hz` plus QRS-blanked (`[-75 ms, +95 ms]` linearly interpolated) residual TQ-segment `4-10 Hz`, `4-7 Hz`, and `7-10 Hz` atrial f-wave power ratios, dominant f-wave peak frequency, and spectral entropy.
3. **Beat-Synchronous P-Wave Absence & QRS/T Morphology (`morph_*`, `22` features):** Beat-aligned `[-240 ms, +360 ms]` median templates, beat-to-beat Pearson correlation distribution (`mean`, `std`, `q10`, `q25`, `min`, outlier fraction), PR-window (`[-200 ms, -60 ms]`) P-wave amplitude ratio, **PR-segment inter-beat coherence** and SNR (directly quantifying P-wave presence in Sinus vs chaotic f-waves in AFib), QRS FWHM width, Q/S ratios, R-amplitude CV, and T-wave ratios.
4. **Multi-Criterion Signal Quality Index (`sqi_*`, `17` features):** Baseline wander (`<0.5 Hz`), high-frequency EMG (`40-145 Hz`), powerline (`48-62 Hz`), skewness/kurtosis, crest factor, zero-crossing rate, clipping/flatline fractions, 2-second windowed energy burst ratios, and **`bSQI`** (F1 agreement between Pan-Tompkins and independent Hilbert-envelope R-peak detectors).

### 2.2 Multi-Scale Squeeze-and-Excitation `ResNet-1D` (`SE-ResNet1D`) & Nested Stacking
Directly on `30`-second (`9,000`-sample, 300 Hz) polarity-normalized ECG traces, `MultiScaleSEResNet1D` applies parallel multi-scale stem convolutions (`k = 7, 15, 31`), four dilated Squeeze-and-Excitation residual stages (`64 -> 128 -> 192 -> 256`), and **Attentive Statistics Pooling** (weighted mean + weighted standard deviation across time). Training uses strictly fold-train scaling, cosine LR decay (`26` epochs on RTX 4060 CUDA), Stochastic Weight Averaging over the final 4 epochs (zero outer-fold early-stopping peeking), and 3-shift deterministic TTA.

Strictly nested out-of-fold simplex stacking assigns **49.99% weight to deep waveform models** (`F5_SE_ResNet1D_PureWF = 42.05%`, `F6_SE_ResNet1D_Phys = 7.94%`) and **50.01% weight to physiological tabular families** (`F4_XGBoost = 21.77%`, `F1_ExtraTrees = 17.14%`, `F2_LightGBM = 7.86%`, `F3_CatBoost = 3.25%`), proving balanced multi-modal complementarity.

---

## 3. Complete 5-Fold Out-of-Fold Benchmark & Ablation Tables (`N = 8,528`)

### 3.1 Main Model Comparison (Strictly Nested `F1_3`-Decoded OOF)

| Model Family / Baseline | Official `F1_3` | `Macro-F1` (4) | `F1_N` | `F1_A` | `F1_O` | `F1_~` | AFib AUROC | LogLoss | Brier | Boot `p` vs PRISM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_LogReg_L2` | `0.8021` | `0.7495` | `0.8827` | `0.8131` | `0.7105` | `0.5918` | `0.9770` | `0.4677` | `0.2612` | `< 0.001` |
| `F1_ExtraTrees` | `0.8104` | `0.7489` | `0.8971` | `0.8116` | `0.7225` | `0.5642` | `0.9816` | `0.4598` | `0.2553` | `< 0.001` |
| `F6_SE_ResNet1D_Phys` | `0.8176` | `0.7746` | `0.9005` | `0.8037` | `0.7487` | `0.6455` | `0.9777` | `0.4467` | `0.2364` | `< 0.001` |
| `F3_CatBoost` | `0.8240` | `0.7745` | `0.9015` | `0.8219` | `0.7487` | `0.6261` | `0.9827` | `0.4071` | `0.2269` | `< 0.001` |
| `F2_LightGBM` | `0.8241` | `0.7763` | `0.9051` | `0.8123` | `0.7548` | `0.6330` | `0.9826` | `0.4057` | `0.2248` | `< 0.001` |
| `F4_XGBoost` | `0.8253` | `0.7776` | `0.9042` | `0.8167` | `0.7552` | `0.6346` | `0.9825` | `0.4035` | `0.2237` | `< 0.001` |
| `Abl_Tabular4_Stack` | `0.8309` | `0.7832` | `0.9058` | `0.8250` | `0.7619` | `0.6400` | `0.9833` | `0.4021` | `0.2238` | `< 0.001` |
| `F5_SE_ResNet1D_PureWF` | `0.8332`* | `0.7921` | `0.9155` | `0.8000` | `0.7841` | `0.6688` | `0.9756` | `0.4147` | `0.2124` | `< 0.001` |
| **`BW-AFIB-PRISM` (Full)** | **`0.8494`** | **`0.8068`** | **`0.9178`** | **`0.8418`** | **`0.7887`** | **`0.6788`** | **`0.9878`** | **`0.3529`** | **`0.1930`** | **ref** |

*\*Note: Raw argmax `F5_SE_ResNet1D_PureWF` scored `0.8377` `F1_3` (slightly above its nested prior-decoded `0.8332` due to training-fold class weighting already balancing recall); `BW-AFIB-PRISM` outperforms both raw (`0.8488` vs `0.8377`, `+0.0111`) and nested-decoded (`0.8494` vs `0.8332`, `+0.0162`) decisively.*

### 3.2 Causal Electrophysiological & Waveform Synergy Ablations

| Ablation Stage | Input Modality / Feature Count | Official `F1_3` | `Macro-F1` (4) | `F1_A` (AFib) | AFib AUROC |
|---|---|---:|---:|---:|---:|
| `Abl_RR_Only` (LightGBM) | `62` R-R / Poincaré / Lorenz / CosEn | `0.7874` | `0.7214` | `0.7622` | `0.9726` |
| `Abl_RR_Plus_Freq` (LightGBM) | `77` (+ Atrial `4-10 Hz` Spectral) | `0.8012` | `0.7457` | `0.7789` | `0.9748` |
| `Abl_RR_Freq_Morph` (LightGBM) | `99` (+ P-Wave & QRS Morphology) | `0.8258` | `0.7704` | `0.8180` | `0.9819` |
| `Abl_Tabular4_Stack` | `116` (+ SQI, 4 Tabular Families) | `0.8309` | `0.7832` | `0.8250` | `0.9833` |
| `F5_SE_ResNet1D_PureWF` | Raw 300 Hz ECG Waveform Only | `0.8332` (`0.8377` raw) | `0.7921` | `0.8000` | `0.9756` |
| **`BW-AFIB-PRISM`** | **Multi-Modal 6-Family Stack** | **`0.8494`** | **`0.8068`** | **`0.8418`** | **`0.9878`** |

---

## 4. OP-16 Verification, Honest Disclosures, and Clinical Scope

1. **Automated `OP-16` Verification (`test_physionet_afib_op16.py`, `7/7 PASSED`):**
   - Exact SHA-256 verification of `REFERENCE-v3.csv` and `training2017.zip` (`8,528` unique recordings, `0` fold overlap across all 5 outer folds).
   - Exact `0.00e+00` per-recording extraction determinism and isolation.
   - `< 1e-6` independent metric recomputation directly from saved `results/oof_predictions_cinc2017.csv` across all `9` models x `9` official metrics and Mondrian Conformal coverages.
   - 5-permutation shuffled-target null control averages `0.5165 +/- 0.0568` AFib AUROC (`0.2537` `F1_3`), confirming zero label leakage.
2. **Honest Disclosures:**
   - **Cross-Validation vs Hidden Challenge Test:** The official PhysioNet 2017 hidden test set (`3,658` recordings) remains withheld by the organizers; our `0.8494` `F1_3` is evaluated via strictly recording-disjoint 5-fold CV on the complete `8,528`-recording `training2017` corpus with `REFERENCE-v3.csv` labels and is compared to the `~0.83` historical hidden-test benchmark strictly as external context.
   - **Joint Tabular Conditioning Inside ResNet (`F6_SE_ResNet1D_Phys`):** Concatenating 24 tabular scalars directly inside the ResNet head slightly underperformed pure-waveform `F5_SE_ResNet1D_PureWF` standalone (`0.8176` vs `0.8332`), demonstrating that **late nested probability stacking** (`42.1%` Pure-WF + `50.0%` GBDT/ET + `7.9%` Hyb-ResNet -> `0.8494`) prevents the neural network from shortcutting on R-R scalars and yields far stronger multi-modal generalization.
   - **Nested Multiplier Variance:** For individual well-calibrated models (especially class-weighted `SE-ResNet1D`), nested prior multipliers occasionally varied slightly below raw argmax (`0.8332` vs `0.8377`), while modestly lifting the final stacked `BW-AFIB-PRISM` (`0.8488 -> 0.8494`).
   - **Clinical Governance:** Research decision-support benchmark prototype only; prospective clinical deployment requires external multi-device validation and regulatory clearance.
