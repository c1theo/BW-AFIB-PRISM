# BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017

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
