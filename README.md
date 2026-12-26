# BW-AFIB-PRISM: Beat-Synchronous Electrophysiology, Multi-Scale SE-ResNet1D, Nested Prior-Adjusted Decoding, and Mondrian Conformal Stroke Triage on Official PhysioNet / CinC Challenge 2017

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai), Birmingham, United Kingdom)  
**Programme:** *Frontiers of Intelligence* Clinical Cardiology AI Programme  
**License:** MIT (Code) / CC-BY-4.0 (Preprint and Verification Reports)  
**Clinical Notice:** Research decision-support benchmark study only; not a cleared medical device or autonomous arrhythmia triage system.

---

## Headline Verified 5-Fold Recording-Disjoint OOF Results (`N = 8,528` Single-Lead 300 Hz ECGs)

Evaluated across all `8,528` official **PhysioNet / Computing in Cardiology Challenge 2017** AliveCor single-lead ECG recordings (`REFERENCE-v3.csv`: `5,076` Normal, `758` AFib, `2,415` Other, `279` Noisy; strict 5-fold recording-disjoint CV, `0` overlap, `0.00e+00` per-recording isolation drift, `0` `TabPFN v2.5` weights):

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

- **Mondrian Conformal Stroke Triage (Strictly Out-of-Fold, `0.0%` Empty Sets):**
  - `90%` Target: `Cov(N/AFib/O/~) = 89.97% / 90.63% / 90.23% / 91.04%`, `84.91%` singletons, `49.54%` auto-cleared Normal (`0.047%` AFib miss), `92.59%` AFib singleton precision.
  - `95%` Target: `Cov(N/AFib/O/~) = 95.00% / 95.12% / 94.87% / 95.70%`, `64.81%` singletons, `38.88%` (`3,316` recordings) auto-cleared Normal with **`0.000%` (`0 / 3,316`) missed AFib cases** and `93.56%` AFib singleton precision.

![BW-AFIB-PRISM Clinical Dashboard](results/fig1_bw_afib_prism_dashboard.png)

## Reproducibility and Verification

1. Download official PhysioNet / CinC Challenge 2017 `training2017.zip` and `REFERENCE-v3.csv` from `https://physionet.org/content/challenge-2017/1.0.0/` into `data/` and verify against `data/manifest_physionet2017_sha256.json`.
2. Run `python run_afib_prism.py` to reproduce beat-synchronous feature extraction, 6-family 5-fold CV, nested simplex stacking, nested `F1_3` decoding, and Mondrian conformal calibration.
3. Run `python -m pytest -v test_physionet_afib_op16.py` (`7/7 PASSED`).
