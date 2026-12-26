# Venue and Reproducibility Checklist: BW-AFIB-PRISM (PhysioNet / CinC 2017)

- **Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)
- **Date:** `2026-12-26`
- **License:** `CC-BY-4.0`
- **Public Verification Repository:** `https://github.com/c1theo/BW-AFIB-PRISM`
- **Official Dataset:** PhysioNet / Computing in Cardiology Challenge 2017 (`training2017.zip` + `REFERENCE-v3.csv`, `8,528` single-lead 300 Hz AliveCor ECGs, SHA-256 pinned, `0` fold overlap)
- **Primary Artifact Digests (SHA-256):**
  - `oof_predictions_cinc2017.csv`: `dcada683af4d237fdeb9fcd62d2d897470d26c7c4b509f78884f76564b9d1647`
  - `fig1_bw_afib_prism_dashboard.png`: `d7cd5c9536daae7e3e77fc8ac4f5c7879f013c708218fefda2008543e4d7559f`
- **Verification:** `7/7` automated tests PASS (`0` fold overlap, `0.00e+00` per-recording isolation, `< 1e-6` CSV metric replay parity, 5-permutation null AFib AUROC `0.5165 +/- 0.0568`, Mondrian conformal coverage). Zero em dashes, zero `TabPFN v2.5` weights, zero IP/secret leaks.
