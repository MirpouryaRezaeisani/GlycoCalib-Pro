# GlycoCalib-Pro: Uncertainty Calibration & Risk-Aware Hypoglycemia Alerting on Real T1D CGM Data

A GPU-accelerated, reproducible deep learning benchmark for **blood glucose trajectory forecasting**, **conformal uncertainty calibration**, and **risk-aware hypoglycemia alerting (`< 70 mg/dL`)** evaluated on **160 real Type 1 Diabetes (T1D) patients** (**3,066,512** 5-minute CGM readings) from the open **DiaData** repository (Zenodo `17285631`).

## Key Highlights
- **Strict Chronological Evaluation:** Per-patient `60% / 20% / 20%` temporal split (`648,796` train windows, `216,271` val/calibration windows) with gap-aware segmentation and zero cross-patient or future leakage.
- **3 Multi-Million-Parameter Architectures (FP16 AMP + RevIN):**
  - `DeepPatchTST` (`2.54M` params) — Patch Time-Series Transformer
  - `DeepBiGRUAttn` (`2.35M` params) — 3-Layer Bidirectional GRU + Multi-Head Self-Attention
  - `DeepResTCN` (`1.22M` params) — 5-Block Dilated Causal Residual TCN
- **Clinical Composite Quantile Loss:** Multi-quantile Pinball Loss (`[0.1, 0.5, 0.9]`) + non-crossing penalty + asymmetric hypoglycemia margin penalty + temporal smoothness regularization.
- **Post-Hoc Uncertainty Calibration:** Compares **Raw Quantiles**, **Split Conformalized Quantile Regression (CQR)**, and **Per-Patient Online Adaptive Conformal Inference (ACI)** targeting `80%` empirical coverage (`α = 0.2`).

## Benchmark Results (160 Real T1D Patients)

### Prediction Horizon: PH = 30 min
| Model | Method | RMSE (mg/dL) | Coverage (%) | Width (mg/dL) | Winkler ↓ | Med Hypo Sen (%) | LB Hypo Sen (%) | LB FAR (%) | Clarke A+B (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepPatchTST** | Raw | 22.27 ± 7.65 | 76.53 | 47.35 | 77.36 | 51.59 | 87.93 | 7.38 | 98.65 |
| **DeepPatchTST** | Split CQR | 22.27 ± 7.65 | 79.98 | 50.47 | 77.10 | 51.59 | 89.44 | 8.03 | 98.65 |
| **DeepPatchTST** | Online ACI | 22.27 ± 7.65 | 79.72 | 54.82 | 74.73 | 51.59 | 92.38 | 8.90 | 98.65 |
| **DeepBiGRUAttn** | Raw | 22.37 ± 7.70 | 75.77 | 45.31 | 77.01 | 54.17 | 89.59 | 7.64 | 98.72 |
| **DeepBiGRUAttn** | Split CQR | 22.37 ± 7.70 | 80.18 | 49.30 | 76.63 | 54.17 | 91.21 | 8.56 | 98.72 |
| **DeepBiGRUAttn** | Online ACI | 22.37 ± 7.70 | 79.71 | 54.25 | 74.42 | 54.17 | 93.12 | 9.40 | 98.72 |
| **DeepResTCN** | Raw | **22.15 ± 7.61** | 77.03 | 47.06 | 76.60 | **55.03** | 89.31 | 7.53 | **98.73** |
| **DeepResTCN** | Split CQR | **22.15 ± 7.61** | 80.18 | 49.94 | 76.41 | **55.03** | 90.13 | 8.16 | **98.73** |
| **DeepResTCN** | Online ACI | **22.15 ± 7.61** | 79.71 | 54.19 | **73.76** | **55.03** | **93.17** | 8.90 | **98.73** |

### Prediction Horizon: PH = 60 min
| Model | Method | RMSE (mg/dL) | Coverage (%) | Width (mg/dL) | Winkler ↓ | Med Hypo Sen (%) | LB Hypo Sen (%) | LB FAR (%) | Clarke A+B (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepPatchTST** | Raw | 39.38 ± 12.18 | 75.18 | 85.22 | 141.39 | 24.52 | 73.57 | 14.21 | 96.78 |
| **DeepPatchTST** | Split CQR | 39.38 ± 12.18 | 80.29 | 93.91 | 140.45 | 24.52 | 77.40 | 16.49 | 96.78 |
| **DeepPatchTST** | Online ACI | 39.38 ± 12.18 | 79.53 | 97.67 | 124.97 | 24.52 | 86.38 | 17.19 | 96.78 |
| **DeepBiGRUAttn** | Raw | 39.46 ± 12.20 | 75.88 | 86.25 | 140.70 | 24.81 | 73.78 | 14.49 | 96.81 |
| **DeepBiGRUAttn** | Split CQR | 39.46 ± 12.20 | 80.17 | 93.62 | 140.01 | 24.81 | 77.88 | 16.40 | 96.81 |
| **DeepBiGRUAttn** | Online ACI | 39.46 ± 12.20 | 79.50 | 97.65 | 124.96 | 24.81 | 87.02 | 17.22 | 96.81 |
| **DeepResTCN** | Raw | **39.23 ± 12.11** | 75.72 | 85.70 | 140.59 | **25.56** | 73.04 | 14.38 | **96.81** |
| **DeepResTCN** | Split CQR | **39.23 ± 12.11** | 80.18 | 93.39 | 139.84 | **25.56** | 77.31 | 16.34 | **96.81** |
| **DeepResTCN** | Online ACI | **39.23 ± 12.11** | 79.56 | 97.24 | **124.13** | **25.56** | **87.44** | 16.99 | **96.81** |

## Visuals
![Calibration Comparison](outputs/calibration_comparison.png)
![DeepPatchTST PH=60m Trace](outputs/trace_DeepPatchTST_PH60m.png)
![GPU Training Curves](outputs/gpu_training_curves.png)

## Quickstart
```bash
pip install -r requirements.txt
python src/prepare_diadata.py
python run_heavy_bench.py
```
