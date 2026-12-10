# A Novel AI Driven Framework for Intelligent Network Traffic Analysis and Security Insights

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20SVDD%20%2B%20VAE-ee4c2c.svg)](#architecture-overview)
[![GBDT](https://img.shields.io/badge/Ensemble-LightGBM%20%2B%20XGBoost-brightgreen.svg)](#architecture-overview)

This repository contains the official, leakage-free implementation of **"A Novel AI Driven Framework for Intelligent Network Traffic Analysis and Security Insights"**—a unified **Dual-Gate Hybrid Network Intrusion Detection System (NIDS)** designed to detect both high-speed known cyber-attacks and unseen zero-day anomalies with sub-100 microsecond inference latency.

---

## Architecture Overview

1. **Dual-Stream Leakage-Free Preprocessing (`src/preprocessing/`)**
   - Strictly separated train/validation/test statistical fitting (medians, top-$K$ rare-category grouping, train-only $|r| > 0.95$ collinearity pruning).
   - **Neural Stream (Gate 1)**: Signed $\log(1+|x|)$ + Uniform `QuantileTransformer` + One-Hot Encoding.
   - **Tabular + Domain Stream (Gate 2)**: Raw traffic attributes + domain-engineered flow ratios (`bytes_ratio`, `pkts_ratio`, `bytes_per_pkt`, `load_ratio`, `ttl_diff`, `loss_total`, service/error rates, packet-size variance).

2. **Gate 1 — Unsupervised Multi-Modal Anomaly Filter (`src/models/gate1_models.py`)**
   - Trained **exclusively on benign traffic** using four complementary paradigms: **Extended Isolation Forest (EIF)**, **Deep SVDD**, **Variational Autoencoder (VAE)**, and **8-Component Diagonal GMM** in 16-D VAE latent space.
   - Standardized via **Robust Median/MAD Z-Scoring** (`RobustZScoreCalibrator`), combined with **Weighted + Max-Peak Fusion**, calibrated by maximizing Balanced Accuracy on mixed validation under `FPR <= 5%`, and paired with **Top-3 Feature Attribution** explainability.

3. **Gate 2 — Supervised Multi-Class Diagnosis & Calibrated OOD Zero-Day Gate (`src/models/gate2_models.py`)**
   - Fuses **Raw + Domain Features + 16-D VAE Latent Embeddings + Gate-1 Anomaly Z-Scores** (`68–87` features).
   - Uses validation-selected **Auto-SMOTE** (`Borderline-SMOTE` toggled on internal validation macro-F1), **power-damped class weights** ($w_c \propto N_c^{-0.35}$), and a **LightGBM + XGBoost multi-class ensemble**.
   - Applies an **Unlabeled Drift & Confidence/Entropy OOD Zero-Day Router** (`P(Attack)` Rescue + Entropy/Peak-Z gating) to catch unknown zero-day intrusions while minimizing false alarms on normal traffic.

---

## Repository Structure

```text
integrated final project/
├── .gitignore
├── requirements.txt
├── README.md
├── demo_app.py                        # Interactive Streamlit live security demo for viva / judge inspection
├── run_integrated_benchmark.py        # End-to-end training, ablation, LOAO zero-day & metrics runner
├── generate_plots.py                  # Generates 300 DPI figures from CSV benchmark outputs
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── feature_engineering.py     # Domain ratio engineering + train-only collinearity pruning
│   │   └── integrated_loader.py       # Strict official/disjoint dual-stream loaders (UNSW/NSL/CICIDS)
│   └── models/
│       ├── gate1_models.py            # EIF + DeepSVDD + VAE + 8-GMM + MAD calibration + XAI
│       ├── gate2_models.py            # Auto-SMOTE + LGBM/XGBoost + OOD Zero-Day Gate
│       └── dual_gate_pipeline.py      # Unified Dual-Gate integration & routing
└── results/
    ├── README.md
    ├── metrics/                       # Reproducible CSV benchmark outputs
    └── plots/                         # 300 DPI architectural and evaluation visualizations
```

---

## Key Verified Results

### End-to-End Holistic Performance (`results/metrics/holistic_integrated_final_metrics.csv`)

| Dataset | Test Flows | Accuracy | Precision | Recall | F1-Score | FPR | ROC-AUC | Latency ($\mu$s/flow) | Throughput (flows/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **UNSW-NB15** (Official Split) | 60,000 | **98.58%** | 92.11% | **99.78%** | **95.79%** | **1.66%** | **0.9976** | 52.73 | 18,963 |
| **NSL-KDD** (`KDDTest+` Unseen) | 22,544 | **89.70%** | **95.31%** | 86.14% | **90.49%** | 5.60% | **0.9741** | 36.75 | 27,211 |
| **CICIDS2017** (5-Day / 8 CSVs Disjoint) | 35,000 | **99.68%** | **99.60%** | **99.54%** | **99.57%** | **0.24%** | **0.9985** | 59.44 | 16,825 |

### Leave-One-Attack-Out (LOAO) & Unseen Zero-Day Recovery (`results/metrics/zeroday_loao_and_kddtest_metrics.csv`)

| Zero-Day Scenario | Pure Supervised Baseline | Integrated Dual-Gate Framework | Gain |
| :--- | ---: | ---: | ---: |
| **UNSW-NB15 `Worms`** | 89.86% | **98.55%** | +8.69% |
| **UNSW-NB15 `Backdoor`** | 99.50% | **99.75%** | +0.25% |
| **UNSW-NB15 `Shellcode`** | 97.67% | **97.67%** | Matched |
| **NSL-KDD 17 Unseen `KDDTest+` Subtypes** | — | **76.00%** (2,850 / 3,750) | Strict Unseen |
| **CICIDS2017 `PortScan`** | 0.12% | **95.84%** (1,614 / 1,684) | **+95.72%** |
| **CICIDS2017 `DDoS`** | 16.10% | **60.01%** (1,010 / 1,683) | **+43.91%** |
| **CICIDS2017 `FTP-Patator`** | 10.18% | 0.54% (known single-flow blind spot) | — |

---

## Installation & Usage

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare datasets** (UNSW-NB15 `train.csv`/`test.csv`, NSL-KDD `KDDTrain+`/`KDDTest+`, CICIDS2017 CSVs) and set the dataset root directory via environment variable (defaults to `d:\Btechproject\DATASETS CSV` locally):
   ```bash
   export NIDS_DATASETS_DIR="/path/to/DATASETS CSV"   # Linux/macOS
   set NIDS_DATASETS_DIR=d:\Btechproject\DATASETS CSV  # Windows CMD
   ```

3. **Launch the Live Interactive Security Demo (Recommended for Viva / Judge Demo)**:
   ```bash
   streamlit run demo_app.py
   ```
   Opens a local browser console letting you inspect individual unseen flows, Gate-1 detector Z-scores, Gate-2 confidence & entropy, Top-3 VAE feature clues, and live batch replay in real time.

4. **Run the complete benchmark & ablation suite**:
   ```bash
   python run_integrated_benchmark.py
   ```

5. **Regenerate publication plots** from `results/metrics/`:
   ```bash
   python generate_plots.py
   ```

---

## Team Contributions

> Developed at the **Department of Information Technology, University Institute of Engineering and Technology (UIET), CSJM University, Kanpur** (B.Tech. Final Year, 7th Semester) under the supervision of **Dr. Prateek Srivastava**:

- **Shreya Jain (`CSJMA23001390102`) — Unsupervised Anomaly Modeling, Representation Fusion & Security Calibration**:
  - Designed and implemented the **Gate 1 Unsupervised Anomaly Ensemble** (Extended Isolation Forest, Deep SVDD, Variational Autoencoder with 16-D latent space, and Multi-Modal 8-Component GMM).
  - Engineered the **Dual-Stream Signed-Log Quantile Scaling** pipeline, **Robust Median/MAD Z-Score Calibrator**, Balanced-Accuracy validation thresholding under strict FPR guardrails, **Unlabeled Drift & Entropy OOD Zero-Day Router**, and **Top-3 Feature Attribution** explainability.
  - Built the unified **Dual-Gate End-to-End Integration Architecture**, LOAO zero-day evaluation suite, and publication visualization/ablation pipeline.

- **Madhu Maddheshiya (`CSJMA23001390106`) — Supervised Multi-Class Classification, Domain Feature Engineering & Literature Benchmarking**:
  - Designed and implemented the **Domain-Engineered Network Ratio Features** across UNSW-NB15 (8 traffic ratio features), NSL-KDD, and CICIDS2017 (`bytes_ratio`, `pkts_ratio`, `bytes_per_pkt`, `load_ratio`, `ttl_diff`, `loss_total`, service/error rates).
  - Developed the **Supervised Multi-Class Gradient Boosted Ensemble** (LightGBM + XGBoost with Borderline Auto-SMOTE resampling, power-damped class balancing, and collinearity pruning).
  - Conducted the **Comprehensive Literature Review & Comparative Benchmarking** across 40+ published NIDS research papers and per-dataset baseline evaluations.
