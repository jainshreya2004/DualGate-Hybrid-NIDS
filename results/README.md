# Verified Benchmark Results

All CSV tables in `metrics/` and 300 DPI publication plots in `plots/` were generated directly by executing `run_integrated_benchmark.py` and `generate_plots.py`.

## Files
- `metrics/holistic_integrated_final_metrics.csv` — End-to-end Dual-Gate metrics (Accuracy, Precision, Recall, F1, FPR, FNR, MCC, ROC-AUC, Latency, Throughput) across UNSW-NB15, NSL-KDD (`KDDTest+`), and CICIDS2017.
- `metrics/gate1_ablation_metrics.csv` — Standalone Unsupervised Gate 1 ensemble anomaly detection metrics.
- `metrics/gate2_ablation_raw_vs_fused.csv` — Gate 2 multi-class feature representation and classifier ablation (`Latent-16D`, `Raw+Eng`, `Integrated Fused`, `Fused + AutoSMOTE + LGBM/XGB`).
- `metrics/per_attack_recall_comparison.csv` — Per-attack-family recall comparison across all three datasets.
- `metrics/zeroday_loao_and_kddtest_metrics.csv` — Leave-One-Attack-Out (LOAO) zero-day evaluation and unseen `KDDTest+` attack subtype interception.
- `plots/` — 300 DPI architecture and benchmark visualizations for academic reporting and GitHub documentation.

