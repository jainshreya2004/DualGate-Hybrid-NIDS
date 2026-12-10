"""
generate_plots_bw.py
====================
Generates print-ready, high-contrast 300 DPI Black & White / Grayscale plots
with hatched bar patterns for the CSJMU B.Tech. Final Project Report, plus a
redesigned, easy-to-follow step-by-step System Architecture Diagram.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_DIR = os.path.join(BASE_DIR, "results", "metrics")
PLOTS_BW_DIR = os.path.join(BASE_DIR, "results", "plots_bw")
os.makedirs(PLOTS_BW_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "text.color": "#000000",
    "axes.labelcolor": "#000000",
    "axes.edgecolor": "#000000",
    "xtick.color": "#000000",
    "ytick.color": "#000000",
})


def _box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#000000", lw=1.4,
         ls="-", title_size=9.2, body_size=7.7, title_y=0.73, body_y=0.33):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(rect)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#000000", zorder=4)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center",
                fontsize=body_size, color="#1A1A1A", linespacing=1.28, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color="#000000", zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", ls="-", lw=1.4, rad=0.0,
           lx_off=0.0, ly_off=0.0, label_bg="#FFFFFF"):
    arr = patches.FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        mutation_scale=1.1,
        color="#000000", linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.6,
                fontweight="bold", color="#000000", zorder=6,
                bbox=dict(boxstyle="round,pad=0.16", facecolor=label_bg, edgecolor="#888888", lw=0.6))


def plot_architecture_bw():
    """Clear, left-to-right 5-stage step-by-step flowchart with zero crossing arrows."""
    fig, ax = plt.subplots(figsize=(14.0, 6.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(
        0.50, 0.968,
        "System Architecture: Step-by-Step Flow of the Dual-Gate Hybrid NIDS Framework",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#000000"
    )
    ax.text(
        0.50, 0.930,
        "Strict Training-Only Fitting  ->  Two Feature Streams  ->  Benign-Only Anomaly Filter (Gate 1)  ->  Feature Fusion  ->  Classifier & Zero-Day Router (Gate 2)",
        ha="center", va="center", fontsize=8.4, color="#333333", style="italic"
    )

    # Column / Stage banners at top
    col_headers = [
        (0.015, 0.165, "STEP 1: INPUT & CLEANING"),
        (0.205, 0.180, "STEP 2: FEATURE STREAMS"),
        (0.415, 0.185, "STEP 3: GATE 1 & FUSION"),
        (0.630, 0.175, "STEP 4: GATE 2 ROUTER"),
        (0.835, 0.150, "STEP 5: OUTPUTS"),
    ]
    for cx, cw, ctxt in col_headers:
        ax.text(cx + cw / 2, 0.885, ctxt, ha="center", va="center", fontsize=8.0,
                fontweight="bold", color="#000000",
                bbox=dict(boxstyle="square,pad=0.3", facecolor="#E6E6E6", edgecolor="#000000", lw=0.9))

    # STEP 1: Input
    _box(ax, 0.015, 0.32, 0.165, 0.38,
         "Network Flow Input",
         "Datasets:\nUNSW-NB15 / NSL-KDD /\nCICIDS2017 (8 CSVs)\n\nCleaning (Train-Only):\n- Drop IPs, ports, timestamps\n- Fill missing medians\n- Remove correlated (|r|>0.95)",
         fc="#F5F5F5", lw=1.6, title_y=0.84, body_y=0.41)

    # STEP 2: Two parallel clean streams
    _box(ax, 0.205, 0.54, 0.180, 0.24,
         "Stream A: Neural Scaling",
         "Signed log1p compression\n+ Uniform Quantile [0, 1]\n+ Top-K One-Hot Encoding\n(Fitted on Gate-1 normal rows)",
         fc="#FFFFFF", lw=1.4, title_y=0.78, body_y=0.38)

    _box(ax, 0.205, 0.14, 0.180, 0.28,
         "Stream B: Traffic Ratios",
         "Natural tabular values\n+ 7 to 8 domain ratios:\nbytes_ratio, pkts_ratio,\nbytes_per_pkt, ttl_diff,\nflag_sum, iat_ratio\n(Preserved for decision trees)",
         fc="#FFFFFF", lw=1.4, title_y=0.82, body_y=0.39)

    # Arrows Step 1 -> Step 2
    _arrow(ax, 0.180, 0.56, 0.205, 0.66, label="Neural", lx_off=0.0, ly_off=0.04)
    _arrow(ax, 0.180, 0.42, 0.205, 0.28, label="Trees", lx_off=0.0, ly_off=-0.04)

    # STEP 3 Top: Gate 1
    _box(ax, 0.415, 0.48, 0.185, 0.32,
         "Gate 1: Anomaly Filter",
         "(Trained ONLY on Normal Flows)\n1. Extended Isolation Forest\n2. Deep SVDD (128-64-32)\n3. 16-D VAE Reconstruction\n4. 8-Cluster Diagonal GMM\n\nMedian/MAD Z-Scores (z1..z4)\nCutoff tau: Val FPR <= 5%",
         fc="#EFEFEF", lw=1.7, title_y=0.88, body_y=0.43, body_size=7.4)

    # STEP 3 Bottom: Feature Fusion Hub
    _box(ax, 0.415, 0.12, 0.185, 0.26,
         "Feature Fusion Hub",
         "Combines per flow (68-87 dims):\n+ Stream B Raw & Ratios\n+ 16-D VAE Latent Codes\n+ 4 Gate-1 MAD Z-Scores\n+ Peak Anomaly Score (z_peak)",
         fc="#E6E6E6", lw=1.6, title_y=0.81, body_y=0.38, body_size=7.5)

    # Straight arrows Step 2 -> Step 3
    _arrow(ax, 0.385, 0.66, 0.415, 0.66)
    _arrow(ax, 0.385, 0.26, 0.415, 0.26)
    _arrow(ax, 0.507, 0.48, 0.507, 0.38, label="16-D Z + Peak", lx_off=0.0, ly_off=0.0)

    # STEP 4: Gate 2 Classifier & Router
    _box(ax, 0.630, 0.22, 0.175, 0.54,
         "Gate 2: Classifier &\nZero-Day Router",
         "Training Balance:\n- Power-damped weights (Nc^-0.35)\n- Validation-checked Auto-SMOTE\n\nSupervised Ensemble:\n- LightGBM (400) + XGBoost (400)\n\nFinal Decision Check:\n- Drift Guard (>50% flagged)\n- Benign Verification Gate\n- Normalized Entropy H(P)\n- Peak Anomaly Check (z_peak)",
         fc="#F5F5F5", lw=1.7, title_y=0.86, body_y=0.39, body_size=7.3)

    # Straight arrows Step 3 -> Step 4
    _arrow(ax, 0.600, 0.64, 0.630, 0.64, label="Flagged", ly_off=0.035)
    _arrow(ax, 0.600, 0.25, 0.630, 0.32, label="Fused\nVector", ly_off=-0.04)

    # Fast safe exit cleanly along orthogonal track between Gate-1 (y=0.80) and Step banners (y=0.885)
    ax.plot([0.507, 0.507, 0.910], [0.80, 0.835, 0.835],
            color="#000000", lw=1.3, ls="--", zorder=2)
    _arrow(ax, 0.910, 0.835, 0.910, 0.79, ls="--", lw=1.3)
    ax.text(0.715, 0.835, "Gate-1 Safe Fast Pass (when z <= tau & no drift)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#000000", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="#666666", lw=0.7))

    # STEP 5: 3 Final Output Boxes (far right, crisp horizontal arrows)
    _box(ax, 0.835, 0.62, 0.150, 0.17,
         "1. Benign Traffic",
         "Normal flow cleared\n(Sub-60 us latency)",
         fc="#FFFFFF", lw=1.5, title_y=0.70, body_y=0.30, body_size=7.6)

    _box(ax, 0.835, 0.37, 0.150, 0.20,
         "2. Known Attack",
         "Exact Attack Family:\nDoS, DDoS, PortScan,\nExploits, Bot, SSH...",
         fc="#E8E8E8", lw=1.6, title_y=0.76, body_y=0.34, body_size=7.5)

    _box(ax, 0.835, 0.11, 0.150, 0.21,
         "3. Zero-Day Alert\n+ Top-3 Features",
         "Unseen OOD Anomaly\nTop-3 VAE error clues\nfor analyst triage",
         fc="#D9D9D9", lw=1.8, title_y=0.74, body_y=0.28, body_size=7.4)

    _arrow(ax, 0.805, 0.70, 0.835, 0.70, label="Safe", ly_off=0.03)
    _arrow(ax, 0.805, 0.47, 0.835, 0.47, label="Known", ly_off=0.03)
    _arrow(ax, 0.805, 0.26, 0.835, 0.21, label="OOD /\nHigh Z", ly_off=-0.04)

    ax.text(0.50, 0.04,
            "Note: Flow moves left-to-right. Dashed bypass clears safe benign traffic quickly without delaying known-attack classification.",
            ha="center", va="center", fontsize=8.0, color="#333333")

    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_1_Architecture_Diagram.png"), dpi=300)
    plt.close(fig)


def plot_holistic_metrics_bw():
    df = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    datasets = df["Dataset"].tolist()
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    grays = ["#FFFFFF", "#CCCCCC", "#8C8C8C", "#4D4D4D", "#1A1A1A"]
    hatches = ["", "///", "...", "xxx", ""]

    x = np.arange(len(datasets))
    width = 0.155
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [3.2, 1.3]})

    for idx, (m, lbl, g, hpat) in enumerate(zip(metrics, labels, grays, hatches)):
        vals = df[m].values * 100.0
        bars = ax1.bar(
            x + (idx - 2) * width, vals, width, label=lbl,
            color=g, edgecolor="#000000", linewidth=0.8, hatch=hpat
        )
        for b in bars:
            hv = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, hv + 0.6, f"{hv:.2f}",
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold", rotation=90, color="#000000")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["UNSW-NB15\n(Official Split)", "NSL-KDD\n(KDDTest+ Unseen)", "CICIDS2017\n(5-Day / 8 CSVs Disjoint)"], fontweight="bold")
    ax1.set_ylim(75, 113.5)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("End-to-End Detection Performance (Black & White Print View)")
    ax1.grid(axis="y", linestyle="--", color="#999999", alpha=0.5)
    ax1.legend(loc="upper center", ncol=5, frameon=True, edgecolor="#000000", facecolor="#FFFFFF", fontsize=8.0)

    fpr_vals = df["FPR"].values * 100.0
    fpr_grays = ["#4D4D4D" if v < 2.0 else "#B3B3B3" for v in fpr_vals]
    fpr_hatches = ["", "///"]
    bars2 = ax2.bar(datasets, fpr_vals, width=0.48, color=fpr_grays, edgecolor="#000000", linewidth=0.9)
    for bi, b in enumerate(bars2):
        if fpr_vals[bi] >= 2.0:
            b.set_hatch("///")
        hv = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, hv + 0.16, f"{hv:.2f}%",
                 ha="center", va="bottom", fontsize=9, fontweight="bold", color="#000000")
    ax2.set_ylim(0, 7.2)
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.set_title("False Positive Rate (Lower is Better)")
    ax2.set_xticks(np.arange(len(datasets)))
    ax2.set_xticklabels(["UNSW", "NSL-KDD", "CICIDS"], fontweight="bold")
    ax2.grid(axis="y", linestyle="--", color="#999999", alpha=0.5)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_2_Holistic_Performance.png"), dpi=300)
    plt.close(fig)


def plot_gate2_ablation_bw():
    df = pd.read_csv(os.path.join(METRICS_DIR, "gate2_ablation_raw_vs_fused.csv"))
    datasets = ["UNSW-NB15", "NSL-KDD", "CICIDS2017"]
    configs = [
        "Old Latent-16D (XGBoost)",
        "Raw+Eng Features (XGBoost)",
        "Integrated Fused (XGBoost, No SMOTE)",
        "Integrated Fused + AutoSMOTE + LGBM/XGB",
    ]
    short_cfg = ["Latent-16D", "Raw+Domain", "Fused (No SMOTE)", "Fused+AutoSMOTE+LGBM/XGB"]
    grays = ["#FFFFFF", "#CCCCCC", "#737373", "#1A1A1A"]
    hatches = ["", "///", "...", ""]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(datasets))
    width = 0.19

    for ax, metric_col, title in [
        (axes[0], "Macro_F1", "Gate-2 Multi-Class Macro-F1 Across Configurations"),
        (axes[1], "Weighted_F1", "Gate-2 Multi-Class Weighted-F1 Across Configurations"),
    ]:
        for idx, (cfg, scfg, g, hpat) in enumerate(zip(configs, short_cfg, grays, hatches)):
            vals = [float(df[(df["Dataset"] == d) & (df["Configuration"] == cfg)][metric_col].iloc[0]) * 100.0 for d in datasets]
            bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=scfg,
                          color=g, edgecolor="#000000", linewidth=0.8, hatch=hpat)
            for b in bars:
                hv = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, hv + 0.8, f"{hv:.1f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#000000")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontweight="bold")
        ax.set_ylim(40, 108 if metric_col == "Weighted_F1" else 100)
        ax.set_ylabel("F1-Score (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", color="#999999", alpha=0.5)
        ax.legend(loc="lower right", fontsize=8, edgecolor="#000000", facecolor="#FFFFFF")

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_3_Gate2_Ablation_F1.png"), dpi=300)
    plt.close(fig)


def plot_zeroday_bw():
    df = pd.read_csv(os.path.join(METRICS_DIR, "zeroday_loao_and_kddtest_metrics.csv"))
    loao = df[df["Withheld_ZeroDay"] != "17 Unseen Attack Subtypes"].copy()
    labels = [
        "UNSW\nShellcode", "UNSW\nWorms", "UNSW\nBackdoor",
        "CICIDS\nFTP-Patator*", "CICIDS\nPortScan", "CICIDS\nDDoS"
    ]
    pure_vals = pd.to_numeric(loao["Pure_Supervised_Baseline_DR_Pct"]).values
    int_vals = pd.to_numeric(loao["Integrated_Detection_Rate_Pct"]).values

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    b1 = ax.bar(x - width / 2, pure_vals, width, label="Pure Supervised Baseline",
                color="#E0E0E0", edgecolor="#000000", linewidth=0.9, hatch="///")
    b2 = ax.bar(x + width / 2, int_vals, width, label="Proposed Integrated Dual-Gate",
                color="#333333", edgecolor="#000000", linewidth=0.9)

    for bars in (b1, b2):
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + 1.4, f"{hv:.2f}%",
                    ha="center", va="bottom", fontsize=8, fontweight="bold", color="#000000")

    ax.axhline(76.0, color="#000000", linestyle="--", linewidth=1.4,
               label="NSL-KDD 17 Unseen KDDTest+ Subtypes Recall: 76.00% (2,850/3,750)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Zero-Day Detection Recall (%)")
    ax.set_title("Leave-One-Attack-Out (LOAO) Zero-Day Generalization (*FTP-Patator: Single-Flow Limit)")
    ax.grid(axis="y", linestyle="--", color="#999999", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True, edgecolor="#000000", facecolor="#FFFFFF")

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_4_ZeroDay_Generalization.png"), dpi=300)
    plt.close(fig)


def plot_per_attack_recovery_bw():
    df = pd.read_csv(os.path.join(METRICS_DIR, "per_attack_recall_comparison.csv"))
    focus = [
        ("UNSW-NB15", "Generic", "UNSW: Generic"),
        ("UNSW-NB15", "Shellcode", "UNSW: Shellcode"),
        ("UNSW-NB15", "Fuzzers", "UNSW: Fuzzers"),
        ("UNSW-NB15", "DoS", "UNSW: DoS"),
        ("NSL-KDD", "DoS", "NSL: DoS"),
        ("NSL-KDD", "U2R", "NSL: U2R"),
        ("CICIDS2017", "Heartbleed", "CICIDS: Heartbleed"),
        ("CICIDS2017", "Infiltration", "CICIDS: Infiltration"),
        ("CICIDS2017", "Web Attack - Sql Injection", "CICIDS: SQLi"),
        ("CICIDS2017", "Web Attack - XSS", "CICIDS: XSS"),
    ]
    sub_labels, old_v, new_v = [], [], []
    for ds, cls, lbl in focus:
        r = df[(df["Dataset"] == ds) & (df["Attack_Category"] == cls)]
        if len(r):
            sub_labels.append(lbl)
            old_v.append(float(r["Old_Latent16D_Recall"].iloc[0]) * 100.0)
            new_v.append(float(r["Integrated_Final_Recall"].iloc[0]) * 100.0)

    x = np.arange(len(sub_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12.5, 4.8))
    b1 = ax.bar(x - width / 2, old_v, width, label="Latent-16D Only",
                color="#E0E0E0", edgecolor="#000000", linewidth=0.8, hatch="///")
    b2 = ax.bar(x + width / 2, new_v, width, label="Proposed Integrated Final",
                color="#262626", edgecolor="#000000", linewidth=0.8)

    for bars in (b1, b2):
        for b in bars:
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + 1.2, f"{hv:.1f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#000000")

    ax.set_xticks(x)
    ax.set_xticklabels(sub_labels, rotation=22, ha="right", fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Per-Class Recall (%)")
    ax.set_title("Minority & Complex Attack Recall Recovery: Latent-Only vs. Proposed Final Model")
    ax.grid(axis="y", linestyle="--", color="#999999", alpha=0.5)
    ax.legend(loc="upper right", edgecolor="#000000", facecolor="#FFFFFF")

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_5_PerAttack_Recovery.png"), dpi=300)
    plt.close(fig)


def plot_latency_throughput_bw():
    df = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    datasets = df["Dataset"].tolist()
    lat = df["Latency_us"].values
    thr = df["Throughput_flows_s"].values

    fig, ax1 = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(datasets))
    width = 0.36

    b1 = ax1.bar(x - width / 2, lat, width, color="#262626", edgecolor="#000000",
                 linewidth=0.9, label="Inference Latency (us/flow)")
    ax1.set_ylabel("Latency (microseconds / flow)", color="#000000", fontweight="bold")
    ax1.set_ylim(0, 75)

    ax2 = ax1.twinx()
    b2 = ax2.bar(x + width / 2, thr, width, color="#D9D9D9", edgecolor="#000000",
                 linewidth=0.9, hatch="///", label="Throughput (flows / sec)")
    ax2.set_ylabel("Throughput (flows / second)", color="#000000", fontweight="bold")
    ax2.set_ylim(0, 34000)

    for b in b1:
        hv = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, hv + 1.2, f"{hv:.2f} us",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#000000")
    for b in b2:
        hv = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, hv + 500, f"{int(hv):,}/s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#000000")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["UNSW-NB15", "NSL-KDD (KDDTest+)", "CICIDS2017"], fontweight="bold")
    ax1.set_title("End-to-End Inference Latency & Processing Throughput (CPU)")
    ax1.grid(axis="y", linestyle="--", color="#999999", alpha=0.45)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", edgecolor="#000000", facecolor="#FFFFFF")

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_6_Latency_vs_Throughput.png"), dpi=300)
    plt.close(fig)


def plot_routing_and_confusion_bw():
    df = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    titles = ["UNSW-NB15\n(60,000 Held-Out Flows)", "NSL-KDD KDDTest+\n(22,544 Unseen Flows)", "CICIDS2017\n(35,000 Disjoint Flows)"]

    for ax, (_, row), title in zip(axes, df.iterrows(), titles):
        n_norm = float(row["Normal_Flows"])
        n_atk = float(row["Attack_Flows"])
        ben_pass = float(row["Benign_Passed"])
        fp = n_norm - ben_pass
        known_tp = float(row["Known_Attacks_Caught"])
        zd_tp = float(row["ZeroDay_Alerts_Caught"])
        fn = n_atk - known_tp - zd_tp

        mat_pct = np.array([
            [ben_pass / n_norm * 100.0, fp / n_norm * 100.0, 0.0],
            [fn / n_atk * 100.0, known_tp / n_atk * 100.0, zd_tp / n_atk * 100.0],
        ])
        mat_cnt = np.array([
            [int(ben_pass), int(fp), 0],
            [int(fn), int(known_tp), int(zd_tp)],
        ])

        ax.imshow(mat_pct, cmap="Greys", vmin=0, vmax=105, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Pred:\nBenign", "Pred:\nKnown Atk", "Pred:\nZero-Day*"], fontsize=8.5, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True:\nBenign", "True:\nAttack"], fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        # Grid lines separating cells clearly in B&W
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
        ax.grid(which="minor", color="#000000", linestyle="-", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)

        for r_i in range(2):
            for c_i in range(3):
                pct_v = mat_pct[r_i, c_i]
                cnt_v = mat_cnt[r_i, c_i]
                if r_i == 0 and c_i == 2:
                    txt = "N/A\n(Benign FP\nin col 2)"
                    col = "#333333"
                else:
                    txt = f"{pct_v:.2f}%\n({cnt_v:,})"
                    col = "#FFFFFF" if pct_v > 52 else "#000000"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.2, fontweight="bold", color=col)

    fig.suptitle("Dual-Gate Decision Routing & Normalized Detection Matrix (*Unseen/OOD Zero-Day Catch)",
                 fontsize=11.5, fontweight="bold", y=1.03, color="#000000")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_7_Decision_Routing_Matrix.png"), dpi=300)
    plt.close(fig)


def plot_sota_comparison_bw():
    df_hol = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    ours_unsw = df_hol[df_hol["Dataset"] == "UNSW-NB15"].iloc[0]
    ours_nsl = df_hol[df_hol["Dataset"] == "NSL-KDD"].iloc[0]
    ours_cic = df_hol[df_hol["Dataset"] == "CICIDS2017"].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6))

    panels = [
        (
            axes[0],
            ["MIAF\n(2024)", "Mohale\n(2025)", "Singh\n(2022)", "Hossain\n(2026)", "Park\n(2025)", "Mubeen\n(2026)", "Ours\n(Final)"],
            [77.00, 87.00, 89.00, 93.42, 97.70, 98.02, float(ours_unsw["Accuracy"]) * 100.0],
            (70, 104), "UNSW-NB15: Accuracy vs. Literature", "Accuracy (%)", 0.5, 0.58
        ),
        (
            axes[1],
            ["MIAF\n(2024)", "Abdelkhalek\n(2023)", "Dinh\n(2017)", "Tang\n(2020)", "Fu DLNID\n(2022)", "Ours\n(Final)"],
            [85.60, 87.00, 88.60, 89.00, 89.65, float(ours_nsl["F1"]) * 100.0],
            (80, 94), "NSL-KDD (KDDTest+): F1 vs. Literature", "F1-Score (%)", 0.28, 0.55
        ),
        (
            axes[2],
            ["Hossain\n(2026)", "Imran\n(2021)", "Mubeen\n(2026)", "MIAF\n(2024)", "Figueiredo\n(2023)", "Khan\n(2021)", "Ours\n(Final)"],
            [95.31, 97.02, 97.98, 98.90, 99.01, 99.35, float(ours_cic["Accuracy"]) * 100.0],
            (92, 101.8), "CICIDS2017: Accuracy vs. Literature", "Accuracy (%)", 0.18, 0.58
        ),
    ]

    for ax, methods, vals, ylim, title, ylabel, tx_off, bw in panels:
        colors = ["#D9D9D9"] * (len(methods) - 1) + ["#1A1A1A"]
        bars = ax.bar(methods, vals, color=colors, edgecolor="#000000", linewidth=0.85, width=bw)
        for bi, b in enumerate(bars):
            if bi < len(bars) - 1:
                b.set_hatch("///")
            hv = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, hv + tx_off, f"{hv:.2f}%",
                    ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#000000")
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", color="#999999", alpha=0.45)
        ax.tick_params(axis="x", labelsize=7.4)

    fig.suptitle("Comparison Against Published Research Benchmarks (Lower Methods Ordered Left -> Proposed Right)",
                 fontsize=11.5, fontweight="bold", y=1.02, color="#000000")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_BW_DIR, "Figure_8_SOTA_Literature_Comparison.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_architecture_bw()
    plot_holistic_metrics_bw()
    plot_gate2_ablation_bw()
    plot_zeroday_bw()
    plot_per_attack_recovery_bw()
    plot_latency_throughput_bw()
    plot_routing_and_confusion_bw()
    plot_sota_comparison_bw()
    print(f"[Plots B&W] Generated 8 print-ready 300 DPI B&W figures in {PLOTS_BW_DIR}")
