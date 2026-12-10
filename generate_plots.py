"""
generate_plots.py
=================
Generates 300 DPI publication-grade visualizations directly from verified CSV
outputs in results/metrics/ plus a clean block diagram of the Dual-Gate architecture.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_DIR = os.path.join(BASE_DIR, "results", "metrics")
PLOTS_DIR = os.path.join(BASE_DIR, "results", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF4FB", edgecolor="#1F4E79", lw=1.5):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=7.8, color="#333333")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#111111")


def draw_arrow(ax, x1, y1, x2, y2, label="", color="#1F4E79", rad=0.0, lx_off=0.0, ly_off=0.0):
    arrow = patches.FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linewidth=1.6
    )
    ax.add_patch(arrow)
    if label:
        mx, my = (x1 + x2) / 2 + lx_off, (y1 + y2) / 2 + ly_off
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.8,
                fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))


def plot_architecture():
    fig, ax = plt.subplots(figsize=(13.5, 6.2))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.96,
            "Proposed Dual-Gate Hybrid Framework for Intelligent Network Traffic Analysis & Security",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F2C59")

    # Stage 1: Ingress & Dual-Stream Preprocessing
    draw_box(ax, 0.02, 0.56, 0.21, 0.28,
             "1. Ingress Network Flows",
             "UNSW-NB15 / NSL-KDD / CICIDS2017\n(Train-Only Cleaning, Top-K & |r|>0.95 Prune)",
             facecolor="#E8F0FE", edgecolor="#1A73E8")

    draw_box(ax, 0.02, 0.20, 0.21, 0.26,
             "Dual-Stream Scaling",
             "Stream A: Signed Log1p + Quantile [0,1]\nStream B: 8 Domain Ratios + Raw Flow",
             facecolor="#F1F8E9", edgecolor="#33691E")

    draw_arrow(ax, 0.125, 0.56, 0.125, 0.46, color="#1A73E8")

    # Stage 2: Gate 1
    draw_box(ax, 0.28, 0.52, 0.27, 0.36,
             "2. Gate 1: Unsupervised Ensemble",
             "Benign-Only Normal Profile Learning:\nEIF + Deep SVDD + VAE (16-D Latent) + 8-GMM\nRobust Median/MAD Z-Scoring + Peak Fusion\nBalanced-Acc Threshold (Val FPR <= 5%)",
             facecolor="#FFF3E0", edgecolor="#E65100")

    draw_arrow(ax, 0.23, 0.70, 0.28, 0.70, "Neural\nStream", color="#1A73E8")
    draw_arrow(ax, 0.23, 0.33, 0.28, 0.62, "", color="#33691E", rad=-0.12)

    # Handshake / Feature Fusion
    draw_box(ax, 0.28, 0.14, 0.27, 0.26,
             "Latent + Domain Fusion Hub",
             "68-87 Fused Features per Flow:\nRaw + Domain Ratios + 16-D VAE Latent Z\n+ 4 Calibrated Gate-1 Z-Scores + Max Peak",
             facecolor="#EDE7F6", edgecolor="#5E35B1")

    draw_arrow(ax, 0.23, 0.28, 0.28, 0.26, "Domain\nStream", color="#33691E")
    draw_arrow(ax, 0.415, 0.52, 0.415, 0.40, "16-D Z +\nAnomaly Scores", color="#5E35B1")

    # Stage 3: Gate 2
    draw_box(ax, 0.60, 0.44, 0.20, 0.42,
             "3. Gate 2: Supervised\nMulti-Class Engine",
             "Auto-SMOTE (Val Toggle)\nPower-Damped Weights\nLightGBM + XGBoost\nMulti-Class Ensemble\n+ OOD Drift / Entropy Gate",
             facecolor="#E0F2F1", edgecolor="#00695C")

    draw_arrow(ax, 0.55, 0.70, 0.60, 0.68, "Flagged\n(+ Rescue)", color="#E65100", ly_off=0.04)
    draw_arrow(ax, 0.55, 0.27, 0.60, 0.52, "Fused\nVector", color="#5E35B1", ly_off=-0.04)

    # Stage 4: Final Decisions + XAI
    draw_box(ax, 0.84, 0.71, 0.14, 0.17,
             "Benign Traffic",
             "Fast-Path Normal\n(Sub-60 us Latency)",
             facecolor="#E8F5E9", edgecolor="#2E7D32")

    draw_box(ax, 0.84, 0.45, 0.14, 0.20,
             "Known Attack",
             "Exact Attack Family\n(DoS, DDoS, PortScan,\nExploits, Bot, SSH...)",
             facecolor="#FFEBEE", edgecolor="#C62828")

    draw_box(ax, 0.84, 0.15, 0.14, 0.23,
             "Zero-Day Alert\n+ Top-3 XAI",
             "Novel/OOD Anomaly\nTop-3 VAE Attribution\nFeatures for SOC Analyst",
             facecolor="#FFF8E1", edgecolor="#F9A825")

    draw_arrow(ax, 0.415, 0.88, 0.91, 0.88, "Gate-1 Normal & Safe Pass", color="#2E7D32", rad=-0.06, ly_off=0.04)
    draw_arrow(ax, 0.80, 0.72, 0.84, 0.78, "G2 Normal", color="#2E7D32", ly_off=0.03)
    draw_arrow(ax, 0.80, 0.58, 0.84, 0.55, "Confident", color="#C62828", ly_off=0.03)
    draw_arrow(ax, 0.80, 0.47, 0.84, 0.27, "OOD / Peak-Z", color="#F57F17", lx_off=0.01)

    fig.savefig(os.path.join(PLOTS_DIR, "Figure_1_Architecture_Diagram.png"), dpi=300)
    plt.close(fig)


def plot_holistic_metrics():
    df = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    datasets = df["Dataset"].tolist()
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    colors = ["#1F4E79", "#2E75B6", "#4CAF50", "#FF9800", "#7B1FA2"]

    x = np.arange(len(datasets))
    width = 0.15

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3.2, 1.3]})

    for idx, (m, lbl, col) in enumerate(zip(metrics, labels, colors)):
        vals = df[m].values * 100.0
        bars = ax1.bar(x + (idx - 2) * width, vals, width, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.2, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["UNSW-NB15\n(Official Split)", "NSL-KDD\n(KDDTest+ Unseen)", "CICIDS2017\n(5-Day / 8 CSVs Disjoint)"], fontweight="bold")
    ax1.set_ylim(75, 108)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Holistic End-to-End Detection Performance")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", ncol=3, frameon=True)

    fpr_vals = df["FPR"].values * 100.0
    bar_cols = ["#2E7D32" if v < 2.0 else "#EF6C00" for v in fpr_vals]
    bars2 = ax2.bar(datasets, fpr_vals, width=0.5, color=bar_cols, edgecolor="white")
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.15, f"{h:.2f}%",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, 7.2)
    ax2.set_ylabel("False Positive Rate (%)")
    ax2.set_title("Holistic False Positive Rate (Lower Better)")
    ax2.set_xticks(np.arange(len(datasets)))
    ax2.set_xticklabels(["UNSW", "NSL-KDD", "CICIDS"], fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_2_Holistic_Performance.png"), dpi=300)
    plt.close(fig)


def plot_gate2_ablation():
    df = pd.read_csv(os.path.join(METRICS_DIR, "gate2_ablation_raw_vs_fused.csv"))
    datasets = ["UNSW-NB15", "NSL-KDD", "CICIDS2017"]
    configs = [
        "Old Latent-16D (XGBoost)",
        "Raw+Eng Features (XGBoost)",
        "Integrated Fused (XGBoost, No SMOTE)",
        "Integrated Fused + AutoSMOTE + LGBM/XGB",
    ]
    short_cfg = ["Latent-16D", "Raw+Domain", "Fused (No SMOTE)", "Fused+AutoSMOTE+LGBM/XGB"]
    colors = ["#90A4AE", "#42A5F5", "#26A69A", "#E65100"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(datasets))
    width = 0.19

    for ax, metric_col, title in [
        (axes[0], "Macro_F1", "Gate-2 Multi-Class Macro-F1 Across Ablations"),
        (axes[1], "Weighted_F1", "Gate-2 Multi-Class Weighted-F1 Across Ablations"),
    ]:
        for idx, (cfg, scfg, col) in enumerate(zip(configs, short_cfg, colors)):
            vals = []
            for d in datasets:
                row = df[(df["Dataset"] == d) & (df["Configuration"] == cfg)]
                vals.append(float(row[metric_col].iloc[0]) * 100.0)
            bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=scfg, color=col, edgecolor="white")
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}",
                        ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontweight="bold")
        ax.set_ylim(40, 108 if metric_col == "Weighted_F1" else 100)
        ax.set_ylabel("F1-Score (%)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_3_Gate2_Ablation_F1.png"), dpi=300)
    plt.close(fig)


def plot_zeroday():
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
    b1 = ax.bar(x - width / 2, pure_vals, width, label="Pure Supervised Baseline", color="#78909C", edgecolor="white")
    b2 = ax.bar(x + width / 2, int_vals, width, label="Proposed Integrated Dual-Gate", color="#1565C0", edgecolor="white")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.2f}%",
                    ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.axhline(76.0, color="#E65100", linestyle="--", linewidth=1.4,
               label="NSL-KDD 17 Unseen KDDTest+ Subtypes Recall: 76.00% (2,850/3,750)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("Zero-Day Interception Recall (%)")
    ax.set_title("Leave-One-Attack-Out (LOAO) Zero-Day Generalization (*FTP-Patator: Known Single-Flow Blind Spot)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=2, fontsize=8.3, frameon=True)

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_4_ZeroDay_Generalization.png"), dpi=300)
    plt.close(fig)


def plot_per_attack_recovery():
    df = pd.read_csv(os.path.join(METRICS_DIR, "per_attack_recall_comparison.csv"))
    # Select notable classes showing architectural improvements + key anchors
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
    b1 = ax.bar(x - width / 2, old_v, width, label="Old Latent-16D Only", color="#B0BEC5", edgecolor="white")
    b2 = ax.bar(x + width / 2, new_v, width, label="Proposed Integrated Final", color="#00897B", edgecolor="white")

    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(sub_labels, rotation=22, ha="right", fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Per-Class Recall (%)")
    ax.set_title("Minority & Complex Attack Class Recall Recovery: Latent-Only vs. Integrated Framework")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_5_PerAttack_Recovery.png"), dpi=300)
    plt.close(fig)


def plot_latency_throughput():
    df = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    datasets = df["Dataset"].tolist()
    lat = df["Latency_us"].values
    thr = df["Throughput_flows_s"].values

    fig, ax1 = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(datasets))
    width = 0.36

    b1 = ax1.bar(x - width / 2, lat, width, color="#1F4E79", label="Inference Latency (us/flow)")
    ax1.set_ylabel("Latency (microseconds / flow)", color="#1F4E79", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#1F4E79")
    ax1.set_ylim(0, 75)

    ax2 = ax1.twinx()
    b2 = ax2.bar(x + width / 2, thr, width, color="#2E7D32", label="Throughput (flows / sec)")
    ax2.set_ylabel("Throughput (flows / second)", color="#2E7D32", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#2E7D32")
    ax2.set_ylim(0, 34000)

    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.2f} us",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1F4E79")
    for b in b2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 500, f"{int(h):,}/s",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#2E7D32")

    ax1.set_xticks(x)
    ax1.set_xticklabels(["UNSW-NB15", "NSL-KDD (KDDTest+)", "CICIDS2017"], fontweight="bold")
    ax1.set_title("End-to-End Inference Latency & Real-Time Processing Throughput")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_6_Latency_vs_Throughput.png"), dpi=300)
    plt.close(fig)


def plot_routing_and_confusion():
    df = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    datasets = df["Dataset"].tolist()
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

        # 2x3 decision routing matrix normalized by true class (%)
        mat_pct = np.array([
            [ben_pass / n_norm * 100.0, fp / n_norm * 100.0, 0.0],
            [fn / n_atk * 100.0, known_tp / n_atk * 100.0, zd_tp / n_atk * 100.0],
        ])
        mat_cnt = np.array([
            [int(ben_pass), int(fp), 0],
            [int(fn), int(known_tp), int(zd_tp)],
        ])

        im = ax.imshow(mat_pct, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Pred:\nBenign", "Pred:\nKnown Atk", "Pred:\nZero-Day*"], fontsize=8.5, fontweight="bold")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["True:\nBenign", "True:\nAttack"], fontsize=8.8, fontweight="bold")
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        for r_i in range(2):
            for c_i in range(3):
                pct_v = mat_pct[r_i, c_i]
                cnt_v = mat_cnt[r_i, c_i]
                if r_i == 0 and c_i == 2:
                    txt = "N/A\n(Benign FP\nin col 2)"
                    col = "#555555"
                else:
                    txt = f"{pct_v:.2f}%\n({cnt_v:,})"
                    col = "white" if pct_v > 52 else "#111111"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.2, fontweight="bold", color=col)

    fig.suptitle("Dual-Gate Decision Routing & Normalized Detection Matrix (*Unseen/OOD Zero-Day Catch)",
                 fontsize=11.5, fontweight="bold", y=1.03, color="#0F2C59")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_7_Decision_Routing_Matrix.png"), dpi=300)
    plt.close(fig)


def plot_sota_comparison():
    df_hol = pd.read_csv(os.path.join(METRICS_DIR, "holistic_integrated_final_metrics.csv"))
    ours_unsw = df_hol[df_hol["Dataset"] == "UNSW-NB15"].iloc[0]
    ours_nsl = df_hol[df_hol["Dataset"] == "NSL-KDD"].iloc[0]
    ours_cic = df_hol[df_hol["Dataset"] == "CICIDS2017"].iloc[0]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.6))

    # Panel A: UNSW-NB15 Accuracy vs Hybrid & SOTA Literature
    unsw_methods = ["MIAF\n(2024)", "Mohale\n(2025)", "Singh\n(2022)", "Hossain\n(2026)", "Park\n(2025)", "Mubeen\n(2026)", "Ours\n(Final)"]
    unsw_acc = [77.00, 87.00, 89.00, 93.42, 97.70, 98.02, float(ours_unsw["Accuracy"]) * 100.0]
    cols_u = ["#90A4AE"] * 6 + ["#1565C0"]
    b = axes[0].bar(unsw_methods, unsw_acc, color=cols_u, width=0.58)
    axes[0].set_ylim(70, 104)
    axes[0].set_title("UNSW-NB15: Accuracy vs. Hybrid & SOTA", fontweight="bold")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].tick_params(axis="x", labelsize=7.5)
    for bar in b:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    # Panel B: NSL-KDD KDDTest+ F1-Score vs Literature
    nsl_methods = ["MIAF\n(2024)", "Abdelkhalek\n(2023)", "Dinh\n(2017)", "Tang\n(2020)", "Fu DLNID\n(2022)", "Ours\n(Final)"]
    nsl_f1 = [85.60, 87.00, 88.60, 89.00, 89.65, float(ours_nsl["F1"]) * 100.0]
    cols_n = ["#90A4AE"] * 5 + ["#00897B"]
    b2 = axes[1].bar(nsl_methods, nsl_f1, color=cols_n, width=0.55)
    axes[1].set_ylim(80, 94)
    axes[1].set_title("NSL-KDD (KDDTest+): F1 vs. Literature", fontweight="bold")
    axes[1].set_ylabel("F1-Score (%)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].tick_params(axis="x", labelsize=7.6)
    for bar in b2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.28, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    # Panel C: CICIDS2017 Accuracy vs Hybrid & SOTA Literature
    cic_methods = ["Hossain\n(2026)", "Imran\n(2021)", "Mubeen\n(2026)", "MIAF\n(2024)", "Figueiredo\n(2023)", "Khan\n(2021)", "Ours\n(Final)"]
    cic_acc = [95.31, 97.02, 97.98, 98.90, 99.01, 99.35, float(ours_cic["Accuracy"]) * 100.0]
    cols_c = ["#90A4AE"] * 6 + ["#E65100"]
    b3 = axes[2].bar(cic_methods, cic_acc, color=cols_c, width=0.58)
    axes[2].set_ylim(92, 101.8)
    axes[2].set_title("CICIDS2017: Accuracy vs. Hybrid & SOTA", fontweight="bold")
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)
    axes[2].tick_params(axis="x", labelsize=7.4)
    for bar in b3:
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.18, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    fig.suptitle("Direct Comparison Against Published Research Benchmarks", fontsize=12, fontweight="bold", y=1.02, color="#0F2C59")
    plt.tight_layout()
    fig.savefig(os.path.join(PLOTS_DIR, "Figure_8_SOTA_Literature_Comparison.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot_architecture()
    plot_holistic_metrics()
    plot_gate2_ablation()
    plot_zeroday()
    plot_per_attack_recovery()
    plot_latency_throughput()
    plot_routing_and_confusion()
    plot_sota_comparison()
    print(f"[Plots] Generated 8 high-res 300 DPI figures in {PLOTS_DIR}")
