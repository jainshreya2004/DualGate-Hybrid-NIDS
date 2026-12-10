"""Live Interactive Security Insights Demo for Judges & Viva Defense.

Run from repository root:
    streamlit run demo_app.py

Trains/caches the actual IntegratedDualGateNIDS pipeline on official disjoint splits
(UNSW-NB15, NSL-KDD, or CICIDS2017) and provides real-time single-flow inspection,
Gate-1 anomaly scoring, Gate-2 confidence & entropy routing, Top-3 VAE feature clues,
and batch stream simulation.
"""
import os
import sys
import time
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.preprocessing.integrated_loader import (
    load_integrated_unsw,
    load_integrated_nsl_kdd,
    load_integrated_cicids2017,
)
from src.models.dual_gate_pipeline import IntegratedDualGateNIDS

METRICS_DIR = os.path.join(BASE_DIR, "results", "metrics")
PLOTS_DIR = os.path.join(BASE_DIR, "results", "plots")
CACHE_DIR = os.path.join(BASE_DIR, ".demo_cache")

st.set_page_config(
    page_title="DualGate Hybrid NIDS — Live Demo",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean academic light-accent CSS styling
st.markdown(
    """
    <style>
    .verdict-safe {
        background-color: #ECFDF5; border-left: 6px solid #059669;
        padding: 14px 18px; border-radius: 8px; color: #064E3B;
    }
    .verdict-attack {
        background-color: #FEF2F2; border-left: 6px solid #DC2626;
        padding: 14px 18px; border-radius: 8px; color: #7F1D1D;
    }
    .verdict-ood {
        background-color: #FFFBEB; border-left: 6px solid #D97706;
        padding: 14px 18px; border-radius: 8px; color: #78350F;
    }
    .hdr-banner {
        background: linear-gradient(90deg, #0F3A68 0%, #1D4ED8 100%);
        color: white; padding: 16px 22px; border-radius: 10px; margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_and_fit_dataset(dataset_name: str, force_retrain: bool = False):
    """Loads cached bundle from .demo_cache/ in <1s if present; otherwise trains cleanly once."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe_name = dataset_name.replace("-", "_").lower()
    cache_path = os.path.join(CACHE_DIR, f"{safe_name}_demo.pkl")
    if (not force_retrain) and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    loaders = {
        "UNSW-NB15": load_integrated_unsw,
        "NSL-KDD": load_integrated_nsl_kdd,
        "CICIDS2017": load_integrated_cicids2017,
    }
    data = loaders[dataset_name](random_state=42)

    pipe = IntegratedDualGateNIDS(
        input_dim=data["X_g1_train"].shape[1],
        neural_feature_names=data["neural_feature_names"],
        max_val_fpr=0.05,
        confidence_threshold=0.65,
        entropy_threshold=0.50,
        latent_ood_z_threshold=10.0,
        use_smote="auto",
        random_state=42,
    )
    pipe.fit(
        X_g1_train_norm=data["X_g1_train"],
        X_val_norm=data["X_val_norm"],
        X_val_mixed=data["X_val_mixed"],
        y_val_mixed=data["y_val_mixed"],
        X_g2_train_neural=data["X_g2_train_neural"],
        R_g2_train=data["R_g2_train"],
        y_g2_train_cat=data["y_g2_train_cat"],
        X_g2_train_raw=data["X_g2_train_raw"],
    )

    out = pipe.predict(
        X_test_neural=data["X_test_neural"],
        R_test=data["R_test"],
        X_test_raw=data["X_test_raw"],
        explain_anomalies=False,
    )

    y_true = data["y_test_bin"]
    y_pred = out["y_pred_bin"]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    score = np.where(y_pred == 1, np.maximum(out["comp_scores"], out["max_probs"] * 5.0), out["comp_scores"] * 0.25)

    summary = {
        "n_test": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100.0, 2),
        "fpr": round(float(fpr) * 100.0, 2),
        "auc": round(float(roc_auc_score(y_true, score)), 4),
        "lat_us": round(float(out["latency_ms_per_flow"]) * 1000.0, 2),
        "throughput": int(1000.0 / max(out["latency_ms_per_flow"], 1e-6)),
    }
    bundle = (pipe, data, out, summary)
    with open(cache_path, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def pick_sample_index(out, data, mode: str) -> int:
    decisions = np.asarray(out["decisions"])
    y_bin = data["y_test_bin"]
    if mode == "benign":
        idx = np.where((decisions == "Benign") & (y_bin == 0))[0]
    elif mode == "known":
        idx = np.where(np.char.startswith(decisions.astype(str), "Known Attack") & (y_bin == 1))[0]
    else:  # ood
        idx = np.where(np.char.find(decisions.astype(str), "ZERO-DAY") >= 0)[0]
    return int(idx[0]) if len(idx) > 0 else 0


def main():
    st.markdown(
        """
        <div class="hdr-banner">
            <h2 style="margin:0;">🛡️ Dual-Gate Hybrid NIDS — Live Security Analysis Console</h2>
            <p style="margin:4px 0 0 0; opacity:0.92; font-size:0.95rem;">
                A Novel AI-Driven Framework for Intelligent Network Traffic Analysis and Security Insights
                &nbsp;|&nbsp; Dept. of IT, UIET, CSJM University, Kanpur
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Pipeline Controls")
        dataset_name = st.selectbox(
            "Select Benchmark Dataset",
            ["UNSW-NB15", "NSL-KDD", "CICIDS2017"],
            index=0,
            help="Loads strict non-overlapping train/test CSV splits and trains Gate 1 + Gate 2 once.",
        )
        retrain_clicked = st.button("Rebuild / Retrain Cache", width="stretch")
        st.info(
            "**Honest Scope Note:** Inference runs live on held-out CSV traffic flows (`UNSW-NB15`, "
            "`NSL-KDD KDDTest+`, `CICIDS2017 5-Day / 8 CSVs`). Live NIC/Zeek streaming is future work."
        )
        st.markdown("---")
        st.caption("**Team:** Shreya Jain (`102`) & Madhu Maddheshiya (`106`)\n\n**Guide:** Dr. Prateek Srivastava")

    try:
        with st.spinner(f"Loading / fitting Gate 1 + Gate 2 models on {dataset_name}..."):
            if retrain_clicked:
                load_and_fit_dataset.clear()
                pipe, data, out, summary = load_and_fit_dataset(dataset_name, force_retrain=True)
            else:
                pipe, data, out, summary = load_and_fit_dataset(dataset_name, force_retrain=False)
    except Exception as exc:
        st.error(
            f"Could not load dataset `{dataset_name}` from `NIDS_DATASETS_DIR`.\n\n"
            f"Details: `{exc}`\n\n"
            "Set `NIDS_DATASETS_DIR` to your dataset folder (e.g. `d:\\Btechproject\\DATASETS CSV`) and refresh."
        )
        return

    # Live KPI Bar from real model execution
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Held-Out Test Flows", f"{summary['n_test']:,}")
    k2.metric("End-to-End Accuracy", f"{summary['acc']:.2f}%")
    k3.metric("F1-Score / ROC-AUC", f"{summary['f1']:.2f}% / {summary['auc']:.4f}")
    k4.metric("False Positive Rate", f"{summary['fpr']:.2f}%")
    k5.metric("CPU Speed", f"{summary['lat_us']:.1f} µs/flow", f"{summary['throughput']:,} flows/s")

    tab1, tab2, tab3 = st.tabs([
        "🔍 Single-Flow Live Inspector",
        "⚡ Live Batch Stream Replay",
        "📊 Verified Benchmark CSVs & Plots",
    ])

    # =========================================================================
    # TAB 1: SINGLE-FLOW LIVE INSPECTOR
    # =========================================================================
    with tab1:
        st.subheader("Inspect Any Individual Unseen Test Flow")
        if "flow_idx" not in st.session_state or st.session_state.get("last_ds") != dataset_name:
            st.session_state["flow_idx"] = pick_sample_index(out, data, "known")
            st.session_state["last_ds"] = dataset_name

        b1, b2, b3, b4 = st.columns([1.2, 1.3, 1.4, 2.1])
        if b1.button("Pick Normal Flow", width="stretch"):
            st.session_state["flow_idx"] = pick_sample_index(out, data, "benign")
        if b2.button("Pick Known Attack", width="stretch"):
            st.session_state["flow_idx"] = pick_sample_index(out, data, "known")
        if b3.button("Pick OOD Alert Flow", width="stretch"):
            st.session_state["flow_idx"] = pick_sample_index(out, data, "ood")

        max_idx = len(data["y_test_bin"]) - 1
        idx = b4.number_input(
            f"Or Enter Held-Out Flow Index (0 – {max_idx:,})",
            min_value=0,
            max_value=max_idx,
            value=int(st.session_state["flow_idx"]),
            step=1,
        )
        st.session_state["flow_idx"] = int(idx)

        # Live single-flow Gate-1 scoring + Top-3 VAE attributions
        t_start = time.perf_counter()
        g1_comp = pipe.gate1.score_components(data["X_test_neural"][idx : idx + 1])
        top3_clues = pipe.gate1.explain(data["X_test_neural"][idx : idx + 1], top_k=3)[0]
        single_ms = (time.perf_counter() - t_start) * 1000.0

        z_vals = g1_comp["z_scores"][0]  # [EIF, Deep SVDD, 16-D VAE, 8-GMM]
        comp_score = float(g1_comp["composite"][0])
        thr = float(pipe.gate1.threshold)

        verdict = str(out["decisions"][idx])
        conf = float(out["max_probs"][idx])
        ent = float(out["norm_ent"][idx])
        g1_flag = int(out["gate1_is_anom"][idx])
        true_cat = str(data["y_test_cat"][idx])
        true_sub = str(data["y_test_sub"][idx])

        # Verdict Banner
        if verdict == "Benign":
            css_cls, icon = "verdict-safe", "✅ NORMAL TRAFFIC (Safe)"
        elif verdict.startswith("Known Attack"):
            css_cls, icon = "verdict-attack", f"🚨 {verdict.upper()}"
        else:
            css_cls, icon = "verdict-ood", "⚠️ UNSEEN / OOD ANOMALY ALERT (Escalated)"

        st.markdown(
            f"""
            <div class="{css_cls}">
                <h3 style="margin:0;">{icon}</h3>
                <p style="margin:6px 0 0 0;">
                    <b>Ground Truth Label:</b> {true_cat} ({true_sub}) &nbsp;|&nbsp;
                    <b>Gate-1 Filter:</b> {"Flagged -> Gate 2" if g1_flag else "Safe Fast-Pass"} &nbsp;|&nbsp;
                    <b>Gate-2 Confidence:</b> {conf*100:.2f}% &nbsp;|&nbsp;
                    <b>Entropy H(P):</b> {ent:.3f} &nbsp;|&nbsp;
                    <b>Single-Call Score + XAI Time:</b> {single_ms:.2f} ms
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        c_left, c_right = st.columns(2)

        with c_left:
            st.markdown("#### Stage 1: Gate-1 Unsupervised Detector Z-Scores")
            z_df = pd.DataFrame({
                "Detector": ["Extended IF", "Deep SVDD", "16-D VAE", "8-GMM Latent", "Composite Score", "Threshold tau"],
                "Value": [round(float(z_vals[0]), 3), round(float(z_vals[1]), 3), round(float(z_vals[2]), 3), round(float(z_vals[3]), 3), round(comp_score, 3), round(thr, 3)],
            })
            st.bar_chart(z_df.set_index("Detector")["Value"], height=250)
            st.dataframe(z_df, width="stretch", hide_index=True)

        with c_right:
            st.markdown("#### Built-In Explainable AI: Top-3 Anomalous Flow Features")
            clue_df = pd.DataFrame([
                {"Rank": f"#{ci + 1}", "Network Feature": c["feature"], "VAE Reconstruction Share (%)": c["contribution_pct"]}
                for ci, c in enumerate(top3_clues)
            ])
            st.bar_chart(clue_df.set_index("Network Feature")["VAE Reconstruction Share (%)"], height=250)
            st.dataframe(clue_df, width="stretch", hide_index=True)

        with st.expander("View Engineered Physical Flow Ratios (Stream B) for This Flow"):
            ratio_df = pd.DataFrame({
                "Engineered Ratio Feature": data["eng_feature_names"],
                "Scaled Ratio Value": [round(float(v), 4) for v in data["R_test"][idx]],
            })
            st.dataframe(ratio_df, width="stretch", hide_index=True)

    # =========================================================================
    # TAB 2: LIVE BATCH STREAM REPLAY
    # =========================================================================
    with tab2:
        st.subheader("Simulate Real-Time Batch Detection Across Held-Out Flows")
        s1, s2 = st.columns([2, 1])
        batch_size = s1.slider("Number of Unseen Flows in Batch", min_value=50, max_value=1000, value=250, step=50)
        seed_offset = s2.number_input("Batch Offset Seed", min_value=0, max_value=100, value=7, step=1)

        if st.button("▶ Run Live Batch Replay", type="primary"):
            rng = np.random.default_rng(int(seed_offset))
            chosen = rng.choice(len(data["y_test_bin"]), size=min(batch_size, len(data["y_test_bin"])), replace=False)

            batch_res = pipe.predict(
                X_test_neural=data["X_test_neural"][chosen],
                R_test=data["R_test"][chosen],
                X_test_raw=data["X_test_raw"][chosen],
                explain_anomalies=True,
            )

            decs = batch_res["decisions"]
            n_ben = sum(1 for d in decs if d == "Benign")
            n_knw = sum(1 for d in decs if d.startswith("Known Attack"))
            n_ood = sum(1 for d in decs if "ZERO-DAY" in d)
            lat_us = batch_res["latency_ms_per_flow"] * 1000.0
            batch_acc = accuracy_score(data["y_test_bin"][chosen], batch_res["y_pred_bin"]) * 100.0

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Batch Accuracy", f"{batch_acc:.2f}%")
            m2.metric("Normal Passed", f"{n_ben}")
            m3.metric("Known Attacks", f"{n_knw}")
            m4.metric("OOD Alerts", f"{n_ood}")
            m5.metric("Batch Latency", f"{lat_us:.1f} µs/flow")

            # Build alert table for flagged rows
            flagged_rows = []
            anom_positions = np.where(batch_res["gate1_is_anom"] == 1)[0]
            exp_list = batch_res["explanations"] or []
            exp_lookup = {int(pos): exp_list[i] for i, pos in enumerate(anom_positions[: len(exp_list)])}

            for bi, dec in enumerate(decs):
                if dec != "Benign":
                    clues = exp_lookup.get(bi)
                    if clues is None:
                        clues = pipe.gate1.explain(data["X_test_neural"][chosen[bi] : chosen[bi] + 1], top_k=3)[0]
                    clue_str = ", ".join(f"{c['feature']} ({c['contribution_pct']:.0f}%)" for c in clues)
                    flagged_rows.append({
                        "Test Row #": int(chosen[bi]),
                        "Model Decision": dec,
                        "True Category": str(data["y_test_cat"][chosen[bi]]),
                        "Confidence (%)": round(float(batch_res["max_probs"][bi]) * 100.0, 1),
                        "Entropy H(P)": round(float(batch_res["norm_ent"][bi]), 3),
                        "Top-3 VAE Attribution Clues": clue_str,
                    })
                if len(flagged_rows) >= 20:
                    break

            if flagged_rows:
                st.markdown("#### Top Flagged Threats & Explanations (Up to 20 Shown)")
                st.dataframe(pd.DataFrame(flagged_rows), width="stretch", hide_index=True)
            else:
                st.success("All sampled flows in this batch were classified Benign.")

    # =========================================================================
    # TAB 3: VERIFIED BENCHMARK CSVS & REPORT PLOTS
    # =========================================================================
    with tab3:
        st.subheader("Verified Benchmark CSV Tables & 300 DPI Report Figures")
        csv_files = [
            ("End-to-End Integrated Metrics", "holistic_integrated_final_metrics.csv"),
            ("Unseen / Zero-Day LOAO Recovery", "zeroday_loao_and_kddtest_metrics.csv"),
            ("Gate-2 Feature Fusion Ablation", "gate2_ablation_raw_vs_fused.csv"),
        ]
        for label, fname in csv_files:
            fpath = os.path.join(METRICS_DIR, fname)
            if os.path.exists(fpath):
                st.markdown(f"**{label}** (`results/metrics/{fname}`)")
                st.dataframe(pd.read_csv(fpath), width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        for col, title, pname in [
            (p1, "Decision Routing Matrices", "Figure_7_Decision_Routing_Matrix.png"),
            (p2, "Inference Latency vs Throughput", "Figure_6_Latency_vs_Throughput.png"),
        ]:
            img_path = os.path.join(PLOTS_DIR, pname)
            if os.path.exists(img_path):
                col.markdown(f"**{title}**")
                col.image(img_path, width="stretch")


if __name__ == "__main__":
    main()

