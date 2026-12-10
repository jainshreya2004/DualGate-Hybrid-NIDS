r"""
run_integrated_benchmark.py
===========================
Complete end-to-end training, ablation, bug-fixing verification, and benchmarking
for the Integrated Dual-Gate NIDS inside d:\Btechproject\integrated final project.

Generates real measured CSVs in results/metrics/:
1. gate1_ablation_metrics.csv            (Upgraded Gate 1 performance across 3 datasets)
2. gate2_ablation_raw_vs_fused.csv       (Raw vs Latent-16D vs Fused-28D vs Fused+SMOTE+LGBM/XGB)
3. per_attack_recall_comparison.csv      (Per-attack recall proving recovery of Worms/Shellcode/DoS/U2R)
4. zeroday_loao_and_kddtest_metrics.csv  (Withheld attacks + NSL-KDD 17 unseen sub-types)
5. holistic_integrated_final_metrics.csv (Complete start-to-end system metrics: Acc, Prec, Rec, F1, MCC, FPR, FNR, AUC, Latency)
"""

import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from src.preprocessing.integrated_loader import (
    load_integrated_unsw,
    load_integrated_nsl_kdd,
    load_integrated_cicids2017,
)
from src.models.gate1_models import UpgradedGate1Filter
from src.models.gate2_models import UpgradedGate2Classifier
from src.models.dual_gate_pipeline import build_fused_features

RESULTS_DIR = os.path.join(BASE_DIR, "results", "metrics")
os.makedirs(RESULTS_DIR, exist_ok=True)


def compute_binary_metrics(y_true, y_pred, scores=None):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_pred)) > 1 else 0.0
    auc = roc_auc_score(y_true, scores) if (scores is not None and len(np.unique(y_true)) > 1) else 0.0
    return dict(
        TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
        Accuracy=round(acc, 4), Precision=round(prec, 4), Recall=round(rec, 4),
        F1=round(f1, 4), FPR=round(fpr, 4), FNR=round(fnr, 4),
        MCC=round(mcc, 4), ROC_AUC=round(auc, 4)
    )


datasets = [
    ("UNSW-NB15", load_integrated_unsw),
    ("NSL-KDD", load_integrated_nsl_kdd),
    ("CICIDS2017", load_integrated_cicids2017),
]

gate1_rows = []
gate2_ablation_rows = []
per_attack_rows = []
zeroday_rows = []
holistic_rows = []

for ds_name, loader in datasets:
    print("\n" + "=" * 80)
    print(f"RUNNING INTEGRATED BENCHMARK ON: {ds_name}")
    print("=" * 80)
    data = loader(random_state=42)

    X_g1_tr = data["X_g1_train"]
    X_g1_tr_tail = data["X_g1_train_tail"]
    X_val_n = data["X_val_norm"]
    X_val_n_tail = data["X_val_norm_tail"]
    X_val_m = data["X_val_mixed"]
    X_val_m_tail = data["X_val_mixed_tail"]
    y_val_m = data["y_val_mixed"]

    X_g2_tr_neu = data["X_g2_train_neural"]
    X_g2_tr_tail = data["X_g2_train_tail"]
    X_g2_tr_raw = data["X_g2_train_raw"]
    R_g2_tr = data["R_g2_train"]
    y_g2_tr_cat = data["y_g2_train_cat"]
    y_g2_tr_sub = data["y_g2_train_sub"]

    X_te_neu = data["X_test_neural"]
    X_te_tail = data["X_test_tail"]
    X_te_raw = data["X_test_raw"]
    R_te = data["R_test"]
    y_te_bin = data["y_test_bin"]
    y_te_cat = data["y_test_cat"]
    y_te_sub = data["y_test_sub"]

    # ── 1. TRAIN & EVALUATE UPGRADED GATE 1 ──────────────────────────────────
    print("\n[1] Training Upgraded Gate 1 (EIF + DeepSVDD + VAE + GMM-Latent + MAD Calib)...")
    g1 = UpgradedGate1Filter(
        input_dim=X_g1_tr.shape[1],
        feature_names=data["neural_feature_names"],
        max_val_fpr=0.05,
        random_state=42,
    )
    g1.fit(
        X_g1_tr, X_val_norm=X_val_n, X_val_mixed=X_val_m, y_val_mixed=y_val_m,
        X_train_tail=X_g1_tr_tail, X_val_norm_tail=X_val_n_tail, X_val_mixed_tail=X_val_m_tail
    )

    t0 = time.time()
    is_anom_te, scores_te, lat_te, z_te = g1.process(X_te_neu, X_te_tail)
    g1_lat_ms = ((time.time() - t0) / len(X_te_neu)) * 1000.0

    _, _, lat_g2_tr, z_g2_tr = g1.process(X_g2_tr_neu, X_g2_tr_tail)
    g1_m = compute_binary_metrics(y_te_bin, is_anom_te, scores_te)
    g1_m.update({"Dataset": ds_name, "Gate1_Train_s": round(g1.train_time, 2), "Gate1_Infer_ms": round(g1_lat_ms, 4)})
    gate1_rows.append(g1_m)
    print(f"    Gate 1 Results -> Acc: {g1_m['Accuracy']} | Rec: {g1_m['Recall']} | F1: {g1_m['F1']} | FPR: {g1_m['FPR']} | AUC: {g1_m['ROC_AUC']} | Lat: {g1_lat_ms:.4f} ms")

    # ── 2. GATE 2 ABLATION: RAW vs LATENT-16D vs FUSED-FULL vs FUSED+SMOTE ─────
    print("\n[2] Running Gate 2 Ablation (Proving Improvement over Raw & Pure Latent-16D)...")
    X_fused_tr = build_fused_features(lat_g2_tr, z_g2_tr, R_g2_tr, raw_features=X_g2_tr_raw)
    X_fused_te = build_fused_features(lat_te, z_te, R_te, raw_features=X_te_raw)

    le_ab = LabelEncoder()
    y_tr_enc = le_ab.fit_transform(y_g2_tr_cat)
    y_te_enc = np.array([le_ab.transform([c])[0] if c in le_ab.classes_ else -1 for c in y_te_cat])
    valid_mask = (y_te_enc != -1)

    # Normal class index for FPR calculation
    norm_cls = [c for c in le_ab.classes_ if c.lower() in {"normal", "benign"}][0]
    norm_idx = int(le_ab.transform([norm_cls])[0])

    # Config A: Old Project Baseline (XGBoost on 16-D Latent only, no SMOTE)
    # Config B: Raw + Engineered Features (XGBoost, no SMOTE)
    # Config C: Integrated Full Fused (Raw+Eng + 16-D Latent + 4 G1 Scores) + Single XGBoost
    # Config D: Integrated Final Gate 2 (Full Fused + Mild SMOTE + LGBM/XGB Blend)
    ab_configs = [
        ("Old Latent-16D (XGBoost)", lat_g2_tr, lat_te, False, "xgb"),
        ("Raw+Eng Features (XGBoost)", X_g2_tr_raw, X_te_raw, False, "xgb"),
        ("Integrated Fused (XGBoost, No SMOTE)", X_fused_tr, X_fused_te, False, "xgb"),
        ("Integrated Fused + AutoSMOTE + LGBM/XGB", X_fused_tr, X_fused_te, "auto", "blend"),
    ]

    best_preds_for_per_attack = {}
    g2_final = None
    for cfg_name, Xtr_c, Xte_c, use_smote, mode in ab_configs:
        t0 = time.time()
        if mode == "xgb":
            clf = XGBClassifier(
                n_estimators=150, max_depth=6, learning_rate=0.1,
                tree_method="hist", n_jobs=-1, random_state=42, eval_metric="mlogloss"
            )
            clf.fit(Xtr_c, y_tr_enc)
            tr_t = time.time() - t0
            t1 = time.time()
            preds_enc = clf.predict(Xte_c)
            inf_ms = ((time.time() - t1) / len(Xte_c)) * 1000.0
            preds_cls = le_ab.classes_[preds_enc]
        else:
            g2_model = UpgradedGate2Classifier(
                confidence_threshold=0.65, entropy_threshold=0.50,
                latent_ood_z_threshold=10.0, use_smote=use_smote, use_resnet=False,
                weight_power=0.0, random_state=42
            )
            g2_model.fit(Xtr_c, y_g2_tr_cat)
            tr_t = time.time() - t0
            t1 = time.time()
            preds_cls, probs_te = g2_model.predict_classes(Xte_c)
            inf_ms = ((time.time() - t1) / len(Xte_c)) * 1000.0
            preds_enc = le_ab.transform(preds_cls)
            g2_final = g2_model
            print(f"    [Auto-SMOTE selected: {g2_model.selected_smote_}]")

        yv = y_te_enc[valid_mask]
        pv = preds_enc[valid_mask]
        acc = accuracy_score(yv, pv)
        macro_f1 = f1_score(yv, pv, average="macro", zero_division=0)
        weighted_f1 = f1_score(yv, pv, average="weighted", zero_division=0)
        macro_rec = recall_score(yv, pv, average="macro", zero_division=0)

        # Binary Attack vs Normal derived from predicted class
        bin_pred = (pv != norm_idx).astype(int)
        bin_true = (yv != norm_idx).astype(int)
        bm = compute_binary_metrics(bin_true, bin_pred)

        print(f"    {cfg_name:40s} | Dim={Xtr_c.shape[1]:2d} | Acc={acc:.4f} | MacroF1={macro_f1:.4f} | MacroRec={macro_rec:.4f} | FPR={bm['FPR']:.4f} | Inf={inf_ms:.4f}ms")
        gate2_ablation_rows.append({
            "Dataset": ds_name,
            "Configuration": cfg_name,
            "Input_Dim": Xtr_c.shape[1],
            "MultiClass_Acc": round(acc, 4),
            "Macro_Recall": round(macro_rec, 4),
            "Macro_F1": round(macro_f1, 4),
            "Weighted_F1": round(weighted_f1, 4),
            "Binary_FPR": bm["FPR"],
            "Binary_Recall": bm["Recall"],
            "Binary_MCC": bm["MCC"],
            "Train_s": round(tr_t, 2),
            "Infer_ms": round(inf_ms, 4),
        })
        if cfg_name in ("Old Latent-16D (XGBoost)", "Integrated Fused + AutoSMOTE + LGBM/XGB"):
            best_preds_for_per_attack[cfg_name] = preds_cls

    # Record per-attack recall comparison (Old Latent-16D vs Integrated Final)
    p_old = best_preds_for_per_attack["Old Latent-16D (XGBoost)"]
    p_new = best_preds_for_per_attack["Integrated Fused + AutoSMOTE + LGBM/XGB"]
    for cls in sorted(np.unique(y_te_cat)):
        mask = (y_te_cat == cls)
        n_cls = int(np.sum(mask))
        rec_old = float(np.mean(p_old[mask] == cls))
        rec_new = float(np.mean(p_new[mask] == cls))
        per_attack_rows.append({
            "Dataset": ds_name,
            "Attack_Category": cls,
            "Test_Samples": n_cls,
            "Old_Latent16D_Recall": round(rec_old, 4),
            "Integrated_Final_Recall": round(rec_new, 4),
            "Recall_Gain": round(rec_new - rec_old, 4),
        })

    # ── 3. HOLISTIC END-TO-END SYSTEM EVALUATION (BIDIRECTIONAL DUAL-GATE) ───
    print("\n[3] Evaluating Full End-to-End Integrated System...")

    t0 = time.time()
    is_anom_run, comp_run, lat_run, z_run = g1.process(X_te_neu, X_te_tail)
    X_fused_run = build_fused_features(lat_run, z_run, R_te, raw_features=X_te_raw)

    probs_all = g2_final.predict_proba(X_fused_run)
    final_decisions, max_p_run, ent_run = g2_final.route_from_probs(
        is_anom_run, probs_all, gmm_z_scores=z_run[:, 3], max_z_scores=np.max(z_run, axis=1)
    )

    p_norm_idx = [i for i, c in enumerate(g2_final.classes_) if c.lower() in {"normal", "benign"}][0]
    p_attack_g2 = 1.0 - probs_all[:, p_norm_idx]
    g1_prob_like = 1.0 / (1.0 + np.exp(-(comp_run - g1.threshold)))
    holistic_score = 0.35 * g1_prob_like + 0.65 * p_attack_g2

    total_infer_ms = ((time.time() - t0) / len(X_te_neu)) * 1000.0
    y_pred_holistic = np.array([0 if d == "Benign" else 1 for d in final_decisions])
    hm = compute_binary_metrics(y_te_bin, y_pred_holistic, holistic_score)

    known_cnt = sum(1 for d, y in zip(final_decisions, y_te_bin) if y == 1 and d.startswith("Known Attack"))
    zd_cnt = sum(1 for d, y in zip(final_decisions, y_te_bin) if y == 1 and "ZERO-DAY" in d)
    benign_pass = hm["TN"]
    throughput = int(1000.0 / max(total_infer_ms, 1e-6))

    print(f"    HOLISTIC SYSTEM -> Acc: {hm['Accuracy']*100:.2f}% | Prec: {hm['Precision']*100:.2f}% | Rec: {hm['Recall']*100:.2f}% | F1: {hm['F1']:.4f} | FPR: {hm['FPR']*100:.2f}% | MCC: {hm['MCC']:.4f} | AUC: {hm['ROC_AUC']:.4f} | Lat: {total_infer_ms*1000:.1f} us")
    holistic_rows.append({
        "Dataset": ds_name,
        "Test_Flows": len(y_te_bin),
        "Normal_Flows": hm["TN"] + hm["FP"],
        "Attack_Flows": hm["TP"] + hm["FN"],
        "Benign_Passed": benign_pass,
        "Known_Attacks_Caught": known_cnt,
        "ZeroDay_Alerts_Caught": zd_cnt,
        "Accuracy": hm["Accuracy"],
        "Precision": hm["Precision"],
        "Recall": hm["Recall"],
        "F1": hm["F1"],
        "FPR": hm["FPR"],
        "FNR": hm["FNR"],
        "MCC": hm["MCC"],
        "ROC_AUC": hm["ROC_AUC"],
        "Latency_us": round(total_infer_ms * 1000.0, 2),
        "Throughput_flows_s": throughput,
    })

    # Natural unseen-subtype zero-day metric on NSL-KDD KDDTest+
    if ds_name == "NSL-KDD":
        seen_subs = set(np.unique(y_g2_tr_sub))
        unseen_mask = (y_te_bin == 1) & (~np.isin(y_te_sub, list(seen_subs)))
        if np.sum(unseen_mask) > 0:
            unseen_caught = int(np.sum(y_pred_holistic[unseen_mask] == 1))
            unseen_tot = int(np.sum(unseen_mask))
            zd_flagged = sum(1 for i in np.where(unseen_mask)[0] if "ZERO-DAY" in final_decisions[i])
            print(f"    NSL-KDD Unseen 17 Subtypes -> Caught: {unseen_caught}/{unseen_tot} ({unseen_caught/unseen_tot*100:.2f}%) | Zero-Day Flagged: {zd_flagged}")
            zeroday_rows.append({
                "Dataset": "NSL-KDD (Official KDDTest+)",
                "Withheld_ZeroDay": "17 Unseen Attack Subtypes",
                "Samples": unseen_tot,
                "Pure_Supervised_Baseline_DR_Pct": "N/A (Naturally Unseen)",
                "Integrated_Total_Caught": unseen_caught,
                "Integrated_Detection_Rate_Pct": round(unseen_caught / unseen_tot * 100.0, 2),
            })

    # ── 4. LEAVE-ONE-ATTACK-OUT ZERO-DAY TEST (UNSW & CICIDS) ────────────────
    loao_list = []
    if ds_name == "UNSW-NB15":
        loao_list = ["Shellcode", "Worms", "Backdoor"]
    elif ds_name == "CICIDS2017":
        loao_list = ["FTP-Patator", "PortScan", "DDoS"]

    for target_att in loao_list:
        te_mask = (y_te_cat == target_att)
        tr_keep = (y_g2_tr_cat != target_att)
        if np.sum(te_mask) == 0 or np.sum(~tr_keep) == 0:
            continue

        # Train a pure supervised XGBoost WITHOUT target_att (closed-world baseline)
        le_z = LabelEncoder()
        y_z_enc = le_z.fit_transform(y_g2_tr_cat[tr_keep])
        pure_xgb = XGBClassifier(n_estimators=120, max_depth=6, tree_method="hist", n_jobs=-1, random_state=42, eval_metric="mlogloss")
        pure_xgb.fit(X_g2_tr_raw[tr_keep], y_z_enc)
        pure_pred = le_z.classes_[pure_xgb.predict(X_te_raw[te_mask])]
        pure_caught = int(np.sum(~np.isin(pure_pred, ["Normal", "normal", "BENIGN"])))

        # Train Integrated Gate 2 WITHOUT target_att
        g2_z = UpgradedGate2Classifier(
            confidence_threshold=0.65, entropy_threshold=0.50,
            latent_ood_z_threshold=10.0, use_smote=g2_final.selected_smote_, use_resnet=False,
            weight_power=0.0, random_state=42
        )
        g2_z.fit(X_fused_tr[tr_keep], y_g2_tr_cat[tr_keep])

        probs_z = g2_z.predict_proba(X_fused_te[te_mask])
        final_z, _, _ = g2_z.route_from_probs(
            is_anom_te[te_mask], probs_z, gmm_z_scores=z_te[te_mask, 3], max_z_scores=np.max(z_te[te_mask], axis=1)
        )

        int_caught = sum(1 for d in final_z if d != "Benign")
        n_att = int(np.sum(te_mask))
        print(f"    LOAO Zero-Day [{target_att}] ({n_att} samples) -> Pure Sup Caught: {pure_caught}/{n_att} ({pure_caught/n_att*100:.1f}%) | Integrated Caught: {int_caught}/{n_att} ({int_caught/n_att*100:.1f}%)")
        zeroday_rows.append({
            "Dataset": ds_name,
            "Withheld_ZeroDay": target_att,
            "Samples": n_att,
            "Pure_Supervised_Baseline_DR_Pct": round(pure_caught / n_att * 100.0, 2),
            "Integrated_Total_Caught": int_caught,
            "Integrated_Detection_Rate_Pct": round(int_caught / n_att * 100.0, 2),
        })

    # Incremental save after each dataset
    pd.DataFrame(gate1_rows).to_csv(os.path.join(RESULTS_DIR, "gate1_ablation_metrics.csv"), index=False)
    pd.DataFrame(gate2_ablation_rows).to_csv(os.path.join(RESULTS_DIR, "gate2_ablation_raw_vs_fused.csv"), index=False)
    pd.DataFrame(per_attack_rows).to_csv(os.path.join(RESULTS_DIR, "per_attack_recall_comparison.csv"), index=False)
    pd.DataFrame(zeroday_rows).to_csv(os.path.join(RESULTS_DIR, "zeroday_loao_and_kddtest_metrics.csv"), index=False)
    pd.DataFrame(holistic_rows).to_csv(os.path.join(RESULTS_DIR, "holistic_integrated_final_metrics.csv"), index=False)
    print(f"    [Saved intermediate metrics for {ds_name}]")
pd.DataFrame(gate1_rows).to_csv(os.path.join(RESULTS_DIR, "gate1_ablation_metrics.csv"), index=False)
pd.DataFrame(gate2_ablation_rows).to_csv(os.path.join(RESULTS_DIR, "gate2_ablation_raw_vs_fused.csv"), index=False)
pd.DataFrame(per_attack_rows).to_csv(os.path.join(RESULTS_DIR, "per_attack_recall_comparison.csv"), index=False)
pd.DataFrame(zeroday_rows).to_csv(os.path.join(RESULTS_DIR, "zeroday_loao_and_kddtest_metrics.csv"), index=False)
pd.DataFrame(holistic_rows).to_csv(os.path.join(RESULTS_DIR, "holistic_integrated_final_metrics.csv"), index=False)

print("\n[SUCCESS] All integrated experiments completed and CSVs saved to:", RESULTS_DIR)

