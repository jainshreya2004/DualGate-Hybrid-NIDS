"""
dual_gate_pipeline.py - Unified End-to-End Integrated Hybrid NIDS Pipeline
=========================================================================
Connects Stage 1 (Leakage-free Dual-Stream Data) -> Stage 2 (Upgraded Gate 1) ->
Stage 3 (Fused 28-D Feature Handshake) -> Stage 4 (Upgraded Gate 2 + OOD Zero-Day Gate).
"""

import time
import numpy as np
from src.models.gate1_models import UpgradedGate1Filter
from src.models.gate2_models import UpgradedGate2Classifier


def build_fused_features(latent_16d, z_scores_4d, ratio_features, raw_features=None):
    """
    Combines non-collinear Raw+Engineered tree features + 16-D VAE latent embeddings
    + 4 Gate-1 Z-scores (EIF, SVDD, VAE, GMM). Including Raw+Engineered ensures
    Gate 2 preserves exact categorical & numeric split boundaries while gaining
    deep latent & anomaly signals from Gate 1.
    """
    if raw_features is not None:
        return np.hstack([raw_features, latent_16d, z_scores_4d]).astype(np.float32)
    return np.hstack([latent_16d, z_scores_4d, ratio_features]).astype(np.float32)


class IntegratedDualGateNIDS:
    def __init__(
        self,
        input_dim,
        neural_feature_names=None,
        max_val_fpr=0.05,
        confidence_threshold=0.65,
        entropy_threshold=0.50,
        latent_ood_z_threshold=10.0,
        use_smote="auto",
        random_state=42,
    ):
        self.gate1 = UpgradedGate1Filter(
            input_dim=input_dim,
            feature_names=neural_feature_names,
            max_val_fpr=max_val_fpr,
            random_state=random_state,
        )
        self.gate2 = UpgradedGate2Classifier(
            confidence_threshold=confidence_threshold,
            entropy_threshold=entropy_threshold,
            latent_ood_z_threshold=latent_ood_z_threshold,
            use_smote=use_smote,
            random_state=random_state,
        )

    def fit(self, X_g1_train_norm, X_val_norm, X_val_mixed, y_val_mixed, X_g2_train_neural, R_g2_train, y_g2_train_cat,
            X_g2_train_raw=None, X_g1_train_tail=None, X_val_norm_tail=None, X_val_mixed_tail=None, X_g2_train_tail=None):
        # 1. Fit Gate 1 strictly on 100% normal traffic
        self.gate1.fit(
            X_train_norm=X_g1_train_norm,
            X_val_norm=X_val_norm,
            X_val_mixed=X_val_mixed,
            y_val_mixed=y_val_mixed,
            X_train_tail=X_g1_train_tail,
            X_val_norm_tail=X_val_norm_tail,
            X_val_mixed_tail=X_val_mixed_tail,
        )
        # 2. Extract Gate 1 latent + Z-scores for Gate 2 training data & fuse with raw+engineered
        _, _, lat_g2, z_g2 = self.gate1.process(X_g2_train_neural, X_g2_train_tail)
        X_fused_train = build_fused_features(lat_g2, z_g2, R_g2_train, raw_features=X_g2_train_raw)

        # 3. Fit Gate 2 balanced multi-class GBDT + FocalResNet ensemble
        self.gate2.fit(X_fused_train, y_g2_train_cat)
        return self

    def predict(self, X_test_neural, R_test, X_test_raw=None, X_test_tail=None, explain_anomalies=False):
        t0 = time.time()
        is_anom, comp_scores, lat_te, z_te = self.gate1.process(X_test_neural, X_test_tail)
        X_fused_te = build_fused_features(lat_te, z_te, R_test, raw_features=X_test_raw)

        # Fast-path gating: compute Gate 2 decisions (with FP rescue & OOD zero-day detection)
        decisions, max_probs, norm_ent = self.gate2.predict_flow(
            is_anom, X_fused_te, gmm_z_scores=z_te[:, 3], max_z_scores=np.max(z_te, axis=1)
        )
        total_ms = (time.time() - t0) * 1000.0
        latency_ms_per_flow = total_ms / max(len(X_test_neural), 1)

        explanations = None
        if explain_anomalies:
            anom_idx = np.where(is_anom == 1)[0][:20]
            if len(anom_idx) > 0:
                explanations = self.gate1.explain(X_test_neural[anom_idx], top_k=3)

        return {
            "decisions": decisions,
            "y_pred_bin": np.array([0 if d == "Benign" else 1 for d in decisions]),
            "comp_scores": comp_scores,
            "gate1_is_anom": is_anom,
            "max_probs": max_probs,
            "norm_ent": norm_ent,
            "X_fused": X_fused_te,
            "latency_ms_per_flow": latency_ms_per_flow,
            "explanations": explanations,
        }

