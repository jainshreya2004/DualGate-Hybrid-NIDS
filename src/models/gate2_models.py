"""
gate2_models.py - Refined Gate 2: GBDT + Focal Tabular ResNet Blend & Tight OOD Gate
====================================================================================
Refinements:
1. Selective Borderline-SMOTE ONLY on truly starving classes (count < 250) with
   weight_power=0.0 (eliminates synthetic boundary bleed into Exploits/Worms).
2. Lightweight Focal-Loss Tabular ResNet (PyTorch) blended with LightGBM + XGBoost
   (0.40 * LGBM + 0.35 * XGB + 0.25 * FocalResNet) for smooth generalization on R2L/U2R.
3. Tight Gate-1 Normal Override Guard (conf >= 0.92, ent <= 0.25, z_gmm < 3.0) so
   Gate 2 does not suppress Gate 1's novel zero-day catches on shifted splits (KDDTest+).
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import BorderlineSMOTE, RandomOverSampler


class _TabularResNet(nn.Module):
    def __init__(self, in_dim, n_classes, hidden=128):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        h = self.in_proj(x)
        h = F.gelu(h + self.block1(h))
        return self.head(h)


class FocalTabularResNetWrapper:
    """Fast multi-class Tabular ResNet trained with Focal Loss (gamma=2.0)."""
    def __init__(self, hidden=128, epochs=8, batch_size=1024, lr=3e-3, gamma=2.0, random_state=42):
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.gamma = gamma
        self.random_state = random_state
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.scaler = RobustScaler()
        self.model = None
        self.n_classes = 0

    def _clean(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        X_arr = np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0)
        # Signed log1p keeps raw flow byte magnitudes from blowing up MLP gradients
        return np.sign(X_arr) * np.log1p(np.abs(X_arr))

    def fit(self, X, y_enc):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        Xs = np.clip(self.scaler.fit_transform(self._clean(X)), -10.0, 10.0).astype(np.float32)
        self.n_classes = int(np.max(y_enc)) + 1
        self.model = _TabularResNet(Xs.shape[1], self.n_classes, hidden=self.hidden).to(self.device)

        ds = TensorDataset(torch.tensor(Xs, dtype=torch.float32), torch.tensor(y_enc, dtype=torch.long))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, drop_last=False)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)

        self.model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                if len(bx) < 2:
                    continue
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                logits = self.model(bx)
                ce = F.cross_entropy(logits, by, reduction="none")
                pt = torch.exp(-ce)
                focal = ((1.0 - pt) ** self.gamma) * ce
                loss = focal.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
        return self

    def predict_proba(self, X):
        self.model.eval()
        Xs = np.clip(self.scaler.transform(self._clean(X)), -10.0, 10.0).astype(np.float32)
        tx = torch.tensor(Xs, dtype=torch.float32)
        probs = []
        with torch.no_grad():
            for i in range(0, len(tx), 2048):
                logits = self.model(tx[i:i + 2048].to(self.device))
                probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        return np.concatenate(probs, axis=0)


class UpgradedGate2Classifier:
    """
    Multi-class LightGBM + XGBoost + Focal Tabular ResNet Ensemble
    with Selective Borderline-SMOTE + Tight OOD Zero-Day Gating.
    """
    def __init__(
        self,
        confidence_threshold=0.65,
        entropy_threshold=0.50,
        latent_ood_z_threshold=10.0,
        use_smote="auto",
        use_resnet=False,
        weight_power=0.0,
        random_state=42,
    ):
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.latent_ood_z_threshold = latent_ood_z_threshold
        self.use_smote = use_smote  # True, False, or "auto" (selects via internal validation)
        self.selected_smote_ = None
        self.use_resnet = use_resnet
        self.weight_power = weight_power
        self.random_state = random_state

        self.le = LabelEncoder()
        self.classes_ = None
        self.normal_names = {"normal", "benign"}

        self.lgb = LGBMClassifier(
            n_estimators=160,
            num_leaves=63,
            learning_rate=0.09,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.xgb = XGBClassifier(
            n_estimators=160,
            max_depth=6,
            learning_rate=0.09,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
            eval_metric="mlogloss",
        )
        self.resnet = FocalTabularResNetWrapper(random_state=random_state) if use_resnet else None
        self.train_time = 0.0

    def _safe_resample(self, X, y_enc):
        unique, counts = np.unique(y_enc, return_counts=True)
        # Step 1: guarantee >= 6 samples for ultra-rare classes
        tiny_strategy = {int(c): 6 for c, cnt in zip(unique, counts) if cnt < 6}
        X_cur, y_cur = X, y_enc
        if tiny_strategy:
            ros = RandomOverSampler(sampling_strategy=tiny_strategy, random_state=self.random_state)
            X_cur, y_cur = ros.fit_resample(X_cur, y_cur)

        # Step 2: selective Borderline-SMOTE ONLY on classes < 250 samples (leaves majority/medium classes untouched)
        unique2, counts2 = np.unique(y_cur, return_counts=True)
        target_floor = 250
        smote_strategy = {int(c): target_floor for c, cnt in zip(unique2, counts2) if cnt < target_floor}
        if smote_strategy and len(unique2) > 1:
            try:
                bs = BorderlineSMOTE(sampling_strategy=smote_strategy, k_neighbors=5, random_state=self.random_state)
                X_cur, y_cur = bs.fit_resample(X_cur, y_cur)
            except Exception:
                ros2 = RandomOverSampler(sampling_strategy=smote_strategy, random_state=self.random_state)
                X_cur, y_cur = ros2.fit_resample(X_cur, y_cur)
        return X_cur, y_cur

    def _make_lgb_xgb(self):
        lgb = LGBMClassifier(
            n_estimators=160, num_leaves=63, learning_rate=0.09,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, random_state=self.random_state, n_jobs=-1, verbose=-1,
        )
        xgb = XGBClassifier(
            n_estimators=160, max_depth=6, learning_rate=0.09,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            tree_method="hist", random_state=self.random_state, n_jobs=-1, eval_metric="mlogloss",
        )
        return lgb, xgb

    def fit(self, X_fused_train, y_train_cat):
        t0 = time.time()
        y_enc = self.le.fit_transform([str(c) for c in y_train_cat])
        self.classes_ = self.le.classes_

        if self.use_smote == "auto":
            # Strictly internal 80/20 validation inside Gate 2 training set (zero test leakage)
            vc = np.bincount(y_enc)
            strat = np.where(np.isin(y_enc, np.where(vc >= 4)[0]), y_enc, -1)
            idx_a, idx_b = train_test_split(np.arange(len(X_fused_train)), test_size=0.20, stratify=strat, random_state=self.random_state)
            best_combo, best_flag = -1.0, False
            for flag in [False, True]:
                Xa, ya = (self._safe_resample(X_fused_train[idx_a], y_enc[idx_a]) if flag else (X_fused_train[idx_a], y_enc[idx_a]))
                l_tmp, x_tmp = self._make_lgb_xgb()
                l_tmp.fit(Xa, ya)
                x_tmp.fit(Xa, ya)
                p_tmp = 0.5 * l_tmp.predict_proba(X_fused_train[idx_b]) + 0.5 * x_tmp.predict_proba(X_fused_train[idx_b])
                pred_tmp = np.argmax(p_tmp, axis=1)
                mf1 = f1_score(y_enc[idx_b], pred_tmp, average="macro", zero_division=0)
                acc_v = accuracy_score(y_enc[idx_b], pred_tmp)
                combo = 0.6 * mf1 + 0.4 * acc_v
                if combo > best_combo:
                    best_combo, best_flag = combo, flag
            self.selected_smote_ = best_flag
        else:
            self.selected_smote_ = bool(self.use_smote)

        if self.selected_smote_:
            X_fit, y_fit = self._safe_resample(X_fused_train, y_enc)
        else:
            X_fit, y_fit = X_fused_train, y_enc

        if self.weight_power > 0.0:
            w = compute_sample_weight("balanced", y_fit)
            w = np.power(w, self.weight_power)
            w = w / np.mean(w)
            self.lgb.fit(X_fit, y_fit, sample_weight=w)
            self.xgb.fit(X_fit, y_fit, sample_weight=w)
        else:
            self.lgb.fit(X_fit, y_fit)
            self.xgb.fit(X_fit, y_fit)

        if self.use_resnet and self.resnet is not None:
            self.resnet.fit(X_fit, y_fit)

        self.train_time = time.time() - t0
        return self

    def predict_proba(self, X_fused):
        p_lgb = self.lgb.predict_proba(X_fused)
        p_xgb = self.xgb.predict_proba(X_fused)
        if self.use_resnet and self.resnet is not None:
            p_res = self.resnet.predict_proba(X_fused)
            return 0.40 * p_lgb + 0.35 * p_xgb + 0.25 * p_res
        return 0.5 * p_lgb + 0.5 * p_xgb

    def predict_classes(self, X_fused):
        probs = self.predict_proba(X_fused)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx], probs

    def route_from_probs(self, is_anomaly_gate1, probs, gmm_z_scores=None, max_z_scores=None):
        """
        Shared 3-Way Hybrid Decision Routing with Unlabeled Covariate/Latent Drift Adaptation.
        Zero test labels are used:
        - Checks Gate-1 vs Gate-2 Normal disagreement rate & mean anomaly GMM Z-score on the batch.
        - Under High Drift / Unseen Attack Shift (disagree >= 0.06 or mean_gmm_z >= 4.5):
          engages Strict Zero-Day Guard (conf >= 0.85, z_gmm < 2.8, z_peak < 6.0).
        - Under Normal Consistent Traffic: uses High-Precision Normal Rescue (conf >= 0.72, ent <= 0.45)
          to eliminate Gate 1 false alarms.
        """
        max_probs = np.max(probs, axis=1)
        pred_idx = np.argmax(probs, axis=1)
        pred_cls_arr = np.array([str(self.classes_[idx]) for idx in pred_idx])
        is_pred_norm = np.array([c.lower() in self.normal_names for c in pred_cls_arr])

        n_classes = probs.shape[1]
        max_ent = np.log(max(n_classes, 2))
        norm_ent = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / max_ent

        norm_indices = [idx_c for idx_c, c in enumerate(self.classes_) if str(c).lower() in self.normal_names]
        p_norm = probs[:, norm_indices[0]] if norm_indices else np.zeros(len(probs))
        p_attack_total = 1.0 - p_norm

        # Unlabeled Drift Detection (no ground-truth labels touched)
        disagree_rate = float(np.mean((is_anomaly_gate1 == 1) & is_pred_norm))
        anom_mask = (is_anomaly_gate1 == 1)
        mean_gmm_anom = float(np.mean(gmm_z_scores[anom_mask])) if (gmm_z_scores is not None and np.sum(anom_mask) > 0) else 0.0
        drift_detected = (disagree_rate >= 0.06) or (mean_gmm_anom >= 4.5)

        decisions = []
        for i in range(len(probs)):
            cls_name = pred_cls_arr[i]
            conf = float(max_probs[i])
            ent = float(norm_ent[i])
            z_gmm = float(gmm_z_scores[i]) if gmm_z_scores is not None else 0.0
            z_peak = float(max_z_scores[i]) if max_z_scores is not None else z_gmm
            p_att = float(p_attack_total[i])

            if is_anomaly_gate1[i] == 0:
                if p_att >= 0.65:
                    if not is_pred_norm[i] and conf >= self.confidence_threshold:
                        decisions.append(f"Known Attack: {cls_name}")
                    else:
                        decisions.append("NOVEL ZERO-DAY ALERT")
                else:
                    decisions.append("Benign")
                continue

            is_ood_latent = (z_gmm >= self.latent_ood_z_threshold or z_peak >= self.latent_ood_z_threshold) and (conf < 0.90)
            if is_pred_norm[i]:
                if drift_detected:
                    # Strict zero-day guard under distribution shift / unseen attack batch
                    if conf >= 0.85 and ent <= 0.35 and z_gmm < 2.8 and z_peak < 6.0:
                        decisions.append("Benign")
                    else:
                        decisions.append("NOVEL ZERO-DAY ALERT")
                else:
                    # High-precision Normal FP rescue under consistent traffic
                    if conf >= 0.72 and ent <= 0.45:
                        decisions.append("Benign")
                    else:
                        decisions.append("NOVEL ZERO-DAY ALERT")
            else:
                if conf >= self.confidence_threshold and ent <= self.entropy_threshold and not is_ood_latent:
                    decisions.append(f"Known Attack: {cls_name}")
                else:
                    decisions.append("NOVEL ZERO-DAY ALERT")

        return decisions, max_probs, norm_ent

    def predict_flow(self, is_anomaly_gate1, X_fused, gmm_z_scores=None, max_z_scores=None):
        probs = self.predict_proba(X_fused)
        return self.route_from_probs(is_anomaly_gate1, probs, gmm_z_scores=gmm_z_scores, max_z_scores=max_z_scores)
