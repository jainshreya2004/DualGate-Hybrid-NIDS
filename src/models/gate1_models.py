"""
gate1_models.py - Upgraded Gate 1 Multi-Paradigm Unsupervised Anomaly Engine
===========================================================================
Upgrades over original Gate 1:
1. Multi-Modal Gaussian Mixture Model (GMM) in 16-D VAE latent space
   (normal traffic like HTTP, DNS, FTP, SSH forms multiple clusters, not 1 ball).
2. Robust MAD Z-Score + Rank Calibration (replaces outlier-fragile MinMaxScaler).
3. Normal-FPR Guarded Threshold Selection on Validation Split
   (maximizes F1 while guaranteeing validation normal FPR <= max_val_fpr).
4. Native Top-3 Feature Attribution Explainability + 16-D Latent Export.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.random_projection import GaussianRandomProjection
from sklearn.metrics import precision_recall_curve


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ExtendedIFModel:
    """Extended Isolation Forest using Gaussian Random Projection hyperplanes."""
    def __init__(self, n_estimators=150, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.projector = None
        self.iforest = None

    def fit(self, X_train):
        n_proj = max(int(np.sqrt(X_train.shape[1])), 6)
        self.projector = GaussianRandomProjection(n_components=n_proj, random_state=self.random_state)
        X_aug = np.hstack([X_train, self.projector.fit_transform(X_train)])
        self.iforest = IsolationForest(
            n_estimators=self.n_estimators,
            contamination="auto",
            max_samples=min(512, len(X_train)),
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.iforest.fit(X_aug)
        return self

    def decision_function(self, X):
        X_aug = np.hstack([X, self.projector.transform(X)])
        return -self.iforest.decision_function(X_aug)


class _DeepSVDDNet(nn.Module):
    def __init__(self, input_dim, hidden1=64, hidden2=32, latent_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1, bias=False),
            nn.BatchNorm1d(hidden1),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden1, hidden2, bias=False),
            nn.BatchNorm1d(hidden2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden2, latent_dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class DeepSVDDModel:
    """One-Class Hypersphere Network (Ruff et al., ICML 2018)."""
    def __init__(self, input_dim, latent_dim=16, epochs=25, batch_size=256, lr=1e-3, random_state=42):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        set_seed(random_state)
        self.model = _DeepSVDDNet(input_dim, 64, 32, latent_dim).to(self.device)
        self.center = None

    def fit(self, X_train):
        self.model.eval()
        tx = torch.tensor(X_train, dtype=torch.float32)
        with torch.no_grad():
            outs = [self.model(tx[i:i + self.batch_size].to(self.device)) for i in range(0, len(tx), self.batch_size)]
            c = torch.mean(torch.cat(outs, dim=0), dim=0)
            eps = 0.1
            c[(c.abs() < eps) & (c < 0)] = -eps
            c[(c.abs() < eps) & (c >= 0)] = eps
            self.center = c.detach()

        loader = DataLoader(TensorDataset(tx), batch_size=self.batch_size, shuffle=True)
        opt = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.model.train()
        for _ in range(self.epochs):
            for (bx,) in loader:
                bx = bx.to(self.device)
                opt.zero_grad()
                z = self.model(bx)
                loss = torch.mean(torch.sum((z - self.center) ** 2, dim=1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
        return self

    def decision_function(self, X):
        self.model.eval()
        tx = torch.tensor(X, dtype=torch.float32)
        scores = []
        with torch.no_grad():
            for i in range(0, len(tx), self.batch_size):
                z = self.model(tx[i:i + self.batch_size].to(self.device))
                scores.append(torch.sum((z - self.center) ** 2, dim=1).cpu().numpy())
        return np.concatenate(scores, axis=0)


class _VAENet(nn.Module):
    def __init__(self, input_dim, hidden1=64, hidden2=32, latent_dim=16):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden1)
        self.bn1 = nn.BatchNorm1d(hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.bn2 = nn.BatchNorm1d(hidden2)
        self.fc_mu = nn.Linear(hidden2, latent_dim)
        self.fc_lv = nn.Linear(hidden2, latent_dim)

        self.fc3 = nn.Linear(latent_dim, hidden2)
        self.bn3 = nn.BatchNorm1d(hidden2)
        self.fc4 = nn.Linear(hidden2, hidden1)
        self.bn4 = nn.BatchNorm1d(hidden1)
        self.fc5 = nn.Linear(hidden1, input_dim)
        self.act = nn.LeakyReLU(0.2)
        self.out = nn.Sigmoid()

    def encode(self, x):
        h = self.act(self.bn1(self.fc1(x)))
        h = self.act(self.bn2(self.fc2(h)))
        return self.fc_mu(h), self.fc_lv(h)

    def decode(self, z):
        h = self.act(self.bn3(self.fc3(z)))
        h = self.act(self.bn4(self.fc4(h)))
        return self.out(self.fc5(h))

    def forward(self, x):
        mu, lv = self.encode(x)
        std = torch.exp(0.5 * torch.clamp(lv, -10.0, 10.0))
        z = mu + std * torch.randn_like(std) if self.training else mu
        return self.decode(z), mu, lv


class VAEModel:
    """Variational Autoencoder with deterministic 16-D latent & per-feature attribution."""
    def __init__(self, input_dim, latent_dim=16, epochs=25, batch_size=256, lr=1e-3, beta=0.01, random_state=42):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.beta = beta
        set_seed(random_state)
        self.model = _VAENet(input_dim, 64, 32, latent_dim).to(self.device)
        self.feat_var = None

    def fit(self, X_train):
        self.feat_var = np.maximum(np.var(X_train, axis=0), 1e-4)
        loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32)), batch_size=self.batch_size, shuffle=True)
        opt = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.model.train()
        for _ in range(self.epochs):
            for (bx,) in loader:
                bx = bx.to(self.device)
                opt.zero_grad()
                rec, mu, lv = self.model(bx)
                recon = nn.functional.mse_loss(rec, bx, reduction="mean")
                kld = -0.5 * torch.mean(torch.sum(1.0 + lv - mu.pow(2) - lv.exp(), dim=1))
                loss = recon + self.beta * kld
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                opt.step()
        return self

    def encode_and_score(self, X):
        self.model.eval()
        tx = torch.tensor(X, dtype=torch.float32)
        fv = torch.tensor(self.feat_var, dtype=torch.float32, device=self.device)
        latents, scores = [], []
        with torch.no_grad():
            for i in range(0, len(tx), self.batch_size):
                bx = tx[i:i + self.batch_size].to(self.device)
                rec, mu, _ = self.model(bx)
                recon_err = torch.mean(((bx - rec) ** 2) / fv, dim=1)
                lat_norm = torch.mean(mu ** 2, dim=1)
                scores.append((recon_err + 0.1 * lat_norm).cpu().numpy())
                latents.append(mu.cpu().numpy())
        return np.concatenate(latents, axis=0), np.concatenate(scores, axis=0)

    def per_feature_errors(self, X):
        self.model.eval()
        tx = torch.tensor(X, dtype=torch.float32)
        fv = torch.tensor(self.feat_var, dtype=torch.float32, device=self.device)
        errs = []
        with torch.no_grad():
            for i in range(0, len(tx), self.batch_size):
                bx = tx[i:i + self.batch_size].to(self.device)
                rec, _, _ = self.model(bx)
                errs.append((((bx - rec) ** 2) / fv).cpu().numpy())
        return np.concatenate(errs, axis=0)


class RobustZScoreCalibrator:
    """
    Replaces MinMaxScaler for score normalization.
    Uses median & MAD on normal validation data so a single extreme outlier
    never squashes all other anomaly scores. Maps z = max(0, (s - med)/(1.4826*MAD)).
    """
    def __init__(self):
        self.median = 0.0
        self.scale = 1.0

    def fit(self, scores):
        s = np.asarray(scores, dtype=np.float64)
        self.median = float(np.median(s))
        mad = float(np.median(np.abs(s - self.median)))
        std = float(np.std(s))
        self.scale = max(1.4826 * mad, 0.25 * std, 1e-6)
        return self

    def transform(self, scores):
        s = np.asarray(scores, dtype=np.float64)
        z = (s - self.median) / self.scale
        return np.clip(z, -2.0, 50.0)


class UpgradedGate1Filter:
    """
    Gate 1 Integrated Filter combining:
    - Extended Isolation Forest (0.30)
    - Deep SVDD Hypersphere (0.30)
    - VAE Standardized Reconstruction (0.25)
    - GMM Multi-Modal Latent Density (0.15)
    """
    def __init__(self, input_dim, feature_names=None, gmm_components=8, max_val_fpr=0.05, random_state=42):
        self.input_dim = input_dim
        self.feature_names = feature_names
        self.max_val_fpr = max_val_fpr
        self.random_state = random_state

        self.eif = ExtendedIFModel(n_estimators=150, random_state=random_state)
        self.svdd = DeepSVDDModel(input_dim=input_dim, latent_dim=16, epochs=20, random_state=random_state)
        self.vae = VAEModel(input_dim=input_dim, latent_dim=16, epochs=20, beta=0.01, random_state=random_state)
        self.gmm = GaussianMixture(n_components=gmm_components, covariance_type="diag", reg_covar=1e-4, random_state=random_state)

        self.cal_eif = RobustZScoreCalibrator()
        self.cal_svdd = RobustZScoreCalibrator()
        self.cal_vae = RobustZScoreCalibrator()
        self.cal_gmm = RobustZScoreCalibrator()

        self.weights = [0.30, 0.30, 0.25, 0.15]
        self.threshold = None
        self.train_time = 0.0

    def fit(self, X_train_norm, X_val_norm=None, X_val_mixed=None, y_val_mixed=None,
            X_train_tail=None, X_val_norm_tail=None, X_val_mixed_tail=None):
        t0 = time.time()
        # Keep bounded [0,1] Quantile stream for Deep SVDD & VAE; optional tail stream only if provided
        self.eif.fit(X_train_norm)
        self.svdd.fit(X_train_norm)
        self.vae.fit(X_train_norm)

        lat_train, _ = self.vae.encode_and_score(X_train_norm)
        self.gmm.fit(lat_train)

        # Fit robust Z calibrators strictly on clean normal holdout (or normal train)
        cal_X = X_val_norm if X_val_norm is not None else X_train_norm[:min(10000, len(X_train_norm))]
        s_eif = self.eif.decision_function(cal_X)
        s_svdd = self.svdd.decision_function(cal_X)
        lat_cal, s_vae = self.vae.encode_and_score(cal_X)
        s_gmm = -self.gmm.score_samples(lat_cal)

        self.cal_eif.fit(s_eif)
        self.cal_svdd.fit(s_svdd)
        self.cal_vae.fit(s_vae)
        self.cal_gmm.fit(s_gmm)

        # Calibrate Gate 1 decision threshold with hard FPR ceiling on clean normal validation
        norm_scores = self.score_components(cal_X)["composite"]
        fpr_ceiling_thr = float(np.percentile(norm_scores, 100.0 * (1.0 - self.max_val_fpr)))

        if X_val_mixed is not None and y_val_mixed is not None and np.sum(y_val_mixed == 1) > 0:
            mixed_scores = self.score_components(X_val_mixed)["composite"]
            # Grid search Balanced Accuracy subject to Normal FPR <= max_val_fpr (prevents high-outlier F1 overshoot)
            cand_thrs = np.percentile(mixed_scores, np.linspace(50.0, 99.5, 60))
            cand_thrs = np.unique(np.concatenate([[fpr_ceiling_thr], cand_thrs[cand_thrs >= fpr_ceiling_thr]]))
            best_bal, best_t = -1.0, fpr_ceiling_thr
            pos_m = (y_val_mixed == 1)
            neg_m = (y_val_mixed == 0)
            for t in cand_thrs:
                tpr = float(np.mean(mixed_scores[pos_m] >= t))
                tnr = float(np.mean(mixed_scores[neg_m] < t))
                bal = 0.5 * (tpr + tnr)
                if bal > best_bal:
                    best_bal, best_t = bal, float(t)
            self.threshold = best_t
        else:
            self.threshold = fpr_ceiling_thr

        self.train_time = time.time() - t0
        return self

    def score_components(self, X, X_tail=None):
        s_eif = self.eif.decision_function(X)
        s_svdd = self.svdd.decision_function(X)
        lat, s_vae = self.vae.encode_and_score(X)
        s_gmm = -self.gmm.score_samples(lat)

        z_eif = self.cal_eif.transform(s_eif)
        z_svdd = self.cal_svdd.transform(s_svdd)
        z_vae = self.cal_vae.transform(s_vae)
        z_gmm = self.cal_gmm.transform(s_gmm)

        z_mat = np.column_stack([z_eif, z_svdd, z_vae, z_gmm])
        w_avg = (
            self.weights[0] * z_eif
            + self.weights[1] * z_svdd
            + self.weights[2] * z_vae
            + self.weights[3] * z_gmm
        )
        # Hybrid Weighted + Max-Peak Fusion: prevents an anomaly caught sharply by 1 paradigm from being diluted
        comp = 0.65 * w_avg + 0.35 * np.max(z_mat, axis=1)
        return {
            "composite": comp,
            "z_scores": z_mat.astype(np.float32),
            "latent": lat.astype(np.float32),
        }

    def process(self, X, X_tail=None):
        out = self.score_components(X, X_tail)
        scores = out["composite"]
        is_anomaly = (scores >= self.threshold).astype(int)
        return is_anomaly, scores, out["latent"], out["z_scores"]

    def explain(self, X_anomalous, top_k=3):
        errs = self.vae.per_feature_errors(X_anomalous)
        explanations = []
        for row in errs:
            top_idx = np.argsort(row)[::-1][:top_k]
            tot = float(np.sum(row)) + 1e-8
            explanations.append([
                {
                    "feature": self.feature_names[i] if self.feature_names is not None else f"feat_{i}",
                    "contribution_pct": round(float(row[i] / tot * 100.0), 2),
                }
                for i in top_idx
            ])
        return explanations

