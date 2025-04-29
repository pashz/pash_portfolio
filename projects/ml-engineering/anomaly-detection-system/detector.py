"""
Anomaly Detection System - Multi-Modal Detection Engine
Zahid Pasha, 2023
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class AnomalyResult:
    score: float
    is_anomaly: bool
    model_contributions: Dict[str, float]
    feature_importance: Dict[str, float]
    confidence: float


class VariationalAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 8, hidden_dims: List[int] = None):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        self.encoder = nn.Sequential(*encoder_layers)

        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)

        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim)
            ])
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def loss_function(self, recon_x, x, mu, logvar):
        mse = nn.functional.mse_loss(recon_x, x, reduction="sum")
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return mse + kld


class AnomalyDetector:
    def __init__(self, input_dim: int, model_weights: Dict[str, float] = None):
        self.input_dim = input_dim
        self.scaler = StandardScaler()
        self.isolation_forest = IsolationForest(
            n_estimators=200, contamination=0.05,
            random_state=42, n_jobs=-1
        )
        self.lof = LocalOutlierFactor(
            n_neighbors=20, contamination=0.05,
            novelty=True, n_jobs=-1
        )
        self.vae = VariationalAutoencoder(input_dim)
        self.vae_trained = False

        self.model_weights = model_weights or {
            "isolation_forest": 0.3,
            "lof": 0.2,
            "vae": 0.5
        }
        self.threshold = 0.6
        self.feature_names = None

    def fit(self, X: np.ndarray, feature_names: List[str] = None,
            vae_epochs: int = 50, batch_size: int = 256):
        self.feature_names = feature_names or [f"f_{i}" for i in range(X.shape[1])]

        logger.info("Fitting scaler and classical models...")
        X_scaled = self.scaler.fit_transform(X)
        self.isolation_forest.fit(X_scaled)
        self.lof.fit(X_scaled)

        logger.info("Training VAE...")
        dataset = TensorDataset(torch.FloatTensor(X_scaled))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.Adam(self.vae.parameters(), lr=1e-3)

        self.vae.train()
        for epoch in range(vae_epochs):
            total_loss = 0
            for batch in loader:
                x = batch[0]
                optimizer.zero_grad()
                recon, mu, logvar = self.vae(x)
                loss = self.vae.loss_function(recon, x, mu, logvar)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            if epoch % 10 == 0:
                logger.info(f"VAE Epoch {epoch}: Loss={total_loss/len(loader):.4f}")

        self.vae.eval()
        self.vae_trained = True

        # Calibrate threshold on training data
        scores = self._compute_ensemble_score(X_scaled)
        self.threshold = np.percentile(scores, 95)  # 95th percentile
        logger.info(f"Anomaly threshold calibrated: {self.threshold:.4f}")
        return self

    def _compute_ensemble_score(self, X_scaled: np.ndarray) -> np.ndarray:
        # Isolation Forest score (normalize to [0,1])
        if_scores = -self.isolation_forest.decision_function(X_scaled)
        if_scores = (if_scores - if_scores.min()) / (if_scores.max() - if_scores.min() + 1e-9)

        # LOF score
        lof_scores = -self.lof.decision_function(X_scaled)
        lof_scores = (lof_scores - lof_scores.min()) / (lof_scores.max() - lof_scores.min() + 1e-9)

        # VAE reconstruction error
        with torch.no_grad():
            x_tensor = torch.FloatTensor(X_scaled)
            recon, mu, logvar = self.vae(x_tensor)
            vae_scores = torch.mean((recon - x_tensor) ** 2, dim=1).numpy()
        vae_scores = (vae_scores - vae_scores.min()) / (vae_scores.max() - vae_scores.min() + 1e-9)

        ensemble = (
            self.model_weights["isolation_forest"] * if_scores +
            self.model_weights["lof"] * lof_scores +
            self.model_weights["vae"] * vae_scores
        )
        return ensemble

    def predict(self, X: np.ndarray) -> List[AnomalyResult]:
        X_scaled = self.scaler.transform(X)
        scores = self._compute_ensemble_score(X_scaled)

        results = []
        for i, score in enumerate(scores):
            is_anomaly = score > self.threshold

            # Feature importance via gradient-based attribution
            feat_imp = self._compute_feature_importance(X_scaled[i:i+1])

            results.append(AnomalyResult(
                score=float(score),
                is_anomaly=bool(is_anomaly),
                model_contributions={
                    "isolation_forest": float(self.model_weights["isolation_forest"] * 
                        (-self.isolation_forest.decision_function(X_scaled[i:i+1])[0])),
                    "lof": float(self.model_weights["lof"] * 
                        (-self.lof.decision_function(X_scaled[i:i+1])[0])),
                    "vae": float(self.model_weights["vae"] * 
                        self._vae_reconstruction_error(X_scaled[i:i+1]))
                },
                feature_importance=feat_imp,
                confidence=min(1.0, score / self.threshold) if is_anomaly else 1.0 - score / self.threshold
            ))
        return results

    def _vae_reconstruction_error(self, x: np.ndarray) -> float:
        with torch.no_grad():
            x_t = torch.FloatTensor(x)
            recon, _, _ = self.vae(x_t)
            return torch.mean((recon - x_t) ** 2).item()

    def _compute_feature_importance(self, x: np.ndarray) -> Dict[str, float]:
        x_t = torch.FloatTensor(x)
        x_t.requires_grad = True
        recon, mu, logvar = self.vae(x_t)
        loss = torch.mean((recon - x_t) ** 2)
        loss.backward()
        grads = x_t.grad.abs().numpy().flatten()
        grads = grads / (grads.sum() + 1e-9)
        return {name: float(grad) for name, grad in zip(self.feature_names, grads)}

    def save(self, path: str):
        joblib.dump({
            "scaler": self.scaler,
            "isolation_forest": self.isolation_forest,
            "lof": self.lof,
            "threshold": self.threshold,
            "feature_names": self.feature_names,
            "weights": self.model_weights
        }, f"{path}_classical.pkl")
        torch.save(self.vae.state_dict(), f"{path}_vae.pt")
        logger.info(f"Models saved to {path}")

    def load(self, path: str):
        data = joblib.load(f"{path}_classical.pkl")
        self.scaler = data["scaler"]
        self.isolation_forest = data["isolation_forest"]
        self.lof = data["lof"]
        self.threshold = data["threshold"]
        self.feature_names = data["feature_names"]
        self.model_weights = data["weights"]

        self.vae.load_state_dict(torch.load(f"{path}_vae.pt"))
        self.vae.eval()
        self.vae_trained = True
        logger.info("Models loaded successfully.")


if __name__ == "__main__":
    # Demo
    np.random.seed(42)
    normal = np.random.randn(1000, 10)
    anomalies = np.random.randn(50, 10) * 5 + 10
    X = np.vstack([normal, anomalies])

    detector = AnomalyDetector(input_dim=10)
    detector.fit(X, feature_names=[f"metric_{i}" for i in range(10)])

    test = np.random.randn(5, 10) * 3 + 5
    results = detector.predict(test)
    for i, r in enumerate(results):
        print(f"Sample {i}: Score={r.score:.4f}, Anomaly={r.is_anomaly}, Confidence={r.confidence:.2f}")

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10

# 2026-06-10
