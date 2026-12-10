"""Anomaly detectors trained on BENIGN traffic only.

They never see an attack, so they can flag attacks nobody has labelled yet:
anything that doesn't look like normal traffic. The price is more false
alarms on unusual-but-harmless flows, so they are paired with the classifier.

Both use log1p + standardisation, because flow features are heavy-tailed
(a few flows are a billion times bigger than typical ones).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


class _Scaled:
    def _prep(self, X: pd.DataFrame, fit: bool = False) -> np.ndarray:
        Z = np.log1p(X.to_numpy(dtype=np.float64))
        if fit:
            self.scaler_ = StandardScaler().fit(Z)
        return np.clip(self.scaler_.transform(Z), -10, 10).astype(np.float32)


class IsoForestDetector(_Scaled):
    """Isolation Forest: attacks are 'easy to isolate' with few random splits."""

    def __init__(self, n_estimators: int = 200, max_samples: int = 2048, seed: int = 42):
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                                     n_jobs=-1, random_state=seed)

    def fit(self, X_benign: pd.DataFrame):
        self.model.fit(self._prep(X_benign, fit=True))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Higher = more anomalous."""
        return -self.model.score_samples(self._prep(X))


class AutoencoderDetector(_Scaled):
    """Small neural autoencoder: learns to rebuild benign flows through a
    16-number bottleneck. Attacks rebuild badly, so a high error = anomaly."""

    def __init__(self, hidden=(48, 16, 48), seed: int = 42):
        self.model = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", batch_size=1024,
                                  learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                                  n_iter_no_change=5, random_state=seed)

    def fit(self, X_benign: pd.DataFrame):
        Z = self._prep(X_benign, fit=True)
        self.model.fit(Z, Z)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.feature_errors(X).mean(axis=1)

    def feature_errors(self, X: pd.DataFrame) -> np.ndarray:
        """Squared reconstruction error per feature: which features look unusual."""
        Z = self._prep(X)
        return (self.model.predict(Z) - Z) ** 2
