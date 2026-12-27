"""Four anomaly detectors that learn from healthy data only.

Each one has fit(X) and contributions(X). Contributions say how much every
sensor adds to the score, so an alarm can name the sensors behind it.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge


class _Scaled:
    """Shared step: put all sensors on the same scale, using healthy data."""

    def _fit_scale(self, X):
        self.mean = X.mean(0)
        std = X.std(0)
        # A sensor that never moved would divide by zero.
        self.std = np.where(std < 1e-9, 1.0, std)

    def _scale(self, X):
        return (X - self.mean) / self.std


class Distance(_Scaled):
    """How far each sensor is from its healthy average. The simple baseline."""

    def fit(self, X):
        self._fit_scale(X)
        return self

    def contributions(self, X):
        return self._scale(X) ** 2


class PCAResidual(_Scaled):
    """Learn the main directions healthy data moves in; score what is left over."""

    def __init__(self, keep=0.9):
        self.keep = keep

    def fit(self, X):
        self._fit_scale(X)
        Z = self._scale(X)
        _, s, vt = np.linalg.svd(Z, full_matrices=False)
        share = np.cumsum(s**2) / np.sum(s**2)
        # Always leave at least one direction out, or there is no residual.
        k = min(int(np.searchsorted(share, self.keep)) + 1, X.shape[1] - 1)
        self.axes = vt[:k]
        return self

    def contributions(self, X):
        Z = self._scale(X)
        return (Z - Z @ self.axes.T @ self.axes) ** 2


class Relationships(_Scaled):
    """Predict every sensor from the other sensors; score the surprise.

    A fault can keep each value in its normal range and still break the link
    between two sensors, for example current and flow.
    """

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, X):
        self._fit_scale(X)
        Z = self._scale(X)
        d = Z.shape[1]
        self.weights = np.zeros((d, d))
        for j in range(d):
            others = [i for i in range(d) if i != j]
            self.weights[j, others] = Ridge(alpha=self.alpha).fit(Z[:, others], Z[:, j]).coef_
        self.noise = np.maximum((Z - Z @ self.weights.T).std(0), 0.05)
        return self

    def contributions(self, X):
        Z = self._scale(X)
        return ((Z - Z @ self.weights.T) / self.noise) ** 2


class Forest(_Scaled):
    """Isolation Forest from scikit-learn, for comparison.

    It has no per-sensor score, so the distance from normal shares it out.
    """

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X):
        self._fit_scale(X)
        self.model = IsolationForest(n_estimators=200, random_state=self.seed).fit(X)
        return self

    def contributions(self, X):
        score = -self.model.score_samples(X)
        share = self._scale(X) ** 2 + 1e-9
        return score[:, None] * share / share.sum(1, keepdims=True)


DETECTORS = {
    "distance": Distance,
    "pca": PCAResidual,
    "relationships": Relationships,
    "forest": Forest,
}


def smooth(X: np.ndarray, window: int) -> np.ndarray:
    """Average of the last `window` rows. Looks back only, never ahead."""
    if window <= 1:
        return X.astype(float)
    total = np.cumsum(np.vstack([np.zeros((1, X.shape[1])), X]), axis=0)
    end = np.arange(1, len(X) + 1)
    start = np.maximum(end - window, 0)
    return (total[end] - total[start]) / (end - start)[:, None]
