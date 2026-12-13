import numpy as np


class MyKNN:
    """Implementim nga e para i k-Nearest Neighbors (k-NN) vetëm me numpy."""

    def __init__(self, k: int = 5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=int)
        return self

    def _distances(self, X: np.ndarray) -> np.ndarray:
        diff = X[:, np.newaxis, :] - self.X_train[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=-1))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        dists = self._distances(X)
        knn_idx = np.argsort(dists, axis=1)[:, : self.k]
        knn_labels = self.y_train[knn_idx]
        prob_1 = np.mean(knn_labels == 1, axis=1)
        return np.column_stack([1.0 - prob_1, prob_1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)