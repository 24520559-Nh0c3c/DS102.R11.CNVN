import numpy as np
import matplotlib.pyplot as plt
class KMeans:
    def __init__(self, k=3, max_iters=300, tol=1e-4, random_state=None):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state

        self.centroids = None
        self.labels = None

    def _init_centroids(self, X, rng):

        idx = rng.choice(X.shape[0], self.k, replace=False)
        return X[idx].copy()

    def _assign_labels(self, X, centroids):

        distances = np.linalg.norm(X[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2)
        return np.argmin(distances, axis=1)

    def _update_centroids(self, X, labels, rng):

        new_centroids = np.zeros((self.k, X.shape[1]))
        for c in range(self.k):
            points = X[labels == c]
            if len(points) > 0:
                new_centroids[c] = points.mean(axis=0)
            else:
                new_centroids[c] = X[rng.integers(0, X.shape[0])]
        return new_centroids

    def fit(self, X):

        rng = np.random.default_rng(self.random_state)
        self.centroids = self._init_centroids(X, rng)

        for _ in range(self.max_iters):

            self.labels = self._assign_labels(X, self.centroids)

            new_centroids = self._update_centroids(X, self.labels, rng)

            shift = np.max(np.linalg.norm(self.centroids - new_centroids, axis=1))
            self.centroids = new_centroids

            if shift < self.tol:
                break

        return self

    def predict(self, X):
        if self.centroids is None:
            raise RuntimeError("Cần gọi hàm fit() trước khi predict.")
        return self._assign_labels(X, self.centroids)

    def get_centroids(self):
        return self.centroids

    def _cluster_accuracy(self, true_labels, pred_labels):
            mapping = {}
            for c in range(self.k):
                mask = pred_labels == c
                if mask.sum() == 0:
                    mapping[c] = -1
                    continue
                vals, counts = np.unique(true_labels[mask], return_counts=True)
                mapping[c] = vals[np.argmax(counts)]

            mapped = np.array([mapping[p] for p in pred_labels])
            return np.mean(mapped == true_labels)

    def _compute_inertia(self, X, labels, centroids):
        total = 0.0
        for c in range(self.k):
            points = X[labels == c]
            if len(points) > 0:
                total += np.sum((points - centroids[c]) ** 2)
        return total
