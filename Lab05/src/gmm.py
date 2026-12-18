import numpy as np

class GMM:
    def __init__(self, k=3, max_iters=300, tol=1e-4, reg_covar=1e-6, random_state=None):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.reg_covar = reg_covar
        self.random_state = random_state

        self.pi = None
        self.mu = None
        self.sigma = None
        self.labels = None
        self.log_likelihoods = []

    def _init_params(self, X, rng):

        n_samples, n_features = X.shape
        self.pi = np.full(self.k, 1.0 / self.k)

        idx = rng.choice(n_samples, self.k, replace=False)
        self.mu = X[idx].copy()

        base_cov = np.cov(X, rowvar=False)
        base_cov = np.atleast_2d(base_cov) + self.reg_covar * np.eye(n_features)
        self.sigma = np.array([base_cov.copy() for _ in range(self.k)])

    def _log_gaussian_pdf(self, X):

        n_samples, n_features = X.shape
        log_prob = np.zeros((n_samples, self.k))
        eye = np.eye(n_features)

        for c in range(self.k):
            cov = self.sigma[c] + self.reg_covar * eye
            _, logdet = np.linalg.slogdet(cov)
            diff = X - self.mu[c]
            sol = np.linalg.solve(cov, diff.T).T
            mahalanobis = np.sum(diff * sol, axis=1)
            log_prob[:, c] = -0.5 * (n_features * np.log(2.0 * np.pi) + logdet + mahalanobis)

        return log_prob

    def _e_step(self, X):

        log_weighted = self._log_gaussian_pdf(X) + np.log(np.maximum(self.pi, 1e-12))
        max_log = np.max(log_weighted, axis=1, keepdims=True)
        log_norm = max_log + np.log(np.sum(np.exp(log_weighted - max_log), axis=1, keepdims=True))

        log_likelihood = float(np.sum(log_norm))
        gamma = np.exp(log_weighted - log_norm)
        return gamma, log_likelihood

    def _m_step(self, X, gamma):

        n_samples, n_features = X.shape
        nk = np.sum(gamma, axis=0)
        nk_safe = np.maximum(nk, 1e-12)

        self.pi = nk / n_samples
        self.mu = (gamma.T @ X) / nk_safe[:, np.newaxis]

        eye = np.eye(n_features)
        for c in range(self.k):
            diff = X - self.mu[c]
            weighted_diff = gamma[:, c:c + 1] * diff
            self.sigma[c] = (weighted_diff.T @ diff) / nk_safe[c] + self.reg_covar * eye

    def fit(self, X):

        X = np.asarray(X, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self._init_params(X, rng)
        self.log_likelihoods = []

        for _ in range(self.max_iters):

            gamma, ll = self._e_step(X)
            self.log_likelihoods.append(ll)

            self._m_step(X, gamma)

            if len(self.log_likelihoods) > 1:
                if abs(self.log_likelihoods[-1] - self.log_likelihoods[-2]) < self.tol:
                    break

        gamma, ll = self._e_step(X)
        self.log_likelihoods.append(ll)
        self.labels = np.argmax(gamma, axis=1)
        return self

    def predict_proba(self, X):
        if self.mu is None:
            raise RuntimeError("Cần gọi hàm fit() trước khi predict_proba.")
        X = np.asarray(X, dtype=np.float64)
        gamma, _ = self._e_step(X)
        return gamma

    def predict(self, X):
        if self.mu is None:
            raise RuntimeError("Cần gọi hàm fit() trước khi predict.")
        return np.argmax(self.predict_proba(X), axis=1)

    def score(self, X):
        if self.mu is None:
            raise RuntimeError("Cần gọi hàm fit() trước khi score.")
        X = np.asarray(X, dtype=np.float64)
        _, ll = self._e_step(X)
        return ll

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
