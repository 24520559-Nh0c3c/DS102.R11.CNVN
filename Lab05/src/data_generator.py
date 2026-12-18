import numpy as np

def generate_data(specs, seed=42):
    rng = np.random.default_rng(seed)
    parts, labels = [], []
    for i, (n, mean, cov) in enumerate(specs):
        parts.append(rng.multivariate_normal(mean, cov, n))
        labels.append(np.full(n, i))
    return np.vstack(parts), np.concatenate(labels)
