import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_generator import generate_data
from src.gmm import GMM

def plot_clusters(X, labels, means, title="GMM Clustering", ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10.colors
    k = means.shape[0]
    for c in range(k):
        mask = labels == c
        ax.scatter(X[mask, 0], X[mask, 1],
                   color=colors[c % len(colors)], alpha=0.4,
                   s=20, label=f"Cluster {c+1}")
        ax.scatter(means[c, 0], means[c, 1],
                   color=colors[c % len(colors)], edgecolors="black",
                   s=250, marker="*", linewidths=1.5, zorder=10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    return ax

def run_gmm_assignment_1():
    Sigma_1 = [[1, 0], [0, 1]]
    Sigma_2 = [[10, 0], [0, 1]]
    specs = [
        (200, [2, 2], Sigma_1),
        (200, [8, 3], Sigma_1),
        (200, [3, 6], Sigma_2),
    ]
    X, y_true = generate_data(specs, seed=42)
    print(f"Dataset shape: {X.shape}")

    gmm = GMM(k=3, max_iters=300, tol=1e-4, random_state=42)
    gmm.fit(X)

    log_likelihood = gmm.log_likelihoods[-1]
    accuracy = gmm._cluster_accuracy(y_true, gmm.labels)

    print(f"Log-Likelihood: {log_likelihood:.2f}")
    print(f"Accuracy      : {accuracy * 100:.2f}%")
    print(f"Iterations    : {len(gmm.log_likelihoods) - 1}")
    print(f"Weights (pi)  :\n{gmm.pi}")
    print(f"Means (mu)    :\n{gmm.mu}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("GMM Assignment 1 — EM on Elliptical Dataset (600 points)",
                 fontsize=14, fontweight="bold")

    plot_clusters(X, gmm.labels, gmm.mu,
                  title=f"GMM Result\nAccuracy={accuracy * 100:.1f}%  "
                        f"Log-Likelihood={log_likelihood:.1f}",
                  ax=axes[0])

    axes[1].plot(range(len(gmm.log_likelihoods)), gmm.log_likelihoods,
                 marker="o", markersize=3, color="steelblue")
    axes[1].set_title("Log-Likelihood Convergence (EM)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Log-Likelihood")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("output/gmm_assignment1_result.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    run_gmm_assignment_1()
