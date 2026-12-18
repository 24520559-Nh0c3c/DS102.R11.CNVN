import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data_generator import generate_data
from src.k_means import KMeans

def plot_clusters(X, labels, centroids, title="K-Means Clustering", ax=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.tab10.colors
    k = centroids.shape[0]
    for c in range(k):
        mask = labels == c
        ax.scatter(X[mask, 0], X[mask, 1],
                   color=colors[c % len(colors)], alpha=0.4,
                   s=20, label=f"Cluster {c+1}")
        ax.scatter(centroids[c, 0], centroids[c, 1],
                   color=colors[c % len(colors)], edgecolors="black",
                   s=250, marker="*", linewidths=1.5, zorder=10)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, linestyle="--", alpha=0.5)
    return ax

def run_assignment_3():
    Sigma_1 = [[1, 0], [0, 1]]
    Sigma_2 = [[10, 0], [0, 1]]
    specs = [
        (200, [2, 2], Sigma_1),
        (200, [8, 3], Sigma_1),
        (200, [3, 6], Sigma_2),
    ]
    X, y_true = generate_data(specs, seed=42)
    print(f"Dataset shape: {X.shape}")

    km = KMeans(k=3, max_iters=300, tol=1e-4, random_state=42)
    km.fit(X)

    inertia  = km._compute_inertia(X, km.labels, km.centroids)
    accuracy = km._cluster_accuracy(y_true, km.labels)

    print(f"Inertia  : {inertia:.2f}")
    print(f"Accuracy : {accuracy*100:.2f}%")
    print(f"Centroids:\n{km.get_centroids()}")

    seeds = list(range(10))
    inertias = []
    for s in seeds:
        km_s = KMeans(k=3, max_iters=300, tol=1e-4, random_state=s)
        km_s.fit(X)
        inertias.append(km_s._compute_inertia(X, km_s.labels, km_s.centroids))

    best_inertia  = min(inertias)
    worst_inertia = max(inertias)
    print(f"\nInertia qua 10 seeds: min={best_inertia:.2f}, max={worst_inertia:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Assignment 3 (200 / 200 / 200)",
                 fontsize=14, fontweight="bold")

    plot_clusters(X, km.labels, km.centroids,
                  title=f"K-Means Result\nAccuracy={accuracy*100:.1f}%  "
                        f"Inertia={inertia:.1f}",
                  ax=axes[0])

    bar_colors = ["steelblue" if v > best_inertia else "tomato" for v in inertias]
    axes[1].bar([f"seed={s}" for s in seeds], inertias,
                color=bar_colors, edgecolor="black")
    axes[1].axhline(best_inertia, color="green", linestyle="--",
                    label=f"Best = {best_inertia:.1f}")
    axes[1].axhline(worst_inertia, color="red", linestyle="--",
                    label=f"Worst = {worst_inertia:.1f}")
    axes[1].set_title("Ảnh hưởng của Random Initialization\n(mỗi bar = 1 lần chạy khác seed)")
    axes[1].set_ylabel("Inertia (WCSS)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    plt.setp(axes[1].get_xticklabels(), rotation=30, fontsize=8)

    plt.tight_layout()
    plt.savefig("output/assignment3_result.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    run_assignment_3()
