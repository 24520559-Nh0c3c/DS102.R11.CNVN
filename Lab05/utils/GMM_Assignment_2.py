import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.gmm import GMM

def run_gmm_assignment_2():
    img_path = os.path.join("data", "cow.jpg")
    img = mpimg.imread(img_path)
    if img.dtype == np.uint8 or img.max() > 1.0:
        img_float = img.astype(np.float64) / 255.0
    else:
        img_float = img.astype(np.float64)

    if img_float.ndim == 3 and img_float.shape[2] > 3:
        img_float = img_float[:, :, :3]

    h, w, c = img_float.shape
    pixels = img_float.reshape(-1, c)
    print(f"Image shape: {img_float.shape}, Total pixels: {pixels.shape[0]}")

    gmm = GMM(k=2, max_iters=100, tol=1e-4, reg_covar=1e-4, random_state=42)
    gmm.fit(pixels)
    labels = gmm.labels.reshape(h, w)

    border_pixels = np.concatenate([
        labels[0, :],
        labels[-1, :],
        labels[:, 0],
        labels[:, -1],
    ])
    vals, counts = np.unique(border_pixels, return_counts=True)
    bg_cluster = vals[np.argmax(counts)]

    fg_mask = (labels != bg_cluster)
    fg_ratio = np.mean(fg_mask) * 100.0
    print(f"Log-Likelihood: {gmm.log_likelihoods[-1]:.2f}")
    print(f"Iterations    : {len(gmm.log_likelihoods) - 1}")
    print(f"Foreground    : {fg_ratio:.2f}% | Background: {100.0 - fg_ratio:.2f}%")

    fg_img = np.where(fg_mask[:, :, np.newaxis], img_float, 1.0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("GMM Assignment 2 — Background Removal (cow.jpg)",
                 fontsize=14, fontweight="bold")

    axes[0].imshow(img_float)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    axes[1].imshow(fg_mask, cmap="gray")
    axes[1].set_title(f"Foreground Mask (k=2)\nFG={fg_ratio:.1f}%")
    axes[1].axis("off")

    axes[2].imshow(fg_img)
    axes[2].set_title("Background Removed")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig("output/gmm_assignment2_result.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    run_gmm_assignment_2()
