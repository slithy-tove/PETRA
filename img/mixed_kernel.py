import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

WORKSPACE = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(WORKSPACE))

from src.utils import ImageIndexer

DATA_PATH = WORKSPACE / "data" / "data.npz"
TIMEPOINT = "2021-07-23T12:00:00Z"

# Fixed parameters for the kernel center
X_IDX = 280
Y_IDX = 300
RADIUS = 200
SIGMA_X = 50  # pixels
OUTPUT_FIG = Path(__file__).with_name("mixed_kernel.png")


def load_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the sample and regression‑mean arrays for the selected channel.

    Returns
    -------
    samples : np.ndarray
        Shape ``(k, w, h)`` – the raw samples.
    reg_mean : np.ndarray
        Shape ``(w, h)`` – the regression mean.
    """
    with np.load(DATA_PATH, allow_pickle=False) as data:
        time_idx = data["timepoints"].tolist().index(TIMEPOINT)
        samples = np.ascontiguousarray(
            data["diff_samples"][time_idx]
        )  # (k, w, h)
        reg_mean = np.ascontiguousarray(
            data["reg_means"][time_idx]
        )  # (w, h)
    return samples, reg_mean


def main() -> None:
    """Generate a figure with three panels:
    left – the regression‑mean field,
    middle – kernel v1 values at neighbor coordinates,
    right – kernel v2 values at neighbor coordinates.
    """
    _, reg_mean = load_data()
    w, h = reg_mean.shape
    indexer = ImageIndexer(w=w, h=h)
    neighbors, dist = indexer.l2_ball(x=X_IDX, y=Y_IDX, radius=RADIUS)
    neighbor_x, neighbor_y = neighbors.T
    spatial_term = -dist**2 / (2 * SIGMA_X**2)
    mean_dist = reg_mean[X_IDX, Y_IDX] - reg_mean[neighbor_x, neighbor_y]
    # choose sigma_mu so that contributions from the two terms are about equal
    sigma_mu = np.sqrt(np.mean(mean_dist ** 2) / np.mean(dist ** 2)) * SIGMA_X
    kernelv1 = np.exp(spatial_term)
    kernelv2 = np.exp(spatial_term - mean_dist**2 / (2 * sigma_mu **2))
    kernelv1 /= kernelv1.sum()
    kernelv2 /= kernelv2.sum()

    # Prepare weight maps for plotting
    weight_map1 = np.zeros(reg_mean.shape, dtype=float)
    weight_map2 = np.zeros(reg_mean.shape, dtype=float)
    weight_map1[neighbor_x, neighbor_y] = kernelv1
    weight_map2[neighbor_x, neighbor_y] = kernelv2

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")

    # Left panel – regression mean
    im0 = axes[0].imshow(reg_mean, cmap="viridis")
    axes[0].set_title("Regression Mean")
    axes[0].set_axis_off()
    fig.colorbar(im0, ax=axes[0], label="Reflectivity")

    # Middle panel – kernel v1
    im1 = axes[1].imshow(weight_map1, cmap="viridis")
    axes[1].set_title("Isometric Kernel")
    axes[1].set_axis_off()
    fig.colorbar(im1, ax=axes[1], label="Kernel weight")

    # Right panel – kernel v2
    im2 = axes[2].imshow(weight_map2, cmap="viridis")
    axes[2].set_title("Mixed Kernel")
    axes[2].set_axis_off()
    fig.colorbar(im2, ax=axes[2], label="Kernel weight")

    fig.savefig(OUTPUT_FIG, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
