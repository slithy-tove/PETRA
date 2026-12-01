import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

WORKSPACE = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(WORKSPACE))

DATA_PATH = WORKSPACE / "data" / "data.npz"
CHANNEL_NAME = "maximum_radar_reflectivity"
TIMEPOINT = "2021-08-12T19:00:00Z"

# Fixed parameters for this static plot
THRESHOLD = 30.0
MIN_PROB = 0.01
MAX_PROB = 0.05
OUTPUT_FIG = Path(__file__).with_name("multiple_samples.png")

# Bounding‑box hyperparameters (horizontal and vertical edges)
BOX_H_START = 10  # left column index
BOX_H_END = 50    # right column index (exclusive)
BOX_V_START = 20  # top row index
BOX_V_END = 70    # bottom row index (exclusive)


def load_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the sample and regression‑mean arrays for the selected channel.

    Returns
    -------
    samples : np.ndarray
        Shape ``(k, w, h)`` – the raw samples.
    reg_mean : np.ndarray
        Shape ``(w, h)`` – the regression mean (unused here but kept for parity).
    """
    with np.load(DATA_PATH, allow_pickle=False) as data:
        channel_idx = data["out_channel_names"].tolist().index(CHANNEL_NAME)
        time_idx = data["times"].tolist().index(TIMEPOINT)
        samples = np.ascontiguousarray(
            data["diff_samples"][time_idx, ..., channel_idx]
        )  # (k, w, h)
        reg_mean = np.ascontiguousarray(
            data["reg_means"][time_idx, ..., channel_idx]
        )  # (w, h)
    return samples, reg_mean


def main() -> None:
    """Generate a side‑by‑side static plot.

    The left pane shows the regression mean for the selected channel, and the
    right pane shows pixels whose active proportion lies between ``MIN_PROB``
    and ``MAX_PROB`` for a fixed ``THRESHOLD``.  The figure is saved to
    ``OUTPUT_FIG``.
    """
    samples, reg_mean = load_data()

    # randomly choose three different indices from range(0, samples.shape[0])
    idxs = np.random.choice(samples.shape[0], size=3, replace=False)
    idxs.sort()  # order indices from least to greatest
    idx1, idx2, idx3 = idxs

    # Determine common color scale across regression mean and selected samples
    selected_samples = samples[idxs]  # shape (3, w, h)
    vmin = min(reg_mean.min(), selected_samples.min())
    vmax = max(reg_mean.max(), selected_samples.max())

    # Create a 2‑row, 4‑column figure
    fig, axes = plt.subplots(2, 4, figsize=(12, 8))
    ax = axes.ravel()

    # ---- First row: full‑size images with bounding box ----
    im0 = ax[0].imshow(reg_mean, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[0].set_title("Regression mean")
    ax[0].add_patch(
        Rectangle(
            (BOX_H_START, BOX_V_START),
            BOX_H_END - BOX_H_START,
            BOX_V_END - BOX_V_START,
            edgecolor="red",
            facecolor="none",
            linewidth=2,
        )
    )
    plt.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    im1 = ax[1].imshow(samples[idx1], cmap="viridis", vmin=vmin, vmax=vmax)
    ax[1].set_title(f"Sample {idx1}")
    ax[1].add_patch(
        Rectangle(
            (BOX_H_START, BOX_V_START),
            BOX_H_END - BOX_H_START,
            BOX_V_END - BOX_V_START,
            edgecolor="red",
            facecolor="none",
            linewidth=2,
        )
    )
    plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    im2 = ax[2].imshow(samples[idx2], cmap="viridis", vmin=vmin, vmax=vmax)
    ax[2].set_title(f"Sample {idx2}")
    ax[2].add_patch(
        Rectangle(
            (BOX_H_START, BOX_V_START),
            BOX_H_END - BOX_H_START,
            BOX_V_END - BOX_V_START,
            edgecolor="red",
            facecolor="none",
            linewidth=2,
        )
    )
    plt.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    im3 = ax[3].imshow(samples[idx3], cmap="viridis", vmin=vmin, vmax=vmax)
    ax[3].set_title(f"Sample {idx3}")
    ax[3].add_patch(
        Rectangle(
            (BOX_H_START, BOX_V_START),
            BOX_H_END - BOX_H_START,
            BOX_V_END - BOX_V_START,
            edgecolor="red",
            facecolor="none",
            linewidth=2,
        )
    )
    plt.colorbar(im3, ax=ax[3], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    # ---- Second row: zoomed‑in images ----
    zoom_reg = reg_mean[BOX_V_START:BOX_V_END, BOX_H_START:BOX_H_END]
    im4 = ax[4].imshow(zoom_reg, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[4].set_title("Zoomed regression mean")
    plt.colorbar(im4, ax=ax[4], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    zoom1 = samples[idx1][BOX_V_START:BOX_V_END, BOX_H_START:BOX_H_END]
    im5 = ax[5].imshow(zoom1, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[5].set_title(f"Zoomed Sample {idx1}")
    plt.colorbar(im5, ax=ax[5], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    zoom2 = samples[idx2][BOX_V_START:BOX_V_END, BOX_H_START:BOX_H_END]
    im6 = ax[6].imshow(zoom2, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[6].set_title(f"Zoomed Sample {idx2}")
    plt.colorbar(im6, ax=ax[6], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    zoom3 = samples[idx3][BOX_V_START:BOX_V_END, BOX_H_START:BOX_H_END]
    im7 = ax[7].imshow(zoom3, cmap="viridis", vmin=vmin, vmax=vmax)
    ax[7].set_title(f"Zoomed Sample {idx3}")
    plt.colorbar(im7, ax=ax[7], fraction=0.046, pad=0.04, label="Maximum Radar Reflectivity")

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=300)


if __name__ == "__main__":
    main()