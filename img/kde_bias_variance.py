import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

from src.estimate import KDEEstimator

WORKSPACE = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):
    sys.path.insert(0, str(WORKSPACE))

DATA_PATH = WORKSPACE / "data" / "data.npz"
CHANNEL_NAME = "maximum_radar_reflectivity"
TIMEPOINT = "2021-08-12T19:00:00Z"

# Fixed parameters for this static plot
THRESHOLD = 10.0
MIN_PROB = -1  # to ensure all pixels are REPs
MAX_PROB = 2  # to ensure all pixels are REPs
OUTPUT_FIG = Path(__file__).with_name("kde_bias_variance.png")
BANDWIDTHS = [1, 2, 5, 10]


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
    samples, reg_mean = load_data()

    # load KDEEstimator which treats all pixels as REPs
    estimator = KDEEstimator(
        diff_samples=samples,
        reg_mean=reg_mean,
        bounds=(MIN_PROB, MAX_PROB),
        threshold=THRESHOLD,
    )

    images = []
    k, w, h = samples.shape
    for bandwidth in BANDWIDTHS:
        r_hat = estimator.sample_ratios(
            n_samples=1,
            sample_size=4, 
            bandwidth=bandwidth,
        )[0]  # (n_points,)
        # reshape to grid
        r_hat = r_hat.reshape((w, h))  # (w, h)
        images.append(r_hat)

    # Plot each image side‑by‑side, labeling the color bar and bandwidth.
    fig, axes = plt.subplots(1, len(images), figsize=(4 * len(images), 4))
    if len(images) == 1:
        axes = [axes]  # type: ignore
    for ax, img, bw in zip(axes, images, BANDWIDTHS):
        im = ax.imshow(img, vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"Bandwidth = {bw}")
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Threshold Ratio")
    plt.tight_layout()
    fig.savefig(OUTPUT_FIG, dpi=300)

if __name__ == "__main__":
    main()
