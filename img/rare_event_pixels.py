import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import numpy as np
import matplotlib.pyplot as plt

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
OUTPUT_FIG = Path(__file__).with_name("rare_event_pixels.png")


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

    # Compute the proportion of samples exceeding the fixed threshold per pixel
    active_prop = np.mean(samples > THRESHOLD, axis=0)

    # Mask pixels within the desired probability range
    mask = (active_prop >= MIN_PROB) & (active_prop <= MAX_PROB)
    display_data = np.where(mask, active_prop, np.nan)

    # Prepare side‑by‑side figure
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12, 6))

    # Left pane: regression mean
    cmap = plt.get_cmap("viridis")
    im_left = ax_left.imshow(reg_mean, cmap=cmap)
    ax_left.set_title("Regression Mean")
    fig.colorbar(im_left, ax=ax_left, fraction=0.046, pad=0.04, label="Mean Value")

    # Right pane: rare event pixels
    im_right = ax_right.imshow(display_data, cmap=cmap, vmin=MIN_PROB, vmax=MAX_PROB)
    ax_right.set_title("Rare Event Pixels")
    cbar = fig.colorbar(im_right, ax=ax_right, fraction=0.046, pad=0.04)
    cbar.set_label("Threshold Ratio")

    # Save the figure
    fig.savefig(OUTPUT_FIG, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
