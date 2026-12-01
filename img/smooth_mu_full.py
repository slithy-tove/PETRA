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
THRESHOLD = 10.0
MIN_PROB = 0.01
MAX_PROB = 0.05
OUTPUT_FIG = Path(__file__).with_name("smooth_mu_full.png")

# A varied 32-by-32 region where every pixel has both active and inactive samples.
ZOOM_ROWS = slice(70, 100)
ZOOM_COLS = slice(225, 265)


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
    """Plot the full fields above a shared local crop."""
    samples, _ = load_data()

    threshold_mask = samples > THRESHOLD
    active_prop = np.mean(threshold_mask, axis=0)

    active_count = threshold_mask.sum(axis=0)
    inactive_count = samples.shape[0] - active_count
    mu_plus = np.divide(
        samples.sum(axis=0, where=threshold_mask, dtype=np.float64),
        active_count,
        out=np.full_like(active_prop, THRESHOLD),
        where=active_count > 0,
    )
    mu_minus = np.divide(
        samples.sum(axis=0, where=~threshold_mask, dtype=np.float64),
        inactive_count,
        out=np.full_like(active_prop, THRESHOLD),
        where=inactive_count > 0,
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
    left, right = ZOOM_COLS.start - 0.5, ZOOM_COLS.stop - 0.5
    top, bottom = ZOOM_ROWS.start - 0.5, ZOOM_ROWS.stop - 0.5
    fields = (active_prop, mu_plus, mu_minus)
    titles = ("Active Proportion", "Mu Plus", "Mu Minus")

    for full_ax, zoom_ax, field, title in zip(*axes, fields, titles):
        full_image = full_ax.imshow(field, cmap="viridis")
        full_ax.set_title(title)
        fig.colorbar(full_image, ax=full_ax, fraction=0.046, pad=0.04)
        full_ax.add_patch(
            Rectangle(
                (left, top), right - left, bottom - top,
                fill=False, edgecolor="tab:red", linewidth=1.8,
            )
        )

        zoom_image = zoom_ax.imshow(
            field[ZOOM_ROWS, ZOOM_COLS],
            extent=(left, right, bottom, top),
            cmap="viridis",
            interpolation="nearest",
        )
        zoom_ax.set_title(f"{title} (zoom)")
        fig.colorbar(zoom_image, ax=zoom_ax, fraction=0.046, pad=0.04)

    fig.savefig(OUTPUT_FIG, dpi=300)


if __name__ == "__main__":
    main()
