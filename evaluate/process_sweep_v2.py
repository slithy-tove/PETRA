import argparse
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SWEEP_NAME = "v2"
parser = argparse.ArgumentParser()
parser.add_argument(
    "results_file", nargs="?", type=pathlib.Path,
    default=pathlib.Path(f"{SWEEP_NAME}_sweep.npy"),
)
args = parser.parse_args()

results = np.load(args.results_file, allow_pickle=True).item()

sample_sizes = results["meta"]["sample_sizes"]          # (n_sample_sizes,)
gks_results = results["gks"] if "gks" in results else results["kde"]
bias_gks = gks_results["bias"]                       # (n_sample_sizes, n_bandwidths)
var_gks = gks_results["variance"]                    # (n_sample_sizes, n_bandwidths)
if "petra_v2" in results:
    petra_results = results["petra_v2"]
    petra_label = "PETRAv2"
else:
    petra_results = results["petra_v2"] if "petra_v2" in results else results["petra"]
    petra_label = "PETRAv2"
bias_petra = petra_results["bias"]                    # (n_sample_sizes, n_bandwidths)
var_petra = petra_results["variance"]                 # (n_sample_sizes, n_bandwidths)

n_samples, n_bandwidths = bias_gks.shape
n_rows = int(np.ceil(np.sqrt(n_samples)))
n_cols = int(np.ceil(n_samples / n_rows))

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(4 * n_cols, 4 * n_rows),
    constrained_layout=True,
)

for idx, sample_size in enumerate(sample_sizes):
    row = idx // n_cols
    col = idx % n_cols
    ax = axes[row, col]

    # Plot GKS results
    ax.scatter(
        bias_gks[idx],
        var_gks[idx],
        color="tab:blue",
        marker="s",
        label="GKS",
    )
    # Plot PETRA results
    ax.scatter(
        bias_petra[idx],
        var_petra[idx],
        color="tab:red",
        marker="o",
        label=petra_label,
    )

    ax.set_title(f"Sample size = {sample_size}")
    ax.set_xlabel("Bias")
    ax.set_ylabel("Variance")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()

# Hide any unused sub‑plots
total_axes = n_rows * n_cols
for empty_idx in range(n_samples, total_axes):
    row = empty_idx // n_cols
    col = empty_idx % n_cols
    axes[row, col].axis("off")

output_path = pathlib.Path("bias_variance_grid_v2.png")
fig.savefig(output_path, dpi=300)
plt.close()
