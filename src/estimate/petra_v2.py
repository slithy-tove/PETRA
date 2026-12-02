import numpy as np
from tqdm import tqdm

from src.utils import ImageIndexer, sample_pixels, find_reps

"""
A modification of the GKS estimator which treats regression mean like an additional spatial "coordinate".
"""

class PETRAv2Estimator:
    def __init__(self, diff_samples: np.ndarray, threshold: float, bounds: tuple, reg_mean: np.ndarray, n_reps: int = None) -> None:
        """
        diff_samples: k sampled downscaled distributions from the diffusion model, shape (k, w, h)
        threshold: threshold for pixel intensity
        bounds: the (minimum, maximum) threshold exceedance ratio of interest.
        reg_mean: the ground-truth mean intensity for each pixel produced from CorrDiff, shape (w, h)
        n_reps: optional number of REPs to retain; if provided and less than the total found, a random subset is selected.
        """
        self.diff_samples = diff_samples
        self.reg_mean = reg_mean
        self.threshold = threshold
        self.bounds = bounds
        self.k, self.w, self. h = diff_samples.shape  # ERROR: typo in attribute assignment
        self.indexer = ImageIndexer(w=self.w, h=self.h)

        # find Rare Event Pixel coordinates
        self.reps = find_reps(
            img_samples=diff_samples,
            threshold=threshold,
            bounds=bounds
        )  # (n_reps, 2)

        if n_reps is not None:
            if n_reps < len(self.reps):
                idx = np.random.choice(len(self.reps), size=n_reps, replace=False)
                self.reps = self.reps[idx]

        self.n_reps = len(self.reps)

    def sample_ratios(self, n_samples: int, sample_size: int, bandwidth: float):
        """
        Estimate the threshold exceedance ratio at each REP using Gaussian kernel smoothing.
        Inputs:
        n_samples: int, how many times to compute the sample.
        sample_size: number of items drawn in each sample.
        bandwidth: Spatial Gaussian kernel bandwidth in pixels
        """
        # only look at the neighbors for which the kernel value will be sufficiently large
        radius = int(np.ceil(np.sqrt(-2 * np.log(1e-4)) * bandwidth))
        ratio_estimates = np.empty((n_samples, self.n_reps))

        for sample_idx in range(n_samples):
            subsample = sample_pixels(self.diff_samples, sample_size)  # (sample_size, w, h)
            for rep_idx, (x_rep, y_rep) in tqdm(enumerate(self.reps), desc=f"Sweeping over REPs for sample {sample_idx}"):
                neighbors, dist = self.indexer.l2_ball(x=x_rep, y=y_rep, radius=radius)
                sub_neighbors = subsample[:, neighbors[:, 0], neighbors[:, 1]]  # (sample_size, n_ball)

                # calculate the ratio with which each neighbor exceeds the threshold
                neighbor_ratios = (sub_neighbors >= self.threshold).mean(axis=0)  # (n_ball,)

                # calculate kernel values at all the neighbors
                neighbor_means = self.reg_mean[neighbors[:, 0], neighbors[:, 1]]  # (n_ball,)
                mean_dist = self.reg_mean[x_rep, y_rep] - neighbor_means  # (n_ball,)
                # choose the mean distance bandwidth such that the two terms in the kernel have roughly equal weight
                sigma_mu = np.sqrt(np.sum(mean_dist ** 2) / np.sum(dist ** 2)) * bandwidth
                kernel = np.exp(-dist ** 2 / (2 * bandwidth ** 2) - mean_dist ** 2 / (2 * sigma_mu ** 2))  # (n_ball,)
                kernel /= kernel.sum()  # (n_ball,)

                # take expectation of neighbor ratios with respect to kernel to get the ratio estimate for this pixel in this sample, then save 
                ratio_hat = np.dot(neighbor_ratios, kernel)
                ratio_estimates[sample_idx, rep_idx] = ratio_hat

        return ratio_estimates
