import numpy as np
from tqdm import tqdm

from src.utils import ImageIndexer, sample_pixels, find_reps

"""
A threshold ratio estimator which takes advantage of the reg_mean output by CorrDiff to get a more sample-efficient estimate.
"""

class PETRAv1Estimator:
    def __init__(self, diff_samples: np.ndarray, threshold: float, bounds: tuple, reg_mean: np.ndarray, n_reps: int = None) -> None:
        """
        diff_samples: k sampled downscaled distributions from the diffusion model, shape (k, w, h)
        threshold: threshold for pixel intensity
        bounds: the (minimum, maximum) threshold exceedance ratio of interest.
        reg_mean: the ground-truth mean intensity for each pixel put out by CorrDif, shape (w, h)
        n_reps: optional number of REPs to retain (if provided, a random subset is selected)
        """
        self.diff_samples = diff_samples
        self.threshold = threshold
        self.bounds = bounds
        self.k, self.w, self.h = diff_samples.shape
        self.indexer = ImageIndexer(w=self.w, h=self.h)
        self.reg_mean = reg_mean

        # find Rare Event Pixel coordinates
        self.reps = find_reps(img_samples=diff_samples,
                              threshold=threshold,
                              bounds=bounds)  # (n_reps, 2)
        if n_reps is not None and n_reps < len(self.reps):
            idx = np.random.choice(len(self.reps), size=n_reps, replace=False)
            self.reps = self.reps[idx]
        self.n_reps = len(self.reps)

    def sample_ratios(self, n_samples: int, sample_size: int, bandwidth: float):
        """
        Estimate the threshold exceedance ratio at each REP using smoothed conditional means.
        Inputs:
        n_samples: int, how many times to compute the sample.
        sample_size: number of items drawn in each sample.
        bandwidth: Gaussian kernel bandwidth in pixels
        """
        # only look at the neighbors for which the kernel value will be sufficiently large
        radius = int(np.ceil(np.sqrt(-2 * np.log(1e-4)) * bandwidth))
        ratio_estimates = np.empty((n_samples, self.n_reps))

        for sample_idx in range(n_samples):
            subsample = sample_pixels(self.diff_samples, sample_size)  # (sample_size, w, h)
            for rep_idx, (x_rep, y_rep) in tqdm(enumerate(self.reps), desc=f"Sweeping over REPs for sample {sample_idx}"):
                neighbors, dist = self.indexer.l2_ball(x=x_rep, y=y_rep, radius=radius)
                sub_neighbors = subsample[:, neighbors[:, 0], neighbors[:, 1]]  # (sample_size, n_ball)

                # calculate kernel values at all the neighbors
                kernel = np.exp(-dist ** 2 / (2 * bandwidth ** 2))  # (n_ball,)
                kernel /= kernel.sum()  # (n_ball,)

                # calculate m_plus and m_minus (mean activation among pixels greater than or less than threshold)
                threshold_mask = (sub_neighbors >= self.threshold).astype(float)
                # if everything or nothing in the neighborhood is above the threshold, abort to avoid division by zero
                if (threshold_mask == 0).all():
                    ratio_hat = 0.
                elif (threshold_mask == 1).all():
                    ratio_hat = 1.
                else:
                    m_plus = (sub_neighbors * threshold_mask * kernel[None, :]).sum() / (threshold_mask * kernel[None, :]).sum()
                    m_minus = (sub_neighbors * (1 - threshold_mask) * kernel[None, :]).sum() / ((1 - threshold_mask) * kernel[None, :]).sum()
                    reg_mean = self.reg_mean[x_rep, y_rep]

                    ratio_hat = (reg_mean - m_minus) / (m_plus - m_minus)

                ratio_estimates[sample_idx, rep_idx] = ratio_hat
        return ratio_estimates