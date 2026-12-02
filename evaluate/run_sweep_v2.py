import numpy as np
from pathlib import Path

from src.estimate import GKSEstimator, PETRAv2Estimator
from src.utils import find_reps
from data import load_data

# load in data
data = load_data()
reg_means = data["reg_means"] # (N, w, h)
diff_samples = data["diff_samples"] # (N, k, w, h)
timepoints = data["timepoints"]

n_times, n_diff, w, h = diff_samples.shape

# hyperparameters for sweep
n_samples = 30 # how many times to run each subsampling
sample_sizes = np.array([1, 2, 5, 20]) # size of the set of subsampled indices
bandwidths = np.arange(1, 11) # bandwidth of the kernel in pixels
n_sample_sizes = len(sample_sizes)
n_bandwidths = len(bandwidths)

# hyperparameters for REPs
threshold = 30
bounds = (0.01, 0.05)
N_REPS = 100

meta = {
  "bounds": np.array(bounds),
  "threshold": threshold,
  "sample_sizes": sample_sizes,
  "bandwidths": bandwidths,
  "timepoints": timepoints
  }


results_dict = {}
results_dict["petra_v2"] = {
    "bias": np.empty((n_sample_sizes, n_bandwidths)),
    "variance": np.empty((n_sample_sizes, n_bandwidths))
}

results_dict["gks"] = {
    "bias": np.empty((n_sample_sizes, n_bandwidths)),
    "variance": np.empty((n_sample_sizes, n_bandwidths))
}

results_dict["meta"] = meta

estimators = {"gks": GKSEstimator, "petra_v2": PETRAv2Estimator}

for sample_size_idx, sample_size in enumerate(sample_sizes):
    for bandwidth_idx, bandwidth in enumerate(bandwidths):
        for estim_name in estimators.keys():
            time_bias = np.empty(n_times)
            time_var = np.empty(n_times)
            for time_idx, timepoint in enumerate(timepoints):
                _reg_mean = reg_means[time_idx] # (w, h)
                _diff_samples = diff_samples[time_idx] # (k, w, h)
                estimator = estimators[estim_name](diff_samples = _diff_samples,
                                                   reg_mean = _reg_mean,
                                                   threshold = threshold,
                                                   bounds = bounds,
                                                   n_reps = N_REPS)

                ratios = estimator.sample_ratios(n_samples = n_samples,
                                                 sample_size = sample_size,
                                                 bandwidth = bandwidth) # (n_samples, n_reps)
                # clip values outside of the [0, 1] range
                ratios = np.clip(ratios, min = 0.0, max = 1.0)

                # calculate ground-truth ratios to estimate bias
                gt_ratios = (_diff_samples >= threshold).mean(axis = 0) # (w, h)
                rep_ratios = gt_ratios[estimator.reps[:, 0], estimator.reps[:, 1]] # (n_reps,)
                avg_variance = ratios.var(axis = 0).mean()
                avg_bias = ((ratios.mean(axis = 0) - rep_ratios) ** 2).mean()
                
                # save to array
                time_bias[time_idx] = avg_bias
                time_var[time_idx] = avg_variance

            # average over timepoints
            results_dict[estim_name]["bias"][sample_size_idx][bandwidth_idx] = time_bias.mean()
            results_dict[estim_name]["variance"][sample_size_idx][bandwidth_idx] = time_var.mean()


SWEEP_NAME = "v2"
save_path = Path(__file__).parent
np.save(save_path / f"{SWEEP_NAME}_sweep.npy", results_dict)
