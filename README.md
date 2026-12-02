<div style="background-color:#f0f0f0; padding:10px; border-radius:5px;">
<small><strong>AI Use Statement:</strong> Generative AI was used for setting up a data pipeline, benchmarking algorithms, editing code files, and generating Fig. 4. It was <strong>not</strong> used for project conception and decisionmaking, mathematical calculations, or writing this report.</small>
</div>

# PETRA: Sample-Efficient Postprocessing for CorrDiff
## Introduction
NVIDIA's CorrDiff model allows for low-resolution global weather forecasts to be accurately downscaled to an ensemble of plausible high-resolution forecasts in specific areas of the world. One of the most exciting features of CorrDiff is its capacity to simulate *uncertainty* in weather prediction; the probability of rare weather events can be estimated with Monte Carlo sampling on repeated samples from CorrDiff's generative distribution:

![](img/multiple_samples.png)

However, owing to the substantial size of the CorrDiff model, performing this kind of iterated inference could be expensive at large scales.

This repo contains code for Post-inference Efficient Threshold Ratio Estimation (`PETRA`), a new postprocessing step for CorrDiff which can calculate "threshold ratios" (probabilities that the radar reflectivity over a given pixel will exceed some threshold) with fewer samples than a standard Monte Carlo/Gaussian kernel smoothing pipeline.

## Report
Details on the motivation, theory, and performance of `PETRA` are all given in the [report document](report/petra.pdf) in this repo.

## Repo Layout

| Path | Description |
| --- | --- |
| `data/` | Loads CorrDiff samples from a public Zenodo archive. |
| `evaluate/` | Scripts for running parameter sweeps and processing benchmark results. |
| `img/` | Scripts and generated images used in the report. |
| `report/` | LaTeX source and compiled PDF for the [report](report/petra.pdf). |
| `src/estimate/` | Implementations of [GKS](src/estimate/gks.py), [PETRAv1](src/estimate/petra_v1.py), and [PETRAv2](src/estimate/petra_v2.py). |
| `src/utils/` | Image indexing and helper functions for identifying rare-event pixels and sampling pixels. |

## Quickstart
```python
from data import load_data
from src.estimate import PETRAv2Estimator

# extract regression mean and diffusion samples from the first timepoint
data = load_data()

reg_mean = data["reg_means"][0] # (448, 448)
diff_samples = data["diff_samples"][0] # (n_samples, 448, 448)

# initialize PETRA estimator: focus on "Rare Event Pixels" (REPs) which exceed a threshold of 30 with a probability between 0.01 and 0.05
estimator = PETRAv2Estimator(diff_samples = diff_samples,
                             reg_mean = reg_mean,
                             threshold = 30,
                             bounds = (0.01, 0.05))

# Repeatedly calculate estimates of threshold ratio for each REP by subsampling a small number of the provided diffusion samples
n_samples = 20 # how many different subsamples we want to calculate
sample_size = 5 # size of each subsample
bandwidth = 10 # Spatial bandwidth in pixels
ratio_hat = estimator.sample_ratios(n_samples = n_samples,
                                    sample_size = sample_size,
                                    bandwidth = bandwidth) # (n_samples, n_reps)
```

## Methods
### Benchmark Method: Gaussian Kernel Smoothing
As a simple benchmark for comparing to my algorithms, I implemented Gaussian Kernel Smoothing (GKS). With this method, the threshold ratio at each pixel is calculated by an empirical Monte Carlo estimate over the provided samples. Then, these estimates are spatially smoothed with an isometric Gaussian kernel with a chosen bandwidth.

While spatial smoothing can reduce the variance of estimation, my experiments have found that it introduces large amounts of bias even at small bandwidths by blurring the finely-resolved spatial structure of the storm:

![](img/gks_bias_variance.png)

### `PETRAv1`
The code for the first iteration on the `PETRA` algorithm is found in [src/estimate/petra_v1.py](src/estimate/petra_v1.py). This algorithm works by estimating two local conditional expectations at each pixel: the expected radar reflectivity given that the reflectivity is above the threshold, and the expected reflectivity below the threshold. These are respectively denoted as $\mu_{i}^{(+)}$ and $\mu_{i}^{(-)}$:

![](img/smooth_mu_full.png)

As outlined in [the report](report/petra.pdf), `PETRAv1` performed substantially worse than GKS across all hyperparameter combinations:

![](evaluate/bias_variance_grid_v1.png)

Thus, it is kept around mainly to record the arc of my project, and is not recommended for use in its current state.

### `PETRAv2`
This more successful variant of PETRA is similar to GKS, in that it computes Monte Carlo estimates of the threshold ratio at each pixel and then performs kernel smoothing. However, rather than use an isometric Gaussian kernel, it uses a "mixed kernel" which takes into account information about both the spatial distance between pixels and the distance between their regression means. This produces a kernel which naturally follows the level sets of the regression mean function, thus learning the local non-Euclidean geometry of a given storm:

![](img/mixed_kernel.png)

In the same benchmark, `PETRAv2` exhibited a more favorable bias-variance tradeoff than GKS across all hyperparameter combinations, with particularly large reductions in bias:

![](evaluate/bias_variance_grid_v2.png)

Thus, `PETRAv2` represents the main contribution of this project.