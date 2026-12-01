import numpy as np

SEED = 42
rng = np.random.default_rng(SEED)


class ImageIndexer:
    def __init__(self, w: int, h: int):
        """w and h: horizontal and vertical dimensions of the image."""
        self.w = w
        self.h = h

    def flatten_idx(self, idx):
        """
        Convert 2D coordinates to 1D.
        idx: np.ndarray of shape (n_idx, 2)
        """
        x_idx = idx[:, 0]
        y_idx = idx[:, 1]
        return self.w * y_idx + x_idx # (n_idx,)

    def unflatten_idx(self, idx):
        """
        Convert 1D coordinates to 2D.
        idx: np.ndarray of shape (n_idx,)
        """
        x_idx = idx % self.w # (n_idx,)
        y_idx = (idx - x_idx) // self.w # (n_idx)
        return np.stack((x_idx, y_idx), axis = -1) # (n_idx, 2)

    def l2_ball(self, x: int, y: int, radius: int):
        """
        Calculate the 1D coordinates of all grid elements which are in the L2 ball of a specified radius around a starting point.
        """
        # get all deltas which will remain inside the grid
        x_min = max(-radius, -x)
        x_max = min(radius, self.w - x - 1)
        y_min = max(-radius, -y)
        y_max = min(radius, self.h - y - 1)
        
        delta_x, delta_y = np.meshgrid(
            np.arange(x_min, x_max + 1), np.arange(y_min, y_max + 1)
        )
        delta = np.stack((delta_x, delta_y), axis = -1) # (n_x, n_y, 2)
        delta_flat = delta.reshape((-1, 2)) # (n_ball, 2)

        # only keep deltas which remain within the grid and do not exceed an l2 norm of radius
        valid_idx = np.sum(delta_flat ** 2, axis = 1) <= radius ** 2  # (n_ball,)
        delta_valid = delta_flat[valid_idx, :] # (n_valid, 2)
        dist = np.sqrt((delta_valid ** 2).sum(axis = 1)) # (n_valid,)
  
        # add delta to get neighboring pixels
        ball = np.array([[x, y]]) + delta_valid # (n_valid, 2)
        return ball, dist


def find_reps(img_samples, threshold, bounds):
    """
    Identify all pixels in an image which exceed an intensity of "threshold" with probability between some specified bounds.
    Inputs:
    img_samples: np.ndarray of shape (k, w, h), a batch of k wxh images.
    threshold: float, an intensity value that pixels will sometimes exceed.
    bounds: tuple, the lower and upper bounds of threshold exceedance ratios which we are interested in.
    """
    exceeds_threshold = (img_samples >= threshold) # (k, w, h)
    ratio = exceeds_threshold.mean(axis = 0) # (w, h)
    in_bounds = (bounds[0] <= ratio) & (ratio <= bounds[1]) # (w, h)
    # get coordinates of in-bounds pixels
    x_idx, y_idx = in_bounds.nonzero() # (n_reps,)
    idx = np.stack((x_idx, y_idx), axis = -1) # (n_reps, 2)
    return idx
   
def sample_pixels(img_batch, n_samples):
    """
    Sample pixel values with replacement from a batch of images.
    Inputs:
    img_batch: np.ndarray of shape (k, w, h), a batch of k wxh images.
    n_samples: int, how many samples we want to take.
    """ 
    k, w, h = img_batch.shape
    # sample random indices with replacement for each pixel index
    batch_idx = rng.integers(0, k, size = (n_samples)) # (n_samples)
    sampled = img_batch[batch_idx] # (n_samples, w, h)
    return sampled
