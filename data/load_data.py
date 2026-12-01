import numpy as np
from pathlib import Path

data_path = Path(__file__).parent / "data.npz"

def load_data():
    data = np.load(data_path)
    return data
