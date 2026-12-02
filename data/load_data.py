from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np

data_path = Path(__file__).parent / "data.npz"
data_url = "https://zenodo.org/records/24739561/files/data.npz"

def load_data():
    if not data_path.exists():
        with TemporaryDirectory(dir=data_path.parent) as tmp_dir:
            download_path = Path(tmp_dir) / data_path.name
            urlretrieve(data_url, download_path)
            download_path.replace(data_path)
    data = np.load(data_path)
    return data
