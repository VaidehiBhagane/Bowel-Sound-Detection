import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as signal
from typing import Tuple


def load_wav(path: str, target_fs: int = None) -> Tuple[int, np.ndarray]:
    rate, data = wav.read(path)

    if data.dtype.kind == "i":
        maxv = np.iinfo(data.dtype).max
        data = data.astype(np.float32) / maxv
    else:
        data = data.astype(np.float32)

    if data.ndim > 1:
        data = data.mean(axis=1)

    if target_fs is not None and target_fs != rate:
        n_samples = round(len(data) * float(target_fs) / rate)
        data = signal.resample(data, n_samples)
        rate = target_fs

    return rate, data
