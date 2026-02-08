import numpy as np
import scipy.signal as signal


def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype="band")
    return b, a


def bandpass_filter(x: np.ndarray, fs: int, lowcut=100.0, highcut=1000.0, order=4):
    b, a = butter_bandpass(lowcut, highcut, fs, order)
    return signal.filtfilt(b, a, x)


def envelope(x: np.ndarray, fs: int, win_ms: float = 50.0):
    win = int(fs * win_ms / 1000.0)
    win = max(1, win)
    sq = x ** 2
    kernel = np.ones(win) / win
    env = np.sqrt(np.convolve(sq, kernel, mode="same"))
    return env
