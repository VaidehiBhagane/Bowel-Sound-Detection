import numpy as np
import scipy.signal as signal
from typing import Dict, Any


def detect_bowel_events(env: np.ndarray, fs: int,
                        min_interval_s: float = 0.1,
                        prominence_factor: float = 0.5):
    min_distance = int(min_interval_s * fs)

    height = np.percentile(env, 60)

    peaks, props = signal.find_peaks(
        env,
        distance=min_distance,
        height=height,
        prominence=prominence_factor * np.std(env)
    )
    return peaks, props


def compute_event_intervals(events: np.ndarray, fs: int) -> np.ndarray:
    if len(events) < 2:
        return np.array([])
    return np.diff(events) / fs


def compute_event_metrics(intervals_s: np.ndarray) -> Dict[str, Any]:
    out = {}
    if intervals_s.size == 0:
        return out

    out["mean_interval_s"] = float(np.mean(intervals_s))
    out["std_interval_s"] = float(np.std(intervals_s))
    out["rate_per_min"] = float(60.0 / np.mean(intervals_s))

    return out


def estimate_snr(signal_data: np.ndarray, events: np.ndarray, fs: int, window_ms: int = 100):
    w = max(1, int(fs * window_ms / 1000.0))
    sig_powers = []
    mask = np.ones_like(signal_data, dtype=bool)

    for e in events:
        start = max(0, e - w)
        end = min(len(signal_data), e + w)
        mask[start:end] = False
        sig_powers.append(np.mean(signal_data[start:end] ** 2))

    if not sig_powers:
        return None

    noise_power = np.mean(signal_data[mask] ** 2) if np.any(mask) else 1e-12
    signal_power = np.mean(sig_powers)

    return float(10.0 * np.log10((signal_power + 1e-12) / (noise_power + 1e-12)))


def energy_distribution(signal_data: np.ndarray, fs: int, cutoff_hz: float = 300.0):
    f, Pxx = signal.welch(signal_data, fs=fs, nperseg=min(4096, len(signal_data)))
    total_energy = np.trapz(Pxx, f)

    below_ix = f <= cutoff_hz
    energy_below = np.trapz(Pxx[below_ix], f[below_ix])

    pct_below = float(100.0 * energy_below / (total_energy + 1e-12))
    centroid = float(np.sum(f * Pxx) / (np.sum(Pxx) + 1e-12))

    return {
        f"pct_energy_below_{int(cutoff_hz)}Hz": pct_below,
        "spectral_centroid_hz": centroid
    }


def frequency_band_energy(signal_data: np.ndarray, fs: int, band=(150, 1000)):
    f, Pxx = signal.welch(signal_data, fs=fs, nperseg=min(4096, len(signal_data)))
    band_ix = (f >= band[0]) & (f <= band[1])

    band_energy = np.trapz(Pxx[band_ix], f[band_ix]) if np.any(band_ix) else 0.0
    total_energy = np.trapz(Pxx, f)

    return {
        "band_hz": band,
        "band_energy_pct": float(100.0 * band_energy / (total_energy + 1e-12))
    }
