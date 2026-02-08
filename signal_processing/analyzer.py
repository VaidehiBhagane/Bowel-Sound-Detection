import numpy as np
from typing import Dict, Any
from .loader import load_wav
from .preprocessing import bandpass_filter, envelope
from .features import (
    detect_bowel_events,
    compute_event_intervals,
    compute_event_metrics,
    estimate_snr,
    energy_distribution,
    frequency_band_energy
)
from .visualizer import plot_results


class BowelSoundAnalyzer:
    def __init__(self, wav_path: str, resample_fs: int = 4000):
        self.wav_path = wav_path
        self.resample_fs = resample_fs
        self._last_results = None

    def analyze(self) -> Dict[str, Any]:
        fs, raw = load_wav(self.wav_path, target_fs=self.resample_fs)
        raw = raw - np.mean(raw)

        # Bowel sounds mostly 100–1000 Hz
        filtered = bandpass_filter(raw, fs, lowcut=100.0, highcut=1000.0, order=4)

        env = envelope(filtered, fs, win_ms=50.0)

        events, _ = detect_bowel_events(env, fs)
        intervals_s = compute_event_intervals(events, fs)

        metrics = compute_event_metrics(intervals_s)
        snr_db = estimate_snr(filtered, events, fs)
        energy = energy_distribution(filtered, fs)
        band = frequency_band_energy(filtered, fs, band=(150, 1000))

        results = {
            "file": self.wav_path,
            "fs": fs,
            "duration_s": len(raw) / fs,
            "events_detected": len(events),
            "event_rate_per_min": metrics.get("rate_per_min"),
            "event_metrics": metrics,
            "SNR_dB": snr_db,
            "energy": energy,
            "150_1000Hz_band": band,
            "_data": {
                "time": np.arange(len(raw)) / fs,
                "raw": raw,
                "filtered": filtered,
                "env": env,
                "events": events,
                "intervals_s": intervals_s
            }
        }

        self._last_results = results
        return results

    def plot_all(self):
        if self._last_results is None:
            raise RuntimeError("Run analyze() first.")

        data = self._last_results["_data"]
        plot_results(
            time=data["time"],
            raw=data["raw"],
            filtered=data["filtered"],
            env=data["env"],
            fs=self._last_results["fs"],
            peaks=data["events"],
            intervals_s=data["intervals_s"]
        )
