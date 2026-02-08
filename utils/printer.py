import json
from typing import Dict, Any


def pretty_print_analysis(result: Dict[str, Any]):
    """
    Nicely formatted console output of bowel sound analysis.
    """
    print("=" * 60)
    print(f" File: {result['file']}")
    print(f" Duration: {result['duration_s']:.2f} s")
    print(f" Events Detected: {result['events_detected']}")
    print(
        f" Event Rate (per min): {result.get('event_rate_per_min', 'N/A'):.2f}"
        if result.get("event_rate_per_min")
        else " Event Rate (per min): N/A"
    )
    print("=" * 60)

    # --- Event Metrics ---
    print("\n[Event Metrics]")
    metrics = result.get("event_metrics", {})
    for k, v in metrics.items():
        if v is not None:
            print(f"  {k:25s} : {v:.2f}")

    # --- Signal Quality ---
    print("\n[Signal Quality]")
    print(
        f"  SNR (dB)                  : {result.get('SNR_dB', 'N/A'):.2f}"
        if result.get("SNR_dB")
        else "  SNR (dB)                  : N/A"
    )

    energy = result.get("energy", {})
    for k, v in energy.items():
        print(f"  {k:25s} : {v:.2f}")

    band = result.get("150_1000Hz_band", {})
    if band:
        print(f"  Band Energy ({band['band_hz']} Hz): {band['band_energy_pct']:.2f}%")

    print("=" * 60)


def export_json(result: Dict[str, Any], path: str):
    """
    Save the analysis result to JSON file.
    """
    safe_result = {k: v for k, v in result.items() if k != "_data"}
    with open(path, "w") as f:
        json.dump(safe_result, f, indent=4)
    print(f"[INFO] Exported results to {path}")
