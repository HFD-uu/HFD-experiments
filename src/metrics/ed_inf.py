from __future__ import annotations

import numpy as np

from metrics.ed import calculate_ed


def calculate_ed_inf(
    pred_features: np.ndarray,
    target_features: np.ndarray,
    n_points: int = 4,
    device: str = "cuda",
) -> tuple[float, dict[str, list[float]]]:
    max_n = min(len(pred_features), len(target_features))
    if max_n < 4:
        raise ValueError("Need at least 4 paired samples for stable ED∞ estimation.")

    sizes = sorted(set(max(2, max_n // (2 ** k)) for k in range(n_points)))
    ed_values = [calculate_ed(pred_features[:n], target_features[:n], device=device) for n in sizes]
    inv_n = [1.0 / n for n in sizes]

    slope, intercept = np.polyfit(inv_n, ed_values, 1)
    return float(intercept), {
        "sizes": [float(s) for s in sizes],
        "inv_n": [float(v) for v in inv_n],
        "ed_values": [float(v) for v in ed_values],
        "slope": [float(slope)],
        "intercept": [float(intercept)],
    }
