from __future__ import annotations

import numpy as np

from metrics.fd import calculate_fd


def calculate_fd_inf(
    pred_features: np.ndarray,
    target_features: np.ndarray,
    n_points: int = 4,
    device: str = "cuda",
) -> tuple[float, dict[str, list[float]]]:
    max_n = min(len(pred_features), len(target_features))
    if max_n < 4:
        raise ValueError("Need at least 4 paired samples for stable FD∞ estimation.")

    sizes = sorted(set(max(2, max_n // (2 ** k)) for k in range(n_points)))
    fd_values = [calculate_fd(pred_features[:n], target_features[:n], device=device) for n in sizes]
    inv_n = [1.0 / n for n in sizes]

    slope, intercept = np.polyfit(inv_n, fd_values, 1)
    return float(intercept), {
        "sizes": [float(s) for s in sizes],
        "inv_n": inv_n,
        "fd_values": fd_values,
        "slope": [float(slope)],
        "intercept": [float(intercept)],
    }
