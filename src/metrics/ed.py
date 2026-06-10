from __future__ import annotations

import numpy as np
import torch


def calculate_ed(
    pred_features: np.ndarray,
    target_features: np.ndarray,
    device: str = "cuda",
) -> float:
    pred_t = torch.as_tensor(pred_features, device=device, dtype=torch.float64)
    target_t = torch.as_tensor(target_features, device=device, dtype=torch.float64)
    return float((pred_t.mean(0) - target_t.mean(0)).norm())
