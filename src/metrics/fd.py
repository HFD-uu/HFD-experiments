from __future__ import annotations

import numpy as np
import torch


def calculate_fd(
    pred_features: np.ndarray,
    target_features: np.ndarray,
    device: str = "cuda",
    eps: float = 1e-6,
) -> float:
    pred_t = torch.as_tensor(pred_features, device=device, dtype=torch.float64)
    target_t = torch.as_tensor(target_features, device=device, dtype=torch.float64)
    n = pred_t.shape[0]

    pred_mean = pred_t.mean(0)
    target_mean = target_t.mean(0)
    mean_term = ((pred_mean - target_mean) ** 2).sum()

    eye = torch.eye(pred_t.shape[1], device=device, dtype=torch.float64) * eps
    pred_cov = (pred_t - pred_mean).T @ (pred_t - pred_mean) / max(n - 1, 1) + eye
    target_cov = (target_t - target_mean).T @ (target_t - target_mean) / max(n - 1, 1) + eye

    eigvals = torch.linalg.eigvals(pred_cov @ target_cov).real.clamp(min=0)
    trace_sqrt = torch.sqrt(eigvals).sum()
    return float(mean_term + pred_cov.trace() + target_cov.trace() - 2 * trace_sqrt)
