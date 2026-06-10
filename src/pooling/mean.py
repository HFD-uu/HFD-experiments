from __future__ import annotations
import numpy as np


def mean_pooling(features: np.ndarray, skip_cls: bool = True) -> np.ndarray:
    return features[:, 1:, :].mean(axis=1) if skip_cls else features.mean(axis=1)
