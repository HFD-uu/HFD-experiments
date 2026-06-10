from __future__ import annotations
import numpy as np


def max_pooling(features: np.ndarray, skip_cls: bool = True) -> np.ndarray:
    return features[:, 1:, :].max(axis=1) if skip_cls else features.max(axis=1)
