from __future__ import annotations
import numpy as np


def cls_pooling(features: np.ndarray) -> np.ndarray:
    return features[:, 0, :]
