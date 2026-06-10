from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from hwd.scores import HWDScore
from tools.pairing import ImagePair


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class _PathDataset(Dataset):
    """Minimal dataset wrapping image paths for HWDScore.digest()."""

    def __init__(self, paths: list[str]) -> None:
        super().__init__()
        self.imgs = [Path(p) for p in paths]
        self.authors = list(range(len(paths)))
        self.labels = [None] * len(paths)
        self.transform = None
        self.preprocess = None

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, index: int):
        img = Image.open(self.imgs[index]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.authors[index], self.labels[index]


def _get_features(scorer: HWDScore, paths: list[str]) -> np.ndarray:
    processed = scorer.digest(_PathDataset(paths))
    return processed.features.numpy()


def extract_hwd_features(
    pairs: list[ImagePair],
    device: str = "auto",
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    dev = _resolve_device(device)
    scorer = HWDScore(height=32)
    scorer.backbone.model.to(dev)

    pred_features = _get_features(scorer, [p.pred_path for p in pairs])
    target_features = _get_features(scorer, [p.target_path for p in pairs])

    return pred_features, target_features
