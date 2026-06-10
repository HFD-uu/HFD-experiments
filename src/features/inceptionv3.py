from __future__ import annotations

import numpy as np
import torch
from tools.pairing import ImagePair
from PIL import Image
from torchvision import models, transforms


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _extract_from_paths(
    paths: list[str],
    model: torch.nn.Module,
    preprocess: transforms.Compose,
    device: str,
    batch_size: int,
    desc: str = "inceptionv3",
) -> np.ndarray:
    features = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start : start + batch_size]
            tensors = []
            for path in batch_paths:
                with Image.open(path) as img:
                    tensors.append(preprocess(img.convert("RGB")))
            batch = torch.stack(tensors).to(device)
            output = model(batch)
            features.append(output.cpu().numpy())
    return np.concatenate(features, axis=0)


def extract_inceptionv3_features(
    pairs: list[ImagePair],
    device: str = "auto",
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract InceptionV3 features for every pair.

    The final fully-connected layer is replaced with an identity so the
    model outputs raw 2048-D pool5 activations.

    Returns:
        (pred_features, target_features) — both shaped (B, 2048).
    """
    runtime_device = _resolve_device(device)

    model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.to(runtime_device)
    model.eval()

    preprocess = transforms.Compose(
        [
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    pred_paths   = [pair.pred_path   for pair in pairs]
    target_paths = [pair.target_path for pair in pairs]

    pred_features = _extract_from_paths(
        pred_paths, model, preprocess, runtime_device, batch_size,
        desc="inceptionv3 pred",
    )
    target_features = _extract_from_paths(
        target_paths, model, preprocess, runtime_device, batch_size,
        desc="inceptionv3 target",
    )
    return pred_features, target_features
