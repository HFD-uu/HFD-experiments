from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from tools.pairing import ImagePair

MODEL_NAME = "facebook/dinov3-vitl16-pretrain-lvd1689m"


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _extract_from_paths(
    paths: list[str],
    processor: AutoImageProcessor,
    model: torch.nn.Module,
    device: str,
    batch_size: int,
) -> np.ndarray:
    all_features: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            images = [Image.open(p).convert("RGB") for p in paths[start : start + batch_size]]
            inputs = {k: v.to(device) for k, v in processor(images=images, return_tensors="pt").items()}
            seq = model(**inputs).last_hidden_state  # (B, N, D)
            seq = torch.cat([seq[:, :1], seq[:, 5:]], dim=1)  # drop 4 register tokens after CLS
            all_features.append(seq.cpu().numpy())
    return np.concatenate(all_features, axis=0)


def extract_dinov3_features(
    pairs: list[ImagePair],
    device: str = "auto",
    batch_size: int = 16,
    model_name: str = MODEL_NAME,
) -> tuple[np.ndarray, np.ndarray]:
    runtime_device = _resolve_device(device)
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(runtime_device).eval()

    pred_paths   = [p.pred_path   for p in pairs]
    target_paths = [p.target_path for p in pairs]

    return (
        _extract_from_paths(pred_paths,   processor, model, runtime_device, batch_size),
        _extract_from_paths(target_paths, processor, model, runtime_device, batch_size),
    )
