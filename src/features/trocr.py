from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from tools.pairing import ImagePair


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _load_encoder(model_name: str, device: str):
    processor = TrOCRProcessor.from_pretrained(model_name)
    model     = VisionEncoderDecoderModel.from_pretrained(model_name)
    encoder   = model.encoder.to(device).eval()
    del model
    return processor, encoder


def _encode(paths: list[str], processor, encoder, device: str, batch_size: int) -> np.ndarray:
    batches = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            pv   = processor(images=imgs, return_tensors="pt").pixel_values.to(device)
            batches.append(encoder(pixel_values=pv).last_hidden_state.cpu().numpy())
    return np.concatenate(batches, axis=0)


def extract_trocr_features(
    pairs: list[ImagePair],
    device: str = "auto",
    batch_size: int = 16,
    model_name: str = "microsoft/trocr-base-handwritten",
) -> tuple[np.ndarray, np.ndarray]:
    dev = _resolve_device(device)
    processor, encoder = _load_encoder(model_name, dev)
    pred   = _encode([p.pred_path   for p in pairs], processor, encoder, dev, batch_size)
    target = _encode([p.target_path for p in pairs], processor, encoder, dev, batch_size)
    return pred, target
