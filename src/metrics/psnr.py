import numpy as np
from PIL import Image

def calculate_pair_psnr(pred: Image.Image, target: Image.Image) -> float:
    assert pred.size == target.size, \
        f"Predicted and target images have different sizes: pred={pred.size}, target={target.size}"

    pred_arr   = np.array(pred.convert("L"), dtype=np.float64)
    target_arr = np.array(target.convert("L"), dtype=np.float64)
    mse = np.mean((pred_arr - target_arr) ** 2)
    if mse == 0:
        return 100.0 # convention for perfect match
    return float(10 * np.log10((255.0 ** 2) / mse))

def calculate_dataset_psnr(preds: list[Image.Image], targets: list[Image.Image]) -> float:
    scores = [calculate_pair_psnr(p, t) for p, t in zip(preds, targets)]
    return float(np.mean(scores))
