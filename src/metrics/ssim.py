import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

def calculate_pair_ssim(pred: Image.Image, target: Image.Image) -> float:
    assert pred.size == target.size, \
        f"Predicted and target images have different sizes: pred={pred.size}, target={target.size}"

    pred_arr   = np.array(pred.convert("L"))
    target_arr = np.array(target.convert("L"))
    return float(ssim(pred_arr, target_arr, data_range=255))

def calculate_dataset_ssim(preds: list[Image.Image], targets: list[Image.Image]) -> float:
    scores = [calculate_pair_ssim(p, t) for p, t in zip(preds, targets)]
    return float(np.mean(scores))
