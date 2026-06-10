import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import tempfile
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
from PIL import Image

from features.attentionHTR import (
    ATTENTIONHTR_MODEL_PATHS,
    extract_attentionhtr_features,
)
from features.dinov3 import extract_dinov3_features
from features.hwd_model import extract_hwd_features
from features.inceptionv3 import extract_inceptionv3_features
from features.trocr import extract_trocr_features
from metrics.ed import calculate_ed
from metrics.fd import calculate_fd
from metrics.fd_inf import calculate_fd_inf
from metrics.psnr import calculate_dataset_psnr
from metrics.ssim import calculate_dataset_ssim
from pooling.cls import cls_pooling
from pooling.max import max_pooling
from pooling.mean import mean_pooling
from tools.pairing import pair_from_h5


# Data types
@dataclass
class RunResult:
    level: str
    backend: str
    pooling: str
    metrics: Dict[str, float] = field(default_factory=dict)


# Output
def write_json(results: Sequence[RunResult], output_path: str) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "level": r.level,
            "backend": r.backend,
            "pooling": r.pooling,
            "metrics": r.metrics,
        }
        for r in results
    ]
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# Backends & poolings
POOLINGS = {
    "mean": mean_pooling,
    "max": max_pooling,
    "cls": cls_pooling,
}

ATTNHTR_POOLINGS = ["mean", "max"]
TRANSFORMER_POOLINGS = ["mean", "max", "cls"]

POOLINGS_NO_CLS = {
    "mean": partial(mean_pooling, skip_cls=False),
    "max": partial(max_pooling, skip_cls=False),
}

# poolings=None means the backend already emits flat (B, D) vectors.
BACKENDS = {
    "inceptionv3": (extract_inceptionv3_features, None),
    "hwd": (extract_hwd_features, None),
    "attnHTR-general": (
        partial(
            extract_attentionhtr_features,
            model_path=ATTENTIONHTR_MODEL_PATHS["attnHTR-general"],
        ),
        ATTNHTR_POOLINGS,
    ),
    "attnHTR-general-sensitive": (
        partial(
            extract_attentionhtr_features,
            model_path=ATTENTIONHTR_MODEL_PATHS["attnHTR-general-sensitive"],
        ),
        ATTNHTR_POOLINGS,
    ),
    "attnHTR-iam": (
        partial(
            extract_attentionhtr_features,
            model_path=ATTENTIONHTR_MODEL_PATHS["attnHTR-iam"],
        ),
        ATTNHTR_POOLINGS,
    ),
    "attnHTR-iam-sensitive": (
        partial(
            extract_attentionhtr_features,
            model_path=ATTENTIONHTR_MODEL_PATHS["attnHTR-iam-sensitive"],
        ),
        ATTNHTR_POOLINGS,
    ),
    "attnHTR-imgur5k": (
        partial(
            extract_attentionhtr_features,
            model_path=ATTENTIONHTR_MODEL_PATHS["attnHTR-imgur5k"],
        ),
        ATTNHTR_POOLINGS,
    ),
    "attnHTR-imgur5k-sensitive": (
        partial(
            extract_attentionhtr_features,
            model_path=ATTENTIONHTR_MODEL_PATHS["attnHTR-imgur5k-sensitive"],
        ),
        ATTNHTR_POOLINGS,
    ),
    "dinov3": (extract_dinov3_features, TRANSFORMER_POOLINGS),
    "trocr-base": (
        partial(extract_trocr_features, model_name="microsoft/trocr-base-handwritten"),
        TRANSFORMER_POOLINGS,
    ),
    "trocr-large": (
        partial(extract_trocr_features, model_name="microsoft/trocr-large-handwritten"),
        TRANSFORMER_POOLINGS,
    ),
    "trocr-riksarkivet": (
        partial(
            extract_trocr_features,
            model_name="Riksarkivet/trocr-base-handwritten-hist-swe-2",
        ),
        TRANSFORMER_POOLINGS,
    ),
}


# Eval logic
def flat_metrics(pred, target, fd_inf_points, device):
    return {
        "fd": calculate_fd(pred, target, device=device),
        "ed": calculate_ed(pred, target, device=device),
        "fd_inf": calculate_fd_inf(pred, target, n_points=fd_inf_points, device=device)[0],
    }


def run_eval(args, backends, level_pairs):
    results = []

    if "pixel" in backends:
        print("\npixel")
        for lvl, pairs in level_pairs.items():
            pred_imgs   = [Image.open(p.pred_path).convert("RGB")   for p in pairs]
            target_imgs = [Image.open(p.target_path).convert("RGB") for p in pairs]
            m = {"ssim": calculate_dataset_ssim(pred_imgs, target_imgs),
                 "psnr": calculate_dataset_psnr(pred_imgs, target_imgs)}
            results.append(RunResult(level=lvl, backend="pixel", pooling="none", metrics=m))
            print(f"  {lvl}: ssim={m['ssim']:.4f}  psnr={m['psnr']:.2f} dB")

    for name, (extract_fn, pooling_keys) in BACKENDS.items():
        if name not in backends:
            continue

        print(f"\n{name}")
        t0 = time.perf_counter()
        is_attnhtr = name.startswith("attnHTR")
        if pooling_keys is None:
            backend_poolings = None
        elif is_attnhtr:
            backend_poolings = {k: POOLINGS_NO_CLS[k] for k in pooling_keys}
        else:
            backend_poolings = {k: POOLINGS[k] for k in pooling_keys}

        for lvl, pairs in level_pairs.items():
            try:
                pf, tf = extract_fn(pairs, device=args.device, batch_size=args.batch_size)
            except Exception as exc:
                print(f"  {lvl} error: {exc}")
                continue
            print(f"  {lvl}")

            if backend_poolings is not None and pf.ndim == 3:
                for pool_name, pool_fn in backend_poolings.items():
                    m = flat_metrics(pool_fn(pf), pool_fn(tf), args.fd_inf_points, device=args.device)
                    results.append(RunResult(level=lvl, backend=name, pooling=pool_name, metrics=m))
                    print(f"    {pool_name}: fd={m['fd']:.4f}  ed={m['ed']:.4f}  fd_inf={m['fd_inf']:.4f}")
            else:
                if name == "hwd":
                    m = {"ed": calculate_ed(pf, tf, device=args.device)}
                    print(f"    ed={m['ed']:.4f}")
                else:
                    m = flat_metrics(pf, tf, args.fd_inf_points, device=args.device)
                    print(f"    fd={m['fd']:.4f}  ed={m['ed']:.4f}  fd_inf={m['fd_inf']:.4f}")
                results.append(RunResult(level=lvl, backend=name, pooling="flat", metrics=m))

        print(f"  done in {time.perf_counter() - t0:.1f}s")

    return results


def main():
    all_backends = list(BACKENDS) + ["pixel"]

    parser = argparse.ArgumentParser(prog="eval.py")
    parser.add_argument(
        "--backends", nargs="+", default=all_backends, choices=all_backends
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--output-json", default="output/results.json")
    parser.add_argument("--fd-inf-points", type=int, default=4)
    parser.add_argument("--h5", required=True, metavar="PATH")
    args = parser.parse_args()

    print(
        f"device={args.device}  batch_size={args.batch_size}  max_images={args.max_images}"
    )
    print(f"backends={args.backends}")
    print(f"output={args.output_json}")

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmpdir:
        print(f"loading h5: {args.h5}")
        level_pairs = pair_from_h5(args.h5, Path(tmpdir), args.max_images)
        for lvl, pairs in level_pairs.items():
            print(f"  {lvl}: {len(pairs)} pairs")
        results = run_eval(args, set(args.backends), level_pairs)

    mins, secs = divmod(time.perf_counter() - t0, 60)
    print(f"\ndone in {int(mins)}m {secs:.1f}s  ({len(results)} results)")
    write_json(results, args.output_json)


if __name__ == "__main__":
    main()
