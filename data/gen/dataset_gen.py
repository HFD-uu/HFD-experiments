import argparse
import io
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

TYPES = ["erosion", "dilation", "blur", "noise", "rotation", "overtext"]
LEVELS = list(range(1, 11))  # [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]

DEFAULT_INPUT = "/proj/berzelius-vll/shared/mFID/data/synthetic_SaintGall_undertext"
DEFAULT_OUTPUT = "/proj/berzelius-vll/shared/mFID/data/degraded_SaintGall"


def load_image(img_path):
    with Image.open(img_path) as img:
        return img.convert("RGB").copy()


def encode_png(img):
    # Force a numpy round-trip to ensure PIL has a concrete pixel buffer before saving.
    # Some source images have format quirks that cause img.save() to write 0 bytes otherwise.
    img = Image.fromarray(np.array(img))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8).copy()
    if len(data) < 8 or data[:4].tobytes() != b'\x89PNG':
        raise RuntimeError(f"encode_png produced invalid PNG ({len(data)} bytes)")
    return data


def degrade_ink(
    image, erosion=0.0, dilation=0.0, blur=0.0, noise=0.0, rotation=0.0, seed=42
):
    rng = np.random.default_rng(seed)
    img = np.array(image)

    if erosion > 0:
        # k_float: 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0 for levels 1-10
        k_float = 1.0 + erosion * 5.0
        k0 = int(k_float)
        t  = k_float - k0
        lo = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k0, k0)))
        if t < 1e-9:
            img = lo
        else:
            hi  = cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k0 + 1, k0 + 1)))
            img = np.clip((1 - t) * lo.astype(np.float32) + t * hi.astype(np.float32), 0, 255).astype(np.uint8)

    if dilation > 0:
        k_float = 1.0 + dilation * 5.0
        k0 = int(k_float)
        t  = k_float - k0
        lo = cv2.erode(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k0, k0)))
        if t < 1e-9:
            img = lo
        else:
            hi  = cv2.erode(img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k0 + 1, k0 + 1)))
            img = np.clip((1 - t) * lo.astype(np.float32) + t * hi.astype(np.float32), 0, 255).astype(np.uint8)

    if blur > 0:
        k = int(blur * 10) * 2 + 1
        img = cv2.GaussianBlur(img, (k, k), sigmaX=blur * 5)

    if noise > 0:
        sigma = noise * 250
        gauss = rng.normal(0, sigma, img.shape[:2]).astype(np.int16)
        gauss_3ch = np.stack([gauss, gauss, gauss], axis=2)
        img = np.clip(img.astype(np.int16) + gauss_3ch, 0, 255).astype(np.uint8)

    if rotation != 0.0:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rotation * 45, 1.0)
        img = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    return Image.fromarray(img)


def _find_fonts():
    cache_root = Path(__file__).resolve().parent / ".font_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    repo_root = cache_root / "Windows-10-Fonts-Default"
    if not repo_root.exists():
        zip_url = "https://github.com/taveevut/Windows-10-Fonts-Default/archive/refs/heads/master.zip"
        zip_path = cache_root / "Windows-10-Fonts-Default.zip"

        urlretrieve(zip_url, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(cache_root)

        extracted = cache_root / "Windows-10-Fonts-Default-master"
        if extracted.exists():
            extracted.rename(repo_root)

        if not repo_root.exists():
            raise RuntimeError("Failed to download and extract Windows-10-Fonts-Default")

    candidates = sorted(
        [p for p in repo_root.rglob("*") if p.suffix.lower() in {".ttf", ".otf"}]
    )

    excluded_tokens = (
        "emoji",
        "symbol",
        "symbols",
        "ding",
        "wingdings",
        "webdings",
        "marlett",
        "seguisym",
        "segoeuiemoji",
        "segoeuisymbol",
    )

    filtered = [
        str(p)
        for p in candidates
        if all(token not in p.stem.lower() for token in excluded_tokens)
    ]

    keep = {Path(p).resolve() for p in filtered}
    for p in repo_root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc", ".fon"}:
            if p.resolve() not in keep:
                p.unlink()

    if not filtered:
        raise RuntimeError("No usable .ttf/.otf fonts found in Windows-10-Fonts-Default")

    return sorted(filtered)


_FONT_CACHE = None


def degrade_overtext(image, opacity, seed=42):
    global _FONT_CACHE
    rng = np.random.default_rng(seed)

    if _FONT_CACHE is None:
        _FONT_CACHE = _find_fonts()

    w, h = image.size
    font_size = int(rng.integers(30, 45))

    if _FONT_CACHE:
        font_path = _FONT_CACHE[int(rng.integers(0, len(_FONT_CACHE)))]
        try:
            font = ImageFont.truetype(font_path, font_size)
        except Exception:
            print(f"WARNING: could not load font {font_path}, falling back to default")
            font = ImageFont.load_default()
    else:
        print("WARNING: no TTF fonts found, falling back to PIL default (install matplotlib for better fonts)")
        font = ImageFont.load_default()

    gray_val = int(rng.integers(0, 51))
    alpha = int(round(opacity * 255))

    chars = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    random_string = "".join(chars[i] for i in rng.integers(0, len(chars), 7))
    rot = float(rng.uniform(-20, 20))

    top_img = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    draw = ImageDraw.Draw(top_img)
    bbox = draw.textbbox((0, 0), random_string, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x, y = (w - tw) // 2, (h - th) // 2
    draw.text((x, y), random_string, font=font, fill=(gray_val, gray_val, gray_val, alpha))

    top_rotated = top_img.rotate(rot, resample=Image.BICUBIC, fillcolor=(255, 255, 255, 0))
    base = image.convert("RGBA")
    base.paste(top_rotated, (0, 0), top_rotated)
    return base.convert("RGB")


def write_level(h5_group, image_paths, degradation_type, level):
    for i, img_path in enumerate(image_paths):
        img = load_image(img_path)

        if level == 0:
            degraded = img
        elif degradation_type == "overtext":
            degraded = degrade_overtext(
                img,
                opacity=level / 10.0,
                seed=42 + i,
            )
        else:
            kwargs = {
                "erosion": 0.0,
                "dilation": 0.0,
                "blur": 0.0,
                "noise": 0.0,
                "rotation": 0.0,
            }
            kwargs[degradation_type] = level / 10.0
            degraded = degrade_ink(img, **kwargs)

        h5_group.create_dataset(img_path.stem, data=encode_png(degraded))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", required=True, choices=TYPES)
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    image_paths = sorted(Path(args.input).glob("*.png"))
    print(f"Found {len(image_paths)} images in {args.input}")

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out_dir / f"{args.type}.h5"

    with h5py.File(h5_path, "w") as f:
        print("level 0 (ground truth)")
        write_level(f.create_group("level_0"), image_paths, args.type, level=0)

        for level in LEVELS:
            print(f"level {level}")
            write_level(
                f.create_group(f"level_{level}"), image_paths, args.type, level=level
            )

    print(f"Saved -> {h5_path}")


if __name__ == "__main__":
    main()
