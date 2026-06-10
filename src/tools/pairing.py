from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py


@dataclass(frozen=True)
class ImagePair:
    pred_path: str
    target_path: str


def pair_from_h5(h5_path: str, tmpdir: Path, max_images: int | None = None) -> dict[str, list[ImagePair]]:
    level_pairs: dict[str, list[ImagePair]] = {}
    with h5py.File(h5_path, "r") as f:
        levels = sorted(f.keys(), key=lambda k: int(k.split("_")[1]))
        gt_level, degraded_levels = levels[0], levels[1:]

        gt_dir = tmpdir / gt_level
        gt_dir.mkdir(parents=True, exist_ok=True)
        for key in f[gt_level].keys():
            (gt_dir / f"{key}.png").write_bytes(bytes(f[gt_level][key][()]))

        for lvl in degraded_levels:
            lvl_dir = tmpdir / lvl
            lvl_dir.mkdir(parents=True, exist_ok=True)
            for key in f[lvl].keys():
                (lvl_dir / f"{key}.png").write_bytes(bytes(f[lvl][key][()]))
            level_pairs[lvl] = pair_by_filename(str(lvl_dir), str(gt_dir), max_images)

    return level_pairs


def pair_by_filename(pred_dir: str, target_dir: str, max_images: int | None = None) -> list[ImagePair]:
    pred_map = {p.name: p for p in Path(pred_dir).glob("*.png")}
    target_map = {p.name: p for p in Path(target_dir).glob("*.png")}

    common = sorted(set(pred_map).intersection(target_map))
    if not common:
        raise ValueError("No shared filenames found between pred_dir and target_dir.")

    if max_images is not None and max_images > 0:
        common = common[:max_images]

    return [ImagePair(pred_path=str(pred_map[name]), target_path=str(target_map[name])) for name in common]
