"""Export pre-labeled keyframe packs (PNG + JSON) and reload manual company annotations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_WB_SRC = Path(__file__).resolve().parents[1]
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.paths import WORKBENCH_ROOT, ensure_thermal_kit_on_path, get_research_root

ensure_thermal_kit_on_path()

from ml_train.real_pseudo_labels import extract_real_scene_samples, is_holdout_dataset
from thermal_kit.protocol import HEIGHT, WIDTH

LABEL_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (20, 24, 34),    # background
    1: (45, 145, 225),  # bed / mattress / warmth
    2: (245, 120, 48),  # human body / limbs
}


def _render_thermal_gray(raw_temp_c: np.ndarray) -> tuple[np.ndarray, float, float]:
    t = raw_temp_c.astype(np.float32)
    lo = float(np.percentile(t, 2))
    hi = max(lo + 4.0, float(np.percentile(t, 99)))
    norm = np.clip((t - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).round().astype(np.uint8), lo, hi


def _render_overlay_preview(raw_u8: np.ndarray, sem_mask: np.ndarray) -> np.ndarray:
    rgb = np.stack([raw_u8, raw_u8, raw_u8], axis=-1).astype(np.float32)
    for cls_id, color in LABEL_PALETTE.items():
        if cls_id == 0:
            continue
        sel = sem_mask == cls_id
        if np.any(sel):
            col = np.array(color, dtype=np.float32)
            rgb[sel] = 0.55 * rgb[sel] + 0.45 * col
    return np.clip(rgb, 0.0, 255.0).astype(np.uint8)


def save_annotation_sample(
    sample_dir: Path,
    raw_temp_c: np.ndarray,
    sem_mask: np.ndarray,
    meta: dict[str, Any],
    features_6ch: np.ndarray | None = None,
) -> Path:
    """Save raw_vis.png, mask.png (uint8 labels 0/1/2), overlay_preview.png, optional features.npz, and meta.json."""
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    raw_u8, lo_c, hi_c = _render_thermal_gray(raw_temp_c)
    mask_u8 = np.where((sem_mask == 1) | (sem_mask == 2), sem_mask, 0).astype(np.uint8)
    overlay_rgb = _render_overlay_preview(raw_u8, mask_u8)

    Image.fromarray(raw_u8, mode="L").save(sample_dir / "raw_vis.png")
    Image.fromarray(mask_u8, mode="L").save(sample_dir / "mask.png")
    Image.fromarray(overlay_rgb, mode="RGB").save(sample_dir / "overlay_preview.png")

    if features_6ch is not None:
        arr6 = np.asarray(features_6ch, dtype=np.float32)
        if arr6.shape == (6, HEIGHT, WIDTH):
            np.savez_compressed(
                sample_dir / "features.npz",
                x=arr6,
                temp_c=np.asarray(raw_temp_c, dtype=np.float16).reshape(HEIGHT, WIDTH),
            )

    meta_out = dict(meta)
    meta_out.setdefault("width", WIDTH)
    meta_out.setdefault("height", HEIGHT)
    meta_out["lo_c"] = round(lo_c, 3)
    meta_out["hi_c"] = round(hi_c, 3)
    meta_out.setdefault("labels", {"0": "background", "1": "bed", "2": "person"})
    (sample_dir / "meta.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return sample_dir


def export_prelabel_pack(
    samples_root: Path,
    out_dir: Path,
    *,
    max_frames: int = 100,
) -> list[Path]:
    """Export teacher-prelabeled real frames (excluding holdout 135208) for quick manual polish."""
    train_s, val_s = extract_real_scene_samples(
        samples_root,
        max_per_dataset=max(10, max_frames),
        stride=6,
    )
    combined = (train_s + val_s)[:max_frames]
    out_paths: list[Path] = []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for s in combined:
        ds_name = str(s["dataset_name"])
        if is_holdout_dataset(ds_name):
            continue
        fidx = int(s["frame_idx"])
        sdir = out_dir / f"{ds_name}_{fidx:05d}"
        meta = {
            "dataset_name": ds_name,
            "mount_mode": str(s["mount_mode"]),
            "frame_idx": fidx,
        }
        save_annotation_sample(
            sdir,
            s["raw_temp_c"],
            s["sem_mask"],
            meta,
            features_6ch=s.get("x"),
        )
        out_paths.append(sdir)
    return out_paths


def load_manual_annotations(root: Path, *, require_verified: bool = False) -> list[dict[str, Any]]:
    """Load scene annotations recursively (with optional 6-ch features.npz and keypoints)."""
    root = Path(root)
    if not root.is_dir():
        return []
    loaded: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for meta_path in sorted(root.rglob("meta.json")):
        sub = meta_path.parent.resolve()
        if sub in seen:
            continue
        if "actions" in sub.parts:
            continue
        mask_path = sub / "mask.png"
        if not mask_path.is_file():
            continue
        seen.add(sub)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if require_verified and meta.get("verified") is not True:
            continue
        ds_name = str(meta.get("dataset") or meta.get("dataset_name") or sub.parent.name)
        if is_holdout_dataset(ds_name):
            raise ValueError(f"Holdout dataset annotation forbidden: {ds_name}")

        mask_arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        if mask_arr.shape != (HEIGHT, WIDTH):
            raise ValueError(f"Invalid mask shape {mask_arr.shape} in {mask_path}")
        if not set(np.unique(mask_arr)).issubset({0, 1, 2}):
            raise ValueError(f"Mask labels must be subset of {{0,1,2}} in {mask_path}")

        features_6ch: np.ndarray | None = None
        npz_path = sub / "features.npz"
        if npz_path.is_file():
            with np.load(npz_path) as data:
                if "x" in data:
                    arr = np.asarray(data["x"], dtype=np.float32)
                    if arr.shape == (6, HEIGHT, WIDTH):
                        features_6ch = arr.copy()

        loaded.append(
            {
                "sample_dir": sub,
                "dataset_name": ds_name,
                "sem_mask": mask_arr.astype(np.int64),
                "x": features_6ch,
                "meta": meta,
            }
        )
    return loaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Export prelabeled thermal keyframes for review.")
    parser.add_argument("--samples-root", type=Path, default=get_research_root() / "datasets" / "train_batches")
    parser.add_argument("--out-dir", type=Path, default=WORKBENCH_ROOT / "artifacts" / "prelabels")
    parser.add_argument("--max-frames", type=int, default=80)
    args = parser.parse_args()
    paths = export_prelabel_pack(args.samples_root, args.out_dir, max_frames=args.max_frames)
    print(f"Exported {len(paths)} prelabeled samples to {args.out_dir}")


if __name__ == "__main__":
    main()
