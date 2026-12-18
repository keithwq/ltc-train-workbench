"""Dataset discovery, holdout guardrails, thermal rendering, and BedROI config persistence."""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np
from PIL import Image

from ml_train.paths import (
    ensure_thermal_kit_on_path,
    get_dataset_configs_path,
    get_research_root,
    get_ts_root,
)

ensure_thermal_kit_on_path()

from thermal_kit.analytics.config import AnalyticsConfig, BedROI
from thermal_kit.analytics.evaluation import estimate_temporal_noise
from thermal_kit.protocol import (
    HEIGHT,
    SPI_FRAME_BYTES,
    ThermalFrame,
    WIDTH,
    analyze_frame_sequence,
    parse_spi_frame,
)
from thermal_kit.recorder import sort_bin_files

ALLOWED_MOUNT_MODES = ("top_down", "side_angled", "ceiling", "wall")
ALLOWED_DEVICE_PROFILES = ("fixed_dual_modal", "portable_ir_service")


def _default_canonical_configs() -> dict[str, dict[str, Any]]:
    """Canonical dataset BedROI/mount configs using 160x120 sensor pixel coordinates."""
    return {
        "ASH01202_20261214": {
            "device_profile": "fixed_dual_modal",
            "mount_mode": "top_down",
            "bed_roi": {
                "x0": 40,
                "y0": 24,
                "x1": 120,
                "y1": 102,
                "polygon": None,
                "source": "manual",
            },
            "notes": "2026-12-14 top-down baseline capture",
        },
        "ASH01202_20261216_1011_1031": {
            "device_profile": "fixed_dual_modal",
            "mount_mode": "top_down",
            "bed_roi": {
                "x0": 20,
                "y0": 21,
                "x1": 123,
                "y1": 119,
                "polygon": [[90, 21], [123, 57], [53, 119], [20, 84]],
                "source": "manual",
            },
            "notes": "2026-12-16 fixed top-down room polygon",
        },
        "ASH01202_20261216_135110": {
            "device_profile": "fixed_dual_modal",
            "mount_mode": "side_angled",
            "bed_roi": {
                "x0": 28,
                "y0": 22,
                "x1": 81,
                "y1": 115,
                "polygon": None,
                "source": "manual",
            },
            "notes": "2026-12-16 side-angled fixed/portable calibration clip",
        },
        # Read-only reference metadata for zero-shot holdout inspection/eval ONLY
        "ASH01202_20261216_135208": {
            "device_profile": "fixed_dual_modal",
            "mount_mode": "side_angled",
            "bed_roi": {
                "x0": 28,
                "y0": 22,
                "x1": 81,
                "y1": 115,
                "polygon": None,
                "source": "manual",
            },
            "notes": "Strict zero-shot holdout evaluation clip (read-only)",
        },
    }


def is_dataset_holdout(dataset_name: str, research_root: Path | None = None) -> bool:
    """Return True if dataset is an isolated holdout dataset (by ID or physical path)."""
    from ml_train.real_pseudo_labels import is_holdout_dataset

    if is_holdout_dataset(dataset_name, research_root=research_root):
        return True
    root = Path(research_root) if research_root is not None else get_research_root()
    return (root / "datasets" / "holdout_eval" / Path(dataset_name).name).exists()


def assert_not_holdout(dataset_name: str, research_root: Path | None = None) -> None:
    """Raise PermissionError whenever a mutating/training operation targets a holdout set."""
    if is_dataset_holdout(dataset_name, research_root=research_root):
        raise PermissionError(
            f"Holdout dataset '{dataset_name}' is strictly isolated and forbidden from training/annotation."
        )


def _normalize_dataset_config(raw: dict[str, Any]) -> dict[str, Any]:
    mount_mode = str(raw.get("mount_mode", "top_down")).strip() or "top_down"
    if mount_mode not in ALLOWED_MOUNT_MODES:
        raise ValueError(f"Unsupported mount_mode '{mount_mode}'; expected one of {ALLOWED_MOUNT_MODES}")

    device_profile = str(raw.get("device_profile", "fixed_dual_modal")).strip() or "fixed_dual_modal"
    if device_profile not in ALLOWED_DEVICE_PROFILES:
        raise ValueError(
            f"Unsupported device_profile '{device_profile}'; expected one of {ALLOWED_DEVICE_PROFILES}"
        )

    roi_raw = raw.get("bed_roi")
    bed_roi_dict: dict[str, Any] | None = None
    if isinstance(roi_raw, dict) and roi_raw.get("enabled", True) is not False:
        # Support either pixel coordinates [0..159]x[0..119] or legacy dict fields
        if all(k in roi_raw for k in ("x0", "y0", "x1", "y1")):
            roi = BedROI.from_dict(roi_raw)
            if roi is not None:
                bed_roi_dict = roi.to_dict()
        elif isinstance(roi_raw.get("polygon"), list) and len(roi_raw["polygon"]) >= 3:
            xs = [int(p[0]) for p in roi_raw["polygon"]]
            ys = [int(p[1]) for p in roi_raw["polygon"]]
            roi = BedROI(min(xs), min(ys), max(xs), max(ys), polygon=[(int(p[0]), int(p[1])) for p in roi_raw["polygon"]]).normalized()
            bed_roi_dict = roi.to_dict()

    return {
        "device_profile": device_profile,
        "mount_mode": mount_mode,
        "bed_roi": bed_roi_dict,
        "notes": str(raw.get("notes", "")),
    }


def load_dataset_configs(research_root: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load persisted dataset BedROI & mount configs merged over canonical defaults."""
    merged = _default_canonical_configs()
    cfg_path = get_dataset_configs_path(research_root=research_root)
    if cfg_path.is_file():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for name, entry in data.items():
                if isinstance(entry, dict):
                    merged[str(name)] = _normalize_dataset_config(entry)
    return merged


def save_dataset_config(
    dataset_name: str,
    payload: dict[str, Any],
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and save BedROI / mount_mode config for a single non-holdout dataset."""
    assert_not_holdout(dataset_name, research_root=research_root)
    if not isinstance(payload, dict):
        raise ValueError("Dataset config payload must be a JSON object")

    normalized = _normalize_dataset_config(payload)
    cfg_path = get_dataset_configs_path(research_root=research_root)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    current = load_dataset_configs(research_root=research_root)
    # Never write holdout overrides into persisted training configs
    current = {
        k: v
        for k, v in current.items()
        if not is_dataset_holdout(k, research_root=research_root)
    }
    current[dataset_name] = normalized
    cfg_path.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return normalized


def analytics_config_from_entry(entry: dict[str, Any] | None) -> AnalyticsConfig:
    """Convert a normalized dataset config dict to an AnalyticsConfig instance."""
    if not entry:
        return AnalyticsConfig(bed_roi=None, mount_mode="top_down", device_profile="fixed_dual_modal")
    roi_raw = entry.get("bed_roi")
    roi = BedROI.from_dict(roi_raw) if isinstance(roi_raw, dict) else None
    mount_mode = str(entry.get("mount_mode", "top_down"))
    # Map UI aliases ceiling/wall cleanly into thermal_kit mount modes if supplied
    if mount_mode == "ceiling":
        mount_mode = "top_down"
    elif mount_mode == "wall":
        mount_mode = "side_angled"
    device_profile = str(entry.get("device_profile", "fixed_dual_modal"))
    return AnalyticsConfig(bed_roi=roi, mount_mode=mount_mode, device_profile=device_profile)


def get_analytics_config_for_dataset(
    dataset_name: str,
    research_root: Path | None = None,
) -> AnalyticsConfig:
    """Build an AnalyticsConfig populated with the dataset's persisted BedROI & mount_mode."""
    configs = load_dataset_configs(research_root=research_root)
    return analytics_config_from_entry(configs.get(dataset_name))


def list_dataset_bins(dataset_dir: Path) -> list[Path]:
    """Recursively locate valid 38,720-byte thermal SPI .bin frames via fast os.scandir."""
    if not dataset_dir.is_dir():
        return []
    bins: list[Path] = []
    stack = [str(dataset_dir)]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.name.lower().endswith(".bin") and entry.is_file(follow_symlinks=False):
                    if entry.stat(follow_symlinks=False).st_size == SPI_FRAME_BYTES:
                        bins.append(Path(entry.path))
    return sort_bin_files(bins)


_BIN_COUNT_CACHE: dict[str, tuple[float, int]] = {}


def count_dataset_bins_fast(dataset_dir: Path) -> int:
    """Count .bin files via os.scandir with root mtime caching (avoids slow cold NTFS rescans)."""
    if not dataset_dir.is_dir():
        return 0
    key = str(dataset_dir.resolve())
    try:
        root_mtime = dataset_dir.stat().st_mtime
    except OSError:
        root_mtime = 0.0
    cached = _BIN_COUNT_CACHE.get(key)
    if cached is not None and cached[0] == root_mtime:
        return cached[1]
    cnt = 0
    stack = [str(dataset_dir)]
    while stack:
        cur = stack.pop()
        with os.scandir(cur) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
                elif entry.name.lower().endswith(".bin") and entry.is_file(follow_symlinks=False):
                    if entry.stat(follow_symlinks=False).st_size == SPI_FRAME_BYTES:
                        cnt += 1
    _BIN_COUNT_CACHE[key] = (root_mtime, cnt)
    return cnt


def resolve_dataset_entry(dataset_name: str, research_root: Path | None = None) -> tuple[Path, str]:
    """Resolve physical path and bucket ('holdout' or 'train') for dataset_name."""
    root = Path(research_root) if research_root is not None else get_research_root()
    holdout_dir = root / "datasets" / "holdout_eval" / dataset_name
    train_dir = root / "datasets" / "train_batches" / dataset_name
    if is_dataset_holdout(dataset_name, research_root=root):
        if not holdout_dir.is_dir():
            raise FileNotFoundError(f"Holdout dataset directory missing: {holdout_dir}")
        return holdout_dir, "holdout"
    if train_dir.is_dir():
        return train_dir, "train"
    if holdout_dir.is_dir():
        return holdout_dir, "holdout"
    raise FileNotFoundError(f"Dataset '{dataset_name}' not found under {root / 'datasets'}")


def list_datasets(research_root: Path | None = None) -> list[dict[str, Any]]:
    """Discover train_batches and holdout_eval datasets with counts and saved configs."""
    root = Path(research_root) if research_root is not None else get_research_root()
    configs = load_dataset_configs(research_root=root)
    results: list[dict[str, Any]] = []

    for bucket_dir_name, bucket in (("train_batches", "train"), ("holdout_eval", "holdout")):
        base_dir = root / "datasets" / bucket_dir_name
        if not base_dir.is_dir():
            continue
        for ds_dir in sorted((p for p in base_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
            frame_count = count_dataset_bins_fast(ds_dir)
            holdout = bucket == "holdout" or is_dataset_holdout(ds_dir.name, research_root=root)
            cfg = configs.get(ds_dir.name)
            results.append(
                {
                    "name": ds_dir.name,
                    "bucket": "holdout" if holdout else "train",
                    "is_holdout": holdout,
                    "path": str(ds_dir),
                    "frame_count": frame_count,
                    "has_config": cfg is not None,
                    "config": cfg
                    or _normalize_dataset_config(
                        {"device_profile": "fixed_dual_modal", "mount_mode": "top_down", "bed_roi": None}
                    ),
                }
            )
    return results


def parse_bin_frame(bin_path: Path, verify_crc: bool = True) -> ThermalFrame:
    """Parse one SPI .bin frame into a ThermalFrame object."""
    return parse_spi_frame(bin_path.read_bytes(), source_name=bin_path.name, verify_crc=verify_crc)


def render_thermal_png(temp_c: np.ndarray) -> tuple[bytes, float, float]:
    """Render a (120, 160) temperature frame as grayscale PNG bytes + robust [lo, hi] bounds."""
    arr = np.asarray(temp_c, dtype=np.float32).reshape(HEIGHT, WIDTH)
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.5))
    hi = max(hi, lo + 2.0)
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    gray = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(gray, mode="L").save(buf, format="PNG")
    return buf.getvalue(), round(lo, 3), round(hi, 3)


def get_frame_preview(
    dataset_name: str,
    frame_idx: int,
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Return grayscale thermal PNG (base64 data URI) and frame statistics for frame_idx."""
    ds_dir, bucket = resolve_dataset_entry(dataset_name, research_root=research_root)
    bins = list_dataset_bins(ds_dir)
    if not bins:
        raise FileNotFoundError(f"Dataset '{dataset_name}' contains no valid 38720-byte .bin frames")
    idx = max(0, min(int(frame_idx), len(bins) - 1))
    frame = parse_bin_frame(bins[idx], verify_crc=False)
    temp_c = frame.temp_c.astype(np.float32)
    png_bytes, lo_c, hi_c = render_thermal_png(temp_c)
    return {
        "dataset": dataset_name,
        "bucket": bucket,
        "is_holdout": bucket == "holdout",
        "frame_idx": idx,
        "total_frames": len(bins),
        "bin_name": bins[idx].name,
        "frame_counter": int(frame.header.frame_counter),
        "timestamp_ms": int(frame.header.timestamp_ms),
        "crc_ok": bool(frame.crc_ok),
        "min_c": round(float(np.min(temp_c)), 2),
        "max_c": round(float(np.max(temp_c)), 2),
        "ambient_c": round(float(np.percentile(temp_c, 25.0)), 2),
        "lo_c": lo_c,
        "hi_c": hi_c,
        "image_base64": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
    }


def inspect_dataset_health(
    dataset_name: str,
    sample_stride: int | None = None,
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Compute CRC health, dropped-frame gaps, temporal noise, and temperature bounds."""
    ds_dir, bucket = resolve_dataset_entry(dataset_name, research_root=research_root)
    bins = list_dataset_bins(ds_dir)
    total = len(bins)
    if total == 0:
        return {
            "dataset": dataset_name,
            "bucket": bucket,
            "is_holdout": bucket == "holdout",
            "total_frames": 0,
            "sampled_frames": 0,
            "crc_fail_count": 0,
            "noise_c": None,
            "noise_grade": "INSUFFICIENT_FRAMES",
            "sequence": {},
            "status": "empty",
        }

    stride = sample_stride if sample_stride and sample_stride >= 1 else max(1, total // 240)
    sampled_bins = bins[::stride]
    parsed_frames: list[ThermalFrame] = []
    temp_stack: list[np.ndarray] = []
    crc_fail = 0
    for p in sampled_bins:
        fr = parse_bin_frame(p, verify_crc=True)
        if not fr.crc_ok:
            crc_fail += 1
        parsed_frames.append(fr)
        temp_stack.append(fr.temp_c.astype(np.float32))

    # When striding across frames, also grab adjacent pairs at start for clean temporal noise estimate
    noise_frames = [parse_bin_frame(p, verify_crc=False) for p in bins[: min(len(bins), 42)]]
    noise_info = estimate_temporal_noise(noise_frames, max_pairs=40)
    seq_stats = analyze_frame_sequence(parsed_frames)
    t_arr = np.stack(temp_stack, axis=0)
    return {
        "dataset": dataset_name,
        "bucket": bucket,
        "is_holdout": bucket == "holdout",
        "total_frames": total,
        "sampled_frames": len(parsed_frames),
        "sample_stride": stride,
        "crc_fail_count": crc_fail,
        "noise_c": noise_info.get("noise_std_c"),
        "noise_mk": noise_info.get("noise_mk"),
        "noise_grade": noise_info.get("grade"),
        "noise_note": noise_info.get("note"),
        "min_c": round(float(np.min(t_arr)), 2),
        "max_c": round(float(np.max(t_arr)), 2),
        "p50_c": round(float(np.percentile(t_arr, 50.0)), 2),
        "sequence": seq_stats,
        "status": "ok" if crc_fail == 0 else "crc_warn",
    }


LOCAL_SOURCE_BUCKETS: tuple[tuple[str, str], ...] = (
    ("recordings", "现场刚录"),
    ("samples", "本机教学样例"),
    ("oss_cache", "云端缓存"),
)


def _validate_single_segment_name(name: str) -> str:
    """Validate that a dataset/source name is a single safe path segment without traversal."""
    clean = str(name or "").strip()
    if not clean or "/" in clean or "\\" in clean or clean in (".", "..") or Path(clean).name != clean:
        raise ValueError(f"Invalid dataset name '{name}': must be a single folder name")
    return clean


def list_local_sources(
    ts_root: Path | None = None,
    research_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover non-holdout local .bin sessions under sibling code/ts/data buckets."""
    t_root = Path(ts_root) if ts_root is not None else get_ts_root()
    r_root = Path(research_root) if research_root is not None else get_research_root()
    data_dir = t_root / "data"
    if not data_dir.is_dir():
        return []

    out: list[dict[str, Any]] = []
    for bucket, label in LOCAL_SOURCE_BUCKETS:
        bucket_dir = data_dir / bucket
        if not bucket_dir.is_dir():
            continue
        subdirs = [p for p in bucket_dir.iterdir() if p.is_dir() and not p.is_symlink()]
        if bucket == "recordings":
            subdirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        else:
            subdirs.sort(key=lambda p: p.name)
        for sub in subdirs:
            if is_dataset_holdout(sub.name, research_root=r_root):
                continue
            frame_count = count_dataset_bins_fast(sub)
            if frame_count <= 0:
                continue
            train_dst = r_root / "datasets" / "train_batches" / sub.name
            already_imported = count_dataset_bins_fast(train_dst) > 0
            out.append(
                {
                    "name": sub.name,
                    "source_bucket": bucket,
                    "source_label": label,
                    "frame_count": frame_count,
                    "already_imported": already_imported,
                }
            )
    return out


def import_local_source(
    source_bucket: str,
    name: str,
    *,
    ts_root: Path | None = None,
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Safely copy a non-holdout local session into datasets/train_batches/<name>."""
    allowed_buckets = {b for b, _ in LOCAL_SOURCE_BUCKETS}
    bucket_str = str(source_bucket or "").strip()
    if bucket_str not in allowed_buckets:
        raise ValueError(f"Unsupported source_bucket '{source_bucket}'; expected one of {sorted(allowed_buckets)}")

    clean_name = _validate_single_segment_name(name)
    r_root = Path(research_root) if research_root is not None else get_research_root()
    assert_not_holdout(clean_name, research_root=r_root)

    t_root = Path(ts_root) if ts_root is not None else get_ts_root()
    bucket_root = (t_root / "data" / bucket_str).resolve()
    src_dir = (bucket_root / clean_name).resolve()
    try:
        src_dir.relative_to(bucket_root)
    except ValueError as exc:
        raise PermissionError("Path traversal rejected") from exc

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Local recording '{clean_name}' not found under {bucket_str}")

    bins = list_dataset_bins(src_dir)
    if not bins:
        raise ValueError(f"Local recording '{clean_name}' contains no valid {SPI_FRAME_BYTES}-byte .bin frames")

    dst_dir = (r_root / "datasets" / "train_batches" / clean_name).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    for bp in bins:
        rel = bp.relative_to(src_dir)
        target = dst_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size == bp.stat().st_size:
            continue
        shutil.copy2(bp, target)

    for meta_name in ("scenario.json", "metadata.json"):
        meta_src = src_dir / meta_name
        if meta_src.is_file() and not meta_src.is_symlink():
            shutil.copy2(meta_src, dst_dir / meta_name)

    _BIN_COUNT_CACHE.pop(str(dst_dir), None)
    return {
        "dataset": clean_name,
        "source_bucket": bucket_str,
        "frame_count": len(bins),
        "path": str(dst_dir),
    }
