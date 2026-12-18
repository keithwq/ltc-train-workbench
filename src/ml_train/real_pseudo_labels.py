"""Safe real-dataset pseudo-label extraction with strict holdout enforcement."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_WB_SRC = Path(__file__).resolve().parents[1]
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.paths import ensure_thermal_kit_on_path, get_research_root

ensure_thermal_kit_on_path()

from thermal_kit.analytics.config import AnalyticsConfig, BedROI
from thermal_kit.analytics.detector import ThermalHumanDetector, binary_dilate_3x3
from thermal_kit.analytics.ml_features import ThermalFeatureExtractor
from thermal_kit.protocol import HEIGHT, WIDTH, parse_spi_frame
from thermal_kit.recorder import sort_bin_files

HOLDOUT_DATASETS: frozenset[str] = frozenset({"ASH01202_20261216_135208"})

REAL_CANONICAL_CONFIGS: dict[str, AnalyticsConfig] = {
    "ASH01202_20261216_1011_1031": AnalyticsConfig(
        mount_mode="top_down",
        device_profile="fixed_dual_modal",
        bed_roi=BedROI(
            x0=20,
            y0=21,
            x1=123,
            y1=119,
            polygon=[[90, 21], [123, 57], [53, 119], [20, 84]],
        ),
    ),
    "ASH01202_20261216_135110": AnalyticsConfig(
        mount_mode="side_angled",
        device_profile="fixed_dual_modal",
        bed_roi=BedROI(x0=28, y0=22, x1=81, y1=115),
    ),
    # Strict zero-shot holdout config (benchmark evaluation ONLY; never training)
    "ASH01202_20261216_135208": AnalyticsConfig(
        mount_mode="side_angled",
        device_profile="fixed_dual_modal",
        bed_roi=BedROI(x0=28, y0=22, x1=81, y1=115),
    ),
}

_HALF_H = HEIGHT // 2
_HALF_W = WIDTH // 2
_HY_GRID, _HX_GRID = np.mgrid[0:_HALF_H, 0:_HALF_W].astype(np.float32)
_FULL_X_AT_HALF = _HX_GRID * 2.0 + 0.5
_FULL_Y_AT_HALF = _HY_GRID * 2.0 + 0.5


def is_holdout_dataset(name: str, research_root: Path | None = None) -> bool:
    """Return True if a dataset name belongs to the strict zero-shot holdout set."""
    norm = Path(name).name.strip()
    if not norm:
        return False
    if norm in HOLDOUT_DATASETS or "135208" in norm:
        return True
    root = get_research_root() if research_root is None else Path(research_root)
    holdout_dir = root / "datasets" / "holdout_eval"
    return (holdout_dir / norm).exists()


def _infer_dataset_defaults(ds_name: str) -> tuple[str, str]:
    lower = ds_name.lower()
    mount_mode = "top_down" if ("top_down" in lower or "topdown" in lower) else "side_angled"
    device_profile = "portable_ir_service" if "portable" in lower else "fixed_dual_modal"
    return mount_mode, device_profile


def _resolve_dataset_config(ds_name: str, ds_dir: Path, research_root: Path | None = None) -> AnalyticsConfig:
    """Resolve AnalyticsConfig from dataset_configs.json, canonical configs, or session metadata."""
    from ml_train.dataset_store import analytics_config_from_entry, load_dataset_configs

    configs = load_dataset_configs(research_root=research_root)
    if ds_name in configs:
        return analytics_config_from_entry(configs[ds_name])

    if ds_name in REAL_CANONICAL_CONFIGS:
        return REAL_CANONICAL_CONFIGS[ds_name]

    cfg_path = ds_dir / "analytics_config.json"
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return AnalyticsConfig.from_dict(raw)
        except Exception:
            pass

    default_mount, default_profile = _infer_dataset_defaults(ds_name)
    session_path = ds_dir / "session.json"
    if session_path.is_file():
        try:
            raw = json.loads(session_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                mount_mode = str(raw.get("mount_mode") or raw.get("recommended_mount_mode") or default_mount)
                device_profile = str(raw.get("device_profile") or default_profile)
                roi_raw = raw.get("bed_roi") or raw.get("auto_measured_bed_roi")
                bed_roi = (
                    BedROI.from_dict(roi_raw)
                    if isinstance(roi_raw, dict) and device_profile != "portable_ir_service"
                    else None
                )
                return AnalyticsConfig(
                    mount_mode=mount_mode,
                    device_profile=device_profile,
                    bed_roi=bed_roi,
                )
        except Exception:
            pass

    default_roi = None if default_profile == "portable_ir_service" else BedROI(x0=28, y0=22, x1=81, y1=115)
    return AnalyticsConfig(
        mount_mode=default_mount,
        device_profile=default_profile,
        bed_roi=default_roi,
    )


def _ring_2px(mask: np.ndarray) -> np.ndarray:
    """Return a 2-pixel boundary band around mask edges for ignore_index=-100."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    d1 = binary_dilate_3x3(mask)
    core = ~binary_dilate_3x3(~mask)
    return d1 & (~core)


def _splat(hm: np.ndarray, ch: int, fx: float, fy: float, sigma: float = 1.9) -> None:
    d2 = (_HX_GRID - fx * 0.5) ** 2 + (_HY_GRID - fy * 0.5) ** 2
    hm[ch] = np.maximum(hm[ch], np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32))


def build_keypoint_targets_from_instances(
    sem_mask: np.ndarray,
    instances: list[dict[str, Any]] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate (center_hm, offset_map, offset_weight, kp_weight) from verified dual-person keypoints."""
    center_hm = np.zeros((2, _HALF_H, _HALF_W), dtype=np.float32)
    offset_map = np.zeros((2, _HALF_H, _HALF_W), dtype=np.float32)
    offset_weight = np.zeros((_HALF_H, _HALF_W), dtype=np.float32)

    human_mask = np.asarray(sem_mask) == 2
    inst_list = [it for it in (instances or []) if isinstance(it, dict)]

    if not inst_list:
        # Confirmed empty-person frame teaches zero heatmaps; mask-only edit disables kp supervision
        kp_weight = 0.0 if human_mask.any() else 1.0
        return center_hm, offset_map, offset_weight, kp_weight

    for inst in inst_list:
        _splat(center_hm, 0, float(inst["cx"]), float(inst["cy"]), sigma=1.9)
        _splat(center_hm, 1, float(inst["hx"]), float(inst["hy"]), sigma=1.6)

    if human_mask.any():
        ys_h, xs_h = np.where(human_mask)
        best_k = np.zeros(len(xs_h), dtype=np.int32)
        best_d2 = np.full(len(xs_h), 1e12, dtype=np.float32)
        for k, inst in enumerate(inst_list):
            d2 = (xs_h - float(inst["cx"])) ** 2 + (ys_h - float(inst["cy"])) ** 2
            better = d2 < best_d2
            best_k[better] = k
            best_d2[better] = d2[better]

        owner = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
        owner[ys_h, xs_h] = best_k
        h_owner = np.full((_HALF_H, _HALF_W), -1, dtype=np.int32)
        for dy in (0, 1):
            for dx in (0, 1):
                sub = owner[dy::2, dx::2]
                fill = (h_owner < 0) & (sub >= 0)
                h_owner[fill] = sub[fill]
        for k, inst in enumerate(inst_list):
            sel = h_owner == k
            if sel.any():
                offset_map[0, sel] = (float(inst["cx"]) - _FULL_X_AT_HALF[sel]) / 40.0
                offset_map[1, sel] = (float(inst["cy"]) - _FULL_Y_AT_HALF[sel]) / 40.0
                offset_weight[sel] = 1.0

    return center_hm, offset_map, offset_weight, 1.0


def extract_real_scene_samples(
    samples_root: Path,
    *,
    max_per_dataset: int = 180,
    stride: int = 4,
    val_fraction: float = 0.15,
    dataset_names: tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract chronological teacher pseudo-labels from clean non-holdout real datasets.

    Raises ValueError if any strict holdout dataset (e.g. 135208) is explicitly requested.
    """
    samples_root = Path(samples_root)
    inferred_root = samples_root.parent.parent if samples_root.parent.name == "datasets" else None
    if dataset_names is not None:
        for name in dataset_names:
            if is_holdout_dataset(name, research_root=inferred_root):
                raise ValueError(
                    f"Holdout dataset '{name}' must never be used for training or pseudo-labeling"
                )
        target_names = list(dataset_names)
    else:
        target_names = (
            sorted(
                p.name
                for p in samples_root.iterdir()
                if p.is_dir()
                and not is_holdout_dataset(p.name, research_root=inferred_root)
                and any(p.rglob("*.bin"))
            )
            if samples_root.is_dir()
            else []
        )

    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []

    for ds_name in target_names:
        if is_holdout_dataset(ds_name, research_root=inferred_root):
            continue
        ds_dir = samples_root / ds_name
        if not ds_dir.is_dir():
            continue
        from ml_train.dataset_store import list_dataset_bins

        bins = list_dataset_bins(ds_dir)
        if not bins:
            continue

        cfg = _resolve_dataset_config(ds_name, ds_dir, research_root=inferred_root)
        bed_mask = cfg.bed_roi.build_mask() if cfg.bed_roi is not None else np.zeros((HEIGHT, WIDTH), dtype=bool)
        bed_ring = _ring_2px(bed_mask)

        det = ThermalHumanDetector(cfg)
        ext = ThermalFeatureExtractor(cfg)

        ds_collected: list[dict[str, Any]] = []
        prev_ts_ms: int | None = None
        warmup_frames = 5

        for idx, bin_path in enumerate(bins):
            if len(ds_collected) >= max_per_dataset:
                break
            try:
                frame = parse_spi_frame(bin_path.read_bytes(), verify_crc=True)
            except Exception:
                continue

            if prev_ts_ms is None:
                dt_s = 0.2
            else:
                raw_dt = (frame.header.timestamp_ms - prev_ts_ms) / 1000.0
                dt_s = float(np.clip(raw_dt, 0.05, 1.5)) if 0.0 < raw_dt < 10.0 else 0.2
            prev_ts_ms = frame.header.timestamp_ms

            dets = det.detect(frame.temp_c, dt_s=dt_s)
            pkt = ext.extract(frame.temp_c, dt_s=dt_s)

            human_mask = (
                det.last_confirmed_human_mask.copy()
                if det.last_confirmed_human_mask is not None
                else np.zeros((HEIGHT, WIDTH), dtype=bool)
            )
            p_prob = human_mask.astype(np.float32)
            b_prob = (bed_mask & (~human_mask)).astype(np.float32)
            ext.update_state(pkt, p_prob, b_prob, dt_s=dt_s)

            if idx < warmup_frames or (idx % max(1, int(stride))) != 0:
                continue
            if pkt.camera_handling:
                continue

            # Build pseudo semantic mask with 2px boundary ignore_index (-100)
            sem_mask = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
            sem_mask[bed_mask] = 1
            sem_mask[bed_ring] = -100
            if human_mask.any():
                human_ring = _ring_2px(human_mask)
                sem_mask[human_mask] = 2
                sem_mask[human_ring] = -100

            center_hm = np.zeros((2, _HALF_H, _HALF_W), dtype=np.float32)
            offset_map = np.zeros((2, _HALF_H, _HALF_W), dtype=np.float32)
            offset_weight = np.zeros((_HALF_H, _HALF_W), dtype=np.float32)

            if len(dets) == 1 and human_mask.any():
                d = dets[0]
                if d.confidence >= 0.45:
                    _splat(center_hm, 0, d.cx, d.cy, sigma=1.9)
                    _splat(center_hm, 1, d.head_x, d.head_y, sigma=1.6)
                    h_half = (
                        human_mask[0::2, 0::2]
                        | human_mask[1::2, 0::2]
                        | human_mask[0::2, 1::2]
                        | human_mask[1::2, 1::2]
                    )
                    if h_half.any():
                        offset_map[0, h_half] = (d.cx - _FULL_X_AT_HALF[h_half]) / 40.0
                        offset_map[1, h_half] = (d.cy - _FULL_Y_AT_HALF[h_half]) / 40.0
                        offset_weight[h_half] = 1.0
            elif len(dets) > 1 and human_mask.any():
                # Multi-person teacher: assign each human pixel to nearest detected centroid
                ys_h, xs_h = np.where(human_mask)
                best_k = np.zeros(len(xs_h), dtype=np.int32)
                best_d2 = np.full(len(xs_h), 1e12, dtype=np.float32)
                for k, d in enumerate(dets):
                    _splat(center_hm, 0, d.cx, d.cy, sigma=1.9)
                    _splat(center_hm, 1, d.head_x, d.head_y, sigma=1.6)
                    d2 = (xs_h - d.cx) ** 2 + (ys_h - d.cy) ** 2
                    better = d2 < best_d2
                    best_k[better] = k
                    best_d2[better] = d2[better]
                owner = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
                owner[ys_h, xs_h] = best_k
                h_owner = np.full((_HALF_H, _HALF_W), -1, dtype=np.int32)
                for dy in (0, 1):
                    for dx in (0, 1):
                        sub = owner[dy::2, dx::2]
                        fill = (h_owner < 0) & (sub >= 0)
                        h_owner[fill] = sub[fill]
                for k, d in enumerate(dets):
                    sel = h_owner == k
                    if sel.any():
                        offset_map[0, sel] = (d.cx - _FULL_X_AT_HALF[sel]) / 40.0
                        offset_map[1, sel] = (d.cy - _FULL_Y_AT_HALF[sel]) / 40.0
                        offset_weight[sel] = 1.0

            ds_collected.append(
                {
                    "dataset_name": ds_name,
                    "frame_idx": idx,
                    "mount_mode": cfg.mount_mode,
                    "x": pkt.tensor.copy(),
                    "raw_temp_c": frame.temp_c.astype(np.float32),
                    "sem_mask": sem_mask,
                    "center_hm": center_hm,
                    "offset_map": offset_map,
                    "offset_weight": offset_weight,
                }
            )

        n_tot = len(ds_collected)
        if n_tot < 4:
            train_samples.extend(ds_collected)
            continue
        n_val = max(1, int(round(n_tot * val_fraction)))
        gap = min(2, max(0, n_tot - n_val - 1))
        split_idx = max(1, n_tot - n_val - gap)
        train_samples.extend(ds_collected[:split_idx])
        val_samples.extend(ds_collected[split_idx + gap :])

    return train_samples, val_samples
