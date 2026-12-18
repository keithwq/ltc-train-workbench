"""Scene (6-ch features.npz + mask + dual-head keypoints) & Action timeline annotation store.

Semantic mask convention (matches ThermalSceneNet / real_pseudo_labels / export_prelabels):
  0 = background
  1 = bed / mattress
  2 = person / human limbs
"""

from __future__ import annotations

import base64
from collections import deque
from io import BytesIO
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ml_train.dataset_store import (
    assert_not_holdout,
    get_analytics_config_for_dataset,
    list_dataset_bins,
    parse_bin_frame,
    render_thermal_png,
    resolve_dataset_entry,
)
from ml_train.paths import (
    ensure_thermal_kit_on_path,
    get_action_annotations_dir,
    get_annotations_root,
    get_scene_annotations_dir,
)

ensure_thermal_kit_on_path()

from thermal_kit.analytics.detector import ThermalHumanDetector
from thermal_kit.analytics.ml_action import ACTION_EVENT_NAMES, ACTION_POSTURE_CLASSES
from thermal_kit.analytics.ml_detector import MlThermalDetector
from thermal_kit.analytics.ml_features import ThermalFeatureExtractor
from thermal_kit.analytics.ml_runtime import is_ml_available
from thermal_kit.analytics.tracker import MultiPersonTracker
from thermal_kit.protocol import HEIGHT, WIDTH

LABEL_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (20, 24, 34),    # background
    1: (45, 145, 225),  # bed
    2: (245, 120, 48),  # person
}

SOP_CORNER_CHECKLIST = [
    {"id": "T10_bedside_seated", "label": "床边坐起/久坐 (SITTING)"},
    {"id": "T11_fall_impact", "label": "跌倒瞬间+倒地不动 (fall_impact -> LYING_FLOOR)"},
    {"id": "T12_slow_slide", "label": "慢速滑坐跌倒 (fall_down)"},
    {"id": "T13_bed_lie", "label": "正常卧床/入睡 (LYING_IN_BED)"},
    {"id": "T14_dual_care", "label": "双人床边护理/俯身盖被 (bed_care, 非跌倒)"},
]


def _render_overlay_preview(raw_gray: np.ndarray, sem_mask: np.ndarray) -> Image.Image:
    rgb = np.stack([raw_gray, raw_gray, raw_gray], axis=-1).astype(np.float32)
    for cls_id, col in LABEL_PALETTE.items():
        if cls_id == 0:
            continue
        m = sem_mask == cls_id
        if np.any(m):
            rgb[m] = 0.55 * rgb[m] + 0.45 * np.array(col, dtype=np.float32)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def _extract_human_instances(
    human_mask: np.ndarray,
    dets: list[Any] | None = None,
    max_instances: int = 2,
) -> list[dict[str, float | int]]:
    """Build up to 2 person instances {id, cx, cy, hx, hy, area} from detections or CC blobs."""
    if dets:
        ranked = sorted(dets, key=lambda d: int(getattr(d, "area", 0)), reverse=True)
        out: list[dict[str, float | int]] = []
        for idx, d in enumerate(ranked[:max_instances], start=1):
            out.append(
                {
                    "id": idx,
                    "cx": round(float(np.clip(d.cx, 0.0, WIDTH - 1.0)), 2),
                    "cy": round(float(np.clip(d.cy, 0.0, HEIGHT - 1.0)), 2),
                    "hx": round(float(np.clip(d.head_x, 0.0, WIDTH - 1.0)), 2),
                    "hy": round(float(np.clip(d.head_y, 0.0, HEIGHT - 1.0)), 2),
                    "area": int(getattr(d, "area", 0)),
                }
            )
        if out:
            return out

    h, w = human_mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[int, float, float, float, float]] = []
    mask_bool = np.asarray(human_mask, dtype=bool)
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return []

    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        q: deque[tuple[int, int]] = deque([(sy, sx)])
        visited[sy, sx] = True
        pts_y: list[int] = []
        pts_x: list[int] = []
        while q:
            cy, cx = q.popleft()
            pts_y.append(cy)
            pts_x.append(cx)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask_bool[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))
        if len(pts_x) < 12:
            continue
        arr_x = np.asarray(pts_x, dtype=np.float32)
        arr_y = np.asarray(pts_y, dtype=np.float32)
        cx_val = float(np.mean(arr_x))
        cy_val = float(np.mean(arr_y))
        top_thresh = float(np.percentile(arr_y, 20.0))
        top_pts = arr_x[arr_y <= top_thresh + 1.0]
        hx_val = float(np.mean(top_pts)) if len(top_pts) > 0 else cx_val
        hy_val = float(np.percentile(arr_y, 12.0))
        comps.append((len(pts_x), cx_val, cy_val, hx_val, hy_val))

    comps.sort(key=lambda item: item[0], reverse=True)
    return [
        {
            "id": idx,
            "cx": round(float(np.clip(cx_val, 0.0, WIDTH - 1.0)), 2),
            "cy": round(float(np.clip(cy_val, 0.0, HEIGHT - 1.0)), 2),
            "hx": round(float(np.clip(hx_val, 0.0, WIDTH - 1.0)), 2),
            "hy": round(float(np.clip(hy_val, 0.0, HEIGHT - 1.0)), 2),
            "area": int(area),
        }
        for idx, (area, cx_val, cy_val, hx_val, hy_val) in enumerate(comps[:max_instances], start=1)
    ]


def _validate_instances(raw_instances: Any) -> list[dict[str, float | int]]:
    if raw_instances is None:
        return []
    if not isinstance(raw_instances, list):
        raise ValueError("instances must be a list")
    cleaned: list[dict[str, float | int]] = []
    for idx, item in enumerate(raw_instances[:2], start=1):
        if not isinstance(item, dict):
            raise ValueError("each instance must be an object")
        try:
            cx = float(item["cx"])
            cy = float(item["cy"])
            hx = float(item["hx"])
            hy = float(item["hy"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"instance #{idx} missing numeric cx/cy/hx/hy") from exc
        if not (0.0 <= cx < WIDTH and 0.0 <= hx < WIDTH and 0.0 <= cy < HEIGHT and 0.0 <= hy < HEIGHT):
            raise ValueError(f"instance #{idx} coordinates out of (160, 120) bounds")
        cleaned.append(
            {
                "id": int(item.get("id", idx)),
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "hx": round(hx, 2),
                "hy": round(hy, 2),
                "area": int(item.get("area", 0)),
            }
        )
    return cleaned


def _validate_sem_mask(sem_mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(sem_mask, dtype=np.uint8)
    if arr.shape != (HEIGHT, WIDTH):
        raise ValueError(f"sem_mask shape must be ({HEIGHT}, {WIDTH}), got {arr.shape}")
    unique_vals = set(int(v) for v in np.unique(arr))
    if not unique_vals.issubset({0, 1, 2}):
        raise ValueError(f"sem_mask contains invalid label values: {sorted(unique_vals - {0, 1, 2})}")
    return arr


def _write_scene_sample_files(
    sample_dir: Path,
    temp_c: np.ndarray,
    sem_mask: np.ndarray,
    meta: dict[str, Any],
    features_6ch: np.ndarray | None = None,
) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    sem = _validate_sem_mask(sem_mask)
    png_bytes, lo_c, hi_c = render_thermal_png(temp_c)
    (sample_dir / "raw_vis.png").write_bytes(png_bytes)

    raw_gray = np.asarray(Image.open(BytesIO(png_bytes)).convert("L"), dtype=np.uint8)
    Image.fromarray(sem, mode="L").save(sample_dir / "mask.png")
    _render_overlay_preview(raw_gray, sem).save(sample_dir / "overlay_preview.png")

    if features_6ch is not None:
        arr6 = np.asarray(features_6ch, dtype=np.float32)
        if arr6.shape != (6, HEIGHT, WIDTH):
            raise ValueError(f"features_6ch must have shape (6, {HEIGHT}, {WIDTH}), got {arr6.shape}")
        np.savez_compressed(
            sample_dir / "features.npz",
            x=arr6,
            temp_c=np.asarray(temp_c, dtype=np.float16).reshape(HEIGHT, WIDTH),
        )

    meta_out = dict(meta)
    meta_out["lo_c"] = lo_c
    meta_out["hi_c"] = hi_c
    meta_out["height"] = HEIGHT
    meta_out["width"] = WIDTH
    meta_out.setdefault("labels", {"0": "background", "1": "bed", "2": "person"})
    (sample_dir / "meta.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")


def extract_keyframes_for_dataset(
    dataset_name: str,
    count: int = 30,
    strategy: str = "combined",
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Run stateful 6-channel feature extraction and save prelabeled keyframes for UI editing."""
    assert_not_holdout(dataset_name, research_root=research_root)
    if count < 1 or count > 200:
        raise ValueError("count must be between 1 and 200")
    if strategy not in ("stratified", "diff_peak", "combined"):
        raise ValueError(f"Unsupported keyframe strategy: {strategy}")

    ds_dir, bucket = resolve_dataset_entry(dataset_name, research_root=research_root)
    if bucket == "holdout":
        raise PermissionError(f"Holdout dataset '{dataset_name}' is isolated")
    bins = list_dataset_bins(ds_dir)
    if not bins:
        raise FileNotFoundError(f"No .bin frames found for '{dataset_name}'")

    cfg = get_analytics_config_for_dataset(dataset_name, research_root=research_root)
    extractor = ThermalFeatureExtractor(cfg)
    detector = ThermalHumanDetector(cfg)
    bed_mask = cfg.bed_roi.build_mask() if cfg.bed_roi is not None else np.zeros((HEIGHT, WIDTH), dtype=bool)

    total = len(bins)
    base_stride = max(1, total // 1200)
    sampled_indices = list(range(0, total, base_stride))

    candidates: list[dict[str, Any]] = []
    prev_ts_ms: int | None = None
    for idx in sampled_indices:
        frame = parse_bin_frame(bins[idx], verify_crc=False)
        if prev_ts_ms is None:
            dt_s = 0.2 * base_stride
        else:
            raw_dt = (frame.header.timestamp_ms - prev_ts_ms) / 1000.0
            dt_s = float(np.clip(raw_dt, 0.05, 1.5)) if 0.0 < raw_dt < 10.0 else 0.2 * base_stride
        prev_ts_ms = frame.header.timestamp_ms

        temp_c = frame.temp_c.astype(np.float32)
        dets = detector.detect(temp_c, dt_s=dt_s)
        pkt = extractor.extract(temp_c, dt_s=dt_s)
        h_mask = (
            detector.last_confirmed_human_mask.copy()
            if detector.last_confirmed_human_mask is not None
            else np.zeros((HEIGHT, WIDTH), dtype=bool)
        )
        p_prob = h_mask.astype(np.float32)
        b_prob = (bed_mask & (~h_mask)).astype(np.float32)
        extractor.update_state(pkt, p_prob, b_prob, dt_s=dt_s)

        diff_energy = float(np.mean(np.abs(pkt.tensor[2])))
        active_px = int(np.count_nonzero(h_mask))
        candidates.append(
            {
                "frame_idx": idx,
                "bin_name": bins[idx].name,
                "score": diff_energy + (0.015 if active_px > 40 else 0.0),
                "temp_c": temp_c,
                "features": pkt.tensor.copy(),
                "human_mask": h_mask,
                "dets": dets,
            }
        )

    chosen: list[dict[str, Any]] = []
    chosen_frame_set: set[int] = set()
    min_gap = max(1, total // max(2, count * 2))

    if strategy in ("stratified", "combined"):
        strat_n = count if strategy == "stratified" else max(1, count // 2)
        pick_positions = np.linspace(0, len(candidates) - 1, num=min(strat_n, len(candidates)), dtype=int)
        for pos in pick_positions.tolist():
            item = candidates[pos]
            if item["frame_idx"] not in chosen_frame_set:
                chosen.append(item)
                chosen_frame_set.add(item["frame_idx"])

    if strategy in ("diff_peak", "combined") and len(chosen) < count:
        ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
        for item in ranked:
            if len(chosen) >= count:
                break
            fidx = item["frame_idx"]
            if all(abs(fidx - existing) >= min_gap for existing in chosen_frame_set):
                chosen.append(item)
                chosen_frame_set.add(fidx)
        for item in ranked:
            if len(chosen) >= count:
                break
            if item["frame_idx"] not in chosen_frame_set:
                chosen.append(item)
                chosen_frame_set.add(item["frame_idx"])

    chosen.sort(key=lambda c: c["frame_idx"])

    scene_dir = get_scene_annotations_dir(research_root=research_root) / dataset_name
    scene_dir.mkdir(parents=True, exist_ok=True)

    saved_ids: list[str] = []
    for item in chosen:
        sample_id = f"{dataset_name}_f{item['frame_idx']:06d}"
        sample_dir = scene_dir / sample_id
        meta_path = sample_dir / "meta.json"
        if meta_path.is_file():
            existing_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("verified") is True:
                if not (sample_dir / "features.npz").is_file():
                    np.savez_compressed(
                        sample_dir / "features.npz",
                        x=item["features"].astype(np.float32),
                        temp_c=item["temp_c"].astype(np.float16),
                    )
                saved_ids.append(f"{dataset_name}/{sample_id}")
                continue

        # 0=background, 1=bed, 2=person
        sem = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        if np.any(bed_mask):
            sem[bed_mask] = 1
        sem[item["human_mask"]] = 2
        instances = _extract_human_instances(item["human_mask"], dets=item["dets"], max_instances=2)
        meta = {
            "sample_id": f"{dataset_name}/{sample_id}",
            "dataset": dataset_name,
            "dataset_name": dataset_name,
            "frame_idx": int(item["frame_idx"]),
            "bin_name": item["bin_name"],
            "mount_mode": cfg.mount_mode,
            "verified": False,
            "annotator_status": "prelabel",
            "instances": instances,
            "notes": f"prelabel strategy={strategy}",
        }
        _write_scene_sample_files(sample_dir, item["temp_c"], sem, meta, features_6ch=item["features"])
        saved_ids.append(f"{dataset_name}/{sample_id}")

    return {
        "dataset": dataset_name,
        "strategy": strategy,
        "extracted_count": len(saved_ids),
        "sample_ids": saved_ids,
    }


def _find_sample_dir(sample_id: str, research_root: Path | None = None) -> tuple[Path, str]:
    """Locate a sample directory by relative id (e.g. 'dataset/sample_name' or legacy name)."""
    scene_root = get_scene_annotations_dir(research_root=research_root)
    ann_root = get_annotations_root(research_root=research_root)
    clean_id = sample_id.strip().strip("/\\").replace("\\", "/")
    if ".." in clean_id.split("/"):
        raise ValueError("Invalid sample_id")

    for base in (scene_root, ann_root):
        cand = (base / clean_id).resolve()
        if cand.is_dir() and (cand / "meta.json").is_file() and (cand / "mask.png").is_file():
            cand.relative_to(base.resolve())
            meta = json.loads((cand / "meta.json").read_text(encoding="utf-8"))
            ds_name = str(meta.get("dataset") or meta.get("dataset_name") or clean_id.split("/")[0]).strip()
            return cand, ds_name
    raise FileNotFoundError(f"Scene annotation sample '{sample_id}' not found")


def list_scene_samples(
    dataset_name: str | None = None,
    research_root: Path | None = None,
) -> list[dict[str, Any]]:
    """List scene annotation samples under datasets/annotations/scene (and legacy annotations/)."""
    scene_root = get_scene_annotations_dir(research_root=research_root)
    ann_root = get_annotations_root(research_root=research_root)
    seen_dirs: set[Path] = set()
    items: list[dict[str, Any]] = []

    search_roots = [scene_root]
    if ann_root.is_dir():
        for p in ann_root.iterdir():
            if p.is_dir() and p.name not in ("scene", "actions"):
                search_roots.append(p)

    for base in search_roots:
        if not base.is_dir():
            continue
        for meta_path in sorted(base.rglob("meta.json")):
            sdir = meta_path.parent.resolve()
            if sdir in seen_dirs or not (sdir / "mask.png").is_file():
                continue
            seen_dirs.add(sdir)
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ds_name = str(meta.get("dataset") or meta.get("dataset_name") or sdir.parent.name)
            if dataset_name and ds_name != dataset_name:
                continue
            rel_base = scene_root.resolve() if str(sdir).startswith(str(scene_root.resolve())) else ann_root.resolve()
            sid = str(sdir.relative_to(rel_base)).replace("\\", "/")
            verified = bool(meta.get("verified", False))
            items.append(
                {
                    "sample_id": sid,
                    "dataset": ds_name,
                    "frame_idx": int(meta.get("frame_idx", -1)),
                    "bin_name": str(meta.get("bin_name", "")),
                    "verified": verified,
                    "status": "annotated" if verified else str(meta.get("annotator_status", "prelabel")),
                    "instance_count": len(meta.get("instances") or []),
                    "has_features_npz": (sdir / "features.npz").is_file(),
                    "notes": str(meta.get("notes", "")),
                }
            )
    items.sort(key=lambda it: (it["dataset"], it["frame_idx"], it["sample_id"]))
    return items


def load_scene_sample(sample_id: str, research_root: Path | None = None) -> dict[str, Any]:
    """Load one scene sample with grayscale PNG, raw uint8 mask bytes, and instance keypoints."""
    sdir, ds_name = _find_sample_dir(sample_id, research_root=research_root)
    assert_not_holdout(ds_name, research_root=research_root)
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    mask = np.asarray(Image.open(sdir / "mask.png").convert("L"), dtype=np.uint8)
    raw_vis_bytes = (sdir / "raw_vis.png").read_bytes() if (sdir / "raw_vis.png").is_file() else b""
    cfg = get_analytics_config_for_dataset(ds_name, research_root=research_root)
    return {
        "sample_id": sample_id,
        "dataset": ds_name,
        "meta": meta,
        "instances": meta.get("instances") or [],
        "bed_roi": cfg.bed_roi.to_dict() if cfg.bed_roi is not None else None,
        "has_features_npz": (sdir / "features.npz").is_file(),
        "raw_vis_base64": "data:image/png;base64," + base64.b64encode(raw_vis_bytes).decode("ascii"),
        "mask_base64": base64.b64encode(mask.reshape(HEIGHT * WIDTH).tobytes()).decode("ascii"),
        "height": HEIGHT,
        "width": WIDTH,
    }


def save_scene_sample(
    sample_id: str,
    payload: dict[str, Any],
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and persist edited mask + dual-person instances + verified flag."""
    sdir, ds_name = _find_sample_dir(sample_id, research_root=research_root)
    assert_not_holdout(ds_name, research_root=research_root)

    if "mask_base64" in payload and payload["mask_base64"]:
        raw_bytes = base64.b64decode(str(payload["mask_base64"]), validate=True)
        if len(raw_bytes) != HEIGHT * WIDTH:
            raise ValueError(f"mask_base64 decoded byte count must be {HEIGHT * WIDTH}, got {len(raw_bytes)}")
        sem_mask = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(HEIGHT, WIDTH).copy()
    elif "mask" in payload and payload["mask"] is not None:
        sem_mask = np.asarray(payload["mask"], dtype=np.uint8)
    else:
        raise ValueError("Request must include mask_base64 or mask")

    sem_mask = _validate_sem_mask(sem_mask)
    instances = _validate_instances(payload.get("instances", []))

    meta_path = sdir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["instances"] = instances
    meta["verified"] = bool(payload.get("verified", True))
    meta["annotator_status"] = "annotated" if meta["verified"] else "prelabel"
    if "notes" in payload:
        meta["notes"] = str(payload["notes"])

    Image.fromarray(sem_mask, mode="L").save(sdir / "mask.png")
    if (sdir / "raw_vis.png").is_file():
        raw_gray = np.asarray(Image.open(sdir / "raw_vis.png").convert("L"), dtype=np.uint8)
        _render_overlay_preview(raw_gray, sem_mask).save(sdir / "overlay_preview.png")

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "sample_id": sample_id,
        "dataset": ds_name,
        "verified": meta["verified"],
        "instance_count": len(instances),
    }


def _validate_action_payload(dataset_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Action annotation payload must be a JSON object")

    segments_in = payload.get("posture_segments") or []
    events_in = payload.get("event_markers") or []
    if not isinstance(segments_in, list) or not isinstance(events_in, list):
        raise ValueError("posture_segments and event_markers must be lists")

    cleaned_segments: list[dict[str, Any]] = []
    for idx, seg in enumerate(segments_in):
        if not isinstance(seg, dict):
            raise ValueError(f"posture_segments[{idx}] must be an object")
        start_f = int(seg["start_frame"])
        end_f = int(seg["end_frame"])
        label = str(seg["label"]).strip()
        if start_f < 0 or end_f < start_f:
            raise ValueError(f"Invalid frame range [{start_f}, {end_f}] in posture_segments[{idx}]")
        if label not in ACTION_POSTURE_CLASSES:
            raise ValueError(f"Unsupported posture label '{label}'; expected one of {ACTION_POSTURE_CLASSES}")
        cleaned_segments.append(
            {
                "id": str(seg.get("id") or f"seg_{idx}"),
                "start_frame": start_f,
                "end_frame": end_f,
                "label": label,
                "track_id": int(seg.get("track_id", 1)),
            }
        )

    cleaned_events: list[dict[str, Any]] = []
    for idx, ev in enumerate(events_in):
        if not isinstance(ev, dict):
            raise ValueError(f"event_markers[{idx}] must be an object")
        frame = int(ev["frame"])
        ev_name = str(ev["event"]).strip()
        if frame < 0:
            raise ValueError(f"Negative frame index in event_markers[{idx}]")
        if ev_name not in ACTION_EVENT_NAMES:
            raise ValueError(f"Unsupported action event '{ev_name}'; expected one of {ACTION_EVENT_NAMES}")
        cleaned_events.append(
            {
                "id": str(ev.get("id") or f"ev_{idx}"),
                "frame": frame,
                "event": ev_name,
                "track_id": int(ev.get("track_id", 1)),
                "window_radius": max(2, min(30, int(ev.get("window_radius", 8)))),
            }
        )

    corners_in = payload.get("corner_tags") or {}
    cleaned_corners = {
        str(k): bool(v)
        for k, v in (corners_in.items() if isinstance(corners_in, dict) else [])
    }

    return {
        "dataset": dataset_name,
        "posture_segments": cleaned_segments,
        "event_markers": cleaned_events,
        "corner_tags": cleaned_corners,
        "notes": str(payload.get("notes", "")),
        "updated_at": str(payload.get("updated_at", "")),
    }


def load_action_annotation(dataset_name: str, research_root: Path | None = None) -> dict[str, Any]:
    """Load action posture intervals & event markers for a non-holdout dataset."""
    assert_not_holdout(dataset_name, research_root=research_root)
    resolve_dataset_entry(dataset_name, research_root=research_root)
    ann_path = get_action_annotations_dir(research_root=research_root) / f"{dataset_name}.json"
    if ann_path.is_file():
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        out = _validate_action_payload(dataset_name, data)
    else:
        out = _validate_action_payload(dataset_name, {})
    out["sop_checklist"] = SOP_CORNER_CHECKLIST
    return out


def save_action_annotation(
    dataset_name: str,
    payload: dict[str, Any],
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Validate and save action posture segments and fall/care event markers."""
    assert_not_holdout(dataset_name, research_root=research_root)
    resolve_dataset_entry(dataset_name, research_root=research_root)
    cleaned = _validate_action_payload(dataset_name, payload)
    ann_dir = get_action_annotations_dir(research_root=research_root)
    ann_dir.mkdir(parents=True, exist_ok=True)
    ann_path = ann_dir / f"{dataset_name}.json"
    ann_path.write_text(json.dumps(cleaned, ensure_ascii=False, indent=2), encoding="utf-8")
    cleaned["sop_checklist"] = SOP_CORNER_CHECKLIST
    return cleaned


def scan_action_tracks_summary(
    dataset_name: str,
    max_frames: int = 600,
    research_root: Path | None = None,
) -> dict[str, Any]:
    """Run tracker over prefix frames to list detected tracks for Action Timeline selection."""
    assert_not_holdout(dataset_name, research_root=research_root)
    ds_dir, _ = resolve_dataset_entry(dataset_name, research_root=research_root)
    bins = list_dataset_bins(ds_dir)
    if not bins:
        return {"dataset": dataset_name, "tracks": [], "sampled_frames": 0}

    cfg = get_analytics_config_for_dataset(dataset_name, research_root=research_root)
    detector = MlThermalDetector(cfg) if is_ml_available() else ThermalHumanDetector(cfg)
    tracker = MultiPersonTracker(cfg)

    use_bins = bins[: max(1, min(len(bins), int(max_frames)))]
    track_spans: dict[int, dict[str, Any]] = {}
    for fidx, bpath in enumerate(use_bins):
        frame = parse_bin_frame(bpath, verify_crc=False)
        dets = detector.detect(frame.temp_c.astype(np.float32), dt_s=0.2)
        tracks = tracker.update(dets, dt_s=0.2, ambient_c=detector.last_ambient_c)
        for tr in tracks:
            entry = track_spans.setdefault(
                tr.track_id,
                {"track_id": tr.track_id, "first_frame": fidx, "last_frame": fidx, "count": 0},
            )
            entry["last_frame"] = fidx
            entry["count"] += 1

    return {
        "dataset": dataset_name,
        "sampled_frames": len(use_bins),
        "total_frames": len(bins),
        "tracks": sorted(track_spans.values(), key=lambda t: t["track_id"]),
    }
