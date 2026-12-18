"""Quantitative & visual A/B benchmark comparing heuristic vs lightweight ML kernel."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

_WB_SRC = Path(__file__).resolve().parents[1]
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.dataset_store import analytics_config_from_entry, list_dataset_bins, load_dataset_configs
from ml_train.paths import (
    WORKBENCH_ROOT,
    ensure_thermal_kit_on_path,
    get_annotations_root,
    get_experiments_dir,
    get_research_root,
    get_ts_root,
)
from ml_train.real_pseudo_labels import REAL_CANONICAL_CONFIGS, is_holdout_dataset
ensure_thermal_kit_on_path()

from thermal_kit.analytics import ml_action, ml_detector, ml_runtime
from thermal_kit.analytics.config import AnalyticsConfig
from thermal_kit.analytics.evaluation import run_algorithm_stress_suite
from thermal_kit.analytics.pipeline import ThermalAnalyticsPipeline
from thermal_kit.protocol import HEIGHT, WIDTH, parse_spi_frame
from thermal_kit.recorder import sort_bin_files

OUT_DIR = get_research_root() / "experiments" / "ml_kernel_ab_benchmark"
DEFAULT_MODELS_DIR = WORKBENCH_ROOT / "artifacts" / "models"
SAMPLES_DIR = get_research_root() / "datasets" / "train_batches"


def _thermal_to_rgb(temp_c: np.ndarray) -> np.ndarray:
    t = temp_c.astype(np.float32)
    lo = float(np.percentile(t, 2))
    hi = max(lo + 5.0, float(np.percentile(t, 99.2)))
    v = np.clip((t - lo) / (hi - lo), 0.0, 1.0)
    # Ironbow-like perceptual ramp
    r = np.clip(v * 1.45, 0.0, 1.0)
    g = np.clip((v - 0.30) * 1.45, 0.0, 1.0)
    b = np.clip(0.35 * np.sin(v * np.pi) + np.maximum(0.0, v - 0.72) * 3.0, 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).round().astype(np.uint8)


def _gray_rgb(temp_c: np.ndarray) -> np.ndarray:
    t = temp_c.astype(np.float32)
    lo = float(np.percentile(t, 2))
    hi = max(lo + 5.0, float(np.percentile(t, 99.2)))
    v = (np.clip((t - lo) / (hi - lo), 0.0, 1.0) * 220.0).round().astype(np.uint8)
    return np.stack([v, v, v], axis=-1)


def _tint_mask(base_rgb: np.ndarray, mask: np.ndarray | None, color: tuple[int, int, int], alpha: float = 0.58) -> np.ndarray:
    out = base_rgb.astype(np.float32)
    if mask is not None and mask.any():
        col = np.array(color, dtype=np.float32)
        out[mask] = (1.0 - alpha) * out[mask] + alpha * col
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _parse_hhmmss(bin_path: Path) -> str:
    stem = bin_path.stem
    parts = stem.split("_")
    for p in parts:
        if len(p) == 6 and p.isdigit():
            return f"{p[0:2]}:{p[2:4]}:{p[4:6]}"
    return stem[:16]


def _render_contact_sheet(
    snapshots: list[dict[str, Any]],
    out_path: Path,
    title: str,
) -> None:
    if not snapshots:
        return
    scale = 2
    pw, ph = WIDTH * scale, HEIGHT * scale
    cols = 4
    header_h = 28
    row_h = ph + 24
    canvas = Image.new("RGB", (cols * pw, header_h + len(snapshots) * row_h), (12, 16, 24))
    draw = ImageDraw.Draw(canvas)
    col_titles = [
        "1. Raw Thermal",
        "2. ML Bed / Imprint Mask",
        "3. ML Clean Person Mask",
        "4. Instances + Actions + BedROI",
    ]
    draw.text((8, 6), title, fill=(226, 232, 240))
    for c_i, c_txt in enumerate(col_titles):
        draw.text((c_i * pw + 8, header_h - 14), c_txt, fill=(148, 163, 184))

    for r_i, snap in enumerate(snapshots):
        y_off = header_h + r_i * row_h
        raw_t = snap["temp_c"]
        bed_m = snap["bed_mask"]
        per_m = snap["person_mask"]
        tracks = snap["tracks"]
        bed_roi = snap["bed_roi"]
        meta_lbl = snap["label"]

        p1 = _thermal_to_rgb(raw_t)
        gray = _gray_rgb(raw_t)
        p2 = _tint_mask(gray, bed_m, (56, 189, 248), alpha=0.62)
        p3 = _tint_mask(gray, per_m, (251, 132, 38), alpha=0.65)
        p4 = _tint_mask(_tint_mask(p1, bed_m, (56, 189, 248), 0.25), per_m, (251, 132, 38), 0.30)

        panels = [p1, p2, p3, p4]
        for c_i, arr in enumerate(panels):
            im = Image.fromarray(arr, mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)
            canvas.paste(im, (c_i * pw, y_off))

        # Overlay vectors on column 4 (instances + bed ROI)
        x4 = 3 * pw
        if bed_roi is not None:
            if bed_roi.polygon and len(bed_roi.polygon) >= 3:
                pts = [(x4 + pt[0] * scale, y_off + pt[1] * scale) for pt in bed_roi.polygon]
                draw.polygon(pts, outline=(129, 140, 248))
            else:
                draw.rectangle(
                    [x4 + bed_roi.x0 * scale, y_off + bed_roi.y0 * scale, x4 + bed_roi.x1 * scale, y_off + bed_roi.y1 * scale],
                    outline=(129, 140, 248),
                    width=2,
                )

        for tr in tracks:
            bx0, by0, bx1, by1 = tr["bbox"]
            col = (56, 189, 248)
            if tr.get("fall_state") == "FALL_CONFIRMED":
                col = (239, 68, 68)
            elif tr.get("fall_state") == "FALL_SUSPECTED":
                col = (245, 158, 11)
            elif tr.get("role") == "CAREGIVER":
                col = (192, 132, 252)
            elif tr.get("posture") == "LYING_IN_BED":
                col = (52, 211, 153)
            draw.rectangle(
                [x4 + int(bx0 * scale), y_off + int(by0 * scale), x4 + int(bx1 * scale), y_off + int(by1 * scale)],
                outline=col,
                width=2,
            )
            tag = f"#{tr['id']} {tr['role']} {tr['posture']} {tr['fall_state']}"
            draw.text((x4 + int(bx0 * scale) + 2, max(y_off + 2, y_off + int(by0 * scale) - 12)), tag, fill=col)

        draw.text((8, y_off + ph + 4), meta_lbl, fill=(203, 213, 225))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _run_dataset_pass(
    ds_name: str,
    cfg: AnalyticsConfig,
    *,
    capture_frames: set[int] | None = None,
    capture_fall_window: tuple[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from ml_train.paths import resolve_dataset_dir

    ds_dir = resolve_dataset_dir(ds_name)
    bins = list_dataset_bins(ds_dir)
    if not bins:
        raise FileNotFoundError(f"Dataset '{ds_name}' has no valid .bin frames under {ds_dir}")
    pipe = ThermalAnalyticsPipeline(cfg)

    dts_ms: list[float] = []
    snapshots: list[dict[str, Any]] = []
    max_persons = 0
    zero_person_frames = 0
    total_bed_px = 0
    fall_event_times: list[dict[str, Any]] = []
    prev_ts_ms: int | None = None
    seen_events = 0
    last_fall_snap_idx = -100

    for idx, bpath in enumerate(bins):
        frame = parse_spi_frame(bpath.read_bytes(), verify_crc=False)
        ts_ms = frame.header.timestamp_ms
        if prev_ts_ms is None:
            dt_s = 0.2
        else:
            raw_dt = (ts_ms - prev_ts_ms) / 1000.0
            dt_s = float(np.clip(raw_dt, 0.05, 1.5)) if 0.0 < raw_dt < 10.0 else 0.2
        prev_ts_ms = ts_ms

        t0 = time.perf_counter()
        res = pipe.process_frame(frame, frame_index=idx, dt_override_s=dt_s, extract_matte=False)
        dts_ms.append((time.perf_counter() - t0) * 1000.0)

        p_cnt = int(res["person_count"])
        max_persons = max(max_persons, p_cnt)
        if p_cnt == 0:
            zero_person_frames += 1
        sep = res.get("scene_separation") or {}
        total_bed_px += int(sep.get("bed_pixels", 0))

        cur_events = list(pipe._events)
        hhmmss = _parse_hhmmss(bpath)
        for ev in cur_events[seen_events:]:
            if "FALL" in ev.event_type:
                fall_event_times.append(
                    {
                        "event_type": ev.event_type,
                        "frame_index": ev.frame_index,
                        "wall_time": hhmmss,
                        "timestamp_s": round(ev.timestamp_s, 1),
                        "detail": ev.detail,
                    }
                )
        seen_events = len(cur_events)

        want_capture = bool(capture_frames and idx in capture_frames)
        if (
            not want_capture
            and capture_fall_window is not None
            and capture_fall_window[0] <= hhmmss <= capture_fall_window[1]
            and (idx - last_fall_snap_idx) >= 22
            and len(snapshots) < 6
        ):
            want_capture = True
            last_fall_snap_idx = idx

        if want_capture:
            bed_m = getattr(pipe.detector, "last_bed_mask", None)
            per_m = getattr(pipe.detector, "last_confirmed_human_mask", None)
            snapshots.append(
                {
                    "frame_idx": idx,
                    "wall_time": hhmmss,
                    "temp_c": frame.temp_c.copy(),
                    "bed_mask": bed_m.copy() if bed_m is not None else None,
                    "person_mask": per_m.copy() if per_m is not None else None,
                    "tracks": res["tracks"],
                    "bed_roi": cfg.bed_roi,
                    "label": (
                        f"frame {idx} ({hhmmss}) | backend={res['engine_backend']} | "
                        f"persons={p_cnt} | bed_px={sep.get('bed_pixels', 0)} | fall={res['fall']['state']}"
                    ),
                }
            )

    pipe.ltc.finalize_offline_audit(emit_fn=pipe._emit_event)
    bed_sum = pipe.bed.summary()
    ltc_sum = pipe.ltc.summary(bed_sum)
    summary = {
        "dataset": ds_name,
        "mount_mode": cfg.mount_mode,
        "device_profile": cfg.device_profile,
        "requested_backend": cfg.perception_backend,
        "active_backend": pipe.active_backend,
        "frame_count": len(bins),
        "median_ms": round(float(np.median(dts_ms)), 2) if dts_ms else 0.0,
        "p95_ms": round(float(np.percentile(dts_ms, 95)), 2) if dts_ms else 0.0,
        "confirmed_falls_total": int(pipe.fall.confirmed_falls_total),
        "fall_events": fall_event_times,
        "max_concurrent_persons": int(max_persons),
        "zero_person_frames": int(zero_person_frames),
        "avg_bed_pixels": round(total_bed_px / max(1, len(bins)), 1),
        "bed_occupancy_pct": float(bed_sum.get("bed_occupancy_pct", 0.0)),
        "service_verdict": ltc_sum.get("fake_service", {}).get("verdict"),
        "bedside_care_s": float(ltc_sum.get("fake_service", {}).get("bedside_care_s", 0.0)),
    }
    return summary, snapshots


def _resolve_models_dir(explicit_dir: str | Path | None = None) -> Path:
    """Resolve ONNX model directory: explicit path > workbench artifacts > shipped ts fallback."""
    if explicit_dir is not None:
        resolved = Path(explicit_dir).resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Models directory not found: {resolved}")
        return resolved
    if (DEFAULT_MODELS_DIR / "thermal_scene_v1.onnx").is_file() and (
        DEFAULT_MODELS_DIR / "thermal_action_v1.onnx"
    ).is_file():
        return DEFAULT_MODELS_DIR
    return get_ts_root() / "src" / "thermal_kit" / "analytics" / "models"


@contextlib.contextmanager
def _use_models_dir(models_dir: Path) -> Iterator[None]:
    """Temporarily point thermal_kit runtime singletons at a target candidate models dir."""
    scene_p = Path(models_dir) / "thermal_scene_v1.onnx"
    action_p = Path(models_dir) / "thermal_action_v1.onnx"
    manifest_p = Path(models_dir) / "model_manifest.json"
    ml_runtime.clear_ort_session_cache()
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(ml_runtime, "DEFAULT_SCENE_MODEL_PATH", scene_p))
            stack.enter_context(patch.object(ml_runtime, "DEFAULT_ACTION_MODEL_PATH", action_p))
            stack.enter_context(patch.object(ml_runtime, "DEFAULT_MANIFEST_PATH", manifest_p))
            stack.enter_context(patch.object(ml_detector, "DEFAULT_SCENE_MODEL_PATH", scene_p))
            stack.enter_context(patch.object(ml_action, "DEFAULT_ACTION_MODEL_PATH", action_p))
            yield
    finally:
        ml_runtime.clear_ort_session_cache()


def _evaluate_gates(
    models_dir: Path,
    heur_stress: dict[str, Any],
    ml_stress: dict[str, Any],
    runs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """Compute the 5 automated release gates + Gate 6 pending human sign-off."""
    sys_scripts = str(WORKBENCH_ROOT / "scripts")
    if sys_scripts not in sys.path:
        sys.path.insert(0, sys_scripts)
    from publish_models import validate_candidate_models

    # Gate 1: Export parity + size limits
    gate1_ok = True
    gate1_detail: dict[str, Any] = {}
    try:
        gate1_detail = validate_candidate_models(models_dir)
    except Exception as exc:
        gate1_ok = False
        gate1_detail = {"error": str(exc)}

    # Gate 2: Stress suite parity
    h_pass = int(heur_stress.get("passed_cases") or 0)
    m_pass = int(ml_stress.get("passed_cases") or 0)
    gate2_ok = bool(ml_stress.get("all_passed")) and (m_pass >= h_pass)

    # Gate 3: Holdout zero-shot evaluation
    holdout_ml = [r for r in runs if r.get("is_holdout") and r.get("active_backend") == "ml"]
    holdout_heur = {
        r["dataset"]: r for r in runs if r.get("is_holdout") and r.get("active_backend") == "heuristic"
    }
    gate3_ok = len(holdout_ml) > 0
    for mr in holdout_ml:
        hr = holdout_heur.get(mr["dataset"], {})
        if hr.get("confirmed_falls_total", 0) > 0 and mr.get("confirmed_falls_total", 0) < 1:
            gate3_ok = False

    # Gate 4: Latency budget across ML runs
    ml_runs = [r for r in runs if r.get("active_backend") == "ml"]
    max_med = max((float(r.get("median_ms", 0.0)) for r in ml_runs), default=0.0)
    max_p95 = max((float(r.get("p95_ms", 0.0)) for r in ml_runs), default=0.0)
    gate4_ok = bool(ml_runs) and max_med <= 25.0 and max_p95 <= 45.0

    # Gate 5: Holdout dataset physical & manifest isolation
    leakage_issues: list[str] = []
    manifest_p = models_dir / "model_manifest.json"
    if manifest_p.is_file():
        mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
        for k in ("thermal_scene_v1", "thermal_action_v1"):
            if int((mdata.get(k) or {}).get("holdout_real_leakage", 0)) != 0:
                leakage_issues.append(f"manifest.{k}.holdout_real_leakage != 0")
    ann_root = get_annotations_root()
    if ann_root.is_dir():
        for mf in ann_root.rglob("meta.json"):
            md = json.loads(mf.read_text(encoding="utf-8"))
            dsn = str(md.get("dataset") or md.get("dataset_name") or "")
            if dsn and is_holdout_dataset(dsn):
                leakage_issues.append(f"holdout scene annotation detected: {mf}")
        act_dir = ann_root / "actions"
        if act_dir.is_dir():
            for af in act_dir.glob("*.json"):
                if is_holdout_dataset(af.stem):
                    leakage_issues.append(f"holdout action annotation detected: {af}")
    gate5_ok = len(leakage_issues) == 0

    gates = [
        {
            "id": "gate_1_export_parity",
            "title": "导出体积与 ORT 推理校验",
            "passed": gate1_ok,
            "status": "passed" if gate1_ok else "failed",
            "summary": "Scene <= 2MB, Action <= 0.5MB, 无 sidecar",
            "detail": gate1_detail,
        },
        {
            "id": "gate_2_stress_suite",
            "title": "核心 LTC 算法压测集 (>= Heuristic)",
            "passed": gate2_ok,
            "status": "passed" if gate2_ok else "failed",
            "summary": f"ML {m_pass}/{ml_stress.get('total_cases')} vs Heuristic {h_pass}/{heur_stress.get('total_cases')}",
        },
        {
            "id": "gate_3_holdout_eval",
            "title": "零样本留出集实测 (Fall 检出与分离)",
            "passed": gate3_ok,
            "status": "passed" if gate3_ok else "failed",
            "summary": f"Holdout ML runs={len(holdout_ml)}",
        },
        {
            "id": "gate_4_latency_budget",
            "title": "推理耗时预算 (Median <= 25ms, P95 <= 45ms)",
            "passed": gate4_ok,
            "status": "passed" if gate4_ok else "failed",
            "summary": f"max median={max_med:.2f}ms, max p95={max_p95:.2f}ms",
        },
        {
            "id": "gate_5_holdout_isolation",
            "title": "留出集物理隔离零泄漏校验",
            "passed": gate5_ok,
            "status": "passed" if gate5_ok else "failed",
            "summary": "zero holdout leakage" if gate5_ok else "; ".join(leakage_issues),
        },
        {
            "id": "gate_6_human_signoff",
            "title": "人工抽检四列视觉图组确认",
            "passed": False,
            "status": "pending_human",
            "summary": "需人工核验分离图组后解锁发布",
        },
    ]
    auto_ok = all(g["passed"] for g in gates[:5])
    return gates, auto_ok


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark heuristic vs candidate ONNX ML kernel.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Optional candidate ONNX directory (defaults to artifacts/models when complete, else shipped ts/models).",
    )
    parser.add_argument(
        "--exp-id",
        type=str,
        default=None,
        help="Optional experiment ID under research/experiments/<exp-id>.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for JSON/Markdown report and visual contact sheets.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    elif args.exp_id:
        out_dir = get_experiments_dir() / str(args.exp_id).strip()
    else:
        out_dir = OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    models_dir = _resolve_models_dir(args.models_dir)
    print(f"[bench] Using models_dir: {models_dir}")

    ds_configs = load_dataset_configs()
    contact_sheets: list[str] = []
    runs: list[dict[str, Any]] = []
    with _use_models_dir(models_dir):
        print("[bench] Running Stress Suite A/B (heuristic vs ml)...")
        ml_stress = run_algorithm_stress_suite(seed=2026)
        with patch("thermal_kit.analytics.pipeline.is_ml_available", return_value=False):
            heur_stress = run_algorithm_stress_suite(seed=2026)

        # 1. ASH01202_20261216_1011_1031 (top_down)
        cfg_1011 = (
            analytics_config_from_entry(ds_configs["ASH01202_20261216_1011_1031"])
            if "ASH01202_20261216_1011_1031" in ds_configs
            else REAL_CANONICAL_CONFIGS["ASH01202_20261216_1011_1031"]
        )
        cap_1011 = {120, 1200, 3800, 8200}
        for bk in ("heuristic", "ml"):
            print(f"[bench] Running 1011_1031 ({bk})...")
            s, snaps = _run_dataset_pass(
                "ASH01202_20261216_1011_1031",
                cfg_1011.updated({"perception_backend": bk}),
                capture_frames=cap_1011 if bk == "ml" else None,
            )
            s["is_holdout"] = False
            runs.append(s)
            if bk == "ml":
                sheet_name = "separation_contact_sheet_1011_topdown.png"
                _render_contact_sheet(
                    snaps[:4],
                    out_dir / sheet_name,
                    "ASH01202_20261216_1011_1031 (top_down canonical polygon) - ML Separation",
                )
                if (out_dir / sheet_name).is_file():
                    contact_sheets.append(sheet_name)

        # 2. ASH01202_20261216_135110 (side_angled fixed + portable_ir_service zero-ROI)
        cfg_1351 = (
            analytics_config_from_entry(ds_configs["ASH01202_20261216_135110"])
            if "ASH01202_20261216_135110" in ds_configs
            else REAL_CANONICAL_CONFIGS["ASH01202_20261216_135110"]
        )
        cap_1351 = {20, 180, 360, 540}
        for bk in ("heuristic", "ml"):
            print(f"[bench] Running 135110 fixed ({bk})...")
            s, _ = _run_dataset_pass("ASH01202_20261216_135110", cfg_1351.updated({"perception_backend": bk}))
            s["is_holdout"] = False
            runs.append(s)

        print("[bench] Running 135110 portable_ir_service (bed_roi=None, ml)...")
        cfg_port = AnalyticsConfig(
            mount_mode="side_angled",
            bed_roi=None,
            device_profile="portable_ir_service",
            perception_backend="ml",
        )
        s_port, snaps_port = _run_dataset_pass(
            "ASH01202_20261216_135110",
            cfg_port,
            capture_frames=cap_1351,
        )
        s_port["is_holdout"] = False
        runs.append(s_port)
        sheet_port = "separation_contact_sheet_135110_portable.png"
        _render_contact_sheet(
            snaps_port[:4],
            out_dir / sheet_port,
            "ASH01202_20261216_135110 (portable_ir_service, bed_roi=None) - ML Zero-ROI Separation",
        )
        if (out_dir / sheet_port).is_file():
            contact_sheets.append(sheet_port)

        # 3. Auto-discover ALL zero-shot holdout datasets under datasets/holdout_eval/
        holdout_base = get_research_root() / "datasets" / "holdout_eval"
        holdout_names: list[str] = []
        if holdout_base.is_dir():
            for hd in sorted(holdout_base.iterdir(), key=lambda p: p.name):
                if hd.is_dir() and list_dataset_bins(hd):
                    holdout_names.append(hd.name)
        if not holdout_names:
            holdout_names = ["ASH01202_20261216_135208"]

        for hd_name in holdout_names:
            cfg_hd = (
                REAL_CANONICAL_CONFIGS[hd_name]
                if hd_name in REAL_CANONICAL_CONFIGS
                else (
                    analytics_config_from_entry(ds_configs[hd_name])
                    if hd_name in ds_configs
                    else AnalyticsConfig(mount_mode="side_angled", device_profile="fixed_dual_modal", bed_roi=None)
                )
            )
            cap_hd = {300, 1500} if "135208" in hd_name else {60, 240, 480}
            fall_win = ("13:58:03", "13:58:25") if "135208" in hd_name else None
            for bk in ("heuristic", "ml"):
                print(f"[bench] Running HOLDOUT {hd_name} ({bk})...")
                s, snaps_hold = _run_dataset_pass(
                    hd_name,
                    cfg_hd.updated({"perception_backend": bk}),
                    capture_frames=cap_hd if bk == "ml" else None,
                    capture_fall_window=fall_win if bk == "ml" else None,
                )
                s["is_holdout"] = True
                runs.append(s)
                if bk == "ml":
                    sheet_hd = f"separation_contact_sheet_{hd_name}_holdout.png"
                    _render_contact_sheet(
                        snaps_hold[:4],
                        out_dir / sheet_hd,
                        f"{hd_name} (ZERO-SHOT HOLDOUT) - ML Fall & Bed Separation",
                    )
                    if (out_dir / sheet_hd).is_file():
                        contact_sheets.append(sheet_hd)

    gates, auto_gates_passed = _evaluate_gates(models_dir, heur_stress, ml_stress, runs)
    eval_report = {
        "exp_id": args.exp_id or out_dir.name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_dir": str(models_dir),
        "auto_gates_passed": auto_gates_passed,
        "gates": gates,
        "contact_sheets": contact_sheets,
        "stress_suite": {
            "heuristic": {
                "all_passed": bool(heur_stress.get("all_passed")),
                "passed_cases": heur_stress.get("passed_cases"),
                "total_cases": heur_stress.get("total_cases"),
            },
            "ml": {
                "all_passed": bool(ml_stress.get("all_passed")),
                "passed_cases": ml_stress.get("passed_cases"),
                "total_cases": ml_stress.get("total_cases"),
            },
        },
        "dataset_runs": runs,
    }
    (out_dir / "eval_report.json").write_text(
        json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "generated_at_utc": eval_report["generated_at_utc"],
        "models_dir": str(models_dir),
        "stress_suite": eval_report["stress_suite"],
        "dataset_runs": runs,
    }
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# MI1602 Lightweight ML Kernel v1 — Heuristic vs ML A/B Benchmark",
        "",
        f"Generated: `{summary['generated_at_utc']}`",
        f"Models dir: `{models_dir}`",
        "",
        "## 1. Deterministic Algorithm Stress Suite (`run_algorithm_stress_suite`)",
        "",
        "| Backend | All Passed | Passed / Total Cases |",
        "|---|---|---|",
        f"| `heuristic` | `{heur_stress.get('all_passed')}` | {heur_stress.get('passed_cases')} / {heur_stress.get('total_cases')} |",
        f"| `ml` (ONNX v1) | `{ml_stress.get('all_passed')}` | {ml_stress.get('passed_cases')} / {ml_stress.get('total_cases')} |",
        "",
        "## 2. Real Dataset A/B Benchmark (Including 100% Zero-Shot Holdout `135208`)",
        "",
        "| Dataset | Mode / SKU | Backend | Frames | Median ms | P95 ms | Falls | Bed Occ % | Avg ML Bed px | Service Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in runs:
        lines.append(
            f"| `{r['dataset']}` | `{r['mount_mode']} / {r['device_profile']}` | `{r['active_backend']}` | "
            f"{r['frame_count']} | {r['median_ms']:.2f} | {r['p95_ms']:.2f} | "
            f"{r['confirmed_falls_total']} | {r['bed_occupancy_pct']:.1f}% | {r['avg_bed_pixels']:.0f} | "
            f"`{r['service_verdict']}` |"
        )
    lines.extend(["", "### Holdout `ASH01202_20261216_135208` Fall Event Timestamps", ""])
    for r in runs:
        if "135208" in r["dataset"]:
            lines.append(f"- **`{r['active_backend']}`**: `{r['fall_events']}`")

    lines.extend(
        [
            "",
            "## 3. Visual Person / Bed Separation Contact Sheets",
            "",
            "- `separation_contact_sheet_1011_topdown.png` (`top_down` canonical polygon)",
            "- `separation_contact_sheet_135110_portable.png` (`portable_ir_service` zero-ROI)",
            "- `separation_contact_sheet_135208_holdout_fall.png` (`135208` zero-shot fall holdout)",
            "",
        ]
    )
    (out_dir / "ml_kernel_v1_ab_benchmark.md").write_text("\n".join(lines), encoding="utf-8")
    print("[bench] Saved report to", out_dir)


if __name__ == "__main__":
    main()
