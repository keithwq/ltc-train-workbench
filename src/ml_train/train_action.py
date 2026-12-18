"""Train ThermalActionNet strictly on synthetic trajectories run through frozen SceneNet + Tracker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

_WB_SRC = Path(__file__).resolve().parents[1]
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.paths import WORKBENCH_ROOT, ensure_thermal_kit_on_path, get_ts_root

ensure_thermal_kit_on_path()

from ml_train.dataset_store import (
    assert_not_holdout,
    get_analytics_config_for_dataset,
    list_dataset_bins,
    resolve_dataset_entry,
)
from ml_train.models_torch import ThermalActionNet
from ml_train.paths import WORKBENCH_ROOT, ensure_thermal_kit_on_path, get_research_root, get_ts_root
from ml_train.synth_generator import _render_person, generate_training_sequences
from thermal_kit.analytics.config import AnalyticsConfig
from thermal_kit.analytics.ml_action import (
    ACTION_EVENT_NAMES,
    ACTION_FEATURE_DIM,
    ACTION_POSTURE_CLASSES,
    ACTION_WINDOW_LEN,
    build_track_sequence,
)
from thermal_kit.analytics.ml_detector import MlThermalDetector
from thermal_kit.analytics.simulator import (
    DEFAULT_SCENARIO_BED,
    SCENARIO_META,
    generate_scenario_frames,
)
from thermal_kit.analytics.tracker import MultiPersonTracker
from thermal_kit.protocol import HEIGHT, WIDTH, parse_spi_frame

_CANDIDATE_SCENE = WORKBENCH_ROOT / "artifacts" / "models" / "thermal_scene_v1.onnx"
DEFAULT_SCENE_ONNX = (
    _CANDIDATE_SCENE
    if _CANDIDATE_SCENE.is_file()
    else (get_ts_root() / "src" / "thermal_kit" / "analytics" / "models" / "thermal_scene_v1.onnx")
)
DEFAULT_OUT_MODEL = WORKBENCH_ROOT / "artifacts" / "models" / "thermal_action_v1.onnx"
DEFAULT_MANIFEST = WORKBENCH_ROOT / "artifacts" / "models" / "model_manifest.json"

_POSTURE_TO_IDX = {name: i for i, name in enumerate(ACTION_POSTURE_CLASSES)}


def _collect_synth_sequence_windows(
    scene_onnx_path: Path,
    *,
    num_seqs: int,
    frames_per_seq: int,
    seed: int,
) -> tuple[list[tuple[int, np.ndarray, int, np.ndarray]], list[tuple[int, np.ndarray, int, np.ndarray]]]:
    """Run synthetic sequences through frozen MlThermalDetector + MultiPersonTracker to harvest aligned (16, 18) windows."""
    seqs = generate_training_sequences(
        num_sequences=num_seqs,
        seed=seed,
        include_portable_fraction=0.0,  # portable mode skips action classifier; train on fixed mount modes
        top_down_fraction=0.18,
        frames_per_seq=frames_per_seq,
    )

    n_val = max(4, int(round(len(seqs) * 0.15)))
    train_items: list[tuple[int, np.ndarray, int, np.ndarray]] = []
    val_items: list[tuple[int, np.ndarray, int, np.ndarray]] = []

    for seq_idx, seq in enumerate(seqs):
        det = MlThermalDetector(seq.cfg, model_path=scene_onnx_path)
        trk = MultiPersonTracker(seq.cfg)
        dt_s = 1.0 / max(1.0, seq.fps)
        bucket = val_items if seq_idx < n_val else train_items

        for fr_idx, fr in enumerate(seq.frames):
            dets = det.detect(fr.raw_temp_c, dt_s=dt_s)
            tracks = trk.update(dets, dt_s=dt_s, ambient_c=det.last_ambient_c)
            if not fr.instances or fr_idx < 3:
                continue

            for tr in tracks:
                if tr.missed_frames > 1 or tr.hits < 2:
                    continue
                # Match detected track to nearest GT actor
                best_gt = min(
                    fr.instances,
                    key=lambda g: (tr.cx - g["cx"]) ** 2 + (tr.cy - g["cy"]) ** 2,
                )
                d_px = ((tr.cx - best_gt["cx"]) ** 2 + (tr.cy - best_gt["cy"]) ** 2) ** 0.5
                if d_px > 26.0:
                    continue
                post_idx = _POSTURE_TO_IDX.get(best_gt["posture"], 0)
                act_tgt = np.array(
                    [
                        float(best_gt["fall_impact"]),
                        float(best_gt["fall_down"]),
                        float(best_gt["bed_care"]),
                    ],
                    dtype=np.float32,
                )
                win = build_track_sequence(tr, seq.cfg)
                bucket.append((seq_idx, win, post_idx, act_tgt))

    return train_items, val_items


def _collect_ltc_scenario_windows(
    scene_onnx_path: Path,
) -> list[tuple[int, np.ndarray, int, np.ndarray]]:
    """Run deterministic simulator LTC scenarios (at 5fps & 3fps) through frozen SceneNet + Tracker for calibration."""
    out: list[tuple[int, np.ndarray, int, np.ndarray]] = []
    scenarios = tuple(SCENARIO_META.keys())
    seq_base = 10000
    for sc_i, sc_name in enumerate(scenarios):
        for fps_i, fps in enumerate((5.0, 3.0)):
            raw_frames, cfg = generate_scenario_frames(sc_name, seed=2026 + fps_i)
            det = MlThermalDetector(cfg, model_path=scene_onnx_path)
            trk = MultiPersonTracker(cfg)
            dt_s = 1.0 / fps
            step = 2 if fps == 3.0 else 1

            n_tot = len(raw_frames)
            for idx in range(0, n_tot, step):
                frame = parse_spi_frame(raw_frames[idx], verify_crc=False)
                dets = det.detect(frame.temp_c, dt_s=dt_s)
                tracks = trk.update(dets, dt_s=dt_s, ambient_c=det.last_ambient_c)
                if idx < 4:
                    continue

                for tr in tracks:
                    if tr.missed_frames > 0 or tr.hits < 3:
                        continue
                    win = build_track_sequence(tr, cfg)
                    # Determine physical posture/fall target purely from tracked scenario phase & geometry/bed
                    in_bed = tr.bed_overlap >= cfg.bed_enter_overlap or tr.ml_bed_overlap >= cfg.bed_enter_overlap
                    if sc_name == "sim_ltc_fall_emergency" and tr.cy >= 78.0 and not in_bed and tr.aspect_ratio >= 1.05:
                        post_idx = _POSTURE_TO_IDX["LYING_FLOOR"]
                        # First 1.2s of lying down = impact phase
                        impact = 1.0 if (tr.vy > 8.0 or any(s.vy_px_s > 10.0 for s in list(tr.history)[-6:])) else 0.2
                        act_tgt = np.array([impact, 1.0, 0.0], dtype=np.float32)
                    elif in_bed:
                        if tr.aspect_ratio < 0.78 and tr.orientation_deg < 35.0:
                            post_idx = _POSTURE_TO_IDX["SITTING"]
                        else:
                            post_idx = _POSTURE_TO_IDX["LYING_IN_BED"]
                        act_tgt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
                    else:
                        if tr.aspect_ratio < 0.85:
                            post_idx = _POSTURE_TO_IDX["STANDING"]
                        else:
                            post_idx = _POSTURE_TO_IDX["SITTING"]
                        bed_dist = cfg.bed_roi.distance_to_point(tr.cx, tr.cy) if cfg.bed_roi is not None else 999.0
                        bed_care = 1.0 if (sc_name == "sim_ltc_real_service" and bed_dist <= 24.0) else 0.0
                        act_tgt = np.array([0.0, 0.0, bed_care], dtype=np.float32)

                    out.append((seq_base + sc_i * 10 + fps_i, win, post_idx, act_tgt))

    return out


def _collect_uncalibrated_room_negatives(
    scene_onnx_path: Path,
    *,
    num_seqs: int = 12,
    frames_per_seq: int = 34,
    seed: int = 8808,
) -> list[tuple[int, np.ndarray, int, np.ndarray]]:
    """Generate lower-frame seated/standing/walking negatives with bed_roi=None (uncalibrated room scene)."""
    rng = np.random.default_rng(seed)
    out: list[tuple[int, np.ndarray, int, np.ndarray]] = []
    for s_i in range(num_seqs):
        cfg = AnalyticsConfig(mount_mode="side_angled", bed_roi=None)
        det = MlThermalDetector(cfg, model_path=scene_onnx_path)
        trk = MultiPersonTracker(cfg)
        t_amb = float(rng.uniform(13.5, 22.0))
        post = "SITTING" if (s_i % 2 == 0) else "STANDING"
        cx0 = float(rng.uniform(35.0, 125.0))
        cy0 = float(rng.uniform(66.0, 88.0)) if post == "SITTING" else float(rng.uniform(54.0, 74.0))
        scale = float(rng.uniform(0.85, 1.15))

        for f_i in range(frames_per_seq):
            cx = cx0 + (8.0 * float(np.sin(f_i * 0.25)) if post == "STANDING" else 1.5 * float(np.sin(f_i * 0.2)))
            dp, pm, _, _ = _render_person(
                cx=cx,
                cy=cy0,
                posture=post,
                mount_mode="side_angled",
                t_amb=t_amb,
                scale=scale,
                winter_coat=bool(s_i % 3 == 0),
                lean_dx=float(np.sin(f_i * 0.15) * 3.0),
            )
            frame_t = (np.full((HEIGHT, WIDTH), t_amb, dtype=np.float32) + rng.normal(0.0, 0.22, (HEIGHT, WIDTH)).astype(np.float32))
            frame_t = np.where(pm, np.maximum(frame_t, dp), frame_t)
            dets = det.detect(frame_t, dt_s=0.2)
            tracks = trk.update(dets, dt_s=0.2, ambient_c=det.last_ambient_c)
            if f_i < 4:
                continue
            post_idx = _POSTURE_TO_IDX[post]
            act_tgt = np.array([0.0, 0.0, 0.0], dtype=np.float32)
            for tr in tracks:
                if tr.missed_frames == 0 and tr.hits >= 3:
                    out.append((20000 + s_i, build_track_sequence(tr, cfg), post_idx, act_tgt))
    return out


def _collect_real_action_windows(
    scene_onnx_path: Path,
    action_annotations_dir: Path,
    research_root: Path | None = None,
) -> list[tuple[int, np.ndarray, int, np.ndarray]]:
    """Harvest real (16, 18) track feature windows from action timeline JSONs (oversampled 3x)."""
    action_annotations_dir = Path(action_annotations_dir)
    if not action_annotations_dir.is_dir():
        return []

    collected: list[tuple[int, np.ndarray, int, np.ndarray]] = []
    json_files = sorted(action_annotations_dir.glob("*.json"))
    for ds_idx, jf in enumerate(json_files):
        payload = json.loads(jf.read_text(encoding="utf-8"))
        ds_name = str(payload.get("dataset") or jf.stem).strip()
        assert_not_holdout(ds_name, research_root=research_root)

        segments = payload.get("posture_segments") or []
        events = payload.get("event_markers") or []
        if not segments and not events:
            continue

        ds_dir, _ = resolve_dataset_entry(ds_name, research_root=research_root)
        bins = list_dataset_bins(ds_dir)
        if not bins:
            continue

        cfg = get_analytics_config_for_dataset(ds_name, research_root=research_root)
        det = MlThermalDetector(cfg, model_path=scene_onnx_path)
        trk = MultiPersonTracker(cfg)
        prev_ts_ms: int | None = None

        for fidx, bpath in enumerate(bins):
            frame = parse_spi_frame(bpath.read_bytes(), verify_crc=False)
            ts_ms = frame.header.timestamp_ms
            if prev_ts_ms is None:
                dt_s = 0.2
            else:
                raw_dt = (ts_ms - prev_ts_ms) / 1000.0
                dt_s = float(np.clip(raw_dt, 0.05, 1.5)) if 0.0 < raw_dt < 10.0 else 0.2
            prev_ts_ms = ts_ms

            dets = det.detect(frame.temp_c, dt_s=dt_s)
            tracks = trk.update(dets, dt_s=dt_s, ambient_c=det.last_ambient_c)
            if fidx < 4 or not tracks:
                continue

            for tr in tracks:
                if tr.missed_frames != 0 or tr.hits < 3:
                    continue

                # Match posture segment for this track (or track_id <= 0 wildcard)
                matched_post: str | None = None
                for seg in segments:
                    seg_tid = int(seg.get("track_id", 1))
                    if int(seg["start_frame"]) <= fidx <= int(seg["end_frame"]):
                        if seg_tid <= 0 or seg_tid == tr.track_id or len(tracks) == 1:
                            matched_post = str(seg["label"])

                act_tgt = np.zeros(len(ACTION_EVENT_NAMES), dtype=np.float32)
                has_event = False
                for ev in events:
                    ev_tid = int(ev.get("track_id", 1))
                    rad = int(ev.get("window_radius", 8))
                    if abs(fidx - int(ev["frame"])) <= rad:
                        if ev_tid <= 0 or ev_tid == tr.track_id or len(tracks) == 1:
                            ev_name = str(ev["event"])
                            if ev_name in ACTION_EVENT_NAMES:
                                act_tgt[ACTION_EVENT_NAMES.index(ev_name)] = 1.0
                                has_event = True

                if matched_post is None and not has_event:
                    continue
                post_idx = _POSTURE_TO_IDX.get(matched_post or "LYING_FLOOR", 0)
                seq_feat = build_track_sequence(tr, cfg)
                item = (30000 + ds_idx * 1000 + tr.track_id, seq_feat, post_idx, act_tgt)
                collected.extend([item, item, item])
    return collected


def _evaluate_action(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    tp = np.zeros(4, dtype=np.float64)
    fp = np.zeros(4, dtype=np.float64)
    fn = np.zeros(4, dtype=np.float64)
    fall_tp = 0.0
    fall_fp = 0.0
    fall_fn = 0.0
    with torch.no_grad():
        for xb, yb_p, yb_a in loader:
            p_log, a_log = model(xb)
            p_pred = p_log.argmax(dim=1)
            for c in range(4):
                tp[c] += float(((p_pred == c) & (yb_p == c)).sum().item())
                fp[c] += float(((p_pred == c) & (yb_p != c)).sum().item())
                fn[c] += float(((p_pred != c) & (yb_p == c)).sum().item())

            a_prob = torch.sigmoid(a_log)
            # Fall recall/precision across fall_down >= 0.5
            gt_fall = yb_a[:, 1] >= 0.5
            pr_fall = a_prob[:, 1] >= 0.5
            fall_tp += float((gt_fall & pr_fall).sum().item())
            fall_fp += float((~gt_fall & pr_fall).sum().item())
            fall_fn += float((gt_fall & ~pr_fall).sum().item())

    f1s = []
    for c in range(4):
        denom = 2.0 * tp[c] + fp[c] + fn[c]
        f1s.append(float((2.0 * tp[c]) / max(1.0, denom)))
    fall_rec = float(fall_tp / max(1.0, fall_tp + fall_fn))
    fall_prec = float(fall_tp / max(1.0, fall_tp + fall_fp))
    return {
        "posture_macro_f1": float(np.mean(f1s)),
        "standing_f1": f1s[0],
        "sitting_f1": f1s[1],
        "lying_bed_f1": f1s[2],
        "lying_floor_f1": f1s[3],
        "fall_down_recall": fall_rec,
        "fall_down_precision": fall_prec,
    }


def export_action_onnx(model: ThermalActionNet, out_path: Path) -> float:
    """Export self-contained dynamic-batch ThermalActionNet ONNX model and verify ORT parity."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = out_path.with_suffix(out_path.suffix + ".data")
    if sidecar.exists():
        sidecar.unlink()

    model.eval()
    dummy = torch.randn(2, ACTION_WINDOW_LEN, ACTION_FEATURE_DIM, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["seq"],
            output_names=["posture_logits", "action_logits"],
            dynamic_axes={
                "seq": {0: "batch"},
                "posture_logits": {0: "batch"},
                "action_logits": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
    if sidecar.exists():
        raise RuntimeError(f"Unexpected external ONNX data sidecar emitted: {sidecar}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])

    max_diff = 0.0
    rng = np.random.default_rng(321)
    for n_b in (1, 3):
        arr = rng.normal(0.0, 0.5, size=(n_b, ACTION_WINDOW_LEN, ACTION_FEATURE_DIM)).astype(np.float32)
        with torch.no_grad():
            pt_p, pt_a = [t.cpu().numpy() for t in model(torch.from_numpy(arr))]
        ort_p, ort_a = sess.run(None, {"seq": arr})
        max_diff = max(max_diff, float(np.max(np.abs(pt_p - ort_p))), float(np.max(np.abs(pt_a - ort_a))))
    return max_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ThermalActionNet purely from synthetic runs through frozen SceneNet.")
    parser.add_argument("--scene-model", type=Path, default=DEFAULT_SCENE_ONNX)
    parser.add_argument("--out-model", type=Path, default=DEFAULT_OUT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--num-seqs", type=int, default=56)
    parser.add_argument("--frames-per-seq", type=int, default=36)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument(
        "--real-annotations",
        type=Path,
        default=None,
        help="Optional directory of real action timeline JSONs (datasets/annotations/actions) to mix 3x.",
    )
    args = parser.parse_args()

    if not args.scene_model.is_file():
        raise FileNotFoundError(f"Scene ONNX model missing: {args.scene_model}; run train_scene.py first")

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.perf_counter()
    print(f"[action] Extracting aligned (16, 18) track windows via frozen {args.scene_model.name}...")
    tr_items, val_items = _collect_synth_sequence_windows(
        args.scene_model,
        num_seqs=args.num_seqs,
        frames_per_seq=args.frames_per_seq,
        seed=args.seed,
    )
    ltc_items = _collect_ltc_scenario_windows(args.scene_model)
    neg_items = _collect_uncalibrated_room_negatives(args.scene_model)
    tr_items.extend(ltc_items)
    tr_items.extend(neg_items)

    real_window_count = 0
    if args.real_annotations is not None and args.real_annotations.is_dir():
        real_items = _collect_real_action_windows(args.scene_model, args.real_annotations)
        real_window_count = len(real_items)
        print(f"[action] Collected {real_window_count} real annotated (16, 18) windows (including 3x oversample)")
        tr_items.extend(real_items)

    x_tr = np.stack([it[1] for it in tr_items], axis=0).astype(np.float32)
    p_tr = np.array([it[2] for it in tr_items], dtype=np.int64)
    a_tr = np.stack([it[3] for it in tr_items], axis=0).astype(np.float32)

    x_va = np.stack([it[1] for it in val_items], axis=0).astype(np.float32)
    p_va = np.array([it[2] for it in val_items], dtype=np.int64)
    a_va = np.stack([it[3] for it in val_items], axis=0).astype(np.float32)

    # Class counts & balanced posture CE weights
    counts = np.bincount(p_tr, minlength=4).astype(np.float32)
    inv_w = counts.sum() / np.maximum(counts, 1.0)
    ce_w = torch.from_numpy(np.clip(inv_w / inv_w.mean(), 0.5, 3.0))
    print(f"[action] Train windows={len(x_tr)} (counts={counts.tolist()}), val windows={len(x_va)}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(p_tr), torch.from_numpy(a_tr)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(x_va), torch.from_numpy(p_va), torch.from_numpy(a_va)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = ThermalActionNet()
    ce_fn = nn.CrossEntropyLoss(weight=ce_w)
    pos_w_act = torch.tensor([2.5, 2.0, 2.0], dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    best_score = -1.0
    best_state = None
    best_metrics: dict[str, float] = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for xb, pb, ab in train_loader:
            opt.zero_grad()
            p_log, a_log = model(xb)
            l_p = ce_fn(p_log, pb)
            l_a = F.binary_cross_entropy_with_logits(a_log, ab, pos_weight=pos_w_act)
            loss = l_p + 1.25 * l_a
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1
        sched.step()

        metrics = _evaluate_action(model, val_loader)
        score = 0.55 * metrics["posture_macro_f1"] + 0.45 * (0.6 * metrics["fall_down_recall"] + 0.4 * metrics["fall_down_precision"])
        if ep in (1, 10, 20, 30, args.epochs) or score > best_score:
            print(
                f"[action][ep {ep:02d}/{args.epochs}] loss={ep_loss/max(1,n_b):.4f} "
                f"macroF1={metrics['posture_macro_f1']:.3f} fallRec={metrics['fall_down_recall']:.3f} fallPrec={metrics['fall_down_precision']:.3f}"
            )
        if score >= best_score:
            best_score = score
            best_metrics = metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    max_diff = export_action_onnx(model, args.out_model)
    size_bytes = args.out_model.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)
    print(f"[action] Exported {args.out_model} ({size_mb:.3f} MB), max_abs_diff={max_diff:.2e}")
    if max_diff >= 1e-4:
        raise RuntimeError(f"Action ONNX mismatch: max_abs_diff={max_diff}")
    if size_mb > 0.5:
        raise RuntimeError(f"Action model exceeds 0.5 MB limit: {size_mb:.3f} MB")

    if args.manifest.is_file():
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
    else:
        data = {}
    data["thermal_action_v1"] = {
        "filename": args.out_model.name,
        "params": int(sum(p.numel() for p in model.parameters())),
        "size_bytes": int(size_bytes),
        "opset_version": 17,
        "max_abs_diff": float(max_diff),
        "val_metrics": best_metrics,
        "real_windows": int(real_window_count),
        "train_source": (
            "synthetic_plus_real_action_timelines_through_frozen_scene_v1"
            if real_window_count > 0
            else "100%_synthetic_through_frozen_scene_v1_and_tracker"
        ),
        "holdout_real_leakage": 0,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
