"""Train ThermalSceneNet and export self-contained thermal_scene_v1.onnx + manifest."""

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
from torch.utils.data import DataLoader, Dataset

_WB_SRC = Path(__file__).resolve().parents[1]
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.paths import WORKBENCH_ROOT, ensure_thermal_kit_on_path, get_research_root

ensure_thermal_kit_on_path()

from ml_train.export_prelabels import load_manual_annotations
from ml_train.models_torch import ThermalSceneNet
from ml_train.real_pseudo_labels import (
    HOLDOUT_DATASETS,
    build_keypoint_targets_from_instances,
    extract_real_scene_samples,
)
from ml_train.synth_generator import (
    _encode_targets,
    _render_person,
    generate_training_sequences,
)
from thermal_kit.analytics.config import AnalyticsConfig, BedROI
from thermal_kit.analytics.ml_features import ThermalFeatureExtractor
from thermal_kit.protocol import HEIGHT, WIDTH

DEFAULT_OUT_MODEL = WORKBENCH_ROOT / "artifacts" / "models" / "thermal_scene_v1.onnx"
DEFAULT_MANIFEST = WORKBENCH_ROOT / "artifacts" / "models" / "model_manifest.json"


def _build_close_pair_and_hard_negative_samples(
    seed: int = 99123, num_seqs: int = 24, frames_per_seq: int = 16
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate touching pairs (14-24px spacing) + bright lamps so NMS & offset voting stay razor-sharp."""
    rng = np.random.default_rng(seed)
    y_g, x_g = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    train_s: list[dict[str, Any]] = []
    val_s: list[dict[str, Any]] = []

    for s_idx in range(num_seqs):
        mount = "top_down" if (s_idx % 5 == 0) else "side_angled"
        bed_roi = (
            BedROI(x0=20, y0=50, x1=78, y1=110)
            if mount == "side_angled"
            else BedROI(x0=24, y0=28, x1=96, y1=108)
        )
        cfg = AnalyticsConfig(mount_mode=mount, bed_roi=bed_roi if (s_idx % 3 != 0) else None)
        bed_mask = bed_roi.build_mask()
        ext = ThermalFeatureExtractor(cfg)
        t_amb = float(rng.uniform(14.0, 23.0))
        noise_std = float(rng.uniform(0.18, 0.45))

        # Two close people walking/standing or leaning beside a bright ceiling light
        gap_px = float(rng.uniform(14.0, 24.0))
        mid_x = float(rng.uniform(86.0, 128.0)) if mount == "side_angled" else float(rng.uniform(65.0, 115.0))
        cy_base = float(rng.uniform(54.0, 68.0))
        lamp_x = float(rng.uniform(25.0, 140.0))
        lamp_y = float(rng.uniform(6.0, 18.0))
        lamp_d2 = ((x_g - lamp_x) / 10.0) ** 2 + ((y_g - lamp_y) / 3.5) ** 2
        lamp_heat = float(rng.uniform(22.0, 42.0)) * np.exp(-0.75 * lamp_d2)

        seq_bucket = val_s if (s_idx % 6 == 5) else train_s
        for f_i in range(frames_per_seq):
            dx_osc = 4.0 * math_sin(f_i * 0.3)
            temp = np.full((HEIGHT, WIDTH), t_amb, dtype=np.float32) + lamp_heat
            # Mild cooling imprint on bed
            bys, bxs = np.where(bed_mask)
            if len(bxs) > 0:
                bx, by = float(bxs.mean()), float(bys.mean())
                b_d2 = ((x_g - bx) / 14.0) ** 2 + ((y_g - by) / 8.0) ** 2
                temp += np.where(bed_mask, 5.5 * np.exp(-0.5 * b_d2), 0.0)

            insts: list[dict[str, Any]] = []
            # Skip actors on first/last empty distractors for pure lamp negative samples
            if s_idx % 4 != 3:
                for p_sign in (-1.0, 1.0):
                    px = mid_x + p_sign * (gap_px * 0.5) + dx_osc
                    py = cy_base + (2.0 if p_sign > 0 else -1.0)
                    dp, pm, hx, hy = _render_person(
                        cx=px,
                        cy=py,
                        posture="STANDING",
                        mount_mode=mount,
                        t_amb=t_amb,
                        scale=float(rng.uniform(0.88, 1.08)),
                        winter_coat=bool(s_idx % 2 == 1),
                        lean_dx=-p_sign * 2.5 if gap_px < 18.0 else 0.0,
                        facing_sign=-p_sign,
                    )
                    temp = np.where(pm, np.maximum(temp, dp), temp)
                    ys_p, xs_p = np.where(pm)
                    if len(xs_p) > 0:
                        insts.append(
                            {
                                "cx": float(xs_p.mean()),
                                "cy": float(ys_p.mean()),
                                "head_x": float(hx),
                                "head_y": float(hy),
                                "mask": pm,
                            }
                        )

            raw_t = (temp + rng.normal(0.0, noise_std, size=(HEIGHT, WIDTH))).astype(np.float32)
            sem_mask, center_hm, offset_map, offset_weight = _encode_targets(insts, bed_mask)
            pkt = ext.extract(raw_t, dt_s=0.2)
            ext.update_state(pkt, (sem_mask == 2).astype(np.float32), (sem_mask == 1).astype(np.float32), dt_s=0.2)
            if f_i >= 3:
                seq_bucket.append(
                    {
                        "x": pkt.tensor.copy(),
                        "sem_mask": sem_mask,
                        "center_hm": center_hm,
                        "offset_map": offset_map,
                        "offset_weight": offset_weight,
                        "weight": 1.4,
                    }
                )
    return train_s, val_s


def math_sin(x: float) -> float:
    return float(np.sin(x))


class SceneDataset(Dataset):
    """Dataset supporting hflip augmentation (with offset_dx negation) and 50% bed_prior dropout."""

    def __init__(
        self,
        samples: list[dict[str, Any]],
        *,
        augment: bool = False,
        bed_prior_dropout: float = 0.5,
        seed: int = 123,
    ) -> None:
        self.samples = samples
        self.augment = augment
        self.bed_prior_dropout = bed_prior_dropout
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        x = s["x"].copy()
        sem = s["sem_mask"].copy()
        hm = s["center_hm"].copy()
        off = s["offset_map"].copy()
        ow = s["offset_weight"].copy()
        kp_w = float(s.get("kp_weight", 1.0))

        if self.augment:
            if self.rng.random() < 0.5:
                x = x[:, :, ::-1].copy()
                sem = sem[:, ::-1].copy()
                hm = hm[:, :, ::-1].copy()
                off = off[:, :, ::-1].copy()
                off[0] = -off[0]
                ow = ow[:, ::-1].copy()
            if self.rng.random() < self.bed_prior_dropout:
                x[5].fill(0.0)
            # Mild radiometric channel jitter on sensor normalization channels
            if self.rng.random() < 0.5:
                scale = float(self.rng.uniform(0.92, 1.08))
                x[0] = np.clip(x[0] * scale, -0.5, 1.5)
                x[1] = np.clip(x[1] * scale, -0.5, 1.5)

        return (
            torch.from_numpy(x),
            torch.from_numpy(sem),
            torch.from_numpy(hm),
            torch.from_numpy(off),
            torch.from_numpy(ow),
            torch.tensor(kp_w, dtype=torch.float32),
        )


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, classes: tuple[int, ...] = (1, 2)) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    valid = (target != -100).unsqueeze(1)
    loss = logits.new_tensor(0.0)
    eps = 1e-4
    for cls_id in classes:
        tgt_c = ((target == cls_id).unsqueeze(1) & valid).float()
        prob_c = probs[:, cls_id : cls_id + 1] * valid.float()
        inter = (prob_c * tgt_c).sum(dim=(1, 2, 3))
        denom = prob_c.sum(dim=(1, 2, 3)) + tgt_c.sum(dim=(1, 2, 3))
        dice = 1.0 - (2.0 * inter + eps) / (denom + eps)
        has_pos = (tgt_c.sum(dim=(1, 2, 3)) > 0.5).float()
        # Penalize false positives even when target has 0 pixels of this class
        loss = loss + torch.where(has_pos > 0, dice, prob_c.mean(dim=(1, 2, 3)) * 2.0).mean()
    return loss / float(len(classes))


def _evaluate_val(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    inter = np.zeros(3, dtype=np.float64)
    union = np.zeros(3, dtype=np.float64)
    hm_losses: list[float] = []
    off_losses: list[float] = []
    with torch.no_grad():
        for xb, sem_b, hm_b, off_b, ow_b, _kp_w in loader:
            sem_p, hm_p, off_p = model(xb)
            pred = sem_p.argmax(dim=1)
            valid = sem_b != -100
            for c in range(3):
                p_c = (pred == c) & valid
                t_c = (sem_b == c) & valid
                inter[c] += float((p_c & t_c).sum().item())
                union[c] += float((p_c | t_c).sum().item())
            hm_losses.append(float(F.binary_cross_entropy_with_logits(hm_p, hm_b).item()))
            if float(ow_b.sum().item()) > 0:
                w = ow_b.unsqueeze(1)
                ol = (F.smooth_l1_loss(off_p, off_b, beta=0.05, reduction="none") * w).sum() / w.sum().clamp_min(1.0)
                off_losses.append(float(ol.item()))
    ious = [float(inter[c] / max(1.0, union[c])) for c in range(3)]
    return {
        "bg_iou": ious[0],
        "bed_iou": ious[1],
        "person_iou": ious[2],
        "miou": float(np.mean(ious)),
        "hm_bce": float(np.mean(hm_losses)) if hm_losses else 0.0,
        "offset_l1": float(np.mean(off_losses)) if off_losses else 0.0,
    }


def _fuse_model_for_export(model: ThermalSceneNet) -> None:
    model.eval()
    # Trace/export with opset_version=17 & dynamo=False cleanly inline constants without .onnx.data sidecar


def export_scene_onnx(model: ThermalSceneNet, out_path: Path) -> tuple[float, float]:
    """Export self-contained ONNX file and check PyTorch vs ORT numerical parity."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = out_path.with_suffix(out_path.suffix + ".data")
    if sidecar.exists():
        sidecar.unlink()

    model.eval()
    dummy = torch.randn(1, 6, HEIGHT, WIDTH, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(out_path),
            input_names=["x"],
            output_names=["sem_logits", "center_logits", "offset_map"],
            opset_version=17,
            dynamo=False,
        )
    if sidecar.exists():
        raise RuntimeError(f"Unexpected external ONNX data sidecar emitted: {sidecar}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(out_path), sess_options=so, providers=["CPUExecutionProvider"])

    test_in = np.random.default_rng(777).normal(0.0, 0.6, size=(1, 6, HEIGHT, WIDTH)).astype(np.float32)
    with torch.no_grad():
        pt_out = [t.cpu().numpy() for t in model(torch.from_numpy(test_in))]
    ort_out = sess.run(None, {"x": test_in})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))

    # Measure CPU single-thread median latency across 50 runs
    for _ in range(8):
        sess.run(None, {"x": test_in})
    times_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        sess.run(None, {"x": test_in})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times_ms))
    return max_diff, median_ms


def _update_manifest(manifest_path: Path, entry_key: str, payload: dict[str, Any]) -> None:
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        data = {}
    data[entry_key] = payload
    data["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ThermalSceneNet and export thermal_scene_v1.onnx.")
    parser.add_argument("--num-synth-seqs", type=int, default=48)
    parser.add_argument("--frames-per-seq", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--samples-root", type=Path, default=get_research_root() / "datasets" / "train_batches")
    parser.add_argument("--real-annotations", type=Path, default=get_research_root() / "datasets" / "annotations")
    parser.add_argument("--out-model", type=Path, default=DEFAULT_OUT_MODEL)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t_start = time.perf_counter()
    print(f"[scene] Generating {args.num_synth_seqs} synthetic sequences...")
    seqs = generate_training_sequences(
        num_sequences=args.num_synth_seqs,
        seed=args.seed,
        frames_per_seq=args.frames_per_seq,
    )
    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []

    n_val_seqs = max(4, int(round(len(seqs) * 0.15)))
    for idx, seq in enumerate(seqs):
        bucket = val_samples if idx < n_val_seqs else train_samples
        for f_i, fr in enumerate(seq.frames):
            # Skip first 2 cold-boot frames where bg hadn't seen 1 step yet, or keep half
            if f_i == 0 and idx % 2 == 0:
                continue
            bucket.append(
                {
                    "x": fr.x,
                    "sem_mask": fr.sem_mask,
                    "center_hm": fr.center_hm,
                    "offset_map": fr.offset_map,
                    "offset_weight": fr.offset_weight,
                }
            )

    cp_train, cp_val = _build_close_pair_and_hard_negative_samples(seed=args.seed + 17)
    train_samples.extend(cp_train)
    val_samples.extend(cp_val)

    real_train, real_val = extract_real_scene_samples(
        args.samples_root, max_per_dataset=140, stride=5, val_fraction=0.15
    )
    print(f"[scene] Real pseudo-label frames (non-holdout): train={len(real_train)}, val={len(real_val)}")
    # Upweight clean real samples 2x in training so real sensor spectrum calibrates strongly
    train_samples.extend(real_train)
    train_samples.extend(real_train)
    val_samples.extend(real_val)

    if args.real_annotations is not None and args.real_annotations.is_dir():
        manual = load_manual_annotations(args.real_annotations, require_verified=True)
        if not manual:
            manual = load_manual_annotations(args.real_annotations, require_verified=False)
        npz_count = sum(1 for m in manual if m.get("x") is not None)
        kp_count = 0
        print(f"[scene] Loaded {len(manual)} manual samples (6ch features.npz={npz_count})")
        ext_tmp = ThermalFeatureExtractor(AnalyticsConfig())
        for m in manual:
            meta = m["meta"]
            sem = m["sem_mask"]
            x_tensor = m.get("x")
            if x_tensor is None:
                raw_vis_p = m["sample_dir"] / "raw_vis.png"
                if not raw_vis_p.is_file():
                    continue
                from PIL import Image

                gray = np.asarray(Image.open(raw_vis_p).convert("L"), dtype=np.float32) / 255.0
                lo_c = float(meta.get("lo_c", 14.0))
                hi_c = float(meta.get("hi_c", 34.0))
                pseudo_t = lo_c + gray * max(4.0, hi_c - lo_c)
                ext_tmp.reset()
                x_tensor = ext_tmp.extract(pseudo_t, dt_s=0.2).tensor.copy()
            else:
                x_tensor = np.asarray(x_tensor, dtype=np.float32).copy()

            center_hm, offset_map, offset_weight, kp_weight = build_keypoint_targets_from_instances(
                sem,
                meta.get("instances") or [],
            )
            if kp_weight > 0.0:
                kp_count += 1
            sample = {
                "x": x_tensor,
                "sem_mask": sem,
                "center_hm": center_hm,
                "offset_map": offset_map,
                "offset_weight": offset_weight,
                "kp_weight": kp_weight,
            }
            train_samples.extend([sample, sample, sample])
        print(f"[scene] Manual keypoint-supervised samples={kp_count}/{len(manual)}")

    print(f"[scene] Total samples: train={len(train_samples)}, val={len(val_samples)}")
    train_ds = SceneDataset(train_samples, augment=True, bed_prior_dropout=0.5, seed=args.seed + 1)
    val_ds = SceneDataset(val_samples, augment=False, bed_prior_dropout=0.0, seed=args.seed + 2)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = ThermalSceneNet()
    ce_weights = torch.tensor([0.65, 1.80, 3.20], dtype=torch.float32)
    ce_loss_fn = nn.CrossEntropyLoss(weight=ce_weights, ignore_index=-100)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    best_score = -1.0
    best_state = None
    best_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for xb, sem_b, hm_b, off_b, ow_b, kp_wb in train_loader:
            opt.zero_grad()
            sem_p, hm_p, off_p = model(xb)
            l_ce = ce_loss_fn(sem_p, sem_b)
            l_dice = _soft_dice_loss(sem_p, sem_b, classes=(1, 2))

            pos_w = 1.0 + 6.0 * (hm_b ** 2)
            hm_mask = kp_wb.view(-1, 1, 1, 1)
            l_hm = (F.binary_cross_entropy_with_logits(hm_p, hm_b, reduction="none") * pos_w * hm_mask).sum() / (
                hm_mask.sum().clamp_min(1.0) * hm_b.shape[1] * hm_b.shape[2] * hm_b.shape[3]
            )

            w_off = ow_b.unsqueeze(1) * hm_mask
            off_denom = w_off.sum().clamp_min(1.0)
            l_off = (F.smooth_l1_loss(off_p, off_b, beta=0.05, reduction="none") * w_off).sum() / off_denom

            loss = 1.0 * l_ce + 1.0 * l_dice + 2.5 * l_hm + 3.0 * l_off
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        metrics = _evaluate_val(model, val_loader)
        score = 0.50 * metrics["person_iou"] + 0.35 * metrics["bed_iou"] + 0.15 * metrics["bg_iou"]
        print(
            f"[scene][ep {epoch:02d}/{args.epochs}] loss={ep_loss/max(1,n_batches):.4f} "
            f"val_mIoU={metrics['miou']:.3f} (bg={metrics['bg_iou']:.3f}, bed={metrics['bed_iou']:.3f}, "
            f"person={metrics['person_iou']:.3f}) hm_bce={metrics['hm_bce']:.4f} off_l1={metrics['offset_l1']:.4f}"
        )
        if score > best_score:
            best_score = score
            best_metrics = metrics
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    _fuse_model_for_export(model)
    max_diff, median_ms = export_scene_onnx(model, args.out_model)
    size_bytes = args.out_model.stat().st_size
    size_mb = size_bytes / (1024.0 * 1024.0)

    print(
        f"[scene] Exported {args.out_model} ({size_mb:.3f} MB), "
        f"PyTorch-vs-ORT max_abs_diff={max_diff:.2e}, CPU 1T median={median_ms:.2f} ms"
    )
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX export numerical mismatch: max_abs_diff={max_diff}")
    if size_mb > 2.0:
        raise RuntimeError(f"Scene model exceeds 2.0 MB limit: {size_mb:.3f} MB")

    holdout_eval_dir = get_research_root() / "datasets" / "holdout_eval"
    holdout_names = set(HOLDOUT_DATASETS)
    if holdout_eval_dir.is_dir():
        holdout_names.update(p.name for p in holdout_eval_dir.iterdir() if p.is_dir())
    real_train_names = sorted(
        {str(s["dataset_name"]) for s in (real_train + real_val) if s.get("dataset_name")}
    )

    _update_manifest(
        args.manifest,
        "thermal_scene_v1",
        {
            "filename": args.out_model.name,
            "params": int(sum(p.numel() for p in model.parameters())),
            "size_bytes": int(size_bytes),
            "opset_version": 17,
            "max_abs_diff": float(max_diff),
            "cpu_1t_median_ms": round(median_ms, 2),
            "val_metrics": best_metrics,
            "holdout_excluded": sorted(holdout_names),
            "real_train_datasets": real_train_names,
            "train_seconds": round(time.perf_counter() - t_start, 1),
        },
    )


if __name__ == "__main__":
    main()
