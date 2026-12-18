"""Physics-accurate synthetic MI1602 (160x120) thermal sequence generator for ML training."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_WB_SRC = Path(__file__).resolve().parents[1]
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.paths import ensure_thermal_kit_on_path

ensure_thermal_kit_on_path()

from thermal_kit.analytics.config import AnalyticsConfig, BedROI
from thermal_kit.analytics.ml_features import ThermalFeatureExtractor
from thermal_kit.protocol import HEIGHT, WIDTH

_HALF_H = HEIGHT // 2
_HALF_W = WIDTH // 2
_Y_GRID, _X_GRID = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
_HY_GRID, _HX_GRID = np.mgrid[0:_HALF_H, 0:_HALF_W].astype(np.float32)
_FULL_X_AT_HALF = _HX_GRID * 2.0 + 0.5
_FULL_Y_AT_HALF = _HY_GRID * 2.0 + 0.5


@dataclass(slots=True)
class SynthFrameSample:
    """Single synthetic thermal frame + dense pixel/instance ground truth."""

    x: np.ndarray              # float32 (6, 120, 160)
    raw_temp_c: np.ndarray     # float32 (120, 160)
    sem_mask: np.ndarray       # int64 (120, 160) in {0=bg, 1=bed, 2=person}
    center_hm: np.ndarray      # float32 (2, 60, 80) [center, head]
    offset_map: np.ndarray     # float32 (2, 60, 80) [dx/40, dy/40]
    offset_weight: np.ndarray  # float32 (60, 80)
    mount_mode: str
    device_profile: str
    scenario_tag: str
    bed_roi: BedROI | None
    instances: list[dict[str, Any]]


@dataclass(slots=True)
class SynthSequence:
    """Chronological synthetic sequence preserving temporal continuity."""

    seq_id: int
    mount_mode: str
    device_profile: str
    scenario_tag: str
    cfg: AnalyticsConfig
    fps: float
    frames: list[SynthFrameSample]


def _rotated_rect_polygon(
    cx: float, cy: float, w: float, h: float, angle_deg: float
) -> list[list[int]]:
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw, hh = w * 0.5, h * 0.5
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    poly: list[list[int]] = []
    for dx, dy in corners:
        px = int(round(max(2.0, min(WIDTH - 3.0, cx + dx * ca - dy * sa))))
        py = int(round(max(2.0, min(HEIGHT - 3.0, cy + dx * sa + dy * ca))))
        poly.append([px, py])
    return poly


def _make_bed_roi(
    rng: np.random.Generator, mount_mode: str, *, portable_no_roi: bool = False
) -> tuple[BedROI | None, np.ndarray]:
    """Create canonical or oblique bed geometry and exact physical bed pixel mask."""
    if mount_mode == "top_down":
        cx = float(rng.uniform(55.0, 105.0))
        cy = float(rng.uniform(52.0, 82.0))
        bw = float(rng.uniform(46.0, 64.0))
        bh = float(rng.uniform(76.0, 96.0))
        angle = float(rng.uniform(-45.0, 45.0))
        poly = _rotated_rect_polygon(cx, cy, bw, bh, angle)
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        physical_roi = BedROI(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), polygon=poly)
    else:
        # Side-angled bed on either left or right side, with mild oblique perspective +/-25 deg
        on_left = bool(rng.random() < 0.72)
        cx = float(rng.uniform(36.0, 60.0)) if on_left else float(rng.uniform(98.0, 124.0))
        cy = float(rng.uniform(68.0, 86.0))
        bw = float(rng.uniform(44.0, 66.0))
        bh = float(rng.uniform(46.0, 74.0))
        angle = float(rng.uniform(-22.0, 22.0))
        if abs(angle) < 4.0:
            x0 = int(max(2, round(cx - bw * 0.5)))
            y0 = int(max(18, round(cy - bh * 0.5)))
            x1 = int(min(WIDTH - 3, round(cx + bw * 0.5)))
            y1 = int(min(HEIGHT - 3, round(cy + bh * 0.5)))
            physical_roi = BedROI(x0=x0, y0=y0, x1=x1, y1=y1)
        else:
            poly = _rotated_rect_polygon(cx, cy, bw, bh, angle)
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            physical_roi = BedROI(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys), polygon=poly)

    bed_mask = physical_roi.build_mask()
    exposed_roi = None if portable_no_roi else physical_roi
    return exposed_roi, bed_mask


def _gaussian_ellipse(
    cx: float, cy: float, rx: float, ry: float, angle_deg: float = 0.0
) -> np.ndarray:
    dx = _X_GRID - cx
    dy = _Y_GRID - cy
    if abs(angle_deg) > 1e-3:
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        xr = dx * ca + dy * sa
        yr = -dx * sa + dy * ca
    else:
        xr, yr = dx, dy
    return (xr / max(1.0, rx)) ** 2 + (yr / max(1.0, ry)) ** 2


def _render_person(
    *,
    cx: float,
    cy: float,
    posture: str,
    mount_mode: str,
    t_amb: float,
    scale: float = 1.0,
    winter_coat: bool = False,
    blanket_cover: bool = False,
    lean_dx: float = 0.0,
    facing_sign: float = 1.0,
    bed_angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Render one human thermal contribution field + exact pixel mask + (head_x, head_y)."""
    delta = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)

    if posture in ("lying_h", "LYING_IN_BED", "LYING_FLOOR"):
        ang = bed_angle_deg if posture == "LYING_IN_BED" else float(0.0 if mount_mode == "side_angled" else bed_angle_deg)
        rad = math.radians(ang)
        head_x = cx - facing_sign * 16.0 * scale * math.cos(rad)
        head_y = cy - facing_sign * 16.0 * scale * math.sin(rad)
        # Torso + legs ellipse
        d2_body = _gaussian_ellipse(cx + facing_sign * 3.0 * scale * math.cos(rad), cy + facing_sign * 3.0 * scale * math.sin(rad), 18.0 * scale, 7.2 * scale, ang)
        d2_head = _gaussian_ellipse(head_x, head_y, 5.2 * scale, 4.8 * scale, ang)
        body_mask = d2_body <= 1.0
        head_mask = d2_head <= 1.0
        mask = body_mask | head_mask

        torso_boost = (2.8 if blanket_cover else (4.2 if winter_coat else 10.5))
        body_temp = t_amb + torso_boost * np.exp(-0.55 * d2_body) + 2.0
        head_temp = np.minimum(38.5, t_amb + 13.5 * np.exp(-0.65 * d2_head) + 2.5)
        delta = np.where(body_mask, np.maximum(delta, body_temp), delta)
        delta = np.where(head_mask, np.maximum(delta, head_temp), delta)
        return delta, mask, head_x, head_y

    if posture == "foreshortened_fall":
        head_x = cx + facing_sign * 3.5 * scale
        head_y = cy - 7.0 * scale
        d2_body = _gaussian_ellipse(cx, cy + 2.5 * scale, 10.5 * scale, 9.5 * scale, 20.0 * facing_sign)
        d2_head = _gaussian_ellipse(head_x, head_y, 5.0 * scale, 4.6 * scale, 0.0)
        body_mask = d2_body <= 1.0
        head_mask = d2_head <= 1.0
        mask = body_mask | head_mask
        torso_boost = 5.0 if winter_coat else 10.8
        delta = np.where(body_mask, np.maximum(delta, t_amb + torso_boost * np.exp(-0.55 * d2_body) + 2.0), delta)
        delta = np.where(head_mask, np.maximum(delta, np.minimum(38.2, t_amb + 13.0 * np.exp(-0.65 * d2_head) + 2.5)), delta)
        return delta, mask, head_x, head_y

    if mount_mode == "top_down" and posture in ("STANDING", "SITTING", "BENDING"):
        head_x = cx + lean_dx * 0.4
        head_y = cy - 2.0 * scale
        rx = (10.5 if posture == "STANDING" else 11.5) * scale
        ry = (8.5 if posture == "STANDING" else 9.5) * scale
        d2_body = _gaussian_ellipse(cx, cy, rx, ry, 0.0)
        d2_head = _gaussian_ellipse(head_x, head_y, 5.0 * scale, 5.0 * scale, 0.0)
        body_mask = d2_body <= 1.0
        head_mask = d2_head <= 1.0
        mask = body_mask | head_mask
        torso_boost = 3.8 if winter_coat else 9.8
        delta = np.where(body_mask, np.maximum(delta, t_amb + torso_boost * np.exp(-0.55 * d2_body) + 2.0), delta)
        delta = np.where(head_mask, np.maximum(delta, np.minimum(38.0, t_amb + 13.2 * np.exp(-0.65 * d2_head) + 2.5)), delta)
        return delta, mask, head_x, head_y

    # Side-angled upright / sitting / bending
    if posture == "SITTING":
        torso_h, torso_w = 13.0 * scale, 8.2 * scale
        head_x = cx + lean_dx * 0.45
        head_y = cy - 13.5 * scale
        legs_cx, legs_cy = cx + facing_sign * 7.5 * scale, cy + 9.0 * scale
        d2_legs = _gaussian_ellipse(legs_cx, legs_cy, 7.5 * scale, 4.5 * scale, 12.0 * facing_sign)
    elif posture == "BENDING":
        torso_h, torso_w = 11.5 * scale, 9.2 * scale
        head_x = cx + facing_sign * 9.0 * scale
        head_y = cy - 6.5 * scale
        d2_legs = _gaussian_ellipse(cx - facing_sign * 2.0 * scale, cy + 12.0 * scale, 6.2 * scale, 8.5 * scale, 0.0)
    else:  # STANDING
        torso_h, torso_w = 19.5 * scale, 7.5 * scale
        head_x = cx + lean_dx * 0.65
        head_y = cy - 20.5 * scale
        d2_legs = _gaussian_ellipse(cx, cy + 16.0 * scale, 5.8 * scale, 9.5 * scale, 0.0)

    ang = float(np.clip(lean_dx * 2.2, -32.0, 32.0))
    d2_body = _gaussian_ellipse(cx + lean_dx * 0.25, cy - 1.5 * scale, torso_w, torso_h, ang)
    d2_head = _gaussian_ellipse(head_x, head_y, 4.8 * scale, 5.2 * scale, 0.0)
    body_mask = d2_body <= 1.0
    head_mask = d2_head <= 1.0
    legs_mask = d2_legs <= 1.0
    mask = body_mask | head_mask | legs_mask

    torso_boost = 3.2 if winter_coat else 10.0
    leg_boost = 2.6 if winter_coat else 7.2
    delta = np.where(legs_mask, np.maximum(delta, t_amb + leg_boost * np.exp(-0.6 * d2_legs) + 1.6), delta)
    delta = np.where(body_mask, np.maximum(delta, t_amb + torso_boost * np.exp(-0.55 * d2_body) + 2.0), delta)
    delta = np.where(head_mask, np.maximum(delta, np.minimum(38.5, t_amb + 13.6 * np.exp(-0.65 * d2_head) + 2.5)), delta)

    # Exposed warm hands on caregiver or winter sleeper
    if winter_coat or abs(lean_dx) > 3.5:
        hand_x = cx + (lean_dx * 1.15 if abs(lean_dx) > 3.5 else facing_sign * 8.5 * scale)
        hand_y = cy - 2.0 * scale
        d2_hand = _gaussian_ellipse(hand_x, hand_y, 3.2 * scale, 2.8 * scale, 0.0)
        hand_mask = d2_hand <= 1.0
        mask |= hand_mask
        delta = np.where(hand_mask, np.maximum(delta, np.minimum(36.0, t_amb + 10.5 * np.exp(-0.7 * d2_hand) + 2.0)), delta)

    return delta, mask, head_x, head_y


def _splat_gaussian(hm: np.ndarray, ch: int, fx: float, fy: float, sigma: float = 1.8) -> None:
    hx = fx * 0.5
    hy = fy * 0.5
    d2 = (_HX_GRID - hx) ** 2 + (_HY_GRID - hy) ** 2
    g = np.exp(-0.5 * d2 / (sigma * sigma)).astype(np.float32)
    hm[ch] = np.maximum(hm[ch], g)


def _encode_targets(
    inst_records: list[dict[str, Any]],
    bed_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build pixel-level sem_mask (120x160), center_hm (2x60x80), offset_map (2x60x80), offset_weight."""
    sem_mask = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
    sem_mask[bed_mask] = 1

    owner_map = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
    for k, rec in enumerate(inst_records):
        pm: np.ndarray = rec["mask"]
        if int(pm.sum()) < 16:
            continue
        sem_mask[pm] = 2
        owner_map[pm] = k

    center_hm = np.zeros((2, _HALF_H, _HALF_W), dtype=np.float32)
    offset_map = np.zeros((2, _HALF_H, _HALF_W), dtype=np.float32)
    offset_weight = np.zeros((_HALF_H, _HALF_W), dtype=np.float32)

    # Half-resolution ownership: pick first foreground instance covering 2x2 block
    half_owner = np.full((_HALF_H, _HALF_W), -1, dtype=np.int32)
    for dy in (0, 1):
        for dx in (0, 1):
            sub = owner_map[dy::2, dx::2]
            fill = (half_owner < 0) & (sub >= 0)
            half_owner[fill] = sub[fill]

    for k, rec in enumerate(inst_records):
        if int(rec["mask"].sum()) < 16:
            continue
        cx, cy = float(rec["cx"]), float(rec["cy"])
        hx, hy = float(rec["head_x"]), float(rec["head_y"])
        _splat_gaussian(center_hm, 0, cx, cy, sigma=1.9)
        _splat_gaussian(center_hm, 1, hx, hy, sigma=1.6)
        sel = half_owner == k
        if np.any(sel):
            offset_map[0, sel] = (cx - _FULL_X_AT_HALF[sel]) / 40.0
            offset_map[1, sel] = (cy - _FULL_Y_AT_HALF[sel]) / 40.0
            offset_weight[sel] = 1.0

    return sem_mask, center_hm, offset_map, offset_weight


def generate_training_sequences(
    num_sequences: int = 36,
    seed: int = 20261216,
    *,
    include_portable_fraction: float = 0.15,
    top_down_fraction: float = 0.15,
    frames_per_seq: int = 40,
) -> list[SynthSequence]:
    """Generate physics-backed synthetic sequences covering fixed, portable, and top-down scenarios."""
    rng = np.random.default_rng(seed)
    sequences: list[SynthSequence] = []

    n_portable = max(1, int(round(num_sequences * include_portable_fraction)))
    n_top = max(1, int(round(num_sequences * top_down_fraction)))
    n_side = max(1, num_sequences - n_portable - n_top)

    plan_modes: list[tuple[str, str, str]] = []
    side_tags = [
        "side_lying_blanket_imprint",
        "side_bedside_care_leaning",
        "side_fall_sideways",
        "side_fall_foreshortened",
        "side_bend_squat_negative",
        "side_winter_coat_detached_limbs",
        "side_chair_sit_and_room_walk",
        "empty_room_distractors_and_snow",
    ]
    portable_tags = ["portable_bedside_care_no_roi", "portable_cooling_empty_bed_and_winter"]
    top_tags = ["top_down_bed_and_care", "top_down_fall_and_walk"]

    for i in range(n_side):
        plan_modes.append(("side_angled", "fixed_dual_modal", side_tags[i % len(side_tags)]))
    for i in range(n_portable):
        plan_modes.append(("side_angled", "portable_ir_service", portable_tags[i % len(portable_tags)]))
    for i in range(n_top):
        plan_modes.append(("top_down", "fixed_dual_modal", top_tags[i % len(top_tags)]))
    rng.shuffle(plan_modes)

    for seq_id, (mount_mode, device_profile, tag) in enumerate(plan_modes[:num_sequences]):
        portable_no_roi = device_profile == "portable_ir_service"
        exposed_roi, bed_mask = _make_bed_roi(rng, mount_mode, portable_no_roi=portable_no_roi)
        cfg = AnalyticsConfig(
            mount_mode=mount_mode,
            device_profile=device_profile,
            bed_roi=exposed_roi,
        )
        extractor = ThermalFeatureExtractor(cfg)
        fps = 5.0
        dt_s = 1.0 / fps

        t_amb = float(rng.uniform(13.0, 24.5))
        grad_x = float(rng.uniform(-0.8, 0.8))
        grad_y = float(rng.uniform(-0.6, 0.8))
        base_room = (
            t_amb
            + grad_x * ((_X_GRID - WIDTH * 0.5) / WIDTH)
            + grad_y * ((_Y_GRID - HEIGHT * 0.5) / HEIGHT)
        ).astype(np.float32)

        # Static non-human background fixtures (ceiling lamp / wall downlight / floor warm object)
        static_bg_heat = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        if rng.random() < 0.78:
            lamp_x = float(rng.uniform(18.0, 142.0))
            lamp_y = float(rng.uniform(6.0, 20.0))
            lamp_d2 = _gaussian_ellipse(lamp_x, lamp_y, float(rng.uniform(4.0, 12.0)), float(rng.uniform(2.5, 5.0)), 0.0)
            static_bg_heat += float(rng.uniform(12.0, 34.0)) * np.exp(-0.8 * lamp_d2)
        if rng.random() < 0.40:
            hot_x = float(rng.uniform(80.0, 145.0))
            hot_y = float(rng.uniform(75.0, 108.0))
            hot_d2 = _gaussian_ellipse(hot_x, hot_y, 5.0, 4.0, 0.0)
            static_bg_heat += float(rng.uniform(4.0, 9.0)) * np.exp(-0.8 * hot_d2)

        high_noise = bool(rng.random() < 0.25)
        noise_std = float(rng.uniform(1.05, 1.55)) if high_noise else float(rng.uniform(0.16, 0.28))

        # Bed surface + persistent cooling imprint buffer
        bed_bys, bed_bxs = np.where(bed_mask)
        bed_cx = float(bed_bxs.mean()) if len(bed_bxs) else 48.0
        bed_cy = float(bed_bys.mean()) if len(bed_bys) else 80.0
        bed_heat = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        has_elec_blanket = bool(rng.random() < 0.20)
        if has_elec_blanket and len(bed_bxs) > 0:
            eb_d2 = _gaussian_ellipse(bed_cx, bed_cy, 15.0, 11.0, 0.0)
            bed_heat += np.where(bed_mask, float(rng.uniform(5.0, 10.0)) * np.exp(-0.5 * eb_d2), 0.0)
        if "cooling" in tag or "imprint" in tag:
            # Start with a pre-warmed human imprint inside the bed
            imp_d2 = _gaussian_ellipse(bed_cx, bed_cy, 14.0, 7.0, 0.0)
            bed_heat += np.where(bed_mask, float(rng.uniform(5.5, 9.5)) * np.exp(-0.6 * imp_d2), 0.0)

        cool_tau = float(rng.uniform(22.0, 75.0))
        scale = float(rng.uniform(0.86, 1.15))
        winter = bool("winter" in tag or rng.random() < 0.35)
        walk_dir = 1.0 if bed_cx < 80.0 else -1.0
        off_bed_x = float(np.clip(bed_cx + walk_dir * rng.uniform(42.0, 62.0), 22.0, 138.0))
        floor_y = float(rng.uniform(86.0, 100.0))
        stand_y = float(rng.uniform(54.0, 68.0)) if mount_mode == "side_angled" else float(rng.uniform(45.0, 78.0))

        frames: list[SynthFrameSample] = []
        for f_idx in range(frames_per_seq):
            t_norm = f_idx / float(max(1, frames_per_seq - 1))
            actors_spec: list[dict[str, Any]] = []

            if tag == "empty_room_distractors_and_snow":
                pass
            elif tag == "portable_cooling_empty_bed_and_winter":
                if f_idx < frames_per_seq // 3:
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": bed_cx, "cy": bed_cy,
                        "posture": "LYING_IN_BED", "blanket": True, "winter": winter,
                        "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
                elif f_idx >= frames_per_seq // 2:
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": off_bed_x, "cy": stand_y,
                        "posture": "STANDING", "blanket": False, "winter": True,
                        "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
            elif "lying_blanket_imprint" in tag:
                if f_idx < int(frames_per_seq * 0.55):
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": bed_cx, "cy": bed_cy,
                        "posture": "LYING_IN_BED", "blanket": True, "winter": False,
                        "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
                elif f_idx < int(frames_per_seq * 0.72):
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": bed_cx + walk_dir * 8.0, "cy": bed_cy - 6.0,
                        "posture": "SITTING", "blanket": False, "winter": winter,
                        "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
                else:
                    # Vacated bed -> leaves warm imprint while patient stands aside or leaves
                    if f_idx < int(frames_per_seq * 0.88):
                        actors_spec.append({
                            "track_id": 1, "role": "PATIENT", "cx": off_bed_x, "cy": stand_y,
                            "posture": "STANDING", "blanket": False, "winter": winter,
                            "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                        })
            elif "care" in tag:
                actors_spec.append({
                    "track_id": 1, "role": "PATIENT", "cx": bed_cx, "cy": bed_cy,
                    "posture": "LYING_IN_BED", "blanket": True, "winter": False,
                    "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                })
                # Caregiver approaches bedside and leans closely toward patient
                cg_start_x = float(np.clip(bed_cx + walk_dir * 58.0, 20.0, 140.0))
                cg_end_x = float(np.clip(bed_cx + walk_dir * 26.0, 24.0, 136.0))
                approach = min(1.0, t_norm * 2.2)
                cg_x = cg_start_x + (cg_end_x - cg_start_x) * approach
                cg_y = bed_cy - (12.0 if mount_mode == "side_angled" else 2.0)
                lean = -walk_dir * (6.5 if approach >= 0.8 else 0.0)
                actors_spec.append({
                    "track_id": 2, "role": "CAREGIVER", "cx": cg_x, "cy": cg_y,
                    "posture": "STANDING", "blanket": False, "winter": winter,
                    "fall_impact": 0.0, "fall_down": 0.0,
                    "bed_care": 1.0 if approach >= 0.7 else 0.2,
                    "lean_dx": lean,
                })
            elif "fall_sideways" in tag or "fall_and_walk" in tag:
                f_drop = int(frames_per_seq * 0.42)
                f_land = int(frames_per_seq * 0.56)
                if f_idx < f_drop:
                    walk_x = off_bed_x + walk_dir * 8.0 * math.sin(f_idx * 0.25)
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": walk_x, "cy": stand_y,
                        "posture": "STANDING", "blanket": False, "winter": winter,
                        "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
                elif f_idx < f_land:
                    alpha = (f_idx - f_drop + 1) / float(max(1, f_land - f_drop))
                    cy_mid = stand_y + (floor_y - stand_y) * alpha
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": off_bed_x + walk_dir * 4.0 * alpha, "cy": cy_mid,
                        "posture": "LYING_FLOOR" if alpha > 0.65 else "SITTING",
                        "blanket": False, "winter": winter,
                        "fall_impact": 1.0, "fall_down": 1.0 if alpha > 0.65 else 0.0,
                        "bed_care": 0.0, "lean_dx": walk_dir * 4.0 * alpha,
                    })
                else:
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": off_bed_x + walk_dir * 5.0, "cy": floor_y,
                        "posture": "LYING_FLOOR", "blanket": False, "winter": winter,
                        "fall_impact": 0.35 if f_idx <= f_land + 2 else 0.0,
                        "fall_down": 1.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
            elif "fall_foreshortened" in tag:
                f_drop = int(frames_per_seq * 0.40)
                f_land = int(frames_per_seq * 0.54)
                if f_idx < f_drop:
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": off_bed_x, "cy": stand_y,
                        "posture": "STANDING", "blanket": False, "winter": winter,
                        "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
                elif f_idx < f_land:
                    alpha = (f_idx - f_drop + 1) / float(max(1, f_land - f_drop))
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": off_bed_x, "cy": stand_y + (floor_y - stand_y) * alpha,
                        "posture": "foreshortened_fall" if alpha > 0.6 else "SITTING",
                        "blanket": False, "winter": winter,
                        "fall_impact": 1.0, "fall_down": 1.0 if alpha > 0.6 else 0.0,
                        "bed_care": 0.0, "lean_dx": 0.0,
                    })
                else:
                    actors_spec.append({
                        "track_id": 1, "role": "PATIENT", "cx": off_bed_x, "cy": floor_y,
                        "posture": "foreshortened_fall", "blanket": False, "winter": winter,
                        "fall_impact": 0.25 if f_idx <= f_land + 2 else 0.0,
                        "fall_down": 1.0, "bed_care": 0.0, "lean_dx": 0.0,
                    })
            elif "bend_squat_negative" in tag:
                b0, b1 = int(frames_per_seq * 0.35), int(frames_per_seq * 0.62)
                if b0 <= f_idx <= b1:
                    post = "BENDING"
                    cy_cur = stand_y + 12.0
                else:
                    post = "STANDING"
                    cy_cur = stand_y
                actors_spec.append({
                    "track_id": 1, "role": "PATIENT", "cx": off_bed_x, "cy": cy_cur,
                    "posture": post, "blanket": False, "winter": winter,
                    "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                })
            else:
                # Chair sitting / room walk / winter detached limbs
                post = "SITTING" if (frames_per_seq // 3 <= f_idx <= (2 * frames_per_seq) // 3 and "chair" in tag) else "STANDING"
                cx_cur = off_bed_x + (walk_dir * 10.0 * math.sin(f_idx * 0.18) if post == "STANDING" else 0.0)
                cy_cur = (stand_y + 10.0) if post == "SITTING" else stand_y
                actors_spec.append({
                    "track_id": 1, "role": "PATIENT", "cx": cx_cur, "cy": cy_cur,
                    "posture": post, "blanket": False, "winter": winter,
                    "fall_impact": 0.0, "fall_down": 0.0, "bed_care": 0.0, "lean_dx": 0.0,
                })

            # Assemble clean thermal image
            temp = (base_room + static_bg_heat + bed_heat).copy()
            # Cool existing bed heat passively
            bed_heat *= math.exp(-dt_s / cool_tau)

            inst_records: list[dict[str, Any]] = []
            for a in actors_spec:
                delta_p, p_mask, hx, hy = _render_person(
                    cx=float(a["cx"]),
                    cy=float(a["cy"]),
                    posture=str(a["posture"]),
                    mount_mode=mount_mode,
                    t_amb=t_amb,
                    scale=scale,
                    winter_coat=bool(a["winter"]),
                    blanket_cover=bool(a["blanket"]),
                    lean_dx=float(a["lean_dx"]),
                    facing_sign=walk_dir,
                    bed_angle_deg=0.0,
                )
                temp = np.where(p_mask, np.maximum(temp, delta_p), temp)
                # Deposit heat onto underlying bed if touching bed
                overlap_bed = p_mask & bed_mask
                if np.any(overlap_bed):
                    bed_heat[overlap_bed] = np.minimum(9.5, bed_heat[overlap_bed] + 0.35)

                ys_p, xs_p = np.where(p_mask)
                if len(xs_p) == 0:
                    continue
                canonical_posture = str(a["posture"])
                if canonical_posture == "foreshortened_fall":
                    canonical_posture = "LYING_FLOOR"
                elif canonical_posture == "BENDING":
                    canonical_posture = "SITTING"
                elif canonical_posture not in ("STANDING", "SITTING", "LYING_IN_BED", "LYING_FLOOR"):
                    canonical_posture = "STANDING"

                bed_ov = float(overlap_bed.sum() / max(1, len(xs_p)))
                inst_records.append(
                    {
                        "track_id": int(a["track_id"]),
                        "role": str(a["role"]),
                        "posture": canonical_posture,
                        "fall_impact": float(a["fall_impact"]),
                        "fall_down": float(a["fall_down"]),
                        "bed_care": float(a["bed_care"]),
                        "cx": float(xs_p.mean()),
                        "cy": float(ys_p.mean()),
                        "head_x": float(np.clip(hx, 0.0, WIDTH - 1.0)),
                        "head_y": float(np.clip(hy, 0.0, HEIGHT - 1.0)),
                        "x0": int(xs_p.min()),
                        "y0": int(ys_p.min()),
                        "x1": int(xs_p.max()),
                        "y1": int(ys_p.max()),
                        "bed_overlap": bed_ov,
                        "mask": p_mask,
                    }
                )

            raw_temp_c = (temp + rng.normal(0.0, noise_std, size=(HEIGHT, WIDTH))).astype(np.float32)
            # Optional rare salt-and-pepper hot pixel glitch
            if high_noise and rng.random() < 0.35:
                gx = int(rng.integers(0, WIDTH))
                gy = int(rng.integers(0, HEIGHT))
                raw_temp_c[gy, gx] = float(rng.uniform(36.0, 48.0))

            sem_mask, center_hm, offset_map, offset_weight = _encode_targets(inst_records, bed_mask)
            pkt = extractor.extract(raw_temp_c, dt_s=dt_s)

            # Update extractor state with slightly perturbed GT probs so feature drift matches inference
            gt_person = (sem_mask == 2).astype(np.float32)
            gt_bed = (sem_mask == 1).astype(np.float32)
            if rng.random() < 0.5:
                p_pert = np.clip(gt_person * rng.uniform(0.82, 0.98) + rng.normal(0.0, 0.04, gt_person.shape), 0.0, 1.0).astype(np.float32)
                b_pert = np.clip(gt_bed * rng.uniform(0.80, 0.98) + rng.normal(0.0, 0.04, gt_bed.shape), 0.0, 1.0).astype(np.float32)
            else:
                p_pert, b_pert = gt_person, gt_bed
            extractor.update_state(pkt, p_pert, b_pert, dt_s=dt_s)

            # Strip heavy pixel masks inside instance dicts to keep RAM light across long runs
            slim_instances = [
                {k: v for k, v in rec.items() if k != "mask"} for rec in inst_records
            ]
            frames.append(
                SynthFrameSample(
                    x=pkt.tensor.copy(),
                    raw_temp_c=raw_temp_c,
                    sem_mask=sem_mask,
                    center_hm=center_hm,
                    offset_map=offset_map,
                    offset_weight=offset_weight,
                    mount_mode=mount_mode,
                    device_profile=device_profile,
                    scenario_tag=tag,
                    bed_roi=exposed_roi,
                    instances=slim_instances,
                )
            )

        sequences.append(
            SynthSequence(
                seq_id=seq_id,
                mount_mode=mount_mode,
                device_profile=device_profile,
                scenario_tag=tag,
                cfg=cfg,
                fps=fps,
                frames=frames,
            )
        )

    return sequences
