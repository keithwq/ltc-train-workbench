"""Render 960x600 (16:10) 3D-shaded architectural studio illustrations for coach onboarding.

Generates 10 spatially accurate, anatomical 3D cutaway illustrations (5 room/bed placement
diagrams + 5 action recording scenes) using analytical ray-box/plane intersections, smooth-blended
3D articulated human SDFs, exact 88x66-deg cyan IR frustums & 50-deg emerald radar beams, soft
studio lighting/shadows, and supersampled LANCZOS downsampling.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS_DIR = Path(__file__).resolve().parents[1] / "src" / "ml_train" / "web" / "assets"
FONT_PATH = Path(r"C:\Windows\Fonts\msyhbd.ttc")

OUT_W, OUT_H = 960, 600
SS_SCALE = 1.35  # Render at 1296x810 then LANCZOS downsample -> crisp studio edges

# Palette (linear-friendly normalized RGB)
COL_BG_TOP = np.array([0.045, 0.072, 0.125], dtype=np.float32)
COL_BG_BOT = np.array([0.075, 0.115, 0.195], dtype=np.float32)
COL_WALL_A = np.array([0.135, 0.195, 0.295], dtype=np.float32)
COL_WALL_B = np.array([0.115, 0.170, 0.260], dtype=np.float32)
COL_FLOOR_A = np.array([0.088, 0.132, 0.205], dtype=np.float32)
COL_FLOOR_GRID = np.array([0.145, 0.215, 0.325], dtype=np.float32)
COL_BED_FRAME = np.array([0.12, 0.18, 0.28], dtype=np.float32)
COL_MATTRESS = np.array([0.17, 0.29, 0.48], dtype=np.float32)
COL_PILLOW = np.array([0.36, 0.46, 0.60], dtype=np.float32)
COL_DEVICE = np.array([0.86, 0.90, 0.95], dtype=np.float32)
COL_LENS = np.array([0.10, 0.14, 0.22], dtype=np.float32)
COL_HUMAN = np.array([0.96, 0.66, 0.22], dtype=np.float32)
COL_HUMAN_CARE = np.array([0.94, 0.56, 0.30], dtype=np.float32)
COL_BLANKET = np.array([0.21, 0.41, 0.74], dtype=np.float32)
COL_MAT_SAFE = np.array([0.12, 0.68, 0.38], dtype=np.float32)
COL_CYAN = np.array([0.22, 0.74, 0.97], dtype=np.float32)
COL_EMERALD = np.array([0.13, 0.80, 0.42], dtype=np.float32)
COL_HAZARD = np.array([0.94, 0.29, 0.26], dtype=np.float32)
COL_WARM_RESIDUAL = np.array([0.95, 0.52, 0.14], dtype=np.float32)


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-6)


class Camera:
    def __init__(self, eye: tuple[float, float, float], target: tuple[float, float, float], fov_deg: float = 34.0) -> None:
        self.eye = np.array(eye, dtype=np.float32)
        self.target = np.array(target, dtype=np.float32)
        self.fov_deg = fov_deg
        self.fwd = _norm(self.target - self.eye)
        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self.right = _norm(np.cross(self.fwd, world_up))
        self.up = _norm(np.cross(self.right, self.fwd))

    def make_rays(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        aspect = w / float(h)
        tan_h = math.tan(math.radians(self.fov_deg) * 0.5)
        tan_w = tan_h * aspect
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32) * tan_w
        ys = np.linspace(1.0, -1.0, h, dtype=np.float32) * tan_h
        gx, gy = np.meshgrid(xs, ys)
        dirs = (
            self.fwd[None, None, :]
            + gx[:, :, None] * self.right[None, None, :]
            + gy[:, :, None] * self.up[None, None, :]
        )
        dirs = _norm(dirs)
        ro = np.broadcast_to(self.eye[None, None, :], dirs.shape)
        return ro.reshape(-1, 3), dirs.reshape(-1, 3)

    def project(self, pt: tuple[float, float, float], w: int, h: int) -> tuple[float, float]:
        v = np.array(pt, dtype=np.float32) - self.eye
        z = float(np.dot(v, self.fwd))
        x = float(np.dot(v, self.right)) / max(z, 1e-4)
        y = float(np.dot(v, self.up)) / max(z, 1e-4)
        tan_h = math.tan(math.radians(self.fov_deg) * 0.5)
        tan_w = tan_h * (w / float(h))
        px = (x / tan_w * 0.5 + 0.5) * w
        py = (0.5 - y / tan_h * 0.5) * h
        return px, py


def _intersect_boxes(
    ro: np.ndarray,
    rd: np.ndarray,
    boxes: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Analytical ray-AABB intersection for crisp architectural geometry."""
    n = ro.shape[0]
    best_t = np.full(n, 1e6, dtype=np.float32)
    best_n = np.zeros((n, 3), dtype=np.float32)
    best_col = np.zeros((n, 3), dtype=np.float32)
    best_tag = np.zeros(n, dtype=np.int32)

    inv_rd = 1.0 / np.where(np.abs(rd) < 1e-6, np.where(rd >= 0, 1e-6, -1e-6), rd)

    for b in boxes:
        bmin = np.array(b["min"], dtype=np.float32)
        bmax = np.array(b["max"], dtype=np.float32)
        yaw_deg = float(b.get("yaw_deg", 0.0))
        if abs(yaw_deg) > 1e-4:
            rad = math.radians(yaw_deg)
            c, s = math.cos(rad), math.sin(rad)
            piv = np.array(b.get("pivot", 0.5 * (bmin + bmax)), dtype=np.float32)
            dx_o, dy_o = ro[:, 0] - piv[0], ro[:, 1] - piv[1]
            ro_b = ro.copy()
            ro_b[:, 0] = piv[0] + dx_o * c + dy_o * s
            ro_b[:, 1] = piv[1] - dx_o * s + dy_o * c
            rd_b = rd.copy()
            rd_b[:, 0] = rd[:, 0] * c + rd[:, 1] * s
            rd_b[:, 1] = -rd[:, 0] * s + rd[:, 1] * c
            inv_b = 1.0 / np.where(np.abs(rd_b) < 1e-6, np.where(rd_b >= 0, 1e-6, -1e-6), rd_b)
        else:
            ro_b, rd_b, inv_b = ro, rd, inv_rd

        t0 = (bmin[None, :] - ro_b) * inv_b
        t1 = (bmax[None, :] - ro_b) * inv_b
        tmin_v = np.minimum(t0, t1)
        tmax_v = np.maximum(t0, t1)
        t_enter = np.max(tmin_v, axis=1)
        t_exit = np.min(tmax_v, axis=1)
        hit = (t_exit >= np.maximum(t_enter, 1e-4)) & (t_enter < best_t)
        if not np.any(hit):
            continue

        t_hit = t_enter[hit]
        # Axis normal corresponding to argmax(tmin_v)
        axis = np.argmax(tmin_v[hit], axis=1)
        nrm = np.zeros((t_hit.shape[0], 3), dtype=np.float32)
        idx = np.arange(t_hit.shape[0])
        nrm[idx, axis] = -np.sign(rd_b[hit, axis])
        if abs(yaw_deg) > 1e-4:
            rad = math.radians(yaw_deg)
            c, s = math.cos(rad), math.sin(rad)
            nx_w = nrm[:, 0] * c - nrm[:, 1] * s
            ny_w = nrm[:, 0] * s + nrm[:, 1] * c
            nrm[:, 0] = nx_w
            nrm[:, 1] = ny_w

        best_t[hit] = t_hit
        best_n[hit] = nrm
        best_col[hit] = b["color"]
        best_tag[hit] = b.get("tag", 0)

    return best_t, best_n, best_col, best_tag


def _ray_sphere_culled(ro: np.ndarray, rd: np.ndarray, center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oc = ro - center[None, :]
    b = np.sum(oc * rd, axis=1)
    c = np.sum(oc * oc, axis=1) - radius * radius
    disc = b * b - c
    hit = (disc > 0.0) & ((-b + np.sqrt(np.maximum(disc, 0.0))) > 0.0)
    sq = np.sqrt(np.maximum(disc, 0.0))
    t0 = np.maximum(-b - sq, 0.0)
    t1 = np.maximum(-b + sq, 0.0)
    return hit, t0, t1


def _sdf_capsule(p: np.ndarray, a: np.ndarray, b: np.ndarray, r: np.ndarray | float) -> np.ndarray:
    pa = p - a[None, :]
    ba = b - a
    ba_dot = float(np.dot(ba, ba))
    if ba_dot < 1e-8:
        return np.linalg.norm(pa, axis=1) - r
    h = np.clip(np.sum(pa * ba[None, :], axis=1) / ba_dot, 0.0, 1.0)
    return np.linalg.norm(pa - h[:, None] * ba[None, :], axis=1) - r


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _human_sdf(p: np.ndarray, joints: dict[str, tuple[float, float, float]]) -> np.ndarray:
    """14-limb sculpted smooth-blended human mannequin SDF."""
    j = {k: np.array(v, dtype=np.float32) for k, v in joints.items()}

    # Head & neck
    d_head = np.linalg.norm((p - j["head"][None, :]) * np.array([[1.05, 1.0, 0.92]], dtype=np.float32), axis=1) - 0.105
    d_neck = _sdf_capsule(p, j["head"], j["chest"], 0.055)
    d = _smin(d_head, d_neck, 0.03)

    # Ribcage & pelvis (broad shoulder/chest + waist)
    sh_l = j["sh_l"]
    sh_r = j["sh_r"]
    hip_l = j["hip_l"]
    hip_r = j["hip_r"]
    d_torso = _sdf_capsule(p, j["chest"], j["pelvis"], 0.105)
    d_sh = _sdf_capsule(p, sh_l, sh_r, 0.072)
    d_hip = _sdf_capsule(p, hip_l, hip_r, 0.078)
    d = _smin(d, d_torso, 0.045)
    d = _smin(d, d_sh, 0.05)
    d = _smin(d, d_hip, 0.045)

    # Arms (upper arm + forearm)
    for side in ("l", "r"):
        ua = _sdf_capsule(p, j[f"sh_{side}"], j[f"elb_{side}"], 0.044)
        fa = _sdf_capsule(p, j[f"elb_{side}"], j[f"hand_{side}"], 0.036)
        d = _smin(d, _smin(ua, fa, 0.025), 0.03)

    # Legs (thigh + shin + foot)
    for side in ("l", "r"):
        th = _sdf_capsule(p, j[f"hip_{side}"], j[f"knee_{side}"], 0.064)
        cn = _sdf_capsule(p, j[f"knee_{side}"], j[f"foot_{side}"], 0.046)
        ft = _sdf_capsule(p, j[f"foot_{side}"], j[f"toe_{side}"], 0.036)
        d = _smin(d, _smin(th, _smin(cn, ft, 0.025), 0.03), 0.035)

    return d


def _raymarch_human(
    ro: np.ndarray,
    rd: np.ndarray,
    joints: dict[str, tuple[float, float, float]],
    best_t: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tight sphere-culled raymarching for an articulated 3D human figure."""
    pts = np.array(list(joints.values()), dtype=np.float32)
    c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    rad = float(np.max(np.linalg.norm(pts - c[None, :], axis=1)) + 0.16)

    cand, t0, t1 = _ray_sphere_culled(ro, rd, c, rad)
    cand &= t0 < best_t
    n = ro.shape[0]
    out_hit = np.zeros(n, dtype=bool)
    out_t = np.full(n, 1e6, dtype=np.float32)
    out_n = np.zeros((n, 3), dtype=np.float32)
    if not np.any(cand):
        return out_hit, out_t, out_n

    ro_c = ro[cand]
    rd_c = rd[cand]
    t = t0[cand].copy()
    t_max = np.minimum(t1[cand], best_t[cand])
    active = np.ones(ro_c.shape[0], dtype=bool)

    for _ in range(34):
        if not np.any(active):
            break
        p = ro_c[active] + rd_c[active] * t[active, None]
        d = _human_sdf(p, joints)
        hit_now = d < 0.0022
        step = np.maximum(d, 0.003)
        t_act = t[active] + np.where(hit_now, 0.0, step)
        t[active] = t_act
        still = (~hit_now) & (t_act < t_max[active])
        idx_act = np.where(active)[0]
        active[idx_act] = still

    p_fin = ro_c + rd_c * t[:, None]
    d_fin = _human_sdf(p_fin, joints)
    hit_c = (d_fin < 0.008) & (t < best_t[cand])

    # Central finite difference normal for silky smooth organic shading
    eps = 0.0035
    p_h = p_fin[hit_c]
    nrm_h = np.zeros_like(p_h)
    for ax in range(3):
        off = np.zeros(3, dtype=np.float32)
        off[ax] = eps
        nrm_h[:, ax] = _human_sdf(p_h + off[None, :], joints) - _human_sdf(p_h - off[None, :], joints)
    nrm_h = _norm(nrm_h)

    idx_all = np.where(cand)[0][hit_c]
    out_hit[idx_all] = True
    out_t[idx_all] = t[hit_c]
    out_n[idx_all] = nrm_h
    return out_hit, out_t, out_n


def _lying_joints(
    cx: float,
    cy: float,
    z_mat: float = 0.50,
    side_roll: bool = False,
    head_at_back: bool = False,
) -> dict[str, tuple[float, float, float]]:
    """Articulated supine (or rolled) adult; head near cy-0.50 by default, or cy+0.50 when head_at_back=True."""
    z = z_mat + 0.095
    s = -1.0 if head_at_back else 1.0
    if not side_roll:
        return {
            "head": (cx, cy - s * 0.50, z + 0.04),
            "chest": (cx, cy - s * 0.25, z + 0.015),
            "pelvis": (cx, cy + s * 0.14, z),
            "sh_l": (cx - 0.18, cy - s * 0.28, z + 0.01),
            "sh_r": (cx + 0.18, cy - s * 0.28, z + 0.01),
            "elb_l": (cx - 0.23, cy - s * 0.06, z - 0.01),
            "elb_r": (cx + 0.23, cy - s * 0.06, z - 0.01),
            "hand_l": (cx - 0.19, cy + s * 0.16, z - 0.015),
            "hand_r": (cx + 0.19, cy + s * 0.16, z - 0.015),
            "hip_l": (cx - 0.10, cy + s * 0.15, z),
            "hip_r": (cx + 0.10, cy + s * 0.15, z),
            "knee_l": (cx - 0.11, cy + s * 0.56, z - 0.01),
            "knee_r": (cx + 0.11, cy + s * 0.56, z - 0.01),
            "foot_l": (cx - 0.12, cy + s * 0.94, z - 0.025),
            "foot_r": (cx + 0.12, cy + s * 0.94, z - 0.025),
            "toe_l": (cx - 0.12, cy + s * 1.02, z + 0.03),
            "toe_r": (cx + 0.12, cy + s * 1.02, z + 0.03),
        }
    # Clean comfortable resting pose on floor safety mat (well-separated natural limbs)
    return {
        "head": (cx - 0.03, cy - s * 0.48, z + 0.025),
        "chest": (cx, cy - s * 0.24, z + 0.015),
        "pelvis": (cx, cy + s * 0.14, z),
        "sh_l": (cx - 0.18, cy - s * 0.26, z + 0.01),
        "sh_r": (cx + 0.18, cy - s * 0.26, z + 0.01),
        "elb_l": (cx - 0.28, cy - s * 0.08, z - 0.02),
        "elb_r": (cx + 0.28, cy - s * 0.06, z - 0.02),
        "hand_l": (cx - 0.34, cy + s * 0.14, z - 0.035),
        "hand_r": (cx + 0.32, cy + s * 0.16, z - 0.035),
        "hip_l": (cx - 0.10, cy + s * 0.15, z),
        "hip_r": (cx + 0.10, cy + s * 0.15, z),
        "knee_l": (cx - 0.18, cy + s * 0.54, z - 0.01),
        "knee_r": (cx + 0.20, cy + s * 0.52, z - 0.01),
        "foot_l": (cx - 0.16, cy + s * 0.90, z - 0.03),
        "foot_r": (cx + 0.16, cy + s * 0.88, z - 0.03),
        "toe_l": (cx - 0.22, cy + s * 0.97, z),
        "toe_r": (cx + 0.24, cy + s * 0.95, z),
    }


def _sitting_bedside_joints(
    bx_edge: float,
    cy: float,
    z_mat: float = 0.50,
    facing_dir: float = 1.0,
) -> dict[str, tuple[float, float, float]]:
    """Articulated adult sitting upright on bed edge facing facing_dir * X walkway, feet flat on floor."""
    z_seat = z_mat + 0.08
    d = facing_dir
    return {
        "head": (bx_edge - d * 0.02, cy, z_seat + 0.68),
        "chest": (bx_edge - d * 0.04, cy, z_seat + 0.42),
        "pelvis": (bx_edge - d * 0.08, cy, z_seat + 0.03),
        "sh_l": (bx_edge - d * 0.03, cy - 0.17, z_seat + 0.44),
        "sh_r": (bx_edge - d * 0.03, cy + 0.17, z_seat + 0.44),
        "elb_l": (bx_edge + d * 0.02, cy - 0.20, z_seat + 0.21),
        "elb_r": (bx_edge + d * 0.02, cy + 0.20, z_seat + 0.21),
        "hand_l": (bx_edge + d * 0.14, cy - 0.16, z_seat + 0.06),
        "hand_r": (bx_edge + d * 0.14, cy + 0.16, z_seat + 0.06),
        "hip_l": (bx_edge - d * 0.06, cy - 0.10, z_seat),
        "hip_r": (bx_edge - d * 0.06, cy + 0.10, z_seat),
        "knee_l": (bx_edge + d * 0.24, cy - 0.11, z_seat - 0.02),
        "knee_r": (bx_edge + d * 0.24, cy + 0.11, z_seat - 0.02),
        "foot_l": (bx_edge + d * 0.26, cy - 0.11, 0.06),
        "foot_r": (bx_edge + d * 0.26, cy + 0.11, 0.06),
        "toe_l": (bx_edge + d * 0.35, cy - 0.11, 0.04),
        "toe_r": (bx_edge + d * 0.35, cy + 0.11, 0.04),
    }


def _caregiver_leaning_joints(cx: float, cy: float, lean_dir: float = -1.0) -> dict[str, tuple[float, float, float]]:
    """Standing caregiver at (cx, cy) leaning lean_dir * X toward sleeper to tuck blanket."""
    d = -lean_dir
    return {
        "head": (cx - d * 0.30, cy - 0.06, 1.28),
        "chest": (cx - d * 0.18, cy - 0.03, 1.08),
        "pelvis": (cx, cy, 0.88),
        "sh_l": (cx - d * 0.18, cy - 0.19, 1.10),
        "sh_r": (cx - d * 0.18, cy + 0.13, 1.10),
        "elb_l": (cx - d * 0.38, cy - 0.22, 0.88),
        "elb_r": (cx - d * 0.38, cy + 0.10, 0.88),
        "hand_l": (cx - d * 0.58, cy - 0.18, 0.70),
        "hand_r": (cx - d * 0.58, cy + 0.06, 0.70),
        "hip_l": (cx, cy - 0.10, 0.86),
        "hip_r": (cx, cy + 0.10, 0.86),
        "knee_l": (cx - d * 0.03, cy - 0.11, 0.48),
        "knee_r": (cx + d * 0.03, cy + 0.11, 0.48),
        "foot_l": (cx - d * 0.02, cy - 0.11, 0.06),
        "foot_r": (cx + d * 0.04, cy + 0.11, 0.06),
        "toe_l": (cx - d * 0.11, cy - 0.11, 0.04),
        "toe_r": (cx - d * 0.05, cy + 0.11, 0.04),
    }


def _standing_joints(cx: float, cy: float) -> dict[str, tuple[float, float, float]]:
    """Standing adult near doorway (cooldown panel 3)."""
    return {
        "head": (cx, cy, 1.62),
        "chest": (cx, cy, 1.36),
        "pelvis": (cx, cy, 0.96),
        "sh_l": (cx - 0.18, cy, 1.38),
        "sh_r": (cx + 0.18, cy, 1.38),
        "elb_l": (cx - 0.22, cy + 0.03, 1.10),
        "elb_r": (cx + 0.22, cy + 0.03, 1.10),
        "hand_l": (cx - 0.20, cy + 0.06, 0.86),
        "hand_r": (cx + 0.20, cy + 0.06, 0.86),
        "hip_l": (cx - 0.09, cy, 0.92),
        "hip_r": (cx + 0.09, cy, 0.92),
        "knee_l": (cx - 0.10, cy, 0.50),
        "knee_r": (cx + 0.10, cy, 0.50),
        "foot_l": (cx - 0.10, cy, 0.06),
        "foot_r": (cx + 0.10, cy, 0.06),
        "toe_l": (cx - 0.10, cy + 0.09, 0.04),
        "toe_r": (cx + 0.10, cy + 0.09, 0.04),
    }


def _sensor_basis(pos: tuple[float, float, float], aim: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = np.array(pos, dtype=np.float32)
    fwd = _norm(np.array(aim, dtype=np.float32) - s)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(fwd[2])) > 0.92 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = _norm(np.cross(fwd, up_ref))
    up = _norm(np.cross(right, fwd))
    return s, fwd, right, up


def _render_scene(scene: dict[str, Any], out_w: int = OUT_W, out_h: int = OUT_H) -> Image.Image:
    w = int(round(out_w * SS_SCALE))
    h = int(round(out_h * SS_SCALE))
    cam = scene["cam"]
    ro, rd = cam.make_rays(w, h)
    n = ro.shape[0]

    # 1. Analytical architectural boxes (floor tiles + walls + bed + pillow + mat + sensor + props)
    best_t, best_n, best_col, best_tag = _intersect_boxes(ro, rd, scene["boxes"])

    # Floor & surface subtlety (tile grid on tag==1, residual heat glow on tag==4)
    p_hit = ro + rd * best_t[:, None]
    hit_any = best_t < 1e5

    # Subtle 50cm floor grid lines
    floor_px = hit_any & (best_tag == 1)
    gx = np.abs(((p_hit[floor_px, 0] + 0.01) % 0.50) - 0.01) < 0.012
    gy = np.abs(((p_hit[floor_px, 1] + 0.01) % 0.50) - 0.01) < 0.012
    grid_mask = gx | gy
    col_floor = best_col[floor_px]
    col_floor[grid_mask] = COL_FLOOR_GRID
    best_col[floor_px] = col_floor

    # Optional fading residual heat imprint on mattress (act_1 Panel 3)
    if scene.get("residual_center") is not None:
        rx, ry, rz = scene["residual_center"]
        matt_px = hit_any & (best_tag == 4)
        dp = p_hit[matt_px]
        el = ((dp[:, 0] - rx) / 0.22) ** 2 + ((dp[:, 1] - ry) / 0.58) ** 2
        warm_w = np.clip(np.exp(-el * 1.4), 0.0, 1.0) * (dp[:, 2] > rz - 0.03)
        best_col[matt_px] = best_col[matt_px] * (1.0 - 0.68 * warm_w[:, None]) + COL_WARM_RESIDUAL[None, :] * (0.68 * warm_w[:, None])

    # Track human vs blanket tags
    human_mask = np.zeros(n, dtype=bool)
    human_glow = np.zeros(n, dtype=np.float32)

    for hm in scene.get("humans", []):
        h_hit, h_t, h_n = _raymarch_human(ro, rd, hm["joints"], best_t)
        upd = h_hit & (h_t < best_t)
        best_t[upd] = h_t[upd]
        best_n[upd] = h_n[upd]
        best_col[upd] = hm.get("color", COL_HUMAN)
        best_tag[upd] = 20
        human_mask[upd] = True
        human_glow[upd] = hm.get("glow", 1.0)

    # Optional 3D quilted blanket covering torso/legs smoothly (no flat box clipping!)
    if scene.get("blanket_box"):
        bb = scene["blanket_box"]
        b_min = np.array(bb["min"], dtype=np.float32)
        b_max = np.array(bb["max"], dtype=np.float32)
        bx_mid = 0.5 * (b_min[0] + b_max[0])
        bx_half = 0.5 * (b_max[0] - b_min[0])
        cand_b = (ro[:, 2] >= 0.0) | (rd[:, 2] < -1e-4)
        # Raymarch sculpted rounded quilt box so shoulders/knees never poke through awkwardly
        b_c = 0.5 * (b_min + b_max)
        b_rad = float(np.linalg.norm(b_max - b_min) * 0.5 + 0.08)
        hit_sp, t0_b, t1_b = _ray_sphere_culled(ro, rd, b_c, b_rad)
        hit_sp &= (t0_b < best_t) & cand_b
        if np.any(hit_sp):
            ro_b = ro[hit_sp]
            rd_b = rd[hit_sp]
            t_b = t0_b[hit_sp].copy()
            tmax_b = np.minimum(t1_b[hit_sp], best_t[hit_sp])
            act_b = np.ones(ro_b.shape[0], dtype=bool)
            for _ in range(28):
                if not np.any(act_b):
                    break
                pb = ro_b[act_b] + rd_b[act_b] * t_b[act_b, None]
                # Rounded quilted dome height (higher over sleeper center, tucked nicely at edges)
                dx_n = np.clip((pb[:, 0] - bx_mid) / max(bx_half, 1e-4), -1.0, 1.0)
                top_z = b_max[2] - 0.14 * (dx_n ** 4)
                # Subtle longitudinal ridge over body center
                body_bump = 0.055 * np.exp(-((pb[:, 0] - bb.get("body_cx", bx_mid)) / 0.22) ** 2)
                top_z = top_z + body_bump
                q_x = np.abs(pb[:, 0] - bx_mid) - bx_half
                q_y = np.abs(pb[:, 1] - 0.5 * (b_min[1] + b_max[1])) - 0.5 * (b_max[1] - b_min[1])
                q_z = pb[:, 2] - top_z
                d_bot = b_min[2] - pb[:, 2]
                d_b = np.maximum(np.maximum(q_x, q_y), np.maximum(q_z, d_bot)) - 0.025
                hit_n = d_b < 0.0025
                t_act = t_b[act_b] + np.where(hit_n, 0.0, np.maximum(d_b, 0.004))
                t_b[act_b] = t_act
                act_b[np.where(act_b)[0]] = (~hit_n) & (t_act < tmax_b[act_b])
            pb_f = ro_b + rd_b * t_b[:, None]
            dx_n = np.clip((pb_f[:, 0] - bx_mid) / max(bx_half, 1e-4), -1.0, 1.0)
            top_zf = b_max[2] - 0.14 * (dx_n ** 4) + 0.055 * np.exp(-((pb_f[:, 0] - bb.get("body_cx", bx_mid)) / 0.22) ** 2)
            df = np.maximum(
                np.maximum(np.abs(pb_f[:, 0] - bx_mid) - bx_half, np.abs(pb_f[:, 1] - 0.5 * (b_min[1] + b_max[1])) - 0.5 * (b_max[1] - b_min[1])),
                np.maximum(pb_f[:, 2] - top_zf, b_min[2] - pb_f[:, 2]),
            ) - 0.025
            cov_b = (df < 0.01) & (t_b < best_t[hit_sp])
            if np.any(cov_b):
                pb_h = pb_f[cov_b]
                n_b = np.zeros_like(pb_h)
                n_b[:, 2] = 0.85
                n_b[:, 0] = 0.55 * (pb_h[:, 0] - bx_mid) / max(bx_half, 1e-4)
                n_b[:, 1] = np.where(pb_h[:, 1] > b_max[1] - 0.04, 0.65, np.where(pb_h[:, 1] < b_min[1] + 0.04, -0.65, 0.0))
                n_b = _norm(n_b)
                # Subtle warm body warmth showing through center of quilt
                warm_core = np.exp(-((pb_h[:, 0] - bb.get("body_cx", bx_mid)) / 0.23) ** 2) * (pb_h[:, 2] > b_min[2] + 0.06)
                q_col = bb["color"][None, :] * (1.0 - 0.34 * warm_core[:, None]) + COL_HUMAN[None, :] * (0.34 * warm_core[:, None])
                idx_b = np.where(hit_sp)[0][cov_b]
                best_t[idx_b] = t_b[cov_b]
                best_n[idx_b] = n_b
                best_col[idx_b] = q_col
                best_tag[idx_b] = 25
                human_mask[idx_b] = False

    # 2. Studio 3-Point Lighting + Contact Shadows + Volumetric Sensor Cones
    p_hit = ro + rd * best_t[:, None]
    hit_any = best_t < 1e5

    key_dir = _norm(np.array([0.48, 0.35, 0.80], dtype=np.float32))
    fill_dir = _norm(np.array([-0.55, 0.45, 0.55], dtype=np.float32))
    rim_dir = _norm(np.array([-0.40, -0.60, 0.70], dtype=np.float32))

    ndotl1 = np.clip(np.sum(best_n * key_dir[None, :], axis=1), 0.0, 1.0)
    ndotl2 = np.clip(np.sum(best_n * fill_dir[None, :], axis=1), 0.0, 1.0)
    ndotrim = np.clip(np.sum(best_n * rim_dir[None, :], axis=1), 0.0, 1.0)
    fresnel = np.power(np.clip(1.0 - np.abs(np.sum(best_n * rd, axis=1)), 0.0, 1.0), 2.4)

    # Soft studio contact shadow underneath bed & humans on floor
    ao = np.ones(n, dtype=np.float32)
    bx0, by0, bx1, by1 = scene.get("bed_xy", (0.04, 0.05, 1.24, 2.05))
    fl_sh = hit_any & (best_tag == 1)
    dx_b = np.maximum(np.maximum(bx0 - p_hit[fl_sh, 0], p_hit[fl_sh, 0] - bx1), 0.0)
    dy_b = np.maximum(np.maximum(by0 - p_hit[fl_sh, 1], p_hit[fl_sh, 1] - by1), 0.0)
    bed_dist = np.sqrt(dx_b * dx_b + dy_b * dy_b)
    ao[fl_sh] = 0.42 + 0.58 * np.clip(bed_dist / 0.35, 0.0, 1.0)

    lit = (
        best_col
        * (0.34 + 0.58 * ndotl1[:, None] + 0.24 * ndotl2[:, None] + 0.14 * ndotrim[:, None])
        * ao[:, None]
    )
    # Warm human Fresnel highlight
    lit[human_mask] += COL_HUMAN[None, :] * (0.32 * fresnel[human_mask, None] * human_glow[human_mask, None])

    # Background vertical gradient
    ys_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg_row = COL_BG_TOP[None, None, :] * (1.0 - ys_grad) + COL_BG_BOT[None, None, :] * ys_grad
    bg_grid = np.broadcast_to(bg_row, (h, w, 3)).reshape(-1, 3)
    img_lin = np.where(hit_any[:, None], lit, bg_grid)

    # 3. Exact 3D Cyan IR Frustum & Emerald Radar Beam (surface footprint + translucent volumetric mist)
    sensor_cfg = scene.get("sensor")
    if sensor_cfg is not None:
        s_pos, s_fwd, s_right, s_up = _sensor_basis(sensor_cfg["pos"], sensor_cfg["aim"])
        tan_h = math.tan(math.radians(sensor_cfg.get("hfov", 88.0) * 0.5))
        tan_v = math.tan(math.radians(sensor_cfg.get("vfov", 66.0) * 0.5))
        tan_rad = math.tan(math.radians(sensor_cfg.get("radar_fov", 46.0) * 0.5))
        max_range = float(sensor_cfg.get("max_range", 3.6))

        # Surface footprint illumination
        v_hit = p_hit - s_pos[None, :]
        d_ax = np.sum(v_hit * s_fwd[None, :], axis=1)
        u_ax = np.sum(v_hit * s_right[None, :], axis=1)
        w_ax = np.sum(v_hit * s_up[None, :], axis=1)
        r_len = np.linalg.norm(v_hit, axis=1)

        in_ir = hit_any & (d_ax > 0.08) & (r_len < max_range) & (np.abs(u_ax) <= d_ax * tan_h) & (np.abs(w_ax) <= d_ax * tan_v)
        edge_x = np.clip(1.0 - np.abs(np.abs(u_ax) / np.maximum(d_ax * tan_h, 1e-4) - 0.96) / 0.05, 0.0, 1.0)
        edge_y = np.clip(1.0 - np.abs(np.abs(w_ax) / np.maximum(d_ax * tan_v, 1e-4) - 0.96) / 0.05, 0.0, 1.0)
        edge_line = in_ir.astype(np.float32) * np.maximum(edge_x, edge_y)
        img_lin[in_ir] += COL_CYAN[None, :] * 0.14
        img_lin += COL_CYAN[None, :] * (0.34 * edge_line[:, None])

        if sensor_cfg.get("show_radar", True):
            r_perp = np.sqrt(u_ax * u_ax + w_ax * w_ax)
            in_rad = hit_any & (d_ax > 0.08) & (r_len < 1.75) & (r_perp <= d_ax * tan_rad)
            rad_fade = np.clip(1.0 - r_perp / np.maximum(d_ax * tan_rad, 1e-4), 0.0, 1.0)
            img_lin[in_rad] += COL_EMERALD[None, :] * (0.20 * rad_fade[in_rad, None])

        # Volumetric misty beam along camera rays
        vol_ir = np.zeros(n, dtype=np.float32)
        vol_rad = np.zeros(n, dtype=np.float32)
        t_cap = np.minimum(best_t, 5.8)
        for k_step in range(12):
            frac = (k_step + 0.5) / 12.0
            tk = 1.2 + frac * np.maximum(t_cap - 1.2, 0.0)
            pk = ro + rd * tk[:, None]
            vk = pk - s_pos[None, :]
            da = np.sum(vk * s_fwd[None, :], axis=1)
            ua = np.sum(vk * s_right[None, :], axis=1)
            wa = np.sum(vk * s_up[None, :], axis=1)
            rl = np.linalg.norm(vk, axis=1)
            inside_ir = (da > 0.05) & (rl < max_range) & (np.abs(ua) <= da * tan_h) & (np.abs(wa) <= da * tan_v)
            falloff = np.exp(-rl * 0.42)
            vol_ir += inside_ir.astype(np.float32) * falloff * (t_cap > 1.2)
            if sensor_cfg.get("show_radar", True):
                inside_r = inside_ir & (rl < 1.75) & (np.sqrt(ua * ua + wa * wa) <= da * tan_rad)
                vol_rad += inside_r.astype(np.float32) * falloff * (t_cap > 1.2)

        img_lin += COL_CYAN[None, :] * (np.clip(vol_ir / 12.0, 0.0, 1.0)[:, None] * 0.28)
        img_lin += COL_EMERALD[None, :] * (np.clip(vol_rad / 12.0, 0.0, 1.0)[:, None] * 0.30)

    # Slight radial studio vignette + sRGB tone-mapping
    arr = np.clip(img_lin.reshape(h, w, 3), 0.0, 1.0)
    arr = np.power(arr, 1.0 / 1.15)
    img = Image.fromarray((arr * 255.0).astype(np.uint8), mode="RGB")
    if (w, h) != (out_w, out_h):
        img = img.resize((out_w, out_h), Image.Resampling.LANCZOS)

    draw = ImageDraw.Draw(img, "RGBA")
    _draw_scene_overlays(draw, cam, scene, out_w, out_h)
    return img


def _draw_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font: ImageFont.FreeTypeFont, *, bg=(15, 23, 39, 225), border=(56, 189, 248, 210), fg=(224, 242, 254, 255)) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 10, 5
    rx0, ry0 = x - tw * 0.5 - pad_x, y - th * 0.5 - pad_y
    rx1, ry1 = x + tw * 0.5 + pad_x, y + th * 0.5 + pad_y
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=7, fill=bg, outline=border, width=2)
    draw.text((x - tw * 0.5 - bbox[0], y - th * 0.5 - bbox[1]), text, font=font, fill=fg)


def _draw_scene_overlays(draw: ImageDraw.ImageDraw, cam: Camera, scene: dict[str, Any], w: int, h: int) -> None:
    font = ImageFont.truetype(str(FONT_PATH), 17)
    font_sm = ImageFont.truetype(str(FONT_PATH), 15)

    # Project clean frustum corner wireframe rays for spatial clarity
    sensor_cfg = scene.get("sensor")
    if sensor_cfg is not None:
        s_pos, s_fwd, s_right, s_up = _sensor_basis(sensor_cfg["pos"], sensor_cfg["aim"])
        tan_h = math.tan(math.radians(sensor_cfg.get("hfov", 88.0) * 0.5))
        tan_v = math.tan(math.radians(sensor_cfg.get("vfov", 66.0) * 0.5))
        sp_2d = cam.project(tuple(s_pos.tolist()), w, h)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                ray_c = _norm(s_fwd + sx * tan_h * s_right + sy * tan_v * s_up)
                # Intersect with floor z=0 or stop at 2.6m
                t_ray = -float(s_pos[2]) / float(ray_c[2]) if float(ray_c[2]) < -0.08 else 2.4
                t_ray = max(0.4, min(t_ray, 2.7))
                ep = s_pos + ray_c * t_ray
                ep_2d = cam.project(tuple(ep.tolist()), w, h)
                draw.line([sp_2d, ep_2d], fill=(56, 189, 248, 125), width=2)

    # Project optional 3D BedROI polygon overlay (for angled_bed)
    poly_3d = scene.get("bed_poly_3d")
    if poly_3d:
        pts_2d = [cam.project(p, w, h) for p in poly_3d]
        for i in range(len(pts_2d)):
            p1, p2 = pts_2d[i], pts_2d[(i + 1) % len(pts_2d)]
            draw.line([p1, p2], fill=(56, 189, 248, 245), width=4)
        for px, py in pts_2d:
            draw.rounded_rectangle([px - 6, py - 6, px + 6, py + 6], radius=2, fill=(245, 158, 11, 255), outline=(15, 23, 39, 255), width=2)

    # Turnover arc arrows (act_2_blanket_lie)
    if scene.get("turnover_arrows"):
        anchor = scene.get("turnover_pos", (1.62, 1.95, 0.88))
        p_mid = cam.project(anchor, w, h)
        cx, cy = p_mid
        draw.arc([cx - 54, cy - 22, cx + 54, cy + 22], start=195, end=345, fill=(56, 189, 248, 235), width=4)
        draw.polygon([(cx + 52, cy - 8), (cx + 62, cy - 16), (cx + 44, cy - 18)], fill=(56, 189, 248, 245))
        draw.arc([cx - 54, cy - 10, cx + 54, cy + 34], start=15, end=165, fill=(245, 158, 11, 235), width=4)
        draw.polygon([(cx - 52, cy + 20), (cx - 62, cy + 28), (cx - 44, cy + 30)], fill=(245, 158, 11, 245))

    # Minimal crisp CAD dimension brackets (ONLY 3D-projected compact values, NO prose!)
    for dline in scene.get("dim_lines", []):
        a2 = cam.project(dline["a"], w, h)
        b2 = cam.project(dline["b"], w, h)
        col = dline.get("color", (125, 211, 252, 225))
        draw.line([a2, b2], fill=col, width=2)
        mx, my = 0.5 * (a2[0] + b2[0]), 0.5 * (a2[1] + b2[1])
        _draw_pill(draw, mx + dline.get("dx", 0), my + dline.get("dy", 0), dline["label"], font_sm, border=col)

    for tag in scene.get("tags", []):
        px, py = cam.project(tag["pos"], w, h) if "pos" in tag else tag["xy"]
        _draw_pill(
            draw,
            px + tag.get("dx", 0),
            py + tag.get("dy", 0),
            tag["text"],
            font,
            bg=tag.get("bg", (15, 23, 39, 225)),
            border=tag.get("border", (56, 189, 248, 215)),
            fg=tag.get("fg", (224, 242, 254, 255)),
        )


def _standard_room_boxes(bed_x0: float = 0.05, bed_y0: float = 0.06, bed_w: float = 1.20, bed_l: float = 2.00) -> list[dict[str, Any]]:
    bx1, by1 = bed_x0 + bed_w, bed_y0 + bed_l
    boxes: list[dict[str, Any]] = [
        # Floor
        {"min": (0.0, 0.0, -0.04), "max": (3.2, 3.2, 0.0), "color": COL_FLOOR_A, "tag": 1},
        # Back Wall (Y=0) & Left Wall (X=0)
        {"min": (-0.08, -0.08, 0.0), "max": (3.2, 0.0, 2.25), "color": COL_WALL_A, "tag": 2},
        {"min": (-0.08, 0.0, 0.0), "max": (0.0, 3.2, 2.25), "color": COL_WALL_B, "tag": 2},
        # Bed legs & base frame
        {"min": (bed_x0 + 0.04, bed_y0 + 0.04, 0.0), "max": (bed_x0 + 0.12, bed_y0 + 0.12, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bx1 - 0.12, bed_y0 + 0.04, 0.0), "max": (bx1 - 0.04, bed_y0 + 0.12, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bed_x0 + 0.04, by1 - 0.12, 0.0), "max": (bed_x0 + 0.12, by1 - 0.04, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bx1 - 0.12, by1 - 0.12, 0.0), "max": (bx1 - 0.04, by1 - 0.04, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bed_x0, bed_y0, 0.22), "max": (bx1, by1, 0.34), "color": COL_BED_FRAME, "tag": 3},
        # Mattress top at Z=0.50
        {"min": (bed_x0 + 0.01, bed_y0 + 0.05, 0.34), "max": (bx1 - 0.01, by1 - 0.01, 0.50), "color": COL_MATTRESS, "tag": 4},
        # Headboard
        {"min": (bed_x0, bed_y0 - 0.01, 0.22), "max": (bx1, bed_y0 + 0.06, 0.98), "color": COL_WALL_A * 1.35, "tag": 5},
        # Pillow
        {"min": (bed_x0 + 0.20, bed_y0 + 0.10, 0.50), "max": (bx1 - 0.20, bed_y0 + 0.42, 0.58), "color": COL_PILLOW, "tag": 6},
    ]
    return boxes


def _sensor_boxes(pos: tuple[float, float, float], wall: str = "left") -> list[dict[str, Any]]:
    sx, sy, sz = pos
    if wall == "left":
        return [
            {"min": (sx - 0.03, sy - 0.065, sz - 0.09), "max": (sx + 0.04, sy + 0.065, sz + 0.09), "color": COL_DEVICE, "tag": 7},
            {"min": (sx + 0.035, sy - 0.025, sz + 0.02), "max": (sx + 0.05, sy + 0.025, sz + 0.065), "color": COL_LENS, "tag": 8},
        ]
    if wall == "back":
        return [
            {"min": (sx - 0.065, sy - 0.03, sz - 0.09), "max": (sx + 0.065, sy + 0.05, sz + 0.09), "color": COL_DEVICE, "tag": 7},
            {"min": (sx - 0.025, sy + 0.045, sz + 0.02), "max": (sx + 0.025, sy + 0.06, sz + 0.065), "color": COL_LENS, "tag": 8},
        ]
    if wall == "head_back":
        # Mounted via wall stem on Y=3.00 headboard wall, horizontally yawed -45 deg inward (-X, -Y) toward bed head
        piv = (sx, sy - 0.04, sz)
        return [
            {"min": (sx - 0.025, sy + 0.005, sz - 0.035), "max": (sx + 0.025, 3.00, sz + 0.035), "color": COL_BED_FRAME * 1.4, "tag": 7},
            {"min": (sx - 0.075, sy - 0.08, sz - 0.095), "max": (sx + 0.075, sy, sz + 0.095), "color": COL_DEVICE, "tag": 7, "yaw_deg": -45.0, "pivot": piv},
            {"min": (sx - 0.032, sy - 0.090, sz + 0.005), "max": (sx + 0.032, sy - 0.075, sz + 0.062), "color": COL_LENS, "tag": 8, "yaw_deg": -45.0, "pivot": piv},
        ]
    # ceiling / top-down
    return [
        {"min": (sx - 0.08, sy - 0.08, sz - 0.03), "max": (sx + 0.08, sy + 0.08, sz + 0.04), "color": COL_DEVICE, "tag": 7},
        {"min": (sx - 0.03, sy - 0.03, sz - 0.045), "max": (sx + 0.03, sy + 0.03, sz - 0.02), "color": COL_LENS, "tag": 8},
    ]


def _headwall_action_room_boxes(bed_x0: float = 1.02, bed_y0: float = 0.96, bed_w: float = 1.20, bed_l: float = 2.00) -> list[dict[str, Any]]:
    """Room with headboard wall at Y=3.00 facing viewer and MI1602 shifted RIGHT +75cm along the same wall."""
    bx1, by1 = bed_x0 + bed_w, bed_y0 + bed_l
    return [
        # Floor
        {"min": (0.0, 0.0, -0.04), "max": (3.6, 3.2, 0.0), "color": COL_FLOOR_A, "tag": 1},
        # Back Headboard Wall (Y=3.00) & Left Wall (X=0.0)
        {"min": (-0.08, 3.00, 0.0), "max": (3.6, 3.08, 2.45), "color": COL_WALL_A, "tag": 2},
        {"min": (-0.08, 0.0, 0.0), "max": (0.0, 3.08, 2.45), "color": COL_WALL_B, "tag": 2},
        # Bed legs & base frame
        {"min": (bed_x0 + 0.04, bed_y0 + 0.04, 0.0), "max": (bed_x0 + 0.12, bed_y0 + 0.12, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bx1 - 0.12, bed_y0 + 0.04, 0.0), "max": (bx1 - 0.04, bed_y0 + 0.12, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bed_x0 + 0.04, by1 - 0.12, 0.0), "max": (bed_x0 + 0.12, by1 - 0.04, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bx1 - 0.12, by1 - 0.12, 0.0), "max": (bx1 - 0.04, by1 - 0.04, 0.24), "color": COL_BED_FRAME, "tag": 3},
        {"min": (bed_x0, bed_y0, 0.22), "max": (bx1, by1, 0.34), "color": COL_BED_FRAME, "tag": 3},
        # Mattress top at Z=0.50
        {"min": (bed_x0 + 0.01, bed_y0 + 0.01, 0.34), "max": (bx1 - 0.01, by1 - 0.05, 0.50), "color": COL_MATTRESS, "tag": 4},
        # Headboard against Y=3.00 wall
        {"min": (bed_x0, by1 - 0.06, 0.22), "max": (bx1, by1 + 0.02, 0.98), "color": COL_WALL_A * 1.35, "tag": 5},
        # Pillow near headboard
        {"min": (bed_x0 + 0.20, by1 - 0.42, 0.50), "max": (bx1 - 0.20, by1 - 0.10, 0.58), "color": COL_PILLOW, "tag": 6},
    ] + _sensor_boxes((2.37, 2.95, 1.60), "head_back")


def build_scenes() -> dict[str, Any]:
    std_cam = Camera((3.55, 3.05, 2.25), (1.02, 1.05, 0.56), fov_deg=35.0)
    scenes: dict[str, Any] = {}

    # 1. place_side_wall: Bed parallel to X=0 wall, sleeper at X=0.75, sensor at (0.04, 0.72, 1.60)
    s1_boxes = _standard_room_boxes(bed_x0=0.04, bed_y0=0.05, bed_w=1.20, bed_l=2.00) + _sensor_boxes((0.04, 0.72, 1.60), "left")
    scenes["place_side_wall"] = {
        "cam": std_cam,
        "boxes": s1_boxes,
        "bed_xy": (0.04, 0.05, 1.24, 2.05),
        "humans": [{"joints": _lying_joints(0.75, 0.85, 0.50), "color": COL_HUMAN, "glow": 1.0}],
        "sensor": {"pos": (0.06, 0.72, 1.60), "aim": (0.75, 0.72, 0.62), "hfov": 88.0, "vfov": 66.0, "max_range": 2.9, "show_radar": True},
        "dim_lines": [
            {"a": (0.04, 0.14, 0.50), "b": (0.04, 0.14, 1.60), "label": "高 110cm", "dx": -42, "dy": 0},
            {"a": (0.06, 0.72, 0.52), "b": (0.75, 0.72, 0.52), "label": "偏 75cm", "dx": 14, "dy": 20, "color": (134, 239, 172, 235)},
            {"a": (1.26, 1.55, 0.02), "b": (1.92, 1.55, 0.02), "label": "通道 ≥50cm", "dx": 22, "dy": 18},
        ],
        "tags": [
            {"pos": (0.38, 0.72, 1.28), "text": "下俯 52° · ≤1.5m", "dx": 30, "dy": -16, "border": (34, 197, 94, 225), "fg": (187, 247, 208, 255)},
        ],
    }

    # 2. place_head_wall: Bed with headboard on Y=0 wall, sensor on Y=0.04 wall 75cm left of heart, yawed 45 deg inward
    s2_boxes = _standard_room_boxes(bed_x0=0.60, bed_y0=0.04, bed_w=1.20, bed_l=2.00) + _sensor_boxes((0.50, 0.04, 1.60), "back")
    scenes["place_head_wall"] = {
        "cam": Camera((3.35, 3.25, 2.35), (1.15, 1.05, 0.56), fov_deg=35.0),
        "boxes": s2_boxes,
        "bed_xy": (0.60, 0.04, 1.80, 2.04),
        "humans": [{"joints": _lying_joints(1.25, 0.85, 0.50), "color": COL_HUMAN, "glow": 1.0}],
        "sensor": {"pos": (0.50, 0.07, 1.60), "aim": (1.25, 0.78, 0.62), "hfov": 88.0, "vfov": 66.0, "max_range": 3.0, "show_radar": True},
        "dim_lines": [
            {"a": (0.42, 0.04, 0.50), "b": (0.42, 0.04, 1.60), "label": "高 110cm", "dx": -40, "dy": 0},
            {"a": (0.50, 0.05, 1.60), "b": (1.25, 0.05, 1.60), "label": "偏心 75cm", "dx": 0, "dy": -18, "color": (134, 239, 172, 235)},
        ],
        "tags": [
            {"pos": (0.85, 0.42, 1.15), "text": "内旋 45° 对床", "dx": 0, "dy": -12, "border": (34, 197, 94, 230), "fg": (187, 247, 208, 255)},
        ],
    }

    # 3. place_top_down: Overhead centered sensor above centered bed
    s3_boxes = _standard_room_boxes(bed_x0=0.65, bed_y0=0.25, bed_w=1.20, bed_l=2.00) + _sensor_boxes((1.25, 1.22, 2.25), "ceiling")
    scenes["place_top_down"] = {
        "cam": Camera((3.65, 3.25, 2.55), (1.20, 1.20, 0.60), fov_deg=36.0),
        "boxes": s3_boxes,
        "bed_xy": (0.65, 0.25, 1.85, 2.25),
        "humans": [{"joints": _lying_joints(1.25, 1.05, 0.50), "color": COL_HUMAN, "glow": 1.0}],
        "sensor": {"pos": (1.25, 1.22, 2.20), "aim": (1.25, 1.22, 0.50), "hfov": 84.0, "vfov": 64.0, "max_range": 2.9, "show_radar": True},
        "dim_lines": [
            {"a": (0.12, 1.35, 0.02), "b": (0.64, 1.35, 0.02), "label": "≥50cm", "dx": -12, "dy": 14},
            {"a": (1.86, 1.35, 0.02), "b": (2.40, 1.35, 0.02), "label": "≥50cm", "dx": 18, "dy": 14},
        ],
        "tags": [
            {"pos": (1.25, 1.22, 2.02), "text": "正上方居中", "dx": 72, "dy": -10},
        ],
    }

    # 4. place_angled_bed: Corner mount + glowing 4-corner BedROI polygon on mattress
    s4_boxes = _standard_room_boxes(bed_x0=0.45, bed_y0=0.35, bed_w=1.20, bed_l=2.00) + _sensor_boxes((0.04, 0.06, 1.75), "left")
    scenes["place_angled_bed"] = {
        "cam": Camera((3.60, 3.15, 2.38), (1.05, 1.20, 0.52), fov_deg=35.0),
        "boxes": s4_boxes,
        "bed_xy": (0.45, 0.35, 1.65, 2.35),
        "humans": [{"joints": _lying_joints(1.05, 1.15, 0.50), "color": COL_HUMAN, "glow": 1.0}],
        "sensor": {"pos": (0.06, 0.08, 1.75), "aim": (1.05, 1.25, 0.52), "hfov": 84.0, "vfov": 62.0, "max_range": 3.2, "show_radar": False},
        "bed_poly_3d": [
            (0.46, 0.40, 0.505),
            (1.64, 0.40, 0.505),
            (1.64, 2.34, 0.505),
            (0.46, 2.34, 0.505),
        ],
        "tags": [
            {"pos": (1.64, 0.40, 0.60), "text": "多边形贴床 4 角", "dx": 42, "dy": -18},
        ],
    }

    # 5. place_heat_clear: Clean bed FOV + excluded hot bedside lamp & radiator heater far outside cone
    s5_boxes = (
        _standard_room_boxes(bed_x0=0.04, bed_y0=0.05, bed_w=1.20, bed_l=2.00)
        + _sensor_boxes((0.04, 0.72, 1.60), "left")
        + [
            # Excluded floor heater moved far out to X=2.45, Y=0.55
            {"min": (2.30, 0.35, 0.0), "max": (2.56, 0.75, 0.52), "color": COL_HAZARD * 0.75, "tag": 11},
            # Excluded bedside lamp pedestal & hot shade at X=2.15, Y=2.15
            {"min": (2.05, 2.05, 0.0), "max": (2.25, 2.25, 0.45), "color": COL_BED_FRAME, "tag": 11},
            {"min": (2.00, 2.00, 0.45), "max": (2.30, 2.30, 0.68), "color": COL_HAZARD * 0.88, "tag": 11},
        ]
    )
    scenes["place_heat_clear"] = {
        "cam": Camera((3.65, 3.15, 2.25), (1.18, 1.10, 0.56), fov_deg=36.0),
        "boxes": s5_boxes,
        "bed_xy": (0.04, 0.05, 1.24, 2.05),
        "humans": [{"joints": _lying_joints(0.75, 0.85, 0.50), "color": COL_HUMAN, "glow": 1.0}],
        "sensor": {"pos": (0.06, 0.72, 1.60), "aim": (0.75, 0.72, 0.62), "hfov": 74.0, "vfov": 58.0, "max_range": 2.3, "show_radar": True},
        "tags": [
            {"pos": (2.43, 0.55, 0.66), "text": "✕ 移出暖气", "dx": 0, "dy": -12, "border": (239, 68, 68, 230), "fg": (254, 202, 202, 255)},
            {"pos": (2.15, 2.15, 0.80), "text": "✕ 关掉台灯", "dx": 0, "dy": -12, "border": (239, 68, 68, 230), "fg": (254, 202, 202, 255)},
        ],
    }

    # --- STAGE 1B RECORDING ACTION SCENES (Headboard wall + right +75cm mount folded 45 deg inward) ---
    act_cam = Camera((0.25, -1.55, 2.40), (1.38, 1.90, 0.82), fov_deg=42.0)
    act_boxes = _headwall_action_room_boxes()
    act_bed_xy = (1.02, 0.96, 2.22, 2.96)
    act_sensor = {"pos": (2.37, 2.93, 1.60), "aim": (1.62, 2.18, 0.58), "hfov": 88.0, "vfov": 66.0, "max_range": 3.4, "show_radar": False}

    # 7. act_2_blanket_lie: Lying person covered smoothly by sculpted quilted blanket + curved turn-over arrows
    scenes["act_2_blanket_lie"] = {
        "cam": act_cam,
        "boxes": act_boxes,
        "bed_xy": act_bed_xy,
        "humans": [{"joints": _lying_joints(1.62, 2.05, 0.50, head_at_back=True), "color": COL_HUMAN, "glow": 1.0}],
        "blanket_box": {"min": (1.08, 0.98, 0.50), "max": (2.16, 2.20, 0.72), "body_cx": 1.62, "color": COL_BLANKET},
        "sensor": act_sensor,
        "turnover_arrows": True,
        "turnover_pos": (1.62, 1.85, 0.86),
    }

    # 8. act_3_bedside_sit: Adult sitting steadily upright on visible bed edge facing open aisle
    scenes["act_3_bedside_sit"] = {
        "cam": act_cam,
        "boxes": act_boxes,
        "bed_xy": act_bed_xy,
        "humans": [{"joints": _sitting_bedside_joints(1.08, 1.85, 0.50, facing_dir=-1.0), "color": COL_HUMAN, "glow": 1.0}],
        "sensor": act_sensor,
    }

    # 9. act_4_padded_fall: Thick emerald-green bedside safety mat + adult resting comfortably on mat inside 45 deg cone
    s9_boxes = act_boxes + [
        # Plush emerald-green safety exercise mat laid flat in open left-front bedside walkway
        {"min": (0.06, 1.12, 0.0), "max": (0.96, 2.82, 0.095), "color": COL_MAT_SAFE, "tag": 12},
    ]
    scenes["act_4_padded_fall"] = {
        "cam": act_cam,
        "boxes": s9_boxes,
        "bed_xy": act_bed_xy,
        "humans": [{"joints": _lying_joints(0.51, 2.02, 0.095, side_roll=True, head_at_back=True), "color": COL_HUMAN, "glow": 1.15}],
        "sensor": act_sensor,
    }

    # 10. act_5_dual_care: Person lying in bed under blanket + caregiver leaning cleanly beside waist of bed
    scenes["act_5_dual_care"] = {
        "cam": act_cam,
        "boxes": act_boxes,
        "bed_xy": act_bed_xy,
        "humans": [
            {"joints": _lying_joints(1.62, 2.05, 0.50, head_at_back=True), "color": COL_HUMAN, "glow": 0.95},
            {"joints": _caregiver_leaning_joints(0.62, 1.55, lean_dir=1.0), "color": COL_HUMAN_CARE, "glow": 0.55},
        ],
        "blanket_box": {"min": (1.08, 0.98, 0.50), "max": (2.16, 2.20, 0.72), "body_cx": 1.62, "color": COL_BLANKET},
        "sensor": act_sensor,
    }

    return scenes


def render_cooldown_triptych(out_w: int = OUT_W, out_h: int = OUT_H) -> Image.Image:
    """6. act_1_cooldown: 3-panel horizontal visual storyboard (Empty -> Lying -> Walked Away Residual)."""
    pw = (out_w - 16) // 3
    cam = Camera((0.20, -1.75, 2.50), (1.35, 1.92, 0.84), fov_deg=46.0)
    base_boxes = _headwall_action_room_boxes()
    bed_xy = (1.02, 0.96, 2.22, 2.96)
    sensor_cfg = {"pos": (2.37, 2.93, 1.60), "aim": (1.62, 2.18, 0.58), "hfov": 88.0, "vfov": 66.0, "max_range": 3.4, "show_radar": False}

    panels_cfg = [
        {
            "label": "① 空床 15s",
            "border": (56, 189, 248, 220),
            "scene": {
                "cam": cam,
                "boxes": base_boxes,
                "bed_xy": bed_xy,
                "humans": [],
                "sensor": sensor_cfg,
            },
        },
        {
            "label": "② 躺床 15s",
            "border": (245, 158, 11, 220),
            "scene": {
                "cam": cam,
                "boxes": base_boxes,
                "bed_xy": bed_xy,
                "humans": [{"joints": _lying_joints(1.62, 2.05, 0.50, head_at_back=True), "color": COL_HUMAN, "glow": 1.1}],
                "sensor": sensor_cfg,
            },
        },
        {
            "label": "③ 离开 15s",
            "border": (34, 197, 94, 220),
            "scene": {
                "cam": cam,
                "boxes": base_boxes,
                "bed_xy": bed_xy,
                "humans": [{"joints": _standing_joints(0.76, 1.12), "color": COL_HUMAN, "glow": 0.85}],
                "residual_center": (1.62, 2.00, 0.50),
                "sensor": sensor_cfg,
            },
        },
    ]

    canvas = Image.new("RGB", (out_w, out_h), (11, 18, 32))
    draw = ImageDraw.Draw(canvas, "RGBA")
    font = ImageFont.truetype(str(FONT_PATH), 17)

    for idx, pc in enumerate(panels_cfg):
        sub = _render_scene(pc["scene"], out_w=pw, out_h=out_h)
        x0 = idx * (pw + 8)
        canvas.paste(sub, (x0, 0))
        _draw_pill(draw, x0 + 62, 26, pc["label"], font, border=pc["border"])

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D studio coach illustrations.")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of scene names to render.")
    args = parser.parse_args()

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    scenes = build_scenes()
    all_names = list(scenes.keys()) + ["act_1_cooldown"]
    targets = args.only if args.only else all_names

    for name in targets:
        t0 = time.perf_counter()
        if name == "act_1_cooldown":
            img = render_cooldown_triptych()
        elif name in scenes:
            sc = scenes[name]
            if name.startswith("act_") and sc.get("sensor"):
                _, sy = sc["cam"].project(sc["sensor"]["pos"], OUT_W, OUT_H)
                if sy < 48:
                    raise AssertionError(f"{name}: wall sensor clipped near top (y={sy:.1f} < 48)")
            img = _render_scene(sc)
        else:
            raise ValueError(f"Unknown scene '{name}'. Choices: {all_names}")
        out_path = ASSETS_DIR / f"{name}.png"
        img.save(out_path, format="PNG", optimize=True)
        print(f"Rendered {out_path.name} ({img.size[0]}x{img.size[1]}) in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
