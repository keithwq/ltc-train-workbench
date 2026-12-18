# MI1602 Train Workbench (`:8769`) Design Specification

**Date**: 2026-12-18  
**Repository**: `d:\dev\code\train-workbench`  
**Status**: Approved (`方案1` — Pure Python `aiohttp` + Zero-Build ES2019 Web Studio)

## 1. Goals & Architecture Boundaries

1. Provide a standalone local Web Training & Annotation Studio on `http://127.0.0.1:8769` with zero Node/React build steps (`ES2019` vanilla HTML/CSS/Canvas frontend).
2. Strictly enforce `holdout_eval/` isolation (`ASH01202_20261216_135208` and all `02_独立留出测试集` directories):
   - Holdout datasets can be inspected read-only (health & frame previews) and discovered by `benchmark_ab.py`,
   - Keyframe extraction, scene/action annotation writes, config mutations into training, and training triggers against holdout datasets are rejected with HTTP `403` / `PermissionError`.
3. Fix the three ML training pipeline gaps simultaneously:
   - **Scene**: Save stateful 6-channel `ThermalFeatureExtractor` tensors into `features.npz` and real dual-person `instances` (`cx, cy, hx, hy`) in `meta.json`, supervising both segmentation and center/head + Voronoi offset heads (`kp_weight = 1.0`).
   - **Action**: Harvest real `(16, 18)` trajectory feature windows from `datasets/annotations/actions/<dataset>.json` and oversample 3x alongside synthetic sequences.
   - **Dynamic Configs & 6-Gate A/B**: Persist per-dataset `BedROI`, `mount_mode`, and `device_profile` in `research/mi1602-ltc-ml/datasets/dataset_configs.json`, dynamically override candidate ONNX paths in `benchmark_ab.py`, discover all `holdout_eval/` directories, and gate `POST /api/publish` on automated Gates 1–5 + explicit human confirmation (Gate 6).

## 2. Five Workbench Tabs

1. **数据集与质检 (Dataset & BedROI)**: Dataset list (`train_batches` vs `holdout_eval`), frame count/dropped-frame/noise/thermal health check, frame scrubber, and interactive polygon/rectangle `BedROI` + `mount_mode` (`ceiling` / `wall` / `side_wall`) editor saved to `dataset_configs.json`.
2. **场景标注 (Scene Annotator)**: Stratified / diff-aware keyframe extraction (`features.npz` + `raw_vis.png` + `mask.png` + `meta.json`), 4x crisp `image-rendering: pixelated` dual-canvas overlay (`160x120`), brush/eraser/polygon/rect tools for classes `0=背景`, `1=人体`, `2=床铺`, and dual-person head-point placement (`P1/P2 hx, hy`) with undo and keyboard shortcuts.
3. **动作时序标注 (Action Timeline)**: Frame player + track overlay for assigning timeline posture intervals (`STANDING`, `SITTING`, `LYING_IN_BED`, `LYING_FLOOR`) and instantaneous events (`fall_impact`, `fall_down`, `bed_care`), plus 4-corner visual SOP checklist (`T10_bedside_seated`..`T14_dual_care`).
4. **训练控制台 (Training Console)**: Background single-locked subprocess execution of `extract_prelabels`, `train_scene`, `train_action`, and `benchmark_ab` with live log tailing and cancel support.
5. **A/B 评测与发布 (Evaluation & Publish)**: 6-gate `eval_report.json` dashboard, 4-column visual comparison contact sheets served from `research/mi1602-ltc-ml/experiments/<exp_id>/`, Gate 6 human confirmation checkbox, and gated publish to `code/ts` + `code/sanjia`.
