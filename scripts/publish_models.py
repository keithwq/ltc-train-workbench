"""Validate candidate ONNX models against hard budgets and publish to code/ts -> code/sanjia."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_WB_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_WB_SRC) not in sys.path:
    sys.path.insert(0, str(_WB_SRC))

from ml_train.paths import WORKBENCH_ROOT, get_sanjia_root, get_ts_root

SCENE_MODEL_NAME = "thermal_scene_v1.onnx"
ACTION_MODEL_NAME = "thermal_action_v1.onnx"
MANIFEST_NAME = "model_manifest.json"
REQUIRED_MODEL_FILES = (SCENE_MODEL_NAME, ACTION_MODEL_NAME, MANIFEST_NAME)

SCENE_MAX_BYTES = 2 * 1024 * 1024  # 2.0 MiB
ACTION_MAX_BYTES = 512 * 1024      # 512 KiB


def validate_candidate_models(models_dir: Path) -> dict[str, Any]:
    """Validate ONNX file budgets, single-file embedding, manifest JSON, and ORT inference shapes."""
    models_dir = Path(models_dir).resolve()
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Candidate models directory not found: {models_dir}")

    sidecars = sorted(p.name for p in models_dir.glob("*.onnx.data"))
    if sidecars:
        raise ValueError(f"External ONNX data sidecars forbidden: {sidecars}")

    scene_path = models_dir / SCENE_MODEL_NAME
    action_path = models_dir / ACTION_MODEL_NAME
    manifest_path = models_dir / MANIFEST_NAME

    for req in (scene_path, action_path, manifest_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required candidate model artifact: {req}")

    scene_bytes = scene_path.stat().st_size
    action_bytes = action_path.stat().st_size
    if scene_bytes <= 0 or scene_bytes > SCENE_MAX_BYTES:
        raise ValueError(f"{SCENE_MODEL_NAME} size {scene_bytes}B exceeds budget (1..{SCENE_MAX_BYTES}B)")
    if action_bytes <= 0 or action_bytes > ACTION_MAX_BYTES:
        raise ValueError(f"{ACTION_MODEL_NAME} size {action_bytes}B exceeds budget (1..{ACTION_MAX_BYTES}B)")

    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest_data, dict):
        raise ValueError(f"Invalid manifest JSON object in {manifest_path}")

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1

    scene_sess = ort.InferenceSession(str(scene_path), sess_options=so, providers=["CPUExecutionProvider"])
    scene_in_name = scene_sess.get_inputs()[0].name
    scene_out = scene_sess.run(None, {scene_in_name: np.zeros((1, 6, 120, 160), dtype=np.float32)})
    if len(scene_out) != 3:
        raise ValueError(f"Expected 3 outputs from {SCENE_MODEL_NAME}, got {len(scene_out)}")

    action_sess = ort.InferenceSession(str(action_path), sess_options=so, providers=["CPUExecutionProvider"])
    action_in_name = action_sess.get_inputs()[0].name
    action_out = action_sess.run(None, {action_in_name: np.zeros((1, 16, 18), dtype=np.float32)})
    if len(action_out) != 2:
        raise ValueError(f"Expected 2 outputs from {ACTION_MODEL_NAME}, got {len(action_out)}")

    return {
        "models_dir": str(models_dir),
        "scene_size_bytes": scene_bytes,
        "action_size_bytes": action_bytes,
        "scene_output_shapes": [list(arr.shape) for arr in scene_out],
        "action_output_shapes": [list(arr.shape) for arr in action_out],
        "manifest_keys": sorted(manifest_data.keys()),
    }


def publish_models(
    src_models_dir: Path,
    ts_root: Path,
    sanjia_root: Path | None = None,
    sync_sanjia: bool = True,
) -> dict[str, Any]:
    """Validate candidate models, deploy to code/ts, and optionally sync code/sanjia."""
    src_models_dir = Path(src_models_dir).resolve()
    ts_root = Path(ts_root).resolve()
    summary = validate_candidate_models(src_models_dir)

    dst_models_dir = ts_root / "src" / "thermal_kit" / "analytics" / "models"
    dst_models_dir.mkdir(parents=True, exist_ok=True)
    for fname in REQUIRED_MODEL_FILES:
        data = (src_models_dir / fname).read_bytes()
        (dst_models_dir / fname).write_bytes(data)

    synced_output = ""
    if sync_sanjia:
        target_sanjia = Path(sanjia_root).resolve() if sanjia_root is not None else get_sanjia_root()
        sync_script = target_sanjia / "scripts" / "sync_core_from_ts.py"
        if not sync_script.is_file():
            raise FileNotFoundError(f"sync_core_from_ts.py not found: {sync_script}")
        proc = subprocess.run(
            [sys.executable, str(sync_script), "--ts-root", str(ts_root)],
            capture_output=True,
            text=True,
            check=True,
        )
        synced_output = proc.stdout.strip()

    summary["published_to"] = str(dst_models_dir)
    summary["sanjia_synced"] = bool(sync_sanjia)
    summary["sync_output"] = synced_output
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and publish ONNX models to code/ts and code/sanjia.")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=WORKBENCH_ROOT / "artifacts" / "models",
        help="Candidate models directory (default: artifacts/models)",
    )
    parser.add_argument("--ts-root", type=Path, default=get_ts_root(), help="Target code/ts repository root")
    parser.add_argument("--sanjia-root", type=Path, default=get_sanjia_root(), help="Target code/sanjia repository root")
    parser.add_argument("--check-only", action="store_true", help="Validate candidate models without copying")
    parser.add_argument("--no-sync-sanjia", action="store_true", help="Publish to code/ts without syncing code/sanjia")
    args = parser.parse_args()

    if args.check_only:
        res = validate_candidate_models(args.models_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    res = publish_models(
        args.models_dir,
        args.ts_root,
        sanjia_root=args.sanjia_root,
        sync_sanjia=not args.no_sync_sanjia,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
