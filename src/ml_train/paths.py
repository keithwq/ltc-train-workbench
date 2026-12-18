"""Cross-repository path resolution for code/train-workbench, code/ts, code/sanjia, and research/mi1602-ltc-ml."""

from __future__ import annotations

import os
import sys
from pathlib import Path

WORKBENCH_ROOT = Path(__file__).resolve().parents[2]
DEV_ROOT = WORKBENCH_ROOT.parents[1]


def get_ts_root() -> Path:
    """Return path to sibling code/ts repository (override via THERMAL_TS_ROOT)."""
    override = os.environ.get("THERMAL_TS_ROOT")
    if override:
        return Path(override).resolve()
    return (DEV_ROOT / "code" / "ts").resolve()


def get_sanjia_root() -> Path:
    """Return path to sibling code/sanjia repository (override via THERMAL_SANJIA_ROOT)."""
    override = os.environ.get("THERMAL_SANJIA_ROOT")
    if override:
        return Path(override).resolve()
    return (DEV_ROOT / "code" / "sanjia").resolve()


def get_research_root() -> Path:
    """Return path to research/mi1602-ltc-ml repository (override via THERMAL_RESEARCH_ROOT)."""
    override = os.environ.get("THERMAL_RESEARCH_ROOT")
    if override:
        return Path(override).resolve()
    return (DEV_ROOT / "research" / "mi1602-ltc-ml").resolve()


def ensure_thermal_kit_on_path() -> Path:
    """Insert workbench src and sibling code/ts/src into sys.path and verify thermal_kit exists."""
    wb_src = WORKBENCH_ROOT / "src"
    ts_src = get_ts_root() / "src"
    for p in (wb_src, ts_src):
        p_str = str(p)
        if p_str not in sys.path:
            sys.path.insert(0, p_str)
    if not (ts_src / "thermal_kit").is_dir():
        raise FileNotFoundError(f"thermal_kit package not found under {ts_src}")
    return ts_src


def resolve_dataset_dir(dataset_name: str, research_root: Path | None = None) -> Path:
    """Resolve a dataset directory from holdout_eval/ (for holdout IDs) or train_batches/."""
    from ml_train.real_pseudo_labels import is_holdout_dataset

    root = Path(research_root) if research_root is not None else get_research_root()
    if is_holdout_dataset(dataset_name):
        return root / "datasets" / "holdout_eval" / dataset_name
    holdout_candidate = root / "datasets" / "holdout_eval" / dataset_name
    if holdout_candidate.is_dir():
        return holdout_candidate
    return root / "datasets" / "train_batches" / dataset_name


def get_dataset_configs_path(research_root: Path | None = None) -> Path:
    """Return path to datasets/dataset_configs.json."""
    root = Path(research_root) if research_root is not None else get_research_root()
    return root / "datasets" / "dataset_configs.json"


def get_annotations_root(research_root: Path | None = None) -> Path:
    """Return path to datasets/annotations root directory."""
    root = Path(research_root) if research_root is not None else get_research_root()
    return root / "datasets" / "annotations"


def get_scene_annotations_dir(research_root: Path | None = None) -> Path:
    """Return path to datasets/annotations/scene directory."""
    return get_annotations_root(research_root) / "scene"


def get_action_annotations_dir(research_root: Path | None = None) -> Path:
    """Return path to datasets/annotations/actions directory."""
    return get_annotations_root(research_root) / "actions"


def get_experiments_dir(research_root: Path | None = None) -> Path:
    """Return path to research experiments directory."""
    root = Path(research_root) if research_root is not None else get_research_root()
    return root / "experiments"


def get_candidate_models_dir(workbench_root: Path | None = None) -> Path:
    """Return path to staging candidate ONNX models inside train-workbench."""
    wb = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
    return wb / "artifacts" / "candidate_models"
