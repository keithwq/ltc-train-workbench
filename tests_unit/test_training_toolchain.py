"""Unit tests for cross-repo train-workbench paths, data guards, prelabels, and model publishing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from ml_train.paths import (
    ensure_thermal_kit_on_path,
    get_research_root,
    get_sanjia_root,
    get_ts_root,
    resolve_dataset_dir,
)

ensure_thermal_kit_on_path()


class TestCrossRepoPathsAndIsolation(unittest.TestCase):
    def test_paths_resolution_and_holdout_routing(self) -> None:
        ts_root = get_ts_root()
        sanjia_root = get_sanjia_root()
        research_root = get_research_root()

        self.assertTrue((ts_root / "src" / "thermal_kit").is_dir())
        self.assertEqual(sanjia_root.name, "sanjia")
        self.assertTrue((research_root / "datasets").is_dir())

        holdout_dir = resolve_dataset_dir("ASH01202_20261216_135208", research_root)
        train_dir = resolve_dataset_dir("ASH01202_20261216_135110", research_root)
        self.assertEqual(holdout_dir.parent.name, "holdout_eval")
        self.assertEqual(train_dir.parent.name, "train_batches")
        self.assertTrue(holdout_dir.is_dir())
        self.assertFalse((research_root / "datasets" / "train_batches" / "ASH01202_20261216_135208").exists())
        self.assertFalse((ts_root / "data" / "samples" / "ASH01202_20261216_135208").exists())


class TestMlTrainingToolchainAndGuards(unittest.TestCase):
    def test_synth_generator_shapes_modes_and_cooling_bed_coverage(self) -> None:
        from ml_train.synth_generator import generate_training_sequences

        seqs = generate_training_sequences(num_sequences=12, seed=42, frames_per_seq=18)
        self.assertEqual(len(seqs), 12)
        modes = {s.mount_mode for s in seqs}
        profiles = {s.device_profile for s in seqs}
        self.assertIn("side_angled", modes)
        self.assertIn("top_down", modes)
        self.assertIn("fixed_dual_modal", profiles)
        self.assertIn("portable_ir_service", profiles)

        saw_bed_px = False
        saw_person_px = False
        saw_zero_prior_portable = False
        for seq in seqs:
            self.assertEqual(len(seq.frames), 18)
            for fr in seq.frames:
                self.assertEqual(fr.x.shape, (6, 120, 160))
                self.assertEqual(fr.x.dtype, np.float32)
                self.assertEqual(fr.sem_mask.shape, (120, 160))
                self.assertTrue(set(np.unique(fr.sem_mask)).issubset({0, 1, 2}))
                self.assertEqual(fr.center_hm.shape, (2, 60, 80))
                self.assertEqual(fr.offset_map.shape, (2, 60, 80))
                self.assertEqual(fr.offset_weight.shape, (60, 80))
                if int((fr.sem_mask == 1).sum()) > 50:
                    saw_bed_px = True
                if int((fr.sem_mask == 2).sum()) > 50:
                    saw_person_px = True
                if seq.device_profile == "portable_ir_service":
                    self.assertAlmostEqual(float(fr.x[5].max()), 0.0, places=6)
                    saw_zero_prior_portable = True
        self.assertTrue(saw_bed_px)
        self.assertTrue(saw_person_px)
        self.assertTrue(saw_zero_prior_portable)

    def test_real_pseudo_labels_enforces_strict_135208_holdout_guard(self) -> None:
        from ml_train.real_pseudo_labels import (
            HOLDOUT_DATASETS,
            REAL_CANONICAL_CONFIGS,
            extract_real_scene_samples,
            is_holdout_dataset,
        )

        self.assertIn("ASH01202_20261216_135208", HOLDOUT_DATASETS)
        self.assertTrue(is_holdout_dataset("ASH01202_20261216_135208"))
        self.assertEqual(REAL_CANONICAL_CONFIGS["ASH01202_20261216_1011_1031"].mount_mode, "top_down")
        self.assertEqual(REAL_CANONICAL_CONFIGS["ASH01202_20261216_135110"].mount_mode, "side_angled")

        samples_root = get_research_root() / "datasets" / "train_batches"
        with self.assertRaises(ValueError):
            extract_real_scene_samples(
                samples_root,
                dataset_names=("ASH01202_20261216_135208",),
            )

        if (samples_root / "ASH01202_20261216_135110").exists():
            train_s, val_s = extract_real_scene_samples(samples_root, max_per_dataset=24, stride=5)
            names = {s["dataset_name"] for s in (train_s + val_s)}
            self.assertNotIn("ASH01202_20261216_135208", names)
            self.assertTrue(len(train_s) > 0)

    def test_export_prelabels_and_load_manual_annotations_roundtrip(self) -> None:
        from ml_train.export_prelabels import load_manual_annotations, save_annotation_sample

        with tempfile.TemporaryDirectory() as tmp:
            sample_dir = Path(tmp) / "ASH01202_20261216_135110_00010"
            raw = np.full((120, 160), 16.0, dtype=np.float32)
            raw[60:100, 30:80] = 24.5
            raw[30:75, 95:115] = 32.0
            mask = np.zeros((120, 160), dtype=np.uint8)
            mask[60:100, 30:80] = 1
            mask[30:75, 95:115] = 2
            meta = {"dataset_name": "ASH01202_20261216_135110", "mount_mode": "side_angled", "frame_idx": 10}
            save_annotation_sample(sample_dir, raw, mask, meta)
            self.assertTrue((sample_dir / "raw_vis.png").is_file())
            self.assertTrue((sample_dir / "mask.png").is_file())
            self.assertTrue((sample_dir / "meta.json").is_file())

            loaded = load_manual_annotations(Path(tmp))
            self.assertEqual(len(loaded), 1)
            self.assertTrue(np.array_equal(loaded[0]["sem_mask"], mask))
            self.assertEqual(loaded[0]["meta"]["dataset_name"], "ASH01202_20261216_135110")


class TestPublishModelsGuard(unittest.TestCase):
    def test_validate_and_publish_models_with_sidecar_and_size_guards(self) -> None:
        from publish_models import (
            ACTION_MODEL_NAME,
            MANIFEST_NAME,
            SCENE_MAX_BYTES,
            SCENE_MODEL_NAME,
            publish_models,
            validate_candidate_models,
        )

        shipped_dir = get_ts_root() / "src" / "thermal_kit" / "analytics" / "models"
        summary = validate_candidate_models(shipped_dir)
        self.assertEqual(summary["scene_output_shapes"], [[1, 3, 120, 160], [1, 2, 60, 80], [1, 2, 60, 80]])
        self.assertEqual(summary["action_output_shapes"], [[1, 4], [1, 3]])
        self.assertIn("thermal_scene_v1", summary["manifest_keys"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cand_dir = tmp_path / "cand"
            cand_dir.mkdir()
            for fname in (SCENE_MODEL_NAME, ACTION_MODEL_NAME, MANIFEST_NAME):
                (cand_dir / fname).write_bytes((shipped_dir / fname).read_bytes())

            # Reject external .onnx.data sidecar
            sidecar = cand_dir / (SCENE_MODEL_NAME + ".data")
            sidecar.write_bytes(b"sidecar")
            with self.assertRaises(ValueError):
                validate_candidate_models(cand_dir)
            sidecar.unlink()

            # Reject oversized scene model
            orig_scene = (cand_dir / SCENE_MODEL_NAME).read_bytes()
            (cand_dir / SCENE_MODEL_NAME).write_bytes(b"\x00" * (SCENE_MAX_BYTES + 1))
            with self.assertRaises(ValueError):
                validate_candidate_models(cand_dir)
            (cand_dir / SCENE_MODEL_NAME).write_bytes(orig_scene)

            # Publish cleanly to isolated temp ts target without touching real ts
            fake_ts = tmp_path / "fake_ts"
            res = publish_models(cand_dir, fake_ts, sync_sanjia=False)
            dst_models = fake_ts / "src" / "thermal_kit" / "analytics" / "models"
            self.assertTrue((dst_models / SCENE_MODEL_NAME).is_file())
            self.assertTrue((dst_models / ACTION_MODEL_NAME).is_file())
            self.assertTrue(isinstance(json.loads((dst_models / MANIFEST_NAME).read_text(encoding="utf-8")), dict))
            self.assertFalse(res["sanjia_synced"])


if __name__ == "__main__":
    unittest.main()
