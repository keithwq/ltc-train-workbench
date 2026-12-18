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


class TestCustomDiscoveryAndBenchmarkAbHelpers(unittest.TestCase):
    def test_real_pseudo_labels_discovers_custom_batches_and_holdout_eval_dirs(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch

        from ml_train.real_pseudo_labels import (
            _resolve_dataset_config,
            extract_real_scene_samples,
            is_holdout_dataset,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            holdout_root = root / "datasets" / "holdout_eval" / "custom_holdout_batch"
            train_root = root / "datasets" / "train_batches"
            holdout_dup = train_root / "custom_holdout_batch"
            custom_ds = train_root / "custom_batch_topdown"
            holdout_root.mkdir(parents=True)
            holdout_dup.mkdir(parents=True)
            custom_ds.mkdir(parents=True)

            (custom_ds / "session.json").write_text(
                json.dumps(
                    {
                        "recommended_mount_mode": "top_down",
                        "auto_measured_bed_roi": {"x0": 15, "y0": 15, "x1": 65, "y1": 85},
                    }
                ),
                encoding="utf-8",
            )
            from thermal_kit.protocol import SPI_FRAME_BYTES

            for idx in range(10):
                (holdout_dup / f"frame_{idx:03d}.bin").write_bytes(b"\x00" * SPI_FRAME_BYTES)
                (custom_ds / f"frame_{idx:03d}.bin").write_bytes(b"\x00" * SPI_FRAME_BYTES)

            self.assertTrue(is_holdout_dataset("custom_holdout_batch", research_root=root))
            self.assertFalse(is_holdout_dataset("custom_batch_topdown", research_root=root))

            with self.assertRaises(ValueError):
                extract_real_scene_samples(train_root, dataset_names=("custom_holdout_batch",))

            port_cfg = _resolve_dataset_config("portable_trial_01", root / "missing_dir")
            self.assertEqual(port_cfg.device_profile, "portable_ir_service")
            self.assertIsNone(port_cfg.bed_roi)

            frame_counter = {"ts": 1000}

            def _fake_parse(_raw: bytes, verify_crc: bool = True):
                frame_counter["ts"] += 200
                temp = np.full((120, 160), 21.0, dtype=np.float32)
                temp[20:70, 20:60] = 24.5
                temp[30:50, 100:120] = 31.5
                return SimpleNamespace(
                    header=SimpleNamespace(timestamp_ms=frame_counter["ts"]),
                    temp_c=temp,
                )

            with patch("ml_train.real_pseudo_labels.parse_spi_frame", side_effect=_fake_parse):
                train_s, val_s = extract_real_scene_samples(
                    train_root, dataset_names=None, max_per_dataset=10, stride=1
                )

            all_names = {s["dataset_name"] for s in (train_s + val_s)}
            self.assertEqual(all_names, {"custom_batch_topdown"})
            self.assertEqual((train_s + val_s)[0]["mount_mode"], "top_down")

    def test_benchmark_ab_resolve_models_dir_and_use_models_dir(self) -> None:
        from ml_train.benchmark_ab import _resolve_models_dir, _use_models_dir
        from thermal_kit.analytics import ml_action, ml_detector, ml_runtime

        orig_rt_scene = ml_runtime.DEFAULT_SCENE_MODEL_PATH
        orig_rt_action = ml_runtime.DEFAULT_ACTION_MODEL_PATH
        orig_det_scene = ml_detector.DEFAULT_SCENE_MODEL_PATH
        orig_act_action = ml_action.DEFAULT_ACTION_MODEL_PATH

        with tempfile.TemporaryDirectory() as tmp:
            cand_dir = Path(tmp) / "cand_models"
            cand_dir.mkdir()
            self.assertEqual(_resolve_models_dir(cand_dir), cand_dir.resolve())

            with _use_models_dir(cand_dir):
                self.assertEqual(ml_runtime.DEFAULT_SCENE_MODEL_PATH, cand_dir / "thermal_scene_v1.onnx")
                self.assertEqual(ml_runtime.DEFAULT_ACTION_MODEL_PATH, cand_dir / "thermal_action_v1.onnx")
                self.assertEqual(ml_detector.DEFAULT_SCENE_MODEL_PATH, cand_dir / "thermal_scene_v1.onnx")
                self.assertEqual(ml_action.DEFAULT_ACTION_MODEL_PATH, cand_dir / "thermal_action_v1.onnx")

        self.assertEqual(ml_runtime.DEFAULT_SCENE_MODEL_PATH, orig_rt_scene)
        self.assertEqual(ml_runtime.DEFAULT_ACTION_MODEL_PATH, orig_rt_action)
        self.assertEqual(ml_detector.DEFAULT_SCENE_MODEL_PATH, orig_det_scene)
        self.assertEqual(ml_action.DEFAULT_ACTION_MODEL_PATH, orig_act_action)


class TestWorkbenchPipelineUpgrades(unittest.TestCase):
    def test_dataset_configs_and_6ch_keypoint_targets(self) -> None:
        from ml_train.dataset_store import analytics_config_from_entry, load_dataset_configs, save_dataset_config
        from ml_train.export_prelabels import load_manual_annotations, save_annotation_sample
        from ml_train.real_pseudo_labels import build_keypoint_targets_from_instances

        with tempfile.TemporaryDirectory() as tmp:
            r_root = Path(tmp) / "research"
            (r_root / "datasets" / "train_batches" / "my_custom_room").mkdir(parents=True)
            (r_root / "datasets" / "holdout_eval" / "ASH01202_20261216_135208").mkdir(parents=True)

            with self.assertRaises(PermissionError):
                save_dataset_config("ASH01202_20261216_135208", {"mount_mode": "side_angled"}, research_root=r_root)

            saved = save_dataset_config(
                "my_custom_room",
                {
                    "mount_mode": "top_down",
                    "device_profile": "fixed_dual_modal",
                    "bed_roi": {"x0": 10, "y0": 20, "x1": 90, "y1": 100, "polygon": [[10, 20], [90, 20], [90, 100], [10, 100]]},
                },
                research_root=r_root,
            )
            configs = load_dataset_configs(research_root=r_root)
            self.assertIn("my_custom_room", configs)
            acfg = analytics_config_from_entry(saved)
            self.assertEqual(acfg.mount_mode, "top_down")
            self.assertIsNotNone(acfg.bed_roi)
            self.assertEqual(acfg.bed_roi.x1, 90)

            # Save 6ch features.npz + dual-person instances and load via load_manual_annotations
            sdir = r_root / "datasets" / "annotations" / "scene" / "my_custom_room" / "s_00001"
            raw = np.full((120, 160), 20.0, dtype=np.float32)
            sem = np.zeros((120, 160), dtype=np.uint8)
            sem[25:80, 25:70] = 1
            sem[40:65, 95:115] = 2
            feats = np.ones((6, 120, 160), dtype=np.float32) * 0.25
            meta = {
                "dataset": "my_custom_room",
                "frame_idx": 1,
                "verified": True,
                "instances": [{"id": 1, "cx": 105.0, "cy": 52.0, "hx": 105.0, "hy": 43.0}],
            }
            save_annotation_sample(sdir, raw, sem, meta, features_6ch=feats)
            loaded = load_manual_annotations(r_root / "datasets" / "annotations" / "scene", require_verified=True)
            self.assertEqual(len(loaded), 1)
            self.assertIsNotNone(loaded[0]["x"])
            self.assertEqual(loaded[0]["x"].shape, (6, 120, 160))

            hm, off, ow, kp_w = build_keypoint_targets_from_instances(sem, meta["instances"])
            self.assertEqual(kp_w, 1.0)
            self.assertGreater(float(hm[0].max()), 0.9)
            self.assertGreater(float(hm[1].max()), 0.9)
            self.assertGreater(float(ow.sum()), 10.0)

    def test_collect_real_action_windows_from_synthetic_spi_pack(self) -> None:
        from ml_train.annotation_store import save_action_annotation
        from ml_train.train_action import _collect_real_action_windows
        from thermal_kit.analytics.simulator import encode_spi_frame

        shipped_scene = get_ts_root() / "src" / "thermal_kit" / "analytics" / "models" / "thermal_scene_v1.onnx"
        if not shipped_scene.is_file():
            self.skipTest("shipped thermal_scene_v1.onnx missing")

        with tempfile.TemporaryDirectory() as tmp:
            r_root = Path(tmp) / "research"
            ds_dir = r_root / "datasets" / "train_batches" / "real_fall_clip"
            ds_dir.mkdir(parents=True)
            for idx in range(24):
                temp = np.full((120, 160), 21.0, dtype=np.float32)
                # Walk then drop vertically onto floor
                y0 = 25 if idx < 12 else 72
                temp[y0 : y0 + 28, 70:86] = 33.5
                raw_bytes = encode_spi_frame(temp, frame_counter=idx + 1, timestamp_ms=1000 + idx * 200)
                (ds_dir / f"frame_{idx:05d}.bin").write_bytes(raw_bytes)

            save_action_annotation(
                "real_fall_clip",
                {
                    "posture_segments": [
                        {"start_frame": 0, "end_frame": 11, "label": "STANDING", "track_id": 0},
                        {"start_frame": 12, "end_frame": 23, "label": "LYING_FLOOR", "track_id": 0},
                    ],
                    "event_markers": [
                        {"frame": 13, "event": "fall_impact", "track_id": 0, "window_radius": 6}
                    ],
                },
                research_root=r_root,
            )
            windows = _collect_real_action_windows(
                shipped_scene,
                r_root / "datasets" / "annotations" / "actions",
                research_root=r_root,
            )
            self.assertGreater(len(windows), 0)
            self.assertEqual(windows[0][1].shape, (16, 18))


if __name__ == "__main__":
    unittest.main()
