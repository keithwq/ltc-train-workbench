"""HTTP API & security guardrail tests for the MI1602 Train Workbench server (:8769)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import tempfile

from aiohttp.test_utils import AioHTTPTestCase
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ml_train.paths import ensure_thermal_kit_on_path, get_ts_root

ensure_thermal_kit_on_path()

from ml_train.workbench_server import LIVE_CAPTURE_KEY, create_app
from thermal_kit.analytics.simulator import encode_spi_frame
from thermal_kit.protocol import HEIGHT, WIDTH, parse_spi_frame


class TestWorkbenchServerApi(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.r_root = base / "research"
        self.w_root = base / "workbench"
        self.t_root = base / "ts"

        # Build 1 training dataset and 1 strict holdout dataset with valid SPI frames
        train_ds = self.r_root / "datasets" / "train_batches" / "room_train_01"
        hold_ds = self.r_root / "datasets" / "holdout_eval" / "ASH01202_20261216_135208"
        rec_src = self.t_root / "data" / "recordings" / "live_rec_01"
        smp_src = self.t_root / "data" / "samples" / "sample_bed_01"
        hold_src = self.t_root / "data" / "samples" / "ASH01202_20261216_135208"
        train_ds.mkdir(parents=True)
        hold_ds.mkdir(parents=True)
        rec_src.mkdir(parents=True)
        smp_src.mkdir(parents=True)
        hold_src.mkdir(parents=True)
        (self.r_root / "experiments").mkdir(parents=True)
        self.w_root.mkdir(parents=True)
        (self.t_root / "data").mkdir(parents=True, exist_ok=True)
        (self.t_root / "data" / "devices.json").write_text(
            json.dumps(["ASH01202", "ASH01203"]),
            encoding="utf-8",
        )

        for idx in range(12):
            temp = np.full((HEIGHT, WIDTH), 20.5, dtype=np.float32)
            temp[30:75, 45:65] = 32.0 + (idx % 3) * 0.2
            raw = encode_spi_frame(temp, frame_counter=idx + 1, timestamp_ms=5000 + idx * 200)
            (train_ds / f"f_{idx:05d}.bin").write_bytes(raw)
            (hold_ds / f"f_{idx:05d}.bin").write_bytes(raw)
            if idx < 4:
                (rec_src / f"f_{idx:05d}.bin").write_bytes(raw)
                (smp_src / f"f_{idx:05d}.bin").write_bytes(raw)
                (hold_src / f"f_{idx:05d}.bin").write_bytes(raw)

        return create_app(
            research_root=self.r_root,
            workbench_root=self.w_root,
            ts_root=self.t_root,
            enable_live_capture=False,
        )

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_overview_datasets_and_holdout_guards(self) -> None:
        r = await self.client.get("/")
        self.assertEqual(r.status, 200)
        text = await r.text()
        self.assertIn("static/app.js?v=", text)

        ov = await (await self.client.get("/api/overview")).json()
        self.assertEqual(ov["datasets"]["train_count"], 1)
        self.assertEqual(ov["datasets"]["holdout_count"], 1)

        # Config write allowed on train batch, rejected 403 on holdout
        ok_cfg = await self.client.put(
            "/api/datasets/room_train_01/config",
            json={"mount_mode": "top_down", "device_profile": "fixed_dual_modal", "bed_roi": {"x0": 15, "y0": 20, "x1": 90, "y1": 100}},
        )
        self.assertEqual(ok_cfg.status, 200)

        deny_cfg = await self.client.put(
            "/api/datasets/ASH01202_20261216_135208/config",
            json={"mount_mode": "side_angled"},
        )
        self.assertEqual(deny_cfg.status, 403)

        deny_ext = await self.client.post(
            "/api/datasets/ASH01202_20261216_135208/extract-keyframes",
            json={"count": 5},
        )
        self.assertEqual(deny_ext.status, 403)

        deny_act = await self.client.put(
            "/api/action/annotations/ASH01202_20261216_135208",
            json={"posture_segments": [], "event_markers": []},
        )
        self.assertEqual(deny_act.status, 403)

        deny_job = await self.client.post(
            "/api/jobs/extract_prelabels",
            json={"dataset": "ASH01202_20261216_135208"},
        )
        self.assertEqual(deny_job.status, 403)

    async def test_keyframe_extract_scene_save_and_action_validation(self) -> None:
        ext_res = await self.client.post(
            "/api/datasets/room_train_01/extract-keyframes",
            json={"count": 4, "strategy": "combined"},
        )
        self.assertEqual(ext_res.status, 200)
        ext_data = await ext_res.json()
        self.assertEqual(ext_data["result"]["extracted_count"], 4)
        sample_id = ext_data["result"]["sample_ids"][0]

        lst = await (await self.client.get("/api/scene/samples?dataset=room_train_01")).json()
        self.assertEqual(len(lst["samples"]), 4)
        self.assertTrue(lst["samples"][0]["has_features_npz"])

        loaded = await (await self.client.get(f"/api/scene/samples/{sample_id}")).json()
        self.assertEqual(loaded["sample"]["width"], 160)

        # Invalid label value (e.g., 9) must be rejected 400
        bad_mask = np.full((HEIGHT, WIDTH), 9, dtype=np.uint8)
        bad_put = await self.client.put(
            f"/api/scene/samples/{sample_id}",
            json={"mask_base64": base64.b64encode(bad_mask.tobytes()).decode("ascii"), "instances": []},
        )
        self.assertEqual(bad_put.status, 400)

        # Valid save with dual-person head-point instances
        good_mask = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        good_mask[20:80, 20:70] = 1
        good_mask[35:65, 95:115] = 2
        good_put = await self.client.put(
            f"/api/scene/samples/{sample_id}",
            json={
                "mask_base64": base64.b64encode(good_mask.tobytes()).decode("ascii"),
                "instances": [{"id": 1, "cx": 105, "cy": 50, "hx": 105, "hy": 40}],
                "verified": True,
            },
        )
        self.assertEqual(good_put.status, 200)

        # Invalid action interval (end < start) -> 400; valid -> 200
        bad_act = await self.client.put(
            "/api/action/annotations/room_train_01",
            json={"posture_segments": [{"start_frame": 10, "end_frame": 5, "label": "STANDING"}]},
        )
        self.assertEqual(bad_act.status, 400)

        good_act = await self.client.put(
            "/api/action/annotations/room_train_01",
            json={
                "posture_segments": [{"start_frame": 0, "end_frame": 11, "label": "STANDING", "track_id": 1}],
                "event_markers": [{"frame": 6, "event": "fall_impact", "window_radius": 4}],
                "corner_tags": {"T11_fall_impact": True},
            },
        )
        self.assertEqual(good_act.status, 200)

    async def test_experiment_traversal_guard_and_gated_publish(self) -> None:
        exp_dir = self.r_root / "experiments" / "exp_demo_gate"
        exp_dir.mkdir(parents=True)
        (exp_dir / "eval_report.json").write_text(
            json.dumps(
                {
                    "exp_id": "exp_demo_gate",
                    "auto_gates_passed": True,
                    "gates": [{"id": "gate_6_human_signoff", "passed": False, "status": "pending_human"}],
                }
            ),
            encoding="utf-8",
        )
        # Path traversal attempt must fail
        trav = await self.client.get("/api/experiments/exp_demo_gate/files/../../secret.txt")
        self.assertIn(trav.status, (403, 404))

        # Publish without Gate 6 human signoff must be blocked with 412
        blocked = await self.client.post(
            "/api/publish",
            json={"exp_id": "exp_demo_gate", "confirm_human_signoff": False},
        )
        self.assertEqual(blocked.status, 412)

    async def test_mission_lifecycle_progress_and_holdout_guard(self) -> None:
        init_res = await (await self.client.get("/api/missions")).json()
        self.assertEqual(len(init_res["templates"]), 4)
        self.assertEqual(init_res["missions"], [])

        # Holdout targeting must be rejected with HTTP 403
        deny_ms = await self.client.post(
            "/api/missions",
            json={
                "template_id": "fixed_full_finetune",
                "target_datasets": ["ASH01202_20261216_135208"],
            },
        )
        self.assertEqual(deny_ms.status, 403)

        # Create mission targeting room_train_01 with scene_target_count=2
        created_resp = await self.client.post(
            "/api/missions",
            json={
                "template_id": "fixed_full_finetune",
                "name": "Test Full Guided Flow",
                "target_datasets": ["room_train_01"],
                "scene_target_count": 2,
            },
        )
        self.assertEqual(created_resp.status, 201)
        created = (await created_resp.json())["mission"]
        ms_id = created["mission_id"]
        self.assertEqual(created["next_step"]["id"], "select_and_roi")
        self.assertEqual(created["completed_steps"], 0)

        # Step 1: save BedROI config -> select_and_roi becomes done, next_step -> extract_keyframes
        await self.client.put(
            "/api/datasets/room_train_01/config",
            json={"mount_mode": "top_down", "device_profile": "fixed_dual_modal", "bed_roi": {"x0": 10, "y0": 10, "x1": 90, "y1": 90}},
        )
        after_roi = (await (await self.client.get("/api/missions")).json())["active_mission"]
        self.assertEqual(after_roi["next_step"]["id"], "extract_keyframes")
        self.assertEqual(after_roi["completed_steps"], 1)

        # Step 2: extract keyframes -> extract_keyframes done, next_step -> annotate_scene
        ext = await (await self.client.post("/api/datasets/room_train_01/extract-keyframes", json={"count": 3})).json()
        sample_ids = ext["result"]["sample_ids"]
        after_ext = (await (await self.client.get("/api/missions")).json())["active_mission"]
        self.assertEqual(after_ext["next_step"]["id"], "annotate_scene")
        self.assertEqual(after_ext["completed_steps"], 2)

        # Step 3: verify 2 scene samples -> annotate_scene done, next_step -> annotate_action
        zero_mask = base64.b64encode(np.zeros((HEIGHT, WIDTH), dtype=np.uint8).tobytes()).decode("ascii")
        for sid in sample_ids[:2]:
            await self.client.put(
                f"/api/scene/samples/{sid}",
                json={"mask_base64": zero_mask, "instances": [], "verified": True},
            )
        after_sc = (await (await self.client.get("/api/missions")).json())["active_mission"]
        self.assertEqual(after_sc["next_step"]["id"], "annotate_action")
        self.assertEqual(after_sc["completed_steps"], 3)

        # Step 4: skip annotate_action via PATCH -> next_step becomes train_models
        patched = await (
            await self.client.patch(f"/api/missions/{ms_id}", json={"skipped_steps": ["annotate_action"]})
        ).json()
        self.assertEqual(patched["mission"]["next_step"]["id"], "train_models")
        self.assertEqual(patched["mission"]["completed_steps"], 4)

        # Delete mission cleanly
        del_res = await self.client.delete(f"/api/missions/{ms_id}")
        self.assertEqual(del_res.status, 200)
        final_list = await (await self.client.get("/api/missions")).json()
        self.assertEqual(final_list["missions"], [])

    async def test_local_sources_discovery_import_and_guards(self) -> None:
        res = await (await self.client.get("/api/local-sources")).json()
        self.assertTrue(res["ok"])
        names = [s["name"] for s in res["sources"]]
        self.assertEqual(names[0], "live_rec_01")
        self.assertIn("sample_bed_01", names)
        self.assertNotIn("ASH01202_20261216_135208", names)

        # Holdout import rejected with 403
        deny_hold = await self.client.post(
            "/api/local-sources/import",
            json={"source_bucket": "samples", "name": "ASH01202_20261216_135208"},
        )
        self.assertEqual(deny_hold.status, 403)

        # Path traversal and invalid bucket rejected
        deny_trav = await self.client.post(
            "/api/local-sources/import",
            json={"source_bucket": "samples", "name": "../escape"},
        )
        self.assertIn(deny_trav.status, (400, 403))

        deny_bucket = await self.client.post(
            "/api/local-sources/import",
            json={"source_bucket": "holdout_eval", "name": "live_rec_01"},
        )
        self.assertEqual(deny_bucket.status, 400)

        # Valid import copies .bin frames into train_batches and marks already_imported
        imp = await self.client.post(
            "/api/local-sources/import",
            json={"source_bucket": "recordings", "name": "live_rec_01"},
        )
        self.assertEqual(imp.status, 200)
        imp_data = await imp.json()
        self.assertEqual(imp_data["dataset"], "live_rec_01")
        self.assertEqual(imp_data["frame_count"], 4)

        ds_res = await (await self.client.get("/api/datasets")).json()
        self.assertIn("live_rec_01", [d["name"] for d in ds_res["datasets"]])

        res_after = await (await self.client.get("/api/local-sources")).json()
        rec_entry = next(s for s in res_after["sources"] if s["name"] == "live_rec_01")
        self.assertTrue(rec_entry["already_imported"])

    async def test_inpage_live_recording_direct_to_train_batches(self) -> None:
        st = await (await self.client.get("/api/live/status")).json()
        self.assertTrue(st["ok"])
        self.assertEqual(st["devices"][:2], ["ASH01202", "ASH01203"])
        self.assertFalse(st["recorder"]["active"])

        # Empty 0-frame recording must clean up after itself on stop
        s_empty = await self.client.post(
            "/api/live/record/start",
            json={"device_id": "ASH01202", "scene_id": "s1_cooldown"},
        )
        self.assertEqual(s_empty.status, 200)
        stop_empty = await (await self.client.post("/api/live/record/stop")).json()
        self.assertTrue(stop_empty["recorder"]["discarded_empty"])

        ds_before = await (await self.client.get("/api/datasets")).json()
        names_before = {d["name"] for d in ds_before["datasets"]}

        # Start recording s4_fall, feed 5 live synthetic SPI frames, inspect preview, stop -> auto appears in datasets
        s_rec = await self.client.post(
            "/api/live/record/start",
            json={"device_id": "ASH01202", "scene_id": "s4_fall"},
        )
        self.assertEqual(s_rec.status, 200)

        mgr = self.app[LIVE_CAPTURE_KEY]
        for idx in range(5):
            temp = np.full((HEIGHT, WIDTH), 21.0, dtype=np.float32)
            temp[40:70, 50:80] = 33.5
            raw = encode_spi_frame(temp, frame_counter=200 + idx, timestamp_ms=9000 + idx * 150)
            fr = parse_spi_frame(raw, verify_crc=True)
            await mgr.inject_frame_for_test(fr)

        prev = await (await self.client.get("/api/live/frame")).json()
        self.assertTrue(prev["has_frame"])
        self.assertTrue(prev["image_base64"].startswith("data:image/png;base64,"))
        self.assertEqual(prev["status"]["recorder"]["frame_count"], 5)

        stop_res = await (await self.client.post("/api/live/record/stop")).json()
        self.assertEqual(stop_res["recorder"]["frame_count"], 5)
        self.assertFalse(stop_res["recorder"]["discarded_empty"])
        rec_session_id = stop_res["recorder"]["session_id"]

        ds_after = await (await self.client.get("/api/datasets")).json()
        names_after = {d["name"]: d["frame_count"] for d in ds_after["datasets"]}
        self.assertIn(rec_session_id, names_after)
        self.assertEqual(names_after[rec_session_id], 5)
        self.assertEqual(len(names_after), len(names_before) + 1)
