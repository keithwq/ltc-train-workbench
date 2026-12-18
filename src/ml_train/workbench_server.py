"""aiohttp local API + static server for MI1602 Train Workbench (http://127.0.0.1:8769)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

from aiohttp import web

from ml_train.annotation_store import (
    SOP_CORNER_CHECKLIST,
    extract_keyframes_for_dataset,
    list_scene_samples,
    load_action_annotation,
    load_scene_sample,
    save_action_annotation,
    save_scene_sample,
    scan_action_tracks_summary,
)
from ml_train.dataset_store import (
    get_frame_preview,
    import_local_source,
    inspect_dataset_health,
    list_datasets,
    list_local_sources,
    save_dataset_config,
)
from ml_train.job_manager import JobManager
from ml_train.live_capture import LiveCaptureManager
from ml_train.mission_store import (
    activate_mission,
    create_mission,
    delete_mission,
    list_missions_state,
    update_mission,
)
from ml_train.paths import (
    WORKBENCH_ROOT,
    get_action_annotations_dir,
    get_candidate_models_dir,
    get_dataset_configs_path,
    get_experiments_dir,
    get_research_root,
    get_sanjia_root,
    get_ts_root,
)

WEB_DIR = Path(__file__).resolve().parent / "web"
LIVE_CAPTURE_KEY = web.AppKey("live_capture", LiveCaptureManager)


def _json_error(status: int, message: str) -> web.Response:
    return web.json_response({"ok": False, "error": message}, status=status)


def _handle_domain_error(exc: Exception) -> web.Response:
    if isinstance(exc, PermissionError):
        return _json_error(403, str(exc))
    if isinstance(exc, FileNotFoundError):
        return _json_error(404, str(exc))
    if isinstance(exc, ValueError):
        return _json_error(400, str(exc))
    if isinstance(exc, RuntimeError):
        return _json_error(409, str(exc))
    return _json_error(500, str(exc))


async def _read_json(request: web.Request) -> dict[str, Any]:
    try:
        data = await request.json()
    except Exception as exc:
        raise ValueError(f"Invalid JSON body: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("JSON body must be an object")
    return data


def _list_experiments(research_root: Path) -> list[dict[str, Any]]:
    exp_dir = get_experiments_dir(research_root)
    if not exp_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted(exp_dir.iterdir(), key=lambda p: p.name, reverse=True):
        if not sub.is_dir():
            continue
        eval_p = sub / "eval_report.json"
        bench_p = sub / "benchmark_summary.json"
        entry: dict[str, Any] = {
            "exp_id": sub.name,
            "has_eval_report": eval_p.is_file(),
            "has_benchmark_summary": bench_p.is_file(),
        }
        if eval_p.is_file():
            rep = json.loads(eval_p.read_text(encoding="utf-8"))
            entry["generated_at_utc"] = rep.get("generated_at_utc")
            entry["auto_gates_passed"] = bool(rep.get("auto_gates_passed"))
            entry["gates"] = rep.get("gates") or []
            entry["models_dir"] = rep.get("models_dir")
        elif bench_p.is_file():
            bs = json.loads(bench_p.read_text(encoding="utf-8"))
            entry["generated_at_utc"] = bs.get("generated_at_utc")
            entry["models_dir"] = bs.get("models_dir")
        out.append(entry)
    return out


def create_app(
    *,
    research_root: Path | None = None,
    workbench_root: Path | None = None,
    ts_root: Path | None = None,
    enable_live_capture: bool = True,
) -> web.Application:
    """Create the train-workbench aiohttp web application."""
    r_root = Path(research_root) if research_root is not None else get_research_root()
    w_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
    t_root = Path(ts_root) if ts_root is not None else get_ts_root()
    jobs = JobManager(workbench_root=w_root, research_root=r_root)
    live_capture = LiveCaptureManager(research_root=r_root, ts_root=t_root, enable_network=enable_live_capture)

    RESEARCH_ROOT_KEY = web.AppKey("research_root", Path)
    WORKBENCH_ROOT_KEY = web.AppKey("workbench_root", Path)
    JOB_MANAGER_KEY = web.AppKey("job_manager", JobManager)

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app[RESEARCH_ROOT_KEY] = r_root
    app[WORKBENCH_ROOT_KEY] = w_root
    app[JOB_MANAGER_KEY] = jobs
    app[LIVE_CAPTURE_KEY] = live_capture

    async def on_shutdown(_app: web.Application) -> None:
        await live_capture.shutdown()
        await jobs.shutdown()

    app.on_shutdown.append(on_shutdown)

    async def index_handler(_request: web.Request) -> web.Response:
        idx = WEB_DIR / "index.html"
        if not idx.is_file():
            return web.Response(text="Web UI assets missing", status=404)
        return web.FileResponse(idx, headers={"Cache-Control": "no-store"})

    async def static_handler(request: web.Request) -> web.Response:
        rel = request.match_info["filename"]
        if ".." in Path(rel).parts:
            return _json_error(403, "Forbidden static path")
        target = (WEB_DIR / rel).resolve()
        if not target.is_file() or not str(target).startswith(str(WEB_DIR.resolve())):
            return _json_error(404, "Asset not found")
        return web.FileResponse(target, headers={"Cache-Control": "no-store"})

    async def overview_handler(_request: web.Request) -> web.Response:
        datasets = await asyncio.to_thread(list_datasets, research_root=r_root)
        scene_samples = await asyncio.to_thread(list_scene_samples, research_root=r_root)

        persisted_cfgs: dict[str, Any] = {}
        cfg_path = get_dataset_configs_path(research_root=r_root)
        if cfg_path.is_file():
            try:
                loaded_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(loaded_cfg, dict):
                    persisted_cfgs = loaded_cfg
            except Exception:
                persisted_cfgs = {}

        configured_train_count = sum(
            1 for d in datasets if not d["is_holdout"] and d["name"] in persisted_cfgs
        )

        action_dir = get_action_annotations_dir(r_root)
        action_files = sorted(p.stem for p in action_dir.glob("*.json")) if action_dir.is_dir() else []
        action_segments_total = 0
        action_events_total = 0
        if action_dir.is_dir():
            for ap in action_dir.glob("*.json"):
                try:
                    adata = json.loads(ap.read_text(encoding="utf-8"))
                    if isinstance(adata, dict):
                        action_segments_total += len(adata.get("posture_segments") or [])
                        action_events_total += len(adata.get("event_markers") or [])
                except Exception:
                    pass

        cand_dir = get_candidate_models_dir(w_root)
        cand_manifest = {}
        if (cand_dir / "model_manifest.json").is_file():
            try:
                cand_manifest = json.loads((cand_dir / "model_manifest.json").read_text(encoding="utf-8"))
            except Exception:
                cand_manifest = {}

        scene_model_p = cand_dir / "thermal_scene_v1.onnx"
        action_model_p = cand_dir / "thermal_action_v1.onnx"
        scene_updated_at = (
            datetime.fromtimestamp(scene_model_p.stat().st_mtime, tz=timezone.utc).isoformat()
            if scene_model_p.is_file()
            else None
        )
        action_updated_at = (
            datetime.fromtimestamp(action_model_p.stat().st_mtime, tz=timezone.utc).isoformat()
            if action_model_p.is_file()
            else None
        )

        return web.json_response(
            {
                "ok": True,
                "workbench_root": str(w_root),
                "research_root": str(r_root),
                "datasets": {
                    "train_count": sum(1 for d in datasets if not d["is_holdout"]),
                    "holdout_count": sum(1 for d in datasets if d["is_holdout"]),
                    "total_frames": sum(d["frame_count"] for d in datasets),
                    "configured_train_count": configured_train_count,
                },
                "annotations": {
                    "scene_total": len(scene_samples),
                    "scene_verified": sum(1 for s in scene_samples if s["verified"]),
                    "scene_with_npz": sum(1 for s in scene_samples if s["has_features_npz"]),
                    "action_datasets": action_files,
                    "action_segments_total": action_segments_total,
                    "action_events_total": action_events_total,
                },
                "candidate_models": {
                    "dir": str(cand_dir),
                    "has_scene": scene_model_p.is_file(),
                    "has_action": action_model_p.is_file(),
                    "scene_updated_at_utc": scene_updated_at,
                    "action_updated_at_utc": action_updated_at,
                    "manifest": cand_manifest,
                },
                "active_job": jobs.active_job().to_dict() if jobs.active_job() else None,
                "experiments": _list_experiments(r_root)[:5],
                "sop_checklist": SOP_CORNER_CHECKLIST,
            }
        )

    async def datasets_list_handler(_request: web.Request) -> web.Response:
        datasets = await asyncio.to_thread(list_datasets, research_root=r_root)
        return web.json_response({"ok": True, "datasets": datasets})

    async def local_sources_list_handler(_request: web.Request) -> web.Response:
        sources = await asyncio.to_thread(list_local_sources, ts_root=t_root, research_root=r_root)
        return web.json_response({"ok": True, "sources": sources, "ts_url": "http://127.0.0.1:8765/"})

    async def local_sources_import_handler(request: web.Request) -> web.Response:
        try:
            payload = await _read_json(request)
            source_bucket = str(payload.get("source_bucket") or "")
            name = str(payload.get("name") or "")
            res = await asyncio.to_thread(
                import_local_source,
                source_bucket,
                name,
                ts_root=t_root,
                research_root=r_root,
            )
            return web.json_response({"ok": True, **res})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def live_status_handler(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, **live_capture.status()})

    async def live_connect_handler(request: web.Request) -> web.Response:
        try:
            payload = await _read_json(request) if request.can_read_body else {}
            st = await live_capture.connect(
                device_id=payload.get("device_id"),
                source=payload.get("source"),
            )
            return web.json_response({"ok": True, **st})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def live_disconnect_handler(_request: web.Request) -> web.Response:
        try:
            st = await live_capture.disconnect()
            return web.json_response({"ok": True, **st})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def live_frame_handler(_request: web.Request) -> web.Response:
        try:
            frame_info = await asyncio.to_thread(live_capture.get_latest_frame_preview)
            return web.json_response({"ok": True, **frame_info})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def live_record_start_handler(request: web.Request) -> web.Response:
        try:
            payload = await _read_json(request) if request.can_read_body else {}
            res = await live_capture.start_recording(
                device_id=payload.get("device_id"),
                scene_id=str(payload.get("scene_id") or ""),
                source=payload.get("source"),
            )
            return web.json_response({"ok": True, **res})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def live_record_stop_handler(_request: web.Request) -> web.Response:
        try:
            res = await live_capture.stop_recording()
            return web.json_response({"ok": True, **res})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def dataset_health_handler(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        try:
            health = await asyncio.to_thread(inspect_dataset_health, name, research_root=r_root)
            return web.json_response({"ok": True, "health": health})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def dataset_frame_handler(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        try:
            idx = int(request.query.get("idx", "0"))
            frame = await asyncio.to_thread(get_frame_preview, name, idx, research_root=r_root)
            return web.json_response({"ok": True, "frame": frame})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def dataset_config_put_handler(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        try:
            payload = await _read_json(request)
            saved = save_dataset_config(name, payload, research_root=r_root)
            return web.json_response({"ok": True, "dataset": name, "config": saved})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def dataset_extract_keyframes_handler(request: web.Request) -> web.Response:
        name = request.match_info["name"]
        try:
            payload = await _read_json(request)
            count = int(payload.get("count", 30))
            strategy = str(payload.get("strategy", "combined"))
            res = await asyncio.to_thread(
                extract_keyframes_for_dataset,
                name,
                count=count,
                strategy=strategy,
                research_root=r_root,
            )
            return web.json_response({"ok": True, "result": res})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def scene_samples_list_handler(request: web.Request) -> web.Response:
        ds = request.query.get("dataset") or None
        items = list_scene_samples(dataset_name=ds, research_root=r_root)
        return web.json_response({"ok": True, "samples": items})

    async def scene_sample_get_handler(request: web.Request) -> web.Response:
        sid = request.match_info["sample_id"]
        try:
            sample = load_scene_sample(sid, research_root=r_root)
            return web.json_response({"ok": True, "sample": sample})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def scene_sample_put_handler(request: web.Request) -> web.Response:
        sid = request.match_info["sample_id"]
        try:
            payload = await _read_json(request)
            saved = save_scene_sample(sid, payload, research_root=r_root)
            return web.json_response({"ok": True, "result": saved})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def action_get_handler(request: web.Request) -> web.Response:
        ds = request.match_info["dataset"]
        try:
            data = load_action_annotation(ds, research_root=r_root)
            return web.json_response({"ok": True, "annotation": data})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def action_put_handler(request: web.Request) -> web.Response:
        ds = request.match_info["dataset"]
        try:
            payload = await _read_json(request)
            saved = save_action_annotation(ds, payload, research_root=r_root)
            return web.json_response({"ok": True, "annotation": saved})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def action_tracks_handler(request: web.Request) -> web.Response:
        ds = request.match_info["dataset"]
        try:
            max_frames = int(request.query.get("max_frames", "600"))
            summary = await asyncio.to_thread(
                scan_action_tracks_summary, ds, max_frames=max_frames, research_root=r_root
            )
            return web.json_response({"ok": True, "summary": summary})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def job_start_handler(request: web.Request) -> web.Response:
        job_type = request.match_info["job_type"]
        try:
            payload = await _read_json(request) if request.can_read_body else {}
            job = await jobs.start_job(job_type, payload)
            return web.json_response({"ok": True, "job": job}, status=202)
        except Exception as exc:
            return _handle_domain_error(exc)

    async def jobs_list_handler(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "jobs": jobs.list_jobs()})

    async def job_get_handler(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            since = int(request.query.get("since_line", "0"))
            return web.json_response({"ok": True, "job": jobs.get_job(job_id, since_line=since)})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def job_cancel_handler(request: web.Request) -> web.Response:
        job_id = request.match_info["job_id"]
        try:
            return web.json_response({"ok": True, "job": await jobs.cancel_job(job_id)})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def experiments_list_handler(_request: web.Request) -> web.Response:
        return web.json_response({"ok": True, "experiments": _list_experiments(r_root)})

    async def experiment_get_handler(request: web.Request) -> web.Response:
        exp_id = request.match_info["exp_id"]
        if ".." in Path(exp_id).parts:
            return _json_error(403, "Invalid exp_id")
        exp_dir = (get_experiments_dir(r_root) / exp_id).resolve()
        if not exp_dir.is_dir():
            return _json_error(404, f"Experiment '{exp_id}' not found")
        eval_p = exp_dir / "eval_report.json"
        if eval_p.is_file():
            rep = json.loads(eval_p.read_text(encoding="utf-8"))
        else:
            bench_p = exp_dir / "benchmark_summary.json"
            rep = json.loads(bench_p.read_text(encoding="utf-8")) if bench_p.is_file() else {}
        pngs = sorted(p.name for p in exp_dir.glob("*.png"))
        rep["exp_id"] = exp_id
        rep["contact_sheets"] = rep.get("contact_sheets") or pngs
        return web.json_response({"ok": True, "report": rep})

    async def experiment_signoff_handler(request: web.Request) -> web.Response:
        exp_id = request.match_info["exp_id"]
        if ".." in Path(exp_id).parts:
            return _json_error(403, "Invalid exp_id")
        eval_p = (get_experiments_dir(r_root) / exp_id / "eval_report.json").resolve()
        if not eval_p.is_file():
            return _json_error(404, f"eval_report.json missing for '{exp_id}'")
        try:
            payload = await _read_json(request)
            approved = bool(payload.get("approved", False))
            rep = json.loads(eval_p.read_text(encoding="utf-8"))
            gates = list(rep.get("gates") or [])
            for g in gates:
                if g.get("id") == "gate_6_human_signoff":
                    g["passed"] = approved
                    g["status"] = "passed" if approved else "pending_human"
                    g["reviewer"] = str(payload.get("reviewer", "local_operator"))
                    g["note"] = str(payload.get("note", ""))
                    g["signed_at_utc"] = datetime.now(timezone.utc).isoformat()
            rep["gates"] = gates
            eval_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
            return web.json_response({"ok": True, "report": rep})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def experiment_file_handler(request: web.Request) -> web.Response:
        exp_id = request.match_info["exp_id"]
        filename = request.match_info["filename"]
        if ".." in Path(exp_id).parts or ".." in Path(filename).parts or "/" in filename or "\\" in filename:
            return _json_error(403, "Forbidden file path")
        exp_dir = (get_experiments_dir(r_root) / exp_id).resolve()
        target = (exp_dir / filename).resolve()
        try:
            target.relative_to(exp_dir)
        except ValueError:
            return _json_error(403, "Path traversal rejected")
        if not target.is_file():
            return _json_error(404, "File not found")
        if target.suffix.lower() not in (".png", ".json", ".md"):
            return _json_error(403, "Unsupported artifact extension")
        return web.FileResponse(target)

    async def publish_handler(request: web.Request) -> web.Response:
        try:
            payload = await _read_json(request)
            exp_id = str(payload.get("exp_id") or "").strip()
            confirm_human = bool(payload.get("confirm_human_signoff", False))
            if not exp_id:
                raise ValueError("exp_id is required before publishing")
            eval_p = (get_experiments_dir(r_root) / exp_id / "eval_report.json").resolve()
            if not eval_p.is_file():
                raise FileNotFoundError(f"eval_report.json not found for experiment '{exp_id}'")
            rep = json.loads(eval_p.read_text(encoding="utf-8"))
            if not rep.get("auto_gates_passed"):
                return _json_error(412, "Automated release gates (1-5) have not all passed")

            gates = list(rep.get("gates") or [])
            human_gate = next((g for g in gates if g.get("id") == "gate_6_human_signoff"), None)
            human_signed = bool(human_gate and human_gate.get("passed"))
            if not (human_signed or confirm_human):
                return _json_error(412, "Gate 6 human inspection confirmation is required before publish")

            if confirm_human and human_gate and not human_signed:
                human_gate["passed"] = True
                human_gate["status"] = "passed"
                human_gate["signed_at_utc"] = datetime.now(timezone.utc).isoformat()
                eval_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

            models_dir = Path(str(payload.get("models_dir") or rep.get("models_dir") or get_candidate_models_dir(w_root)))
            scripts_dir = str(w_root / "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            from publish_models import publish_models

            res = publish_models(
                src_models_dir=models_dir,
                ts_root=get_ts_root(),
                sanjia_root=get_sanjia_root(),
                sync_sanjia=bool(payload.get("sync_sanjia", True)),
            )
            return web.json_response({"ok": True, "published": res})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def missions_list_handler(_request: web.Request) -> web.Response:
        try:
            data = await asyncio.to_thread(
                list_missions_state,
                research_root=r_root,
                workbench_root=w_root,
                job_manager=jobs,
            )
            return web.json_response({"ok": True, **data})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def missions_create_handler(request: web.Request) -> web.Response:
        try:
            payload = await _read_json(request)
            mission = await asyncio.to_thread(
                create_mission,
                payload,
                research_root=r_root,
                workbench_root=w_root,
                job_manager=jobs,
            )
            return web.json_response({"ok": True, "mission": mission}, status=201)
        except Exception as exc:
            return _handle_domain_error(exc)

    async def mission_activate_handler(request: web.Request) -> web.Response:
        mission_id = request.match_info["mission_id"]
        try:
            mission = await asyncio.to_thread(
                activate_mission,
                mission_id,
                research_root=r_root,
                workbench_root=w_root,
                job_manager=jobs,
            )
            return web.json_response({"ok": True, "mission": mission})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def mission_patch_handler(request: web.Request) -> web.Response:
        mission_id = request.match_info["mission_id"]
        try:
            payload = await _read_json(request)
            mission = await asyncio.to_thread(
                update_mission,
                mission_id,
                payload,
                research_root=r_root,
                workbench_root=w_root,
                job_manager=jobs,
            )
            return web.json_response({"ok": True, "mission": mission})
        except Exception as exc:
            return _handle_domain_error(exc)

    async def mission_delete_handler(request: web.Request) -> web.Response:
        mission_id = request.match_info["mission_id"]
        try:
            res = await asyncio.to_thread(
                delete_mission,
                mission_id,
                workbench_root=w_root,
            )
            return web.json_response({"ok": True, **res})
        except Exception as exc:
            return _handle_domain_error(exc)

    app.router.add_get("/", index_handler)
    app.router.add_get("/static/{filename:.+}", static_handler)
    app.router.add_get("/api/overview", overview_handler)
    app.router.add_get("/api/missions", missions_list_handler)
    app.router.add_post("/api/missions", missions_create_handler)
    app.router.add_post("/api/missions/{mission_id}/activate", mission_activate_handler)
    app.router.add_patch("/api/missions/{mission_id}", mission_patch_handler)
    app.router.add_delete("/api/missions/{mission_id}", mission_delete_handler)
    app.router.add_get("/api/datasets", datasets_list_handler)
    app.router.add_get("/api/local-sources", local_sources_list_handler)
    app.router.add_post("/api/local-sources/import", local_sources_import_handler)
    app.router.add_get("/api/live/status", live_status_handler)
    app.router.add_post("/api/live/connect", live_connect_handler)
    app.router.add_post("/api/live/disconnect", live_disconnect_handler)
    app.router.add_get("/api/live/frame", live_frame_handler)
    app.router.add_post("/api/live/record/start", live_record_start_handler)
    app.router.add_post("/api/live/record/stop", live_record_stop_handler)
    app.router.add_get("/api/datasets/{name}/health", dataset_health_handler)
    app.router.add_get("/api/datasets/{name}/frame", dataset_frame_handler)
    app.router.add_put("/api/datasets/{name}/config", dataset_config_put_handler)
    app.router.add_post("/api/datasets/{name}/extract-keyframes", dataset_extract_keyframes_handler)
    app.router.add_get("/api/scene/samples", scene_samples_list_handler)
    app.router.add_get("/api/scene/samples/{sample_id:.+}", scene_sample_get_handler)
    app.router.add_put("/api/scene/samples/{sample_id:.+}", scene_sample_put_handler)
    app.router.add_get("/api/action/annotations/{dataset}", action_get_handler)
    app.router.add_put("/api/action/annotations/{dataset}", action_put_handler)
    app.router.add_get("/api/action/tracks/{dataset}", action_tracks_handler)
    app.router.add_post("/api/jobs/{job_type}", job_start_handler)
    app.router.add_get("/api/jobs", jobs_list_handler)
    app.router.add_get("/api/jobs/{job_id}", job_get_handler)
    app.router.add_post("/api/jobs/{job_id}/cancel", job_cancel_handler)
    app.router.add_get("/api/experiments", experiments_list_handler)
    app.router.add_get("/api/experiments/{exp_id}", experiment_get_handler)
    app.router.add_post("/api/experiments/{exp_id}/signoff", experiment_signoff_handler)
    app.router.add_get("/api/experiments/{exp_id}/files/{filename}", experiment_file_handler)
    app.router.add_post("/api/publish", publish_handler)
    return app
