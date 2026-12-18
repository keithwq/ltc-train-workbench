"""Async subprocess job runner with single-active-job lock, log tailing, and cancellation."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import uuid
from typing import Any

from ml_train.dataset_store import assert_not_holdout
from ml_train.paths import (
    WORKBENCH_ROOT,
    get_action_annotations_dir,
    get_candidate_models_dir,
    get_research_root,
    get_scene_annotations_dir,
    get_ts_root,
)

ALLOWED_JOB_TYPES = ("extract_prelabels", "train_scene", "train_action", "benchmark_ab")


@dataclass
class WorkbenchJob:
    """State and log ring buffer for one background workbench task."""

    job_id: str
    job_type: str
    params: dict[str, Any]
    cmd: list[str]
    status: str = "queued"
    created_at_utc: str = ""
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    exit_code: int | None = None
    error: str | None = None
    exp_id: str | None = None
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=1000))
    total_lines: int = 0
    process: asyncio.subprocess.Process | None = field(default=None, repr=False)
    task: asyncio.Task[None] | None = field(default=None, repr=False)

    def to_dict(self, since_line: int = 0) -> dict[str, Any]:
        log_list = list(self.logs)
        base_idx = max(0, self.total_lines - len(log_list))
        rel_start = max(0, int(since_line) - base_idx)
        return {
            "job_id": self.job_id,
            "job_type": self.job_type,
            "params": self.params,
            "cmd": self.cmd,
            "status": self.status,
            "created_at_utc": self.created_at_utc,
            "started_at_utc": self.started_at_utc,
            "finished_at_utc": self.finished_at_utc,
            "exit_code": self.exit_code,
            "error": self.error,
            "exp_id": self.exp_id,
            "total_lines": self.total_lines,
            "log_lines": log_list[rel_start:],
        }


class JobManager:
    """Coordinates single-concurrency background jobs for the training workbench."""

    def __init__(
        self,
        *,
        workbench_root: Path | None = None,
        research_root: Path | None = None,
    ) -> None:
        self.workbench_root = Path(workbench_root) if workbench_root is not None else WORKBENCH_ROOT
        self.research_root = Path(research_root) if research_root is not None else get_research_root()
        self.jobs_dir = self.workbench_root / "artifacts" / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, WorkbenchJob] = {}
        self._active_job_id: str | None = None
        self._load_persisted_jobs()

    def _load_persisted_jobs(self) -> None:
        for jp in sorted(self.jobs_dir.glob("*.json"))[-30:]:
            try:
                data = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            status = str(data.get("status", "failed"))
            if status in ("queued", "running"):
                status = "interrupted"
            job = WorkbenchJob(
                job_id=str(data["job_id"]),
                job_type=str(data["job_type"]),
                params=dict(data.get("params") or {}),
                cmd=list(data.get("cmd") or []),
                status=status,
                created_at_utc=str(data.get("created_at_utc", "")),
                started_at_utc=data.get("started_at_utc"),
                finished_at_utc=data.get("finished_at_utc"),
                exit_code=data.get("exit_code"),
                error=data.get("error"),
                exp_id=data.get("exp_id"),
                total_lines=int(data.get("total_lines", 0)),
            )
            log_p = self.jobs_dir / f"{job.job_id}.log"
            if log_p.is_file():
                for ln in log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]:
                    job.logs.append(ln)
            self._jobs[job.job_id] = job

    def _persist_job(self, job: WorkbenchJob) -> None:
        meta = job.to_dict(since_line=0)
        meta.pop("log_lines", None)
        (self.jobs_dir / f"{job.job_id}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def active_job(self) -> WorkbenchJob | None:
        if self._active_job_id and self._active_job_id in self._jobs:
            j = self._jobs[self._active_job_id]
            if j.status in ("queued", "running"):
                return j
        return None

    def list_jobs(self) -> list[dict[str, Any]]:
        ordered = sorted(self._jobs.values(), key=lambda j: j.created_at_utc, reverse=True)
        return [j.to_dict(since_line=max(0, j.total_lines - 40)) for j in ordered[:25]]

    def get_job(self, job_id: str, since_line: int = 0) -> dict[str, Any]:
        if job_id not in self._jobs:
            raise FileNotFoundError(f"Job '{job_id}' not found")
        return self._jobs[job_id].to_dict(since_line=since_line)

    def _build_command(self, job_type: str, params: dict[str, Any]) -> tuple[list[str], str | None]:
        py = sys.executable
        src_dir = self.workbench_root / "src" / "ml_train"
        candidate_dir = get_candidate_models_dir(self.workbench_root)
        candidate_dir.mkdir(parents=True, exist_ok=True)
        train_batches = self.research_root / "datasets" / "train_batches"
        scene_ann_dir = get_scene_annotations_dir(self.research_root)
        action_ann_dir = get_action_annotations_dir(self.research_root)
        exp_id: str | None = None

        if job_type == "extract_prelabels":
            dataset = str(params.get("dataset", "")).strip()
            if dataset:
                assert_not_holdout(dataset, research_root=self.research_root)
                count = int(params.get("count", 30))
                strategy = str(params.get("strategy", "combined"))
                code = (
                    "import json; from ml_train.annotation_store import extract_keyframes_for_dataset; "
                    f"res = extract_keyframes_for_dataset({dataset!r}, count={count}, strategy={strategy!r}); "
                    "print(json.dumps(res, ensure_ascii=False))"
                )
                return [py, "-u", "-c", code], None
            max_frames = int(params.get("max_frames", 80))
            return [
                py,
                "-u",
                str(src_dir / "export_prelabels.py"),
                "--samples-root",
                str(train_batches),
                "--out-dir",
                str(scene_ann_dir),
                "--max-frames",
                str(max_frames),
            ], None

        if job_type == "train_scene":
            epochs = max(1, min(120, int(params.get("epochs", 25))))
            batch_size = max(4, min(128, int(params.get("batch_size", 16))))
            lr = float(params.get("lr", 2e-3))
            cmd = [
                py,
                "-u",
                str(src_dir / "train_scene.py"),
                "--samples-root",
                str(train_batches),
                "--out-model",
                str(candidate_dir / "thermal_scene_v1.onnx"),
                "--manifest",
                str(candidate_dir / "model_manifest.json"),
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--lr",
                str(lr),
            ]
            if params.get("use_manual_annotations", True) and scene_ann_dir.is_dir():
                cmd.extend(["--real-annotations", str(scene_ann_dir)])
            return cmd, None

        if job_type == "train_action":
            epochs = max(1, min(120, int(params.get("epochs", 35))))
            batch_size = max(8, min(256, int(params.get("batch_size", 64))))
            lr = float(params.get("lr", 3e-3))
            cand_scene = candidate_dir / "thermal_scene_v1.onnx"
            ts_scene = get_ts_root() / "src" / "thermal_kit" / "analytics" / "models" / "thermal_scene_v1.onnx"
            scene_model = cand_scene if cand_scene.is_file() else ts_scene
            cmd = [
                py,
                "-u",
                str(src_dir / "train_action.py"),
                "--scene-model",
                str(scene_model),
                "--out-model",
                str(candidate_dir / "thermal_action_v1.onnx"),
                "--manifest",
                str(candidate_dir / "model_manifest.json"),
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch_size),
                "--lr",
                str(lr),
            ]
            if params.get("use_real_annotations", True) and action_ann_dir.is_dir():
                cmd.extend(["--real-annotations", str(action_ann_dir)])
            return cmd, None

        if job_type == "benchmark_ab":
            exp_id = str(params.get("exp_id") or "").strip() or (
                "exp_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            )
            models_choice = str(params.get("models_source", "auto"))
            cand_scene = candidate_dir / "thermal_scene_v1.onnx"
            cand_action = candidate_dir / "thermal_action_v1.onnx"
            if models_choice == "candidate" or (
                models_choice == "auto" and cand_scene.is_file() and cand_action.is_file()
            ):
                models_dir = candidate_dir
            else:
                models_dir = get_ts_root() / "src" / "thermal_kit" / "analytics" / "models"
            return [
                py,
                "-u",
                str(src_dir / "benchmark_ab.py"),
                "--models-dir",
                str(models_dir),
                "--exp-id",
                exp_id,
            ], exp_id

        raise ValueError(f"Unsupported job_type: {job_type}")

    async def start_job(self, job_type: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if job_type not in ALLOWED_JOB_TYPES:
            raise ValueError(f"Unsupported job_type '{job_type}'; expected {ALLOWED_JOB_TYPES}")
        if self.active_job() is not None:
            raise RuntimeError(f"Another job '{self._active_job_id}' is already running")

        params_dict = dict(params or {})
        cmd, exp_id = self._build_command(job_type, params_dict)
        now = datetime.now(timezone.utc).isoformat()
        job_id = f"{job_type}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        job = WorkbenchJob(
            job_id=job_id,
            job_type=job_type,
            params=params_dict,
            cmd=cmd,
            status="queued",
            created_at_utc=now,
            exp_id=exp_id,
        )
        self._jobs[job_id] = job
        self._active_job_id = job_id
        self._persist_job(job)
        job.task = asyncio.create_task(self._run_job(job))
        return job.to_dict()

    async def _run_job(self, job: WorkbenchJob) -> None:
        log_path = self.jobs_dir / f"{job.job_id}.log"
        job.status = "running"
        job.started_at_utc = datetime.now(timezone.utc).isoformat()
        self._persist_job(job)

        try:
            proc = await asyncio.create_subprocess_exec(
                *job.cmd,
                cwd=str(self.workbench_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            job.process = proc
            with log_path.open("a", encoding="utf-8") as lf:
                assert proc.stdout is not None
                while True:
                    raw_line = await proc.stdout.readline()
                    if not raw_line:
                        break
                    text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    job.logs.append(text)
                    job.total_lines += 1
                    lf.write(text + "\n")
                    lf.flush()
            rc = await proc.wait()
            job.exit_code = int(rc)
            if job.status != "cancelled":
                job.status = "succeeded" if rc == 0 else "failed"
                if rc != 0:
                    job.error = f"Process exited with code {rc}"
        except asyncio.CancelledError:
            job.status = "cancelled"
            if job.process and job.process.returncode is None:
                job.process.kill()
                await job.process.wait()
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
        finally:
            job.finished_at_utc = datetime.now(timezone.utc).isoformat()
            if self._active_job_id == job.job_id:
                self._active_job_id = None
            self._persist_job(job)

    async def cancel_job(self, job_id: str) -> dict[str, Any]:
        if job_id not in self._jobs:
            raise FileNotFoundError(f"Job '{job_id}' not found")
        job = self._jobs[job_id]
        if job.status in ("queued", "running"):
            job.status = "cancelled"
            if job.process and job.process.returncode is None:
                job.process.kill()
            if job.task and not job.task.done():
                job.task.cancel()
        self._persist_job(job)
        return job.to_dict()

    async def shutdown(self) -> None:
        active = self.active_job()
        if active is not None:
            await self.cancel_job(active.job_id)
