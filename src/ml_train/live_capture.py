"""Direct in-page MI1602 live thermal stream & lossless recording manager for train-workbench."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np

from ml_train.dataset_store import _BIN_COUNT_CACHE, assert_not_holdout, render_thermal_png
from ml_train.paths import ensure_thermal_kit_on_path, get_research_root, get_ts_root

ensure_thermal_kit_on_path()

from thermal_kit.oss_client import AliyunOSSClient, AliyunOSSConfig
from thermal_kit.oss_stream import AliyunOSSLiveStreamClient
from thermal_kit.protocol import ThermalFrame
from thermal_kit.recorder import FrameRecorder
from thermal_kit.stream_client import DEFAULT_WS_BASE, ThermalStreamClient

_DEVICE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,48}$")
_SCENE_LABEL_RE = re.compile(r"[^A-Za-z0-9_-]+")


class LiveCaptureManager:
    """Bridges thermal_kit live OSS/WS streams and FrameRecorder straight into train_batches/."""

    def __init__(
        self,
        *,
        research_root: Path | None = None,
        ts_root: Path | None = None,
        enable_network: bool = True,
    ) -> None:
        self.research_root = Path(research_root) if research_root is not None else get_research_root()
        self.ts_root = Path(ts_root) if ts_root is not None else get_ts_root()
        self.enable_network = bool(enable_network)

        self.devices: list[str] = self._load_devices()
        self.device_id: str = self.devices[0]
        self.stream_source: str = "aliyun_oss"

        self.oss = AliyunOSSClient(AliyunOSSConfig.from_local_env(repo_root=self.ts_root))
        self.recorder = FrameRecorder(self.research_root / "datasets" / "train_batches")

        self.stream: AliyunOSSLiveStreamClient | ThermalStreamClient | None = None
        self._last_frame: ThermalFrame | None = None
        self._last_frame_ts: float = 0.0
        self._lock = asyncio.Lock()

    def _load_devices(self) -> list[str]:
        defaults = ["ASH01202", "ASH01203", "ASH01201"]
        dev_file = self.ts_root / "data" / "devices.json"
        loaded: list[str] = []
        if dev_file.is_file():
            try:
                raw = json.loads(dev_file.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    loaded = [str(x).strip() for x in raw if str(x).strip()]
            except Exception:
                loaded = []
        merged: list[str] = []
        for item in loaded + defaults:
            if item and item not in merged:
                merged.append(item)
        return merged

    def _make_stream(self, device_id: str, source: str) -> AliyunOSSLiveStreamClient | ThermalStreamClient:
        if source == "huawei_ws":
            return ThermalStreamClient(
                device_id=device_id,
                ws_base=DEFAULT_WS_BASE,
                on_frame=self._on_frame,
                auto_catchup=True,
                max_lag_s=1.8,
                should_defer_catchup=lambda: self.recorder.status()["active"],
            )
        return AliyunOSSLiveStreamClient(
            device_id=device_id,
            oss_client=self.oss,
            on_frame=self._on_frame,
            auto_catchup=True,
            max_lag_s=1.8,
            should_defer_catchup=lambda: self.recorder.status()["active"],
        )

    async def _on_frame(self, frame: ThermalFrame) -> None:
        self._last_frame = frame
        self._last_frame_ts = time.time()
        if self.recorder.status()["active"]:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, self.recorder.write_frame, frame)

    async def inject_frame_for_test(self, frame: ThermalFrame) -> None:
        """Deterministically feed a synthetic SPI frame during offline unit tests."""
        await self._on_frame(frame)

    def _validate_target(self, device_id: str | None, source: str | None) -> tuple[str, str]:
        target_dev = self.device_id
        if device_id is not None and str(device_id).strip():
            clean = str(device_id).strip()
            if not _DEVICE_ID_RE.match(clean):
                raise ValueError(f"Invalid device_id '{clean}'")
            assert_not_holdout(clean, research_root=self.research_root)
            target_dev = clean

        target_src = self.stream_source
        if source is not None and str(source).strip():
            src = str(source).strip()
            if src not in ("aliyun_oss", "huawei_ws"):
                raise ValueError(f"Unsupported stream source '{src}'; expected 'aliyun_oss' or 'huawei_ws'")
            target_src = src

        if target_dev not in self.devices:
            self.devices.append(target_dev)
        return target_dev, target_src

    async def _ensure_stream_unlocked(self, target_dev: str, target_src: str) -> None:
        changed = (target_dev != self.device_id) or (target_src != self.stream_source)
        self.device_id = target_dev
        self.stream_source = target_src
        if not self.enable_network:
            return

        if self.stream is not None and not changed:
            # Already configured for the requested device & source
            if self.stream._task is not None and not self.stream._task.done():
                return

        if self.stream is not None:
            await self.stream.stop()
            self.stream = None
        if changed:
            self._last_frame = None
            self._last_frame_ts = 0.0

        self.stream = self._make_stream(target_dev, target_src)
        await self.stream.start()

    async def connect(self, *, device_id: str | None = None, source: str | None = None) -> dict[str, Any]:
        async with self._lock:
            target_dev, target_src = self._validate_target(device_id, source)
            await self._ensure_stream_unlocked(target_dev, target_src)
            return self.status()

    async def disconnect(self) -> dict[str, Any]:
        async with self._lock:
            if self.recorder.status()["active"]:
                self._stop_recording_unlocked()
            if self.stream is not None:
                await self.stream.stop()
                self.stream = None
            return self.status()

    async def start_recording(
        self,
        *,
        device_id: str | None = None,
        scene_id: str = "",
        source: str | None = None,
    ) -> dict[str, Any]:
        async with self._lock:
            target_dev, target_src = self._validate_target(device_id, source)
            assert_not_holdout(target_dev, research_root=self.research_root)
            await self._ensure_stream_unlocked(target_dev, target_src)
            clean_label = _SCENE_LABEL_RE.sub("_", str(scene_id or "").strip()).strip("_")[:32]
            rec = self.recorder.start(self.device_id, label=clean_label)
            return {"status": self.status(), "recorder": rec}

    def _stop_recording_unlocked(self) -> dict[str, Any]:
        rec = self.recorder.stop()
        path_str = rec.get("path") or ""
        discarded = False
        if path_str:
            p = Path(path_str)
            if int(rec.get("frame_count") or 0) <= 0:
                if p.exists():
                    shutil.rmtree(p, ignore_errors=True)
                discarded = True
            else:
                _BIN_COUNT_CACHE.pop(str(p.resolve()), None)
        rec["discarded_empty"] = discarded
        return rec

    async def stop_recording(self) -> dict[str, Any]:
        async with self._lock:
            rec = self._stop_recording_unlocked()
            return {"status": self.status(), "recorder": rec}

    def get_latest_frame_preview(self) -> dict[str, Any]:
        fr = self._last_frame
        st = self.status()
        if fr is None:
            return {"has_frame": False, "status": st}
        temp_c = fr.temp_c.astype(np.float32)
        png_bytes, lo_c, hi_c = render_thermal_png(temp_c)
        return {
            "has_frame": True,
            "frame_counter": int(fr.header.frame_counter),
            "timestamp_ms": int(fr.header.timestamp_ms),
            "min_c": round(float(np.min(temp_c)), 2),
            "max_c": round(float(np.max(temp_c)), 2),
            "lo_c": lo_c,
            "hi_c": hi_c,
            "age_s": round(max(0.0, time.time() - self._last_frame_ts), 2) if self._last_frame_ts else None,
            "image_base64": "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii"),
            "status": st,
        }

    def status(self) -> dict[str, Any]:
        if self.stream is not None:
            st = self.stream.status()
            stream_info = {
                "connected": bool(st.get("connected")),
                "stream_state": str(st.get("stream_state") or "connecting"),
                "rx_fps": round(float(st.get("rx_fps") or 0.0), 1),
                "frames_received": int(st.get("frames_received") or 0),
                "oss_age_s": st.get("oss_age_s"),
                "last_error": str(st.get("last_error") or ""),
            }
        else:
            stream_info = {
                "connected": False,
                "stream_state": "idle",
                "rx_fps": 0.0,
                "frames_received": 0,
                "oss_age_s": None,
                "last_error": "",
            }
        return {
            "devices": list(self.devices),
            "device_id": self.device_id,
            "source": self.stream_source,
            "oss_configured": bool(self.oss.config.has_access_key),
            "stream": stream_info,
            "recorder": self.recorder.status(),
            "has_frame": self._last_frame is not None,
        }

    async def shutdown(self) -> None:
        async with self._lock:
            if self.recorder.status()["active"]:
                self._stop_recording_unlocked()
            if self.stream is not None:
                await self.stream.stop()
                self.stream = None
