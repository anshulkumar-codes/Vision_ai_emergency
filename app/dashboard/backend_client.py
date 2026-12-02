"""Backend clients connecting the Streamlit dashboard to FastAPI or embedded runtime."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any, Coroutine, Mapping, Protocol, TypeVar

import cv2
import httpx
import numpy as np

from app.api.main import TrafficEngineRuntime, _format_lane_summary, _format_vehicle_type
from app.api.schemas import (
    DetectionOut,
    HealthResponse,
    ProcessFrameResponse,
    SignalStatusResponse,
)
from app.core.config import DEFAULT_ROI_ID, load_app_config
from app.slm.telemetry_logger import IncidentAuditLog
from app.vision.onnx_detector import ONNXVehicleDetector

T = TypeVar("T")


def _run_coro_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Execute an async coroutine safely even if the caller thread already has an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def default_backend_url() -> str:
    """Resolve the FastAPI backend URL from configs/app_config.yaml."""
    cfg = load_app_config()
    backend_cfg = cfg.get("backend", {})
    host = str(backend_cfg.get("host", "127.0.0.1"))
    port = int(backend_cfg.get("port", 8000))
    return f"http://{host}:{port}"


class DashboardBackend(Protocol):
    """Unified interface shared by HTTP FastAPI and Embedded Standalone backends."""

    mode_label: str

    def health(self) -> dict[str, Any]: ...

    def process_frame(
        self,
        image_bytes: bytes,
        filename: str = "frame.jpg",
        roi_id: str = DEFAULT_ROI_ID,
        include_annotated: bool = True,
    ) -> dict[str, Any]: ...

    def signal_status(self, tick: bool = False) -> dict[str, Any]: ...

    def generate_log(self, payload: Mapping[str, Any]) -> dict[str, Any]: ...

    def list_logs(self, limit: int = 25) -> list[dict[str, Any]]: ...


class FastAPIDashboardClient:
    """HTTP client talking to the Vision AI FastAPI server endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_sec: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = (base_url or default_backend_url()).rstrip("/")
        self.timeout_sec = timeout_sec
        self._transport = transport
        self.mode_label = f"FastAPI HTTP ({self.base_url})"

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout_sec,
            transport=self._transport,
        )

    def health(self) -> dict[str, Any]:
        with self._client() as client:
            resp = client.get("/api/v1/health")
            resp.raise_for_status()
            return dict(resp.json())

    def process_frame(
        self,
        image_bytes: bytes,
        filename: str = "frame.jpg",
        roi_id: str = DEFAULT_ROI_ID,
        include_annotated: bool = True,
    ) -> dict[str, Any]:
        with self._client() as client:
            resp = client.post(
                "/api/v1/process-frame",
                files={"file": (filename, image_bytes, "image/jpeg")},
                data={
                    "roi_id": roi_id,
                    "include_annotated": "true" if include_annotated else "false",
                },
            )
            resp.raise_for_status()
            return dict(resp.json())

    def signal_status(self, tick: bool = False) -> dict[str, Any]:
        with self._client() as client:
            resp = client.get("/api/v1/signal-status", params={"tick": tick})
            resp.raise_for_status()
            return dict(resp.json())

    def generate_log(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._client() as client:
            resp = client.post("/api/v1/generate-log", json=dict(payload))
            resp.raise_for_status()
            return dict(resp.json())

    def list_logs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self._client() as client:
            resp = client.get("/api/v1/logs", params={"limit": limit})
            resp.raise_for_status()
            return list(resp.json())


class EmbeddedDashboardBackend:
    """In-process backend executing the exact TrafficEngineRuntime without an HTTP server."""

    def __init__(self, runtime: TrafficEngineRuntime | None = None) -> None:
        self.runtime = runtime or TrafficEngineRuntime()
        self.mode_label = "Embedded Standalone Pipeline"

    def health(self) -> dict[str, Any]:
        rt = self.runtime
        ollama_status = _run_coro_sync(rt.slm_logger.check_health())
        backend_name = (
            "onnx_runtime"
            if isinstance(rt.detector, ONNXVehicleDetector)
            else type(rt.detector).__name__
        )
        return HealthResponse(
            status="ok",
            project=rt.project_name,
            intersection_id=rt.controller.config.intersection_id,
            detector_backend=backend_name,
            model_path=str(rt.detector.weights_path),
            device=rt.detector.device,
            roi_zones=rt.density_engine.list_zone_ids(),
            frames_processed=rt.frame_counter,
            uptime_sec=round(time.monotonic() - rt.started_at, 2),
            ollama=ollama_status,
        ).model_dump()

    def process_frame(
        self,
        image_bytes: bytes,
        filename: str = "frame.jpg",
        roi_id: str = DEFAULT_ROI_ID,
        include_annotated: bool = True,
    ) -> dict[str, Any]:
        del filename
        rt = self.runtime
        target_zone = rt.density_engine.get_zone(roi_id)

        np_buf = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise ValueError("Could not decode image bytes.")

        detections, inference_ms = rt.detector.detect_frame(frame)
        lane_results = rt.density_engine.evaluate_all_lanes(
            detections,
            frame.shape,
            intersection_id=target_zone.intersection_id,
        )
        primary_result = lane_results[roi_id]
        telemetry = rt.controller.step_from_density_results(lane_results)

        rt.frame_counter += 1
        rt.last_lane_results = lane_results
        rt.last_telemetry = telemetry

        generated_log: IncidentAuditLog | None = None
        if telemetry.completed_event is not None:
            generated_log = _run_coro_sync(
                rt.slm_logger.generate_audit_log(telemetry.completed_event)
            )

        annotated_b64: str | None = None
        if include_annotated:
            annotated = rt.detector.draw_detections(frame, detections)
            annotated = rt.density_engine.draw_all_rois_overlay(annotated, lane_results)
            ok, encoded = cv2.imencode(".jpg", annotated)
            if ok:
                annotated_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")

        emerg_type_raw = (
            primary_result.emergency_vehicle_types[0]
            if primary_result.emergency_vehicle_types
            else None
        )

        return ProcessFrameResponse(
            status="success",
            frame_id=rt.frame_counter,
            roi_id=roi_id,
            intersection_id=target_zone.intersection_id,
            inference_time_ms=round(inference_ms, 2),
            lane_density_score=primary_result.density_score,
            density_percentage=primary_result.density_percentage,
            congestion_level=primary_result.congestion_level.value,
            vehicle_count=primary_result.vehicle_count,
            vehicle_counts_by_class=dict(primary_result.vehicle_counts_by_class),
            emergency_detected=primary_result.emergency_detected,
            emergency_vehicle_type=_format_vehicle_type(emerg_type_raw),
            signal_state=telemetry.signal_state.value,
            active_lane_id=telemetry.active_lane_id,
            lane_lights={k: v.value for k, v in telemetry.lane_lights.items()},
            detections=[
                DetectionOut(
                    class_id=d.class_id,
                    class_name=d.class_name,
                    confidence=round(d.confidence, 4),
                    bbox_xyxy=d.bbox_xyxy,
                    centroid=d.centroid,
                    is_emergency=d.is_emergency,
                )
                for d in detections
            ],
            lane_densities={k: _format_lane_summary(v) for k, v in lane_results.items()},
            generated_audit_log=generated_log,
            annotated_image_b64=annotated_b64,
        ).model_dump()

    def signal_status(self, tick: bool = False) -> dict[str, Any]:
        rt = self.runtime
        if tick:
            densities = {k: v.density_score for k, v in rt.last_lane_results.items()}
            telemetry = rt.controller.update(lane_densities=densities)
            rt.last_telemetry = telemetry
            if telemetry.completed_event is not None:
                _run_coro_sync(rt.slm_logger.generate_audit_log(telemetry.completed_event))
        else:
            telemetry = rt.last_telemetry

        return SignalStatusResponse(
            intersection_id=telemetry.intersection_id,
            signal_state=telemetry.signal_state.value,
            active_lane_id=telemetry.active_lane_id,
            target_lane_id=telemetry.target_lane_id,
            lane_lights={k: v.value for k, v in telemetry.lane_lights.items()},
            phase_elapsed_sec=telemetry.phase_elapsed_sec,
            phase_remaining_sec=telemetry.phase_remaining_sec,
            density_extension_applied=telemetry.density_extension_applied,
            emergency_active=telemetry.emergency_active,
            emergency_pending=telemetry.emergency_pending,
            emergency_vehicle_type=_format_vehicle_type(telemetry.emergency_vehicle_type),
            cooldown_active=telemetry.cooldown_active,
            cooldown_remaining_sec=telemetry.cooldown_remaining_sec,
            lane_densities={k: _format_lane_summary(v) for k, v in rt.last_lane_results.items()},
            completed_events_count=len(rt.controller.completed_events),
            recent_audit_logs=rt.slm_logger.list_logs(limit=10),
        ).model_dump()

    def generate_log(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        log = _run_coro_sync(self.runtime.slm_logger.generate_audit_log(payload))
        return log.model_dump()

    def list_logs(self, limit: int = 25) -> list[dict[str, Any]]:
        return [log.model_dump() for log in self.runtime.slm_logger.list_logs(limit=limit)]
