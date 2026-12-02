"""FastAPI REST service wiring Vision, ROI Density, Signal Controller, and Ollama SLM."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import time
from typing import AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile

from app.api.schemas import (
    DetectionOut,
    HealthResponse,
    LaneSummaryOut,
    ProcessFrameResponse,
    SignalStatusResponse,
)
from app.controller.signal_controller import GreenWaveSignalController, SignalTelemetry
from app.core.config import BASE_DIR, DEFAULT_ROI_ID, load_app_config
from app.density.roi_engine import LaneDensityResult, ROIDensityEngine
from app.slm.telemetry_logger import (
    IncidentAuditLog,
    OllamaTelemetryLogger,
    TelemetryEventInput,
)
from app.vision.base import BaseVehicleDetector
from app.vision.detector import VehicleDetector
from app.vision.onnx_detector import ONNXVehicleDetector


class TrafficEngineRuntime:
    """Holds initialized vision, density, controller, and SLM service components."""

    def __init__(
        self,
        detector: BaseVehicleDetector | None = None,
        density_engine: ROIDensityEngine | None = None,
        controller: GreenWaveSignalController | None = None,
        slm_logger: OllamaTelemetryLogger | None = None,
    ) -> None:
        cfg = load_app_config()
        project_cfg = cfg.get("project", {})
        vision_cfg = cfg.get("vision", {})

        self.project_name = str(
            project_cfg.get("name", "Vision AI Emergency Vehicle Green-Wave Priority Engine")
        )
        self.started_at = time.monotonic()
        self.frame_counter = 0

        if detector is not None:
            self.detector = detector
        else:
            onnx_rel = vision_cfg.get("onnx_model", "models/best_int8.onnx")
            onnx_path = BASE_DIR / onnx_rel
            if onnx_path.exists():
                self.detector = ONNXVehicleDetector(weights_path=onnx_path)
            else:
                self.detector = VehicleDetector()

        self.density_engine = density_engine or ROIDensityEngine()
        self.controller = controller or GreenWaveSignalController()
        self.slm_logger = slm_logger or OllamaTelemetryLogger()

        self.last_lane_results: dict[str, LaneDensityResult] = {}
        self.last_telemetry: SignalTelemetry = self.controller.update()


def _format_lane_summary(res: LaneDensityResult) -> LaneSummaryOut:
    return LaneSummaryOut(
        roi_id=res.roi_id,
        lane_name=res.lane_name,
        density_score=res.density_score,
        density_percentage=res.density_percentage,
        congestion_level=res.congestion_level.value,
        vehicle_count=res.vehicle_count,
        emergency_detected=res.emergency_detected,
        emergency_vehicle_types=list(res.emergency_vehicle_types),
        vehicle_counts_by_class=dict(res.vehicle_counts_by_class),
    )


def _format_vehicle_type(raw_type: str | None) -> str | None:
    if not raw_type:
        return None
    return raw_type.replace("_", " ").title()


def _get_runtime(request: Request) -> TrafficEngineRuntime:
    runtime: TrafficEngineRuntime | None = getattr(request.app.state, "runtime", None)
    if runtime is None:
        runtime = TrafficEngineRuntime()
        request.app.state.runtime = runtime
    return runtime


def create_app(
    detector: BaseVehicleDetector | None = None,
    density_engine: ROIDensityEngine | None = None,
    controller: GreenWaveSignalController | None = None,
    slm_logger: OllamaTelemetryLogger | None = None,
) -> FastAPI:
    """Application factory enabling clean unit testing and dependency injection."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if getattr(app_instance.state, "runtime", None) is None:
            app_instance.state.runtime = TrafficEngineRuntime(
                detector=detector,
                density_engine=density_engine,
                controller=controller,
                slm_logger=slm_logger,
            )
        yield

    application = FastAPI(
        title="Vision AI Emergency Green-Wave API",
        version="1.0.0",
        description="Real-time YOLO vehicle detection, Shapely ROI density, Green-Wave preemption, and Ollama SLM audit logging.",
        lifespan=lifespan,
    )

    # Eagerly attach injected components if any were explicitly supplied
    if any(x is not None for x in (detector, density_engine, controller, slm_logger)):
        application.state.runtime = TrafficEngineRuntime(
            detector=detector,
            density_engine=density_engine,
            controller=controller,
            slm_logger=slm_logger,
        )

    @application.get("/api/v1/health", response_model=HealthResponse)
    async def health_check(request: Request) -> HealthResponse:
        rt = _get_runtime(request)
        ollama_status = await rt.slm_logger.check_health()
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
        )

    @application.post("/api/v1/process-frame", response_model=ProcessFrameResponse)
    async def process_frame(
        request: Request,
        file: UploadFile = File(...),
        roi_id: str = Form(default=DEFAULT_ROI_ID),
        include_annotated: bool = Form(default=False),
    ) -> ProcessFrameResponse:
        rt = _get_runtime(request)
        try:
            target_zone = rt.density_engine.get_zone(roi_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded frame file is empty.")

        np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise HTTPException(status_code=400, detail="Could not decode uploaded image bytes.")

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
            generated_log = await rt.slm_logger.generate_audit_log(telemetry.completed_event)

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
        )

    @application.get("/api/v1/signal-status", response_model=SignalStatusResponse)
    async def signal_status(
        request: Request,
        tick: bool = Query(default=False, description="Advance controller timers before reading status."),
    ) -> SignalStatusResponse:
        rt = _get_runtime(request)
        if tick:
            densities = {k: v.density_score for k, v in rt.last_lane_results.items()}
            telemetry = rt.controller.update(lane_densities=densities)
            rt.last_telemetry = telemetry
            if telemetry.completed_event is not None:
                await rt.slm_logger.generate_audit_log(telemetry.completed_event)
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
        )

    @application.post("/api/v1/generate-log", response_model=IncidentAuditLog)
    async def generate_log(request: Request, payload: TelemetryEventInput) -> IncidentAuditLog:
        rt = _get_runtime(request)
        return await rt.slm_logger.generate_audit_log(payload)

    @application.get("/api/v1/logs", response_model=list[IncidentAuditLog])
    async def list_audit_logs(
        request: Request,
        limit: int = Query(default=25, ge=1, le=200),
    ) -> list[IncidentAuditLog]:
        rt = _get_runtime(request)
        return rt.slm_logger.list_logs(limit=limit)

    return application


app = create_app()
