"""Pydantic request and response schemas for the Vision AI FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.slm.telemetry_logger import IncidentAuditLog


class DetectionOut(BaseModel):
    """Serialized vehicle detection bounding box."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    centroid: tuple[int, int]
    is_emergency: bool


class LaneSummaryOut(BaseModel):
    """Per-lane ROI density summary."""

    roi_id: str
    lane_name: str
    density_score: float
    density_percentage: float
    congestion_level: str
    vehicle_count: int
    emergency_detected: bool
    emergency_vehicle_types: list[str] = Field(default_factory=list)
    vehicle_counts_by_class: dict[str, int] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Response model for GET /api/v1/health."""

    status: str
    project: str
    intersection_id: str
    detector_backend: str
    model_path: str
    device: str
    roi_zones: list[str]
    frames_processed: int
    uptime_sec: float
    ollama: dict[str, Any]


class ProcessFrameResponse(BaseModel):
    """Response model for POST /api/v1/process-frame."""

    status: str = "success"
    frame_id: int
    roi_id: str
    intersection_id: str
    inference_time_ms: float
    lane_density_score: float
    density_percentage: float
    congestion_level: str
    vehicle_count: int
    vehicle_counts_by_class: dict[str, int]
    emergency_detected: bool
    emergency_vehicle_type: str | None = None
    signal_state: str
    active_lane_id: str
    lane_lights: dict[str, str]
    detections: list[DetectionOut]
    lane_densities: dict[str, LaneSummaryOut]
    generated_audit_log: IncidentAuditLog | None = None
    annotated_image_b64: str | None = None


class SignalStatusResponse(BaseModel):
    """Response model for GET /api/v1/signal-status."""

    intersection_id: str
    signal_state: str
    active_lane_id: str
    target_lane_id: str
    lane_lights: dict[str, str]
    phase_elapsed_sec: float
    phase_remaining_sec: float
    density_extension_applied: bool
    emergency_active: bool
    emergency_pending: bool
    emergency_vehicle_type: str | None = None
    cooldown_active: bool
    cooldown_remaining_sec: float
    lane_densities: dict[str, LaneSummaryOut] = Field(default_factory=dict)
    completed_events_count: int
    recent_audit_logs: list[IncidentAuditLog] = Field(default_factory=list)
