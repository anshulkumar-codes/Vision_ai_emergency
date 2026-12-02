"""Integration tests for the FastAPI Vision AI backend endpoints."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from app.api import create_app
from app.controller import GreenWaveSignalController, SignalControllerConfig
from app.core.config import BASE_DIR
from app.density import ROIDensityEngine
from app.slm import OllamaTelemetryLogger
from app.vision import ONNXVehicleDetector


def _offline_logger(tmp_path: Path) -> OllamaTelemetryLogger:
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline in test", request=request)

    return OllamaTelemetryLogger(
        log_file_path=tmp_path / "api_audit.jsonl",
        async_transport=httpx.MockTransport(offline_handler),
    )


@pytest.fixture()
def api_client(tmp_path: Path) -> TestClient:
    detector = ONNXVehicleDetector(providers=["CPUExecutionProvider"])
    density_engine = ROIDensityEngine()
    controller = GreenWaveSignalController(
        config=SignalControllerConfig(
            base_green_sec=30.0,
            yellow_sec=3.0,
            all_red_sec=2.0,
            emergency_hold_min_sec=0.0,
            emergency_clear_grace_sec=0.0,
        )
    )
    slm_logger = _offline_logger(tmp_path)
    app = create_app(
        detector=detector,
        density_engine=density_engine,
        controller=controller,
        slm_logger=slm_logger,
    )
    return TestClient(app)


def test_health_endpoint(api_client: TestClient) -> None:
    resp = api_client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["detector_backend"] == "onnx_runtime"
    assert "8th_and_Main_ZoneA" in body["roi_zones"]
    assert body["ollama"]["reachable"] is False


def test_process_frame_with_sample_ambulance_and_signal_status(api_client: TestClient) -> None:
    sample_img = (
        BASE_DIR
        / "data"
        / "processed"
        / "images"
        / "test"
        / "emergency_dataset_000001_ambulance2-349-_jpg.rf.0871b480cc0de1834b6c3974a62dfee4.jpg"
    )
    if not sample_img.exists():
        pytest.skip("Sample test image not present in workspace.")

    img_bytes = sample_img.read_bytes()
    resp = api_client.post(
        "/api/v1/process-frame",
        files={"file": ("ambulance.jpg", img_bytes, "image/jpeg")},
        data={"roi_id": "8th_and_Main_ZoneA", "include_annotated": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert body["frame_id"] == 1
    assert body["emergency_detected"] is True
    assert body["emergency_vehicle_type"] == "Ambulance"
    assert body["signal_state"] == "GREEN_WAVE_OVERRIDE"
    assert body["lane_lights"]["8th_and_Main_ZoneA"] == "GREEN"
    assert body["lane_lights"]["8th_and_Main_ZoneB"] == "RED"
    assert 0.0 < body["lane_density_score"] <= 1.0
    assert body["annotated_image_b64"] is not None

    decoded = cv2.imdecode(
        np.frombuffer(base64.b64decode(body["annotated_image_b64"]), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert decoded is not None and decoded.shape[:2] == (640, 640)

    # Verify signal-status reflects the override state
    status_resp = api_client.get("/api/v1/signal-status")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["signal_state"] == "GREEN_WAVE_OVERRIDE"
    assert status_body["active_lane_id"] == "8th_and_Main_ZoneA"

    # With hold=0 and grace=0 in fixture, ticking with empty frame clears emergency & generates audit log
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    ok, blank_jpg = cv2.imencode(".jpg", blank)
    assert ok
    clear_resp = api_client.post(
        "/api/v1/process-frame",
        files={"file": ("blank.jpg", blank_jpg.tobytes(), "image/jpeg")},
        data={"roi_id": "8th_and_Main_ZoneA"},
    )
    assert clear_resp.status_code == 200
    clear_body = clear_resp.json()
    assert clear_body["generated_audit_log"] is not None
    assert clear_body["generated_audit_log"]["source"] == "template_fallback"


def test_process_frame_validation_errors(api_client: TestClient) -> None:
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    _, jpg = cv2.imencode(".jpg", blank)

    bad_roi = api_client.post(
        "/api/v1/process-frame",
        files={"file": ("blank.jpg", jpg.tobytes(), "image/jpeg")},
        data={"roi_id": "unknown_zone"},
    )
    assert bad_roi.status_code == 404

    empty_file = api_client.post(
        "/api/v1/process-frame",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
        data={"roi_id": "8th_and_Main_ZoneA"},
    )
    assert empty_file.status_code == 400

    corrupt_file = api_client.post(
        "/api/v1/process-frame",
        files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")},
        data={"roi_id": "8th_and_Main_ZoneA"},
    )
    assert corrupt_file.status_code == 400


def test_generate_log_and_list_logs_endpoints(api_client: TestClient) -> None:
    payload = {
        "event": "Emergency Green Wave Triggered",
        "intersection_id": "8th_and_Main",
        "vehicle_type": "Ambulance",
        "time_saved_sec": 42,
        "status": "Cleared",
    }
    resp = api_client.post("/api/v1/generate-log", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["event"] == "Emergency Green Wave Triggered"
    assert body["intersection_id"] == "8th_and_Main"
    assert body["vehicle_type"] == "Ambulance"
    assert body["time_saved_sec"] == pytest.approx(42.0)
    assert body["severity"] == "HIGH"
    assert body["source"] == "template_fallback"

    logs_resp = api_client.get("/api/v1/logs")
    assert logs_resp.status_code == 200
    logs = logs_resp.json()
    assert len(logs) >= 1
    assert logs[0]["log_id"] == body["log_id"]


def test_signal_status_tick_completes_override_and_logs(tmp_path: Path) -> None:
    clock_now = [100.0]
    detector = ONNXVehicleDetector(providers=["CPUExecutionProvider"])
    density_engine = ROIDensityEngine()
    controller = GreenWaveSignalController(
        config=SignalControllerConfig(
            base_green_sec=30.0,
            yellow_sec=3.0,
            all_red_sec=2.0,
            emergency_hold_min_sec=5.0,
            emergency_clear_grace_sec=2.0,
        ),
        clock=lambda: clock_now[0],
    )
    app = create_app(
        detector=detector,
        density_engine=density_engine,
        controller=controller,
        slm_logger=_offline_logger(tmp_path),
    )
    client = TestClient(app)

    sample_img = (
        BASE_DIR
        / "data"
        / "processed"
        / "images"
        / "test"
        / "emergency_dataset_000001_ambulance2-349-_jpg.rf.0871b480cc0de1834b6c3974a62dfee4.jpg"
    )
    if not sample_img.exists():
        pytest.skip("Sample test image not present in workspace.")

    resp = client.post(
        "/api/v1/process-frame",
        files={"file": ("ambulance.jpg", sample_img.read_bytes(), "image/jpeg")},
        data={"roi_id": "8th_and_Main_ZoneA"},
    )
    assert resp.status_code == 200
    assert resp.json()["signal_state"] == "GREEN_WAVE_OVERRIDE"

    # Advance synthetic clock beyond hold_min + clear_grace and tick via /api/v1/signal-status?tick=true
    clock_now[0] = 108.0
    tick_resp = client.get("/api/v1/signal-status?tick=true")
    assert tick_resp.status_code == 200
    tick_body = tick_resp.json()
    assert tick_body["emergency_active"] is False
    assert tick_body["completed_events_count"] == 1
    assert len(tick_body["recent_audit_logs"]) == 1
    assert tick_body["recent_audit_logs"][0]["source"] == "template_fallback"
