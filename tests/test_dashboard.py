"""Unit and integration tests for the Streamlit Dashboard helpers and backend clients."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import httpx
import numpy as np
import plotly.graph_objects as go
import pytest

from app.api import TrafficEngineRuntime
from app.controller import GreenWaveSignalController, SignalControllerConfig
from app.core.config import BASE_DIR
from app.dashboard import (
    EmbeddedDashboardBackend,
    FastAPIDashboardClient,
    build_density_gauge,
    build_density_history_chart,
    build_vehicle_breakdown_chart,
    decode_b64_image_rgb,
    discover_test_images,
    encode_frame_jpeg,
    extract_video_frames_jpeg,
    format_signal_banner,
)
from app.density import ROIDensityEngine
from app.slm import OllamaTelemetryLogger
from app.vision import ONNXVehicleDetector


def _offline_logger(tmp_path: Path) -> OllamaTelemetryLogger:
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline in test", request=request)

    return OllamaTelemetryLogger(
        log_file_path=tmp_path / "dashboard_audit.jsonl",
        async_transport=httpx.MockTransport(offline_handler),
    )


def test_discover_test_images_mix_and_empty(tmp_path: Path) -> None:
    assert discover_test_images(test_dir=tmp_path / "missing") == []

    for i in range(6):
        (tmp_path / f"emergency_dataset_{i:03d}.jpg").write_bytes(b"e")
        (tmp_path / f"traffic_dataset_{i:03d}.jpg").write_bytes(b"t")

    mixed = discover_test_images(test_dir=tmp_path, limit=6)
    assert len(mixed) == 6
    assert any(p.name.startswith("emergency_") for p in mixed)
    assert any(p.name.startswith("traffic_") for p in mixed)


def test_encode_decode_and_video_extraction(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        encode_frame_jpeg(np.empty((0, 0, 3), dtype=np.uint8))

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :, 2] = 200
    jpg = encode_frame_jpeg(frame)
    b64 = base64.b64encode(jpg).decode("ascii")
    rgb = decode_b64_image_rgb(b64)
    assert rgb.shape == (120, 160, 3)
    assert rgb[10, 10, 0] > 150  # Red channel preserved in RGB conversion

    video_path = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
    )
    for _ in range(6):
        writer.write(frame)
    writer.release()

    extracted = extract_video_frames_jpeg(video_path, stride=2, max_frames=10)
    assert len(extracted) == 3


def test_signal_banner_and_plotly_charts() -> None:
    normal = format_signal_banner(
        {"signal_state": "BASE_GREEN", "active_lane_id": "8th_and_Main_ZoneA", "phase_remaining_sec": 12.0}
    )
    assert normal["level"] == "normal"

    ext = format_signal_banner(
        {"signal_state": "DENSITY_EXTENSION", "active_lane_id": "8th_and_Main_ZoneA", "phase_remaining_sec": 8.0}
    )
    assert ext["level"] == "warning"

    pending = format_signal_banner(
        {
            "signal_state": "YELLOW_TRANSITION",
            "emergency_pending": True,
            "emergency_vehicle_type": "Fire Truck",
            "target_lane_id": "8th_and_Main_ZoneB",
            "phase_remaining_sec": 2.0,
        }
    )
    assert pending["level"] == "emergency"
    assert "FIRE TRUCK" in pending["title"]

    override = format_signal_banner(
        {
            "signal_state": "GREEN_WAVE_OVERRIDE",
            "emergency_active": True,
            "emergency_vehicle_type": "Ambulance",
            "active_lane_id": "8th_and_Main_ZoneA",
        }
    )
    assert override["level"] == "emergency"
    assert "AMBULANCE" in override["title"]

    gauge = build_density_gauge(
        {
            "roi_id": "8th_and_Main_ZoneA",
            "lane_name": "Northbound Approach (Zone A)",
            "density_percentage": 62.4,
            "congestion_level": "HIGH",
            "vehicle_count": 4,
            "emergency_detected": True,
        }
    )
    assert isinstance(gauge, go.Figure)
    assert len(gauge.data) == 1

    history_fig = build_density_history_chart(
        [
            {"frame_id": 1, "densities": {"8th_and_Main_ZoneA": 22.0, "8th_and_Main_ZoneB": 10.0}},
            {"frame_id": 2, "densities": {"8th_and_Main_ZoneA": 55.0, "8th_and_Main_ZoneB": 12.0}},
        ]
    )
    assert isinstance(history_fig, go.Figure)
    assert len(history_fig.data) == 2

    breakdown_fig = build_vehicle_breakdown_chart(
        {
            "8th_and_Main_ZoneA": {"vehicle_counts_by_class": {"car": 2, "ambulance": 1}},
            "8th_and_Main_ZoneB": {"vehicle_counts_by_class": {"truck": 1}},
        }
    )
    assert isinstance(breakdown_fig, go.Figure)
    assert len(breakdown_fig.data) == 5


def test_embedded_dashboard_backend_end_to_end(tmp_path: Path) -> None:
    clock_now = [100.0]
    runtime = TrafficEngineRuntime(
        detector=ONNXVehicleDetector(providers=["CPUExecutionProvider"]),
        density_engine=ROIDensityEngine(),
        controller=GreenWaveSignalController(
            config=SignalControllerConfig(
                emergency_hold_min_sec=5.0,
                emergency_clear_grace_sec=2.0,
            ),
            clock=lambda: clock_now[0],
        ),
        slm_logger=_offline_logger(tmp_path),
    )
    backend = EmbeddedDashboardBackend(runtime=runtime)

    health = backend.health()
    assert health["status"] == "ok"
    assert health["detector_backend"] == "onnx_runtime"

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

    frame_res = backend.process_frame(
        image_bytes=sample_img.read_bytes(),
        filename="ambulance.jpg",
        roi_id="8th_and_Main_ZoneA",
        include_annotated=True,
    )
    assert frame_res["emergency_detected"] is True
    assert frame_res["signal_state"] == "GREEN_WAVE_OVERRIDE"
    assert frame_res["annotated_image_b64"] is not None

    # Advance synthetic clock & tick to clear emergency and trigger audit log
    clock_now[0] = 108.0
    sig = backend.signal_status(tick=True)
    assert sig["emergency_active"] is False
    assert sig["completed_events_count"] == 1
    logs = backend.list_logs(limit=10)
    assert len(logs) == 1
    assert logs[0]["source"] == "template_fallback"

    manual_log = backend.generate_log({"vehicle_type": "Fire Truck", "time_saved_sec": 44.0})
    assert manual_log["severity"] == "CRITICAL"
    assert len(backend.list_logs(limit=10)) == 2


def test_fastapi_dashboard_client_http_contract() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/health":
            return httpx.Response(200, json={"status": "ok", "roi_zones": ["8th_and_Main_ZoneA"]})
        if request.url.path == "/api/v1/process-frame":
            return httpx.Response(
                200,
                json={"status": "success", "frame_id": 1, "signal_state": "BASE_GREEN"},
            )
        if request.url.path == "/api/v1/signal-status":
            assert request.url.params.get("tick") == "true"
            return httpx.Response(200, json={"signal_state": "BASE_GREEN", "completed_events_count": 0})
        if request.url.path == "/api/v1/generate-log":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"log_id": "GW-TEST01", "vehicle_type": body["vehicle_type"]})
        if request.url.path == "/api/v1/logs":
            return httpx.Response(200, json=[{"log_id": "GW-TEST01"}])
        return httpx.Response(404)

    client = FastAPIDashboardClient(
        base_url="http://127.0.0.1:8000",
        transport=httpx.MockTransport(handler),
    )
    assert client.health()["status"] == "ok"
    assert client.process_frame(b"jpg", "f.jpg")["frame_id"] == 1
    assert client.signal_status(tick=True)["signal_state"] == "BASE_GREEN"
    assert client.generate_log({"vehicle_type": "Ambulance", "time_saved_sec": 30.0})["log_id"] == "GW-TEST01"
    assert client.list_logs()[0]["log_id"] == "GW-TEST01"


def test_streamlit_apptest_smoke_and_step_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    sample_dir = BASE_DIR / "data" / "processed" / "images" / "test"
    if not sample_dir.exists() or not any(sample_dir.iterdir()):
        pytest.skip("Sample test images not present in workspace.")

    # Avoid writing test audit entries into the real logs/ directory
    import app.slm.telemetry_logger as slm_mod

    monkeypatch.setattr(slm_mod, "LOGS_DIR", tmp_path)
    default_log = BASE_DIR / "logs" / "incident_audit_logs.jsonl"
    prior_bytes = default_log.read_bytes() if default_log.exists() else None
    try:
        at = AppTest.from_file(
            str(BASE_DIR / "app" / "dashboard" / "streamlit_app.py"), default_timeout=60
        )
        at.run()
        assert not at.exception
        assert any("Green-Wave Command Center" in t.value for t in at.title)

        # Step one frame through the embedded pipeline
        step_btn = next(b for b in at.button if "Step Frame" in b.label)
        step_btn.click().run()
        assert not at.exception
        assert at.session_state["last_frame_result"] is not None
        assert at.session_state["last_frame_result"]["frame_id"] >= 1

        # Simulate an AI audit log entry
        sim_btn = next(b for b in at.button if "Simulate Audit Log" in b.label)
        sim_btn.click().run()
        assert not at.exception
    finally:
        if prior_bytes is None:
            default_log.unlink(missing_ok=True)
        else:
            default_log.write_bytes(prior_bytes)
