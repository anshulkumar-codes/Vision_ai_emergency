"""Unit tests for the Local Ollama SLM Telemetry Logger and deterministic fallback."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.controller import EmergencyEventRecord
from app.slm import OllamaConfig, OllamaTelemetryLogger, TelemetryEventInput


def _sample_payload() -> dict[str, object]:
    return {
        "event": "Emergency Green Wave Triggered",
        "intersection_id": "8th_and_Main",
        "roi_id": "8th_and_Main_ZoneA",
        "vehicle_type": "Ambulance",
        "time_saved_sec": 42.0,
        "status": "Cleared",
    }


def test_ollama_success_and_jsonl_persistence(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/generate"
        slm_json = {
            "summary": "Ambulance granted immediate Green-Wave clearance at 8th_and_Main, saving 42.0s.",
            "severity": "high",
            "recommended_action": "Resume standard adaptive timing and archive event log.",
            "compliance_notes": "Offline municipal preemption audit verified.",
        }
        return httpx.Response(200, json={"response": json.dumps(slm_json)})

    log_file = tmp_path / "audit.jsonl"
    logger = OllamaTelemetryLogger(
        config=OllamaConfig(base_url="http://localhost:11434", model="qwen2.5:3b", timeout_sec=5.0),
        log_file_path=log_file,
        async_transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(logger.generate_audit_log(_sample_payload()))
    assert result.source == "ollama"
    assert result.model == "qwen2.5:3b"
    assert result.severity == "HIGH"
    assert result.fallback_reason is None
    assert "8th_and_Main" in result.summary
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert len(logger.list_logs()) == 1


def test_ollama_markdown_fenced_json_extraction(tmp_path: Path) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        fenced = (
            "```json\n"
            + json.dumps(
                {
                    "summary": "Fire truck corridor cleared at 8th_and_Main with zero queue collision.",
                    "severity": "CRITICAL",
                    "recommended_action": "Verify cross-street recovery.",
                }
            )
            + "\n```"
        )
        return httpx.Response(200, json={"response": fenced})

    logger = OllamaTelemetryLogger(
        log_file_path=tmp_path / "fenced.jsonl",
        async_transport=httpx.MockTransport(handler),
    )
    payload = TelemetryEventInput(vehicle_type="Fire Truck", time_saved_sec=35.5)
    result = asyncio.run(logger.generate_audit_log(payload))
    assert result.source == "ollama"
    assert result.severity == "CRITICAL"


def test_ollama_offline_triggers_deterministic_fallback(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    logger = OllamaTelemetryLogger(
        log_file_path=tmp_path / "fallback.jsonl",
        async_transport=httpx.MockTransport(handler),
    )

    record = EmergencyEventRecord(
        event="Emergency Green Wave Triggered",
        intersection_id="8th_and_Main",
        roi_id="8th_and_Main_ZoneB",
        vehicle_type="Fire Truck",
        started_at_iso="2026-12-01T14:00:00+00:00",
        cleared_at_iso="2026-12-01T14:00:12+00:00",
        duration_sec=12.0,
        time_saved_sec=38.0,
    )

    result = asyncio.run(logger.generate_audit_log(record))
    assert result.source == "template_fallback"
    assert result.severity == "CRITICAL"
    assert result.roi_id == "8th_and_Main_ZoneB"
    assert result.fallback_reason is not None and "ConnectError" in result.fallback_reason
    assert "38.0s" in result.summary


def test_ollama_malformed_json_triggers_fallback(tmp_path: Path) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"response": "not valid json at all"})

    logger = OllamaTelemetryLogger(
        log_file_path=tmp_path / "bad_json.jsonl",
        async_transport=httpx.MockTransport(handler),
    )

    result = asyncio.run(logger.generate_audit_log(_sample_payload()))
    assert result.source == "template_fallback"
    assert result.severity == "HIGH"
    assert result.fallback_reason is not None


def test_ollama_health_probe() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})

    ok_logger = OllamaTelemetryLogger(
        log_file_path=None,
        async_transport=httpx.MockTransport(ok_handler),
    )
    ok_status = asyncio.run(ok_logger.check_health())
    assert ok_status["reachable"] is True
    assert ok_status["model_available"] is True

    def err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    err_logger = OllamaTelemetryLogger(
        log_file_path=None,
        async_transport=httpx.MockTransport(err_handler),
    )
    err_status = asyncio.run(err_logger.check_health())
    assert err_status["reachable"] is False
    assert err_status["model_available"] is False
    assert err_status["error"].startswith("ConnectError")


def test_ollama_schema_validation_and_http_error_fallback(tmp_path: Path) -> None:
    def bad_schema_handler(_: httpx.Request) -> httpx.Response:
        bad_json = {
            "summary": "Too short",
            "severity": "SEVERE",
            "recommended_action": "Act",
        }
        return httpx.Response(200, json={"response": json.dumps(bad_json)})

    log_file = tmp_path / "reload.jsonl"
    logger1 = OllamaTelemetryLogger(
        log_file_path=log_file,
        async_transport=httpx.MockTransport(bad_schema_handler),
    )
    res1 = asyncio.run(logger1.generate_audit_log(_sample_payload()))
    assert res1.source == "template_fallback"
    assert res1.fallback_reason is not None and "ValidationError" in res1.fallback_reason

    def http_500_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model crashed"})

    logger2 = OllamaTelemetryLogger(
        log_file_path=log_file,
        async_transport=httpx.MockTransport(http_500_handler),
    )
    # Existing log from logger1 was reloaded from JSONL on startup
    assert len(logger2.list_logs()) == 1
    res2 = asyncio.run(logger2.generate_audit_log({"vehicle_type": "car", "time_saved_sec": 10.0}))
    assert res2.source == "template_fallback"
    assert res2.severity == "MEDIUM"
    assert res2.fallback_reason is not None and "HTTPStatusError" in res2.fallback_reason
    assert len(logger2.list_logs()) == 2
