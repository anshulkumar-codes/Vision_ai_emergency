"""Local Ollama SLM telemetry audit logger with deterministic fallback."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Literal, Mapping
import uuid

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.controller.signal_controller import EmergencyEventRecord
from app.core.config import DEFAULT_INTERSECTION_ID, DEFAULT_ROI_ID, LOGS_DIR, load_app_config


@dataclass(frozen=True, slots=True)
class OllamaConfig:
    """Configuration for the local Ollama runtime."""

    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b"
    timeout_sec: float = 15.0

    @classmethod
    def from_app_config(cls) -> OllamaConfig:
        cfg = load_app_config()
        ollama_cfg = cfg.get("ollama", {})
        return cls(
            base_url=str(ollama_cfg.get("base_url", "http://localhost:11434")).rstrip("/"),
            model=str(ollama_cfg.get("model", "qwen2.5:3b")),
            timeout_sec=float(ollama_cfg.get("timeout_sec", 15.0)),
        )


class TelemetryEventInput(BaseModel):
    """Input telemetry contract accepted by POST /api/v1/generate-log."""

    event: str = Field(default="Emergency Green Wave Triggered", min_length=1)
    intersection_id: str = Field(default=DEFAULT_INTERSECTION_ID, min_length=1)
    roi_id: str = Field(default=DEFAULT_ROI_ID, min_length=1)
    vehicle_type: str = Field(..., min_length=1)
    time_saved_sec: float = Field(..., ge=0.0)
    duration_sec: float | None = Field(default=None, ge=0.0)
    status: str = Field(default="Cleared", min_length=1)

    @classmethod
    def from_source(
        cls,
        payload: TelemetryEventInput | EmergencyEventRecord | Mapping[str, Any],
    ) -> TelemetryEventInput:
        if isinstance(payload, cls):
            return payload
        if isinstance(payload, EmergencyEventRecord):
            return cls.model_validate(payload.to_slm_payload())
        return cls.model_validate(dict(payload))


class SLMGeneratedFields(BaseModel):
    """Validated JSON schema expected from the local Ollama model."""

    summary: str = Field(..., min_length=10, max_length=600)
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommended_action: str = Field(..., min_length=5, max_length=300)
    compliance_notes: str = Field(
        default="Optical Vision AI Green-Wave preemption completed offline.",
        min_length=5,
        max_length=300,
    )


class IncidentAuditLog(BaseModel):
    """Final municipal incident audit log returned by the SLM service and API."""

    log_id: str
    timestamp_iso: str
    event: str
    intersection_id: str
    roi_id: str
    vehicle_type: str
    time_saved_sec: float
    duration_sec: float | None = None
    status: str
    summary: str
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    recommended_action: str
    compliance_notes: str
    source: Literal["ollama", "template_fallback"]
    model: str
    generation_latency_ms: float
    fallback_reason: str | None = None


def _extract_json_dict(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw SLM text, stripping markdown code fences if present."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        parsed = json.loads(cleaned[start : end + 1])
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("SLM response did not contain a valid JSON object.")


class OllamaTelemetryLogger:
    """Generates validated municipal JSON incident audit logs via Ollama with fallback."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        log_file_path: Path | None = LOGS_DIR / "incident_audit_logs.jsonl",
        async_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config or OllamaConfig.from_app_config()
        self.log_file_path = log_file_path
        self._async_transport = async_transport
        self._logs: list[IncidentAuditLog] = self._load_existing_logs()

    def _load_existing_logs(self) -> list[IncidentAuditLog]:
        """Load previously persisted JSONL audit logs from disk if present."""
        if self.log_file_path is None or not self.log_file_path.exists():
            return []
        loaded: list[IncidentAuditLog] = []
        with self.log_file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    loaded.append(IncidentAuditLog.model_validate_json(stripped))
                except (ValueError, ValidationError):
                    continue
        return loaded

    def list_logs(self, limit: int = 50) -> list[IncidentAuditLog]:
        """Return the most recent audit logs (newest first)."""
        if limit <= 0:
            return []
        return list(reversed(self._logs[-limit:]))

    @staticmethod
    def _build_prompt(event: TelemetryEventInput) -> str:
        payload_json = json.dumps(event.model_dump(), indent=2)
        return (
            "You are a municipal traffic operations audit assistant. "
            "Given the following emergency signal preemption event JSON, produce ONLY a valid JSON object "
            "with exact keys: 'summary', 'severity', 'recommended_action', 'compliance_notes'.\n"
            "Constraints:\n"
            "- 'severity' must be one of: LOW, MEDIUM, HIGH, CRITICAL.\n"
            "- 'summary' must be 1-2 concise formal sentences mentioning intersection, vehicle type, and time saved.\n"
            "- 'recommended_action' must be a short operational follow-up recommendation.\n"
            "- 'compliance_notes' must be a short audit compliance note.\n\n"
            f"Event Telemetry:\n{payload_json}"
        )

    def _build_ollama_request(self, event: TelemetryEventInput) -> dict[str, Any]:
        return {
            "model": self.config.model,
            "prompt": self._build_prompt(event),
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 220,
            },
        }

    def _build_log_from_fields(
        self,
        event: TelemetryEventInput,
        fields: SLMGeneratedFields,
        source: Literal["ollama", "template_fallback"],
        latency_ms: float,
        fallback_reason: str | None = None,
    ) -> IncidentAuditLog:
        return IncidentAuditLog(
            log_id=f"GW-{uuid.uuid4().hex[:10].upper()}",
            timestamp_iso=datetime.now(timezone.utc).isoformat(),
            event=event.event,
            intersection_id=event.intersection_id,
            roi_id=event.roi_id,
            vehicle_type=event.vehicle_type,
            time_saved_sec=round(event.time_saved_sec, 2),
            duration_sec=round(event.duration_sec, 2) if event.duration_sec is not None else None,
            status=event.status,
            summary=fields.summary,
            severity=fields.severity,
            recommended_action=fields.recommended_action,
            compliance_notes=fields.compliance_notes,
            source=source,
            model=self.config.model if source == "ollama" else "deterministic-template-v1",
            generation_latency_ms=round(latency_ms, 2),
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def _build_fallback_fields(event: TelemetryEventInput) -> SLMGeneratedFields:
        normalized_type = event.vehicle_type.strip().lower().replace("_", " ")
        if "fire" in normalized_type:
            severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "CRITICAL"
        elif "ambulance" in normalized_type:
            severity = "HIGH"
        else:
            severity = "MEDIUM"

        duration_note = (
            f" over a {event.duration_sec:.1f}s priority hold"
            if event.duration_sec is not None
            else ""
        )
        summary = (
            f"{event.event}: {event.vehicle_type} granted priority clearance at "
            f"{event.intersection_id} ({event.roi_id}){duration_note}; "
            f"status={event.status}, estimated delay reduction {event.time_saved_sec:.1f}s."
        )
        recommended_action = (
            f"Verify normal signal cadence restoration on {event.intersection_id} "
            f"and archive corridor clearance telemetry."
        )
        compliance_notes = (
            "Generated offline via deterministic audit template fallback; "
            "zero external cloud dependencies."
        )
        return SLMGeneratedFields(
            summary=summary,
            severity=severity,
            recommended_action=recommended_action,
            compliance_notes=compliance_notes,
        )

    def _parse_slm_response(self, response_json: Mapping[str, Any]) -> SLMGeneratedFields:
        raw_text = response_json.get("response")
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Ollama response payload missing non-empty 'response' field.")
        extracted = _extract_json_dict(raw_text)
        if "severity" in extracted and isinstance(extracted["severity"], str):
            extracted["severity"] = extracted["severity"].strip().upper()
        return SLMGeneratedFields.model_validate(extracted)

    def _record_log(self, log: IncidentAuditLog) -> IncidentAuditLog:
        self._logs.append(log)
        if self.log_file_path is not None:
            self.log_file_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file_path.open("a", encoding="utf-8") as fh:
                fh.write(log.model_dump_json() + "\n")
        return log

    async def check_health(self) -> dict[str, Any]:
        """Probe local Ollama server reachability and model availability without raising."""
        timeout = min(2.0, self.config.timeout_sec)
        url = f"{self.config.base_url}/api/tags"
        try:
            async with httpx.AsyncClient(
                timeout=timeout,
                transport=self._async_transport,
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                data = resp.json()
                models = [
                    str(m.get("name", ""))
                    for m in data.get("models", [])
                    if isinstance(m, Mapping)
                ]
                model_ready = any(
                    m == self.config.model or m.startswith(f"{self.config.model}:")
                    for m in models
                )
                return {
                    "reachable": True,
                    "base_url": self.config.base_url,
                    "configured_model": self.config.model,
                    "model_available": model_ready,
                    "available_models": models,
                }
        except Exception as exc:
            detail = str(exc).strip()
            error_msg = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            return {
                "reachable": False,
                "base_url": self.config.base_url,
                "configured_model": self.config.model,
                "model_available": False,
                "error": error_msg,
            }

    async def generate_audit_log(
        self,
        payload: TelemetryEventInput | EmergencyEventRecord | Mapping[str, Any],
    ) -> IncidentAuditLog:
        """Generate a validated JSON audit log via Ollama, falling back deterministically if offline."""
        event = TelemetryEventInput.from_source(payload)
        url = f"{self.config.base_url}/api/generate"
        req_body = self._build_ollama_request(event)
        start = time.perf_counter()

        try:
            async with httpx.AsyncClient(
                timeout=self.config.timeout_sec,
                transport=self._async_transport,
            ) as client:
                resp = await client.post(url, json=req_body)
                resp.raise_for_status()
                fields = self._parse_slm_response(resp.json())
            latency_ms = (time.perf_counter() - start) * 1000.0
            log = self._build_log_from_fields(
                event=event,
                fields=fields,
                source="ollama",
                latency_ms=latency_ms,
            )
            return self._record_log(log)
        except (httpx.HTTPError, ValueError, json.JSONDecodeError, ValidationError) as exc:
            latency_ms = (time.perf_counter() - start) * 1000.0
            fallback_fields = self._build_fallback_fields(event)
            detail = str(exc).strip()
            reason = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
            log = self._build_log_from_fields(
                event=event,
                fields=fallback_fields,
                source="template_fallback",
                latency_ms=latency_ms,
                fallback_reason=reason,
            )
            return self._record_log(log)
