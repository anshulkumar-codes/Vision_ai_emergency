"""Visualization, media source, and telemetry formatting helpers for the dashboard."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import plotly.graph_objects as go

from app.core.config import DATA_DIR, VEHICLE_CLASSES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def discover_test_images(
    test_dir: Path | None = None,
    limit: int = 40,
) -> list[Path]:
    """Return a balanced list of test images prioritizing a mix of emergency and normal traffic."""
    directory = test_dir or (DATA_DIR / "processed" / "images" / "test")
    if not directory.exists():
        return []

    all_images = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if limit <= 0 or len(all_images) <= limit:
        return all_images

    emergency = [p for p in all_images if p.name.startswith("emergency_")]
    traffic = [p for p in all_images if not p.name.startswith("emergency_")]

    if emergency and traffic:
        # Interleave traffic and emergency frames so demos show normal cycles + Green-Wave overrides.
        selected: list[Path] = []
        half = max(1, limit // 2)
        e_step = max(1, len(emergency) // half)
        t_step = max(1, len(traffic) // half)
        e_slice = emergency[::e_step][:half]
        t_slice = traffic[::t_step][: limit - len(e_slice)]
        for i in range(max(len(e_slice), len(t_slice))):
            if i < len(t_slice):
                selected.append(t_slice[i])
            if i < len(e_slice):
                selected.append(e_slice[i])
        return selected[:limit]

    step = len(all_images) / limit
    return [all_images[int(i * step)] for i in range(limit)]


def encode_frame_jpeg(frame_bgr: np.ndarray, quality: int = 88) -> bytes:
    """Encode an OpenCV BGR image as JPEG bytes."""
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Cannot encode an empty frame.")
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG.")
    return encoded.tobytes()


def decode_b64_image_rgb(b64_str: str) -> np.ndarray:
    """Decode a base64-encoded image string into an RGB numpy array for Streamlit."""
    raw = base64.b64decode(b64_str)
    buf = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Decoded image buffer is empty or invalid.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def extract_video_frames_jpeg(
    video_path: str | Path,
    stride: int = 2,
    max_frames: int = 180,
) -> list[bytes]:
    """Read sampled frames from a video file and return JPEG byte buffers."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Video file not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {src}")

    stride = max(1, int(stride))
    frames_jpg: list[bytes] = []
    frame_idx = 0
    try:
        while len(frames_jpg) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % stride == 0:
                frames_jpg.append(encode_frame_jpeg(frame))
            frame_idx += 1
    finally:
        cap.release()
    return frames_jpg


def format_signal_banner(signal_status: Mapping[str, Any]) -> dict[str, str]:
    """Compute banner severity, headline, and subtitle from signal controller status."""
    state = str(signal_status.get("signal_state", "BASE_GREEN"))
    active_lane = str(signal_status.get("active_lane_id", "N/A"))
    target_lane = str(signal_status.get("target_lane_id", active_lane))
    vehicle_type = signal_status.get("emergency_vehicle_type") or "Emergency Vehicle"
    remaining = float(signal_status.get("phase_remaining_sec", 0.0))

    if state == "GREEN_WAVE_OVERRIDE" or signal_status.get("emergency_active"):
        return {
            "level": "emergency",
            "title": f"GREEN-WAVE PREEMPTION ACTIVE — {vehicle_type.upper()} PRIORITY",
            "subtitle": (
                f"Corridor {active_lane} locked GREEN; opposing approaches held RED for safe clearance."
            ),
        }

    if signal_status.get("emergency_pending"):
        return {
            "level": "emergency",
            "title": f"EMERGENCY PREEMPTION IN PROGRESS — CLEARING FOR {vehicle_type.upper()}",
            "subtitle": (
                f"Safety transition ({state}) to grant GREEN to {target_lane} ({remaining:.1f}s remaining)."
            ),
        }

    if state == "DENSITY_EXTENSION":
        return {
            "level": "warning",
            "title": f"ADAPTIVE DENSITY EXTENSION — {active_lane}",
            "subtitle": f"High queue density detected; green phase extended ({remaining:.1f}s remaining).",
        }

    if state in ("YELLOW_TRANSITION", "ALL_RED_CLEARANCE"):
        return {
            "level": "warning",
            "title": f"SIGNAL PHASE TRANSITION — {state.replace('_', ' ')}",
            "subtitle": f"Switching active corridor from {active_lane} to {target_lane} ({remaining:.1f}s).",
        }

    return {
        "level": "normal",
        "title": f"NORMAL ADAPTIVE CYCLE — {active_lane} GREEN",
        "subtitle": f"Standard traffic cadence active ({remaining:.1f}s remaining in base phase).",
    }


def build_density_gauge(
    lane_summary: Mapping[str, Any],
    low_max_pct: float = 25.0,
    medium_max_pct: float = 50.0,
) -> go.Figure:
    """Create a Plotly indicator gauge for a single lane's ROI density percentage."""
    pct = float(lane_summary.get("density_percentage", 0.0))
    lane_name = str(lane_summary.get("lane_name") or lane_summary.get("roi_id", "Lane"))
    congestion = str(lane_summary.get("congestion_level", "LOW"))
    vehicle_count = int(lane_summary.get("vehicle_count", 0))
    emergency = bool(lane_summary.get("emergency_detected", False))

    bar_color = "#dc2626" if emergency or pct >= medium_max_pct else (
        "#d97706" if pct >= low_max_pct else "#16a34a"
    )

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(pct, 1),
            number={"suffix": "%", "font": {"size": 28}},
            title={
                "text": f"{lane_name}<br><span style='font-size:0.75em;color:#64748b'>"
                f"{congestion} | {vehicle_count} vehicle(s)</span>",
                "font": {"size": 14},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, low_max_pct], "color": "rgba(22, 163, 74, 0.15)"},
                    {"range": [low_max_pct, medium_max_pct], "color": "rgba(217, 119, 6, 0.18)"},
                    {"range": [medium_max_pct, 100], "color": "rgba(220, 38, 38, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#b91c1c", "width": 3},
                    "thickness": 0.75,
                    "value": medium_max_pct,
                },
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=18, r=18, t=54, b=12))
    return fig


def build_density_history_chart(history: Sequence[Mapping[str, Any]]) -> go.Figure:
    """Build a multi-lane ROI density percentage trend line chart over processed frames."""
    fig = go.Figure()
    if history:
        lane_ids: list[str] = []
        for entry in history:
            for lid in (entry.get("densities") or {}).keys():
                if lid not in lane_ids:
                    lane_ids.append(lid)

        x_vals = [int(entry.get("frame_id", idx + 1)) for idx, entry in enumerate(history)]
        palette = ["#2563eb", "#059669", "#d97706", "#7c3aed"]
        for idx, lid in enumerate(lane_ids):
            y_vals = [float((entry.get("densities") or {}).get(lid, 0.0)) for entry in history]
            fig.add_trace(
                go.Scatter(
                    x=x_vals,
                    y=y_vals,
                    mode="lines+markers",
                    name=lid,
                    line={"width": 2.5, "color": palette[idx % len(palette)]},
                    marker={"size": 5},
                )
            )

    fig.add_hline(
        y=50.0,
        line_dash="dash",
        line_color="#dc2626",
        annotation_text="Extension Threshold (50%)",
        annotation_position="top left",
    )
    fig.update_layout(
        title="ROI Lane Density Trend",
        xaxis_title="Processed Frame #",
        yaxis_title="Density (%)",
        yaxis_range=[0, 105],
        height=290,
        margin=dict(l=40, r=20, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_vehicle_breakdown_chart(lane_densities: Mapping[str, Mapping[str, Any]]) -> go.Figure:
    """Build a grouped bar chart showing vehicle counts per class for each ROI lane."""
    fig = go.Figure()
    lane_ids = list(lane_densities.keys())
    colors = {
        "car": "#3b82f6",
        "bus": "#8b5cf6",
        "truck": "#f59e0b",
        "ambulance": "#ef4444",
        "fire_truck": "#b91c1c",
    }

    if lane_ids:
        for cls_name in VEHICLE_CLASSES:
            counts = [
                int((lane_densities[lid].get("vehicle_counts_by_class") or {}).get(cls_name, 0))
                for lid in lane_ids
            ]
            fig.add_trace(
                go.Bar(
                    name=cls_name.replace("_", " ").title(),
                    x=lane_ids,
                    y=counts,
                    marker_color=colors.get(cls_name, "#64748b"),
                )
            )

    fig.update_layout(
        title="Detected Vehicles by Class & Lane",
        barmode="group",
        xaxis_title="ROI Lane",
        yaxis_title="Count",
        yaxis_dtick=1,
        height=290,
        margin=dict(l=40, r=20, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
