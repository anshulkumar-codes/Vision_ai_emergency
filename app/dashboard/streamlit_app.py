"""Streamlit Traffic Operations Command Center for Vision AI Green-Wave Engine."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

# Ensure workspace root is importable when launched via `streamlit run app/dashboard/streamlit_app.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import streamlit as st

from app.core.config import DEFAULT_INTERSECTION_ID, DEFAULT_ROI_ID
from app.dashboard.backend_client import (
    DashboardBackend,
    EmbeddedDashboardBackend,
    FastAPIDashboardClient,
    default_backend_url,
)
from app.dashboard.helpers import (
    build_density_gauge,
    build_density_history_chart,
    build_vehicle_breakdown_chart,
    decode_b64_image_rgb,
    discover_test_images,
    extract_video_frames_jpeg,
    format_signal_banner,
)

CUSTOM_CSS = """
<style>
.gw-banner {
    padding: 1rem 1.25rem;
    border-radius: 0.65rem;
    margin-bottom: 1rem;
    border-left: 8px solid;
}
.gw-banner-emergency {
    background: linear-gradient(90deg, rgba(220,38,38,0.18), rgba(185,28,28,0.08));
    border-color: #dc2626;
}
.gw-banner-warning {
    background: linear-gradient(90deg, rgba(217,119,6,0.18), rgba(245,158,11,0.08));
    border-color: #d97706;
}
.gw-banner-normal {
    background: linear-gradient(90deg, rgba(22,163,74,0.14), rgba(16,185,129,0.06));
    border-color: #16a34a;
}
.gw-banner-title {
    font-size: 1.15rem;
    font-weight: 700;
    margin-bottom: 0.2rem;
}
.gw-banner-sub {
    font-size: 0.92rem;
    opacity: 0.9;
}
.signal-card {
    padding: 0.75rem 1rem;
    border-radius: 0.6rem;
    border: 1px solid rgba(148,163,184,0.35);
    margin-bottom: 0.6rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.lamp-pill {
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.85rem;
    color: #ffffff;
}
.lamp-GREEN { background-color: #16a34a; }
.lamp-YELLOW { background-color: #d97706; }
.lamp-RED { background-color: #dc2626; }
</style>
"""


@st.cache_resource(show_spinner="Initializing Embedded Vision AI Engine...")
def _get_embedded_backend() -> EmbeddedDashboardBackend:
    return EmbeddedDashboardBackend()


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "seq_idx": 0,
        "is_playing": False,
        "last_frame_result": None,
        "last_signal_status": None,
        "last_health": None,
        "last_health_key": None,
        "last_health_ts": 0.0,
        "density_history": [],
        "e2e_fps_last": 0.0,
        "uploaded_video_key": None,
        "video_frames": [],
        "video_frame_idx": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _resolve_backend(
    mode: str,
    api_url: str,
    force_refresh: bool = False,
) -> tuple[DashboardBackend, dict[str, Any]]:
    backend_key = f"{mode}|{api_url}"
    now = time.monotonic()

    if mode == "FastAPI Backend (HTTP)":
        backend: DashboardBackend = FastAPIDashboardClient(base_url=api_url)
    else:
        backend = _get_embedded_backend()

    should_probe = (
        force_refresh
        or st.session_state.last_health is None
        or st.session_state.last_health_key != backend_key
        or (not st.session_state.is_playing and (now - st.session_state.last_health_ts) > 30.0)
    )
    if should_probe:
        try:
            health = backend.health()
        except httpx.HTTPError as exc:
            st.sidebar.warning(
                f"FastAPI backend unreachable at {api_url} ({type(exc).__name__}). "
                "Start `uvicorn app.api.main:app` or switch to Embedded Standalone mode."
            )
            health = {"status": "offline", "error": str(exc), "ollama": {"reachable": False}}
        st.session_state.last_health = health
        st.session_state.last_health_key = backend_key
        st.session_state.last_health_ts = now

    return backend, dict(st.session_state.last_health)


def _record_frame_telemetry(frame_res: dict[str, Any], e2e_ms: float) -> None:
    st.session_state.last_frame_result = frame_res
    st.session_state.e2e_fps_last = round(1000.0 / e2e_ms, 1) if e2e_ms > 0 else 0.0

    lane_densities = frame_res.get("lane_densities") or {}
    pct_map = {
        lid: float(summary.get("density_percentage", 0.0))
        for lid, summary in lane_densities.items()
    }
    history: list[dict[str, Any]] = st.session_state.density_history
    history.append(
        {
            "frame_id": int(frame_res.get("frame_id", len(history) + 1)),
            "densities": pct_map,
        }
    )
    if len(history) > 60:
        st.session_state.density_history = history[-60:]


def _process_and_update(
    backend: DashboardBackend,
    image_bytes: bytes,
    filename: str,
    roi_id: str,
) -> None:
    t0 = time.perf_counter()
    frame_res = backend.process_frame(
        image_bytes=image_bytes,
        filename=filename,
        roi_id=roi_id,
        include_annotated=True,
    )
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    _record_frame_telemetry(frame_res, e2e_ms)
    st.session_state.last_signal_status = backend.signal_status(tick=False)


def _render_banner(signal_status: dict[str, Any]) -> None:
    banner = format_signal_banner(signal_status)
    level = banner["level"]
    st.markdown(
        f"""
        <div class="gw-banner gw-banner-{level}">
            <div class="gw-banner-title">{banner['title']}</div>
            <div class="gw-banner-sub">{banner['subtitle']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_signal_cards(signal_status: dict[str, Any]) -> None:
    lane_lights = signal_status.get("lane_lights") or {}
    lane_densities = signal_status.get("lane_densities") or {}
    active_lane = signal_status.get("active_lane_id")

    for lid, light in lane_lights.items():
        summary = lane_densities.get(lid) or {}
        lane_name = summary.get("lane_name", lid)
        pct = float(summary.get("density_percentage", 0.0))
        emerg_tag = " | EMERGENCY" if summary.get("emergency_detected") else ""
        active_tag = " (ACTIVE)" if lid == active_lane else ""
        st.markdown(
            f"""
            <div class="signal-card">
                <div>
                    <strong>{lane_name}</strong>{active_tag}<br>
                    <span style="font-size:0.84rem;color:#64748b;">
                        ID: {lid} | Density: {pct:.1f}%{emerg_tag}
                    </span>
                </div>
                <span class="lamp-pill lamp-{light}">{light}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    elapsed = float(signal_status.get("phase_elapsed_sec", 0.0))
    remaining = float(signal_status.get("phase_remaining_sec", 0.0))
    total = elapsed + remaining
    progress = min(1.0, elapsed / total) if total > 0 else 1.0
    st.progress(progress, text=f"Phase Timer: {elapsed:.1f}s elapsed / {remaining:.1f}s remaining")

    flag_cols = st.columns(3)
    flag_cols[0].caption(
        f"Density Ext: **{'YES' if signal_status.get('density_extension_applied') else 'NO'}**"
    )
    flag_cols[1].caption(
        f"Cooldown: **{'ACTIVE' if signal_status.get('cooldown_active') else 'READY'}**"
    )
    flag_cols[2].caption(
        f"Completed Waves: **{int(signal_status.get('completed_events_count', 0))}**"
    )


def _render_audit_logs(logs: list[dict[str, Any]], backend: DashboardBackend) -> None:
    st.subheader("AI Incident Audit Log Viewer (Local Ollama SLM + Fallback)")

    ctrl_cols = st.columns([1.4, 1.4, 1.2, 1.2])
    source_filter = ctrl_cols[0].selectbox(
        "Filter by Source",
        options=["All", "ollama", "template_fallback"],
        index=0,
    )
    severity_filter = ctrl_cols[1].selectbox(
        "Filter by Severity",
        options=["All", "CRITICAL", "HIGH", "MEDIUM", "LOW"],
        index=0,
    )
    if ctrl_cols[2].button("Simulate Audit Log", use_container_width=True):
        try:
            backend.generate_log(
                {
                    "event": "Emergency Green Wave Triggered",
                    "intersection_id": DEFAULT_INTERSECTION_ID,
                    "roi_id": DEFAULT_ROI_ID,
                    "vehicle_type": "Ambulance",
                    "time_saved_sec": 36.5,
                    "duration_sec": 11.2,
                    "status": "Cleared",
                }
            )
            st.toast("Generated new municipal audit log.")
            st.rerun()
        except Exception as exc:
            st.error(f"Failed to generate audit log: {exc}")

    filtered = [
        item
        for item in logs
        if (source_filter == "All" or item.get("source") == source_filter)
        and (severity_filter == "All" or item.get("severity") == severity_filter)
    ]

    if filtered:
        jsonl_export = "\n".join(json.dumps(item) for item in filtered)
        ctrl_cols[3].download_button(
            "Download JSONL",
            data=jsonl_export,
            file_name="incident_audit_logs.jsonl",
            mime="application/json",
            use_container_width=True,
        )
    else:
        ctrl_cols[3].caption("No matching logs")

    if not filtered:
        st.info(
            "No incident audit logs recorded yet. Trigger an emergency Green-Wave clearance "
            "or click **Simulate Audit Log** to inspect the structured SLM output."
        )
        return

    table_rows = [
        {
            "Log ID": row.get("log_id"),
            "Timestamp": str(row.get("timestamp_iso", ""))[:19],
            "Severity": row.get("severity"),
            "Vehicle": row.get("vehicle_type"),
            "ROI": row.get("roi_id"),
            "Saved (s)": row.get("time_saved_sec"),
            "Source": row.get("source"),
            "Model": row.get("model"),
            "Latency (ms)": row.get("generation_latency_ms"),
        }
        for row in filtered
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    for entry in filtered[:5]:
        title = (
            f"[{entry.get('severity')}] {entry.get('log_id')} — "
            f"{entry.get('vehicle_type')} @ {entry.get('roi_id')} "
            f"({entry.get('source')})"
        )
        with st.expander(title, expanded=(entry == filtered[0])):
            st.markdown(f"**Summary:** {entry.get('summary')}")
            st.markdown(f"**Recommended Action:** {entry.get('recommended_action')}")
            st.markdown(f"**Compliance Notes:** {entry.get('compliance_notes')}")
            if entry.get("fallback_reason"):
                st.caption(f"Fallback Reason: `{entry.get('fallback_reason')}`")


def main() -> None:
    st.set_page_config(
        page_title="Vision AI Green-Wave Command Center",
        page_icon="🚦",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    st.title("Vision AI Emergency Vehicle Green-Wave Command Center")
    st.caption(
        "Real-time YOLOv8 ONNX INT8 vehicle detection, Shapely ROI lane density, "
        "deterministic Green-Wave preemption, and local Ollama SLM incident audit logging."
    )

    with st.sidebar:
        st.header("System Controls")
        backend_mode = st.radio(
            "Runtime Mode",
            options=["Embedded Standalone Pipeline", "FastAPI Backend (HTTP)"],
            index=0,
            help="Use Embedded mode for single-process execution, or connect to a running FastAPI server.",
        )
        api_url = st.text_input("FastAPI Base URL", value=default_backend_url())

        backend, health = _resolve_backend(backend_mode, api_url)
        st.session_state.last_health = health
        backend_online = health.get("status") == "ok"

        if backend_online:
            st.success(f"Backend Ready: {health.get('detector_backend', 'onnx_runtime')}")
        else:
            st.error("Backend Offline")

        roi_options = health.get("roi_zones") or [DEFAULT_ROI_ID, "8th_and_Main_ZoneB"]
        selected_roi = st.selectbox("Primary Focus ROI Zone", options=roi_options, index=0)

        st.divider()
        st.header("Video & Frame Source")
        input_mode = st.selectbox(
            "Input Stream",
            options=[
                "Test Image Sequence",
                "Upload Traffic Video",
                "Upload Single Image",
                "Live Webcam Snapshot",
            ],
            index=0,
        )

        stride = st.slider("Video Frame Stride", min_value=1, max_value=10, value=3)
        interval_ms = st.slider("Playback Interval (ms)", min_value=100, max_value=2000, value=400, step=50)
        loop_playback = st.checkbox("Loop Playback", value=True)

        st.divider()
        st.header("Signal & Log Actions")
        if st.button("Advance Signal Tick", use_container_width=True, disabled=not backend_online):
            try:
                st.session_state.last_signal_status = backend.signal_status(tick=True)
                st.rerun()
            except Exception as exc:
                st.error(f"Tick failed: {exc}")

        if st.button("Refresh Health & Logs", use_container_width=True, disabled=not backend_online):
            try:
                _, health = _resolve_backend(backend_mode, api_url, force_refresh=True)
                st.session_state.last_signal_status = backend.signal_status(tick=False)
                st.rerun()
            except Exception as exc:
                st.error(f"Refresh failed: {exc}")

    # Load current signal status & audit logs
    signal_status: dict[str, Any] = st.session_state.last_signal_status or {}
    audit_logs: list[dict[str, Any]] = []
    if backend_online:
        try:
            if not signal_status:
                signal_status = backend.signal_status(tick=False)
                st.session_state.last_signal_status = signal_status
            audit_logs = backend.list_logs(limit=25)
        except Exception as exc:
            st.warning(f"Could not fetch live signal telemetry: {exc}")

    # Top Green-Wave Override Banner
    _render_banner(signal_status)

    # Top KPI Bar
    frame_res: dict[str, Any] | None = st.session_state.last_frame_result
    ollama_info = health.get("ollama") or {}
    ollama_label = (
        f"Online ({ollama_info.get('configured_model', 'qwen2.5:3b')})"
        if ollama_info.get("reachable")
        else "Offline (Fallback)"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    frames_processed = (
        int(frame_res["frame_id"])
        if frame_res and "frame_id" in frame_res
        else int(health.get("frames_processed", 0))
    )
    k1.metric("Inference Latency", f"{frame_res['inference_time_ms']:.1f} ms" if frame_res else "—")
    k2.metric("End-to-End FPS", f"{st.session_state.e2e_fps_last:.1f}" if frame_res else "—")
    k3.metric("Frames Processed", frames_processed)
    k4.metric("Vehicles in Focus ROI", int(frame_res["vehicle_count"]) if frame_res else 0)
    k5.metric("Signal State", str(signal_status.get("signal_state", "BASE_GREEN")))
    k6.metric("Ollama SLM", ollama_label)

    # Input source controls and frame acquisition
    pending_frame: tuple[bytes, str] | None = None

    if input_mode == "Test Image Sequence":
        test_images = discover_test_images(limit=40)
        if not test_images:
            st.warning("No test images found under `data/processed/images/test/`.")
        else:
            p_cols = st.columns([1, 1, 1, 3])
            if p_cols[0].button("▶ Play" if not st.session_state.is_playing else "⏸ Pause", use_container_width=True):
                st.session_state.is_playing = not st.session_state.is_playing
                st.rerun()
            if p_cols[1].button("⏭ Step Frame", use_container_width=True):
                st.session_state.is_playing = False
                idx = st.session_state.seq_idx % len(test_images)
                chosen = test_images[idx]
                pending_frame = (chosen.read_bytes(), chosen.name)
                st.session_state.seq_idx = (idx + 1) % len(test_images)
            if p_cols[2].button("↺ Reset", use_container_width=True):
                st.session_state.is_playing = False
                st.session_state.seq_idx = 0
                st.session_state.density_history = []
                st.session_state.last_frame_result = None
                st.rerun()

            idx_display = st.session_state.seq_idx % len(test_images)
            p_cols[3].caption(
                f"Sequence index: **{idx_display + 1} / {len(test_images)}** — "
                f"`{test_images[idx_display].name}`"
            )

            if st.session_state.is_playing:
                idx = st.session_state.seq_idx
                if idx >= len(test_images):
                    if loop_playback:
                        idx = 0
                    else:
                        st.session_state.is_playing = False
                if st.session_state.is_playing and idx < len(test_images):
                    chosen = test_images[idx]
                    pending_frame = (chosen.read_bytes(), chosen.name)
                    st.session_state.seq_idx = idx + 1

    elif input_mode == "Upload Traffic Video":
        uploaded_vid = st.file_uploader(
            "Upload traffic intersection video",
            type=["mp4", "avi", "mov", "mkv"],
        )
        if uploaded_vid is not None:
            vid_key = f"{uploaded_vid.name}:{uploaded_vid.size}:{stride}"
            if st.session_state.uploaded_video_key != vid_key:
                suffix = Path(uploaded_vid.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_vid.getvalue())
                    tmp_path = Path(tmp.name)
                try:
                    with st.spinner("Extracting sampled video frames..."):
                        st.session_state.video_frames = extract_video_frames_jpeg(
                            tmp_path, stride=stride, max_frames=180
                        )
                        st.session_state.uploaded_video_key = vid_key
                        st.session_state.video_frame_idx = 0
                finally:
                    tmp_path.unlink(missing_ok=True)

            vframes: list[bytes] = st.session_state.video_frames
            if not vframes:
                st.error("Could not decode any frames from the uploaded video.")
            else:
                v_cols = st.columns([1, 1, 1, 3])
                if v_cols[0].button("▶ Play" if not st.session_state.is_playing else "⏸ Pause", key="vid_play", use_container_width=True):
                    st.session_state.is_playing = not st.session_state.is_playing
                    st.rerun()
                if v_cols[1].button("⏭ Step Frame", key="vid_step", use_container_width=True):
                    st.session_state.is_playing = False
                    vidx = st.session_state.video_frame_idx % len(vframes)
                    pending_frame = (vframes[vidx], f"{uploaded_vid.name}_frame_{vidx}.jpg")
                    st.session_state.video_frame_idx = (vidx + 1) % len(vframes)
                if v_cols[2].button("↺ Reset", key="vid_reset", use_container_width=True):
                    st.session_state.is_playing = False
                    st.session_state.video_frame_idx = 0
                    st.rerun()

                v_cols[3].caption(
                    f"Extracted frames: **{len(vframes)}** | Current: "
                    f"**{(st.session_state.video_frame_idx % len(vframes)) + 1}**"
                )
                if st.session_state.is_playing:
                    vidx = st.session_state.video_frame_idx
                    if vidx >= len(vframes):
                        if loop_playback:
                            vidx = 0
                        else:
                            st.session_state.is_playing = False
                    if st.session_state.is_playing and vidx < len(vframes):
                        pending_frame = (vframes[vidx], f"{uploaded_vid.name}_frame_{vidx}.jpg")
                        st.session_state.video_frame_idx = vidx + 1

    elif input_mode == "Upload Single Image":
        uploaded_img = st.file_uploader(
            "Upload intersection image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )
        if uploaded_img is not None and st.button("Analyze Uploaded Frame", type="primary"):
            pending_frame = (uploaded_img.getvalue(), uploaded_img.name)

    elif input_mode == "Live Webcam Snapshot":
        cam_img = st.camera_input("Capture frame from traffic camera / webcam")
        if cam_img is not None:
            pending_frame = (cam_img.getvalue(), "webcam_snapshot.jpg")

    if pending_frame is not None and backend_online:
        try:
            _process_and_update(
                backend=backend,
                image_bytes=pending_frame[0],
                filename=pending_frame[1],
                roi_id=selected_roi,
            )
            frame_res = st.session_state.last_frame_result
            signal_status = st.session_state.last_signal_status or signal_status
            audit_logs = backend.list_logs(limit=25)
        except Exception as exc:
            st.error(f"Frame processing error: {exc}")
            st.session_state.is_playing = False

    # Main Split: Annotated Video Feed + Signal Controller & Gauges
    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        st.subheader("Live ROI Polygon & Bounding-Box Detection Feed")
        if frame_res and frame_res.get("annotated_image_b64"):
            rgb_img = decode_b64_image_rgb(frame_res["annotated_image_b64"])
            st.image(
                rgb_img,
                caption=(
                    f"Frame #{frame_res['frame_id']} | ROI: {frame_res['roi_id']} | "
                    f"Inference: {frame_res['inference_time_ms']:.1f} ms | "
                    f"Detections: {len(frame_res.get('detections', []))}"
                ),
                use_container_width=True,
            )
            if frame_res.get("generated_audit_log"):
                gen = frame_res["generated_audit_log"]
                st.success(
                    f"Emergency Preemption Cleared — Audit Log `{gen['log_id']}` "
                    f"({gen['source']}): {gen['summary']}"
                )
        else:
            st.info(
                "Click **Step Frame** or **▶ Play** above to stream frames through "
                "YOLOv8 ONNX INT8 + Shapely ROI Density + Green-Wave Controller."
            )

    with right_col:
        st.subheader("Traffic Signal Controller")
        _render_signal_cards(signal_status)

        st.subheader("Live Lane Density Gauges")
        lane_densities = (
            (frame_res or {}).get("lane_densities")
            or signal_status.get("lane_densities")
            or {}
        )
        if lane_densities:
            gauge_cols = st.columns(len(lane_densities))
            for col, (_, summary) in zip(gauge_cols, lane_densities.items()):
                with col:
                    st.plotly_chart(
                        build_density_gauge(summary),
                        use_container_width=True,
                        key=f"gauge_{summary.get('roi_id')}",
                    )
        else:
            st.info("Process at least one frame to populate live ROI density gauges.")

    # Analytics Row
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.plotly_chart(
            build_density_history_chart(st.session_state.density_history),
            use_container_width=True,
            key="density_history_chart",
        )
    with chart_right:
        lane_densities_chart = (frame_res or {}).get("lane_densities") or {}
        st.plotly_chart(
            build_vehicle_breakdown_chart(lane_densities_chart),
            use_container_width=True,
            key="vehicle_breakdown_chart",
        )

    # AI Incident Audit Log Viewer
    _render_audit_logs(audit_logs, backend)

    # Trigger next playback frame if active
    if st.session_state.is_playing and backend_online:
        time.sleep(interval_ms / 1000.0)
        st.rerun()


if __name__ == "__main__":
    main()
