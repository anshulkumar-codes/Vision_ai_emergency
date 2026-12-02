"""Streamlit and Plotly operational dashboard."""

from app.dashboard.backend_client import (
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
    encode_frame_jpeg,
    extract_video_frames_jpeg,
    format_signal_banner,
)

__all__ = [
    "EmbeddedDashboardBackend",
    "FastAPIDashboardClient",
    "build_density_gauge",
    "build_density_history_chart",
    "build_vehicle_breakdown_chart",
    "decode_b64_image_rgb",
    "default_backend_url",
    "discover_test_images",
    "encode_frame_jpeg",
    "extract_video_frames_jpeg",
    "format_signal_banner",
]
