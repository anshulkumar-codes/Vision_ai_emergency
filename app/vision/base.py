"""Shared detection data structures and annotation/video utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from app.core.config import (
    BASE_DIR,
    DEFAULT_INPUT_SIZE,
    EMERGENCY_CLASSES,
    VEHICLE_CLASSES,
    load_app_config,
)


@dataclass(frozen=True, slots=True)
class Detection:
    """Single detected vehicle bounding box and metadata."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]
    centroid: tuple[int, int]
    is_emergency: bool


class BaseVehicleDetector(ABC):
    """Common configuration, drawing, and video processing interface for vehicle detectors."""

    device: str
    weights_path: Path
    conf_threshold: float
    iou_threshold: float
    input_size: int
    allowed_classes: set[str] | None
    emergency_classes: set[str]
    class_names: dict[int, str]

    def _init_common_config(
        self,
        weights_path: str | Path | None,
        default_config_key: str,
        default_fallback_weights: str,
        conf_threshold: float | None,
        iou_threshold: float | None,
        input_size: int | None,
        allowed_classes: Iterable[str] | None,
    ) -> None:
        cfg = load_app_config()
        vision_cfg = cfg.get("vision", {})

        raw_weights = weights_path or vision_cfg.get(default_config_key, default_fallback_weights)
        resolved_weights = Path(raw_weights)
        if not resolved_weights.is_absolute():
            resolved_weights = BASE_DIR / resolved_weights

        self.weights_path = resolved_weights
        self.conf_threshold = (
            float(conf_threshold)
            if conf_threshold is not None
            else float(vision_cfg.get("confidence_threshold", 0.35))
        )
        self.iou_threshold = (
            float(iou_threshold)
            if iou_threshold is not None
            else float(vision_cfg.get("iou_threshold", 0.45))
        )
        self.input_size = (
            int(input_size)
            if input_size is not None
            else int(vision_cfg.get("input_size", DEFAULT_INPUT_SIZE))
        )
        self.allowed_classes = set(allowed_classes) if allowed_classes is not None else None
        self.emergency_classes = set(vision_cfg.get("emergency_classes", EMERGENCY_CLASSES))

    @abstractmethod
    def detect_frame(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """Run object detection on a single BGR frame and return (detections, latency_ms)."""

    @staticmethod
    def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """Return a copy of the frame with bounding boxes and labels drawn."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            color = (0, 0, 255) if det.is_emergency else (0, 200, 0)
            label = f"{det.class_name} {det.confidence:.2f}"
            if det.is_emergency:
                label = f"[PRIORITY] {label}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.circle(annotated, det.centroid, 4, color, -1)
            text_y = max(y1 - 8, 18)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )
        return annotated

    def process_video(
        self,
        video_path: str | Path,
        output_path: str | Path | None = None,
        max_frames: int | None = None,
    ) -> dict[str, float | int]:
        """Run frame-by-frame inference on a video and return summary statistics."""
        src = Path(video_path)
        if not src.exists():
            raise FileNotFoundError(f"Video file not found: {src}")

        cap = cv2.VideoCapture(str(src))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video stream: {src}")

        writer: cv2.VideoWriter | None = None
        if output_path is not None:
            out_file = Path(output_path)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_file), fourcc, fps, (width, height))

        frame_count = 0
        total_detections = 0
        emergency_frames = 0
        total_latency_ms = 0.0

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if max_frames is not None and frame_count >= max_frames:
                    break

                detections, latency_ms = self.detect_frame(frame)
                frame_count += 1
                total_detections += len(detections)
                total_latency_ms += latency_ms
                if any(det.is_emergency for det in detections):
                    emergency_frames += 1

                if writer is not None:
                    annotated = self.draw_detections(frame, detections)
                    fps_est = 1000.0 / latency_ms if latency_ms > 0 else 0.0
                    cv2.putText(
                        annotated,
                        f"Device: {self.device} | Latency: {latency_ms:.1f} ms ({fps_est:.1f} FPS)",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    writer.write(annotated)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        avg_latency = total_latency_ms / frame_count if frame_count else 0.0
        avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
        return {
            "frames_processed": frame_count,
            "total_detections": total_detections,
            "emergency_frames": emergency_frames,
            "avg_latency_ms": round(avg_latency, 2),
            "avg_fps": round(avg_fps, 2),
        }
