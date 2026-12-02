"""Unit tests for the PyTorch YOLO VehicleDetector module."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.vision.detector import Detection, VehicleDetector


@pytest.fixture(scope="module")
def cpu_detector() -> VehicleDetector:
    """Load the pretrained yolo11n model once on CPU for module tests."""
    return VehicleDetector(weights_path="models/yolo11n.pt", device="cpu")


def test_missing_weights_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        VehicleDetector(weights_path="models/does_not_exist.pt", device="cpu")


def test_empty_frame_raises_value_error(cpu_detector: VehicleDetector) -> None:
    empty = np.array([], dtype=np.uint8)
    with pytest.raises(ValueError):
        cpu_detector.detect_frame(empty)


def test_pretrained_coco_classes_check(cpu_detector: VehicleDetector) -> None:
    names = set(cpu_detector.class_names.values())
    assert {"car", "bus", "truck"}.issubset(names)
    assert "ambulance" not in names
    assert "fire_truck" not in names


def test_detect_frame_returns_list_and_latency(cpu_detector: VehicleDetector) -> None:
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    detections, latency_ms = cpu_detector.detect_frame(frame)
    assert isinstance(detections, list)
    assert isinstance(latency_ms, float)
    assert latency_ms >= 0.0


def test_draw_detections_preserves_input_frame() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        Detection(
            class_id=0,
            class_name="car",
            confidence=0.91,
            bbox_xyxy=(20, 30, 120, 110),
            centroid=(70, 70),
            is_emergency=False,
        ),
        Detection(
            class_id=3,
            class_name="ambulance",
            confidence=0.88,
            bbox_xyxy=(140, 40, 280, 180),
            centroid=(210, 110),
            is_emergency=True,
        ),
    ]

    annotated = VehicleDetector.draw_detections(frame, detections)
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros((240, 320, 3), dtype=np.uint8))
    assert not np.array_equal(annotated, frame)


def test_process_video_missing_file_raises(cpu_detector: VehicleDetector) -> None:
    with pytest.raises(FileNotFoundError):
        cpu_detector.process_video("data/missing_sample.mp4")


def test_process_video_synthetic_mp4(tmp_path: Path, cpu_detector: VehicleDetector) -> None:
    video_in = tmp_path / "sample.mp4"
    video_out = tmp_path / "annotated.mp4"

    writer = cv2.VideoWriter(
        str(video_in),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    stats = cpu_detector.process_video(video_in, output_path=video_out, max_frames=3)
    assert stats["frames_processed"] == 3
    assert stats["avg_latency_ms"] >= 0.0
    assert stats["avg_fps"] >= 0.0
    assert video_out.exists() and video_out.stat().st_size > 0
