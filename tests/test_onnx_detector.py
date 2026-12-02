"""Unit tests for the ONNX Runtime ONNXVehicleDetector module."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.core.config import BASE_DIR, VEHICLE_CLASSES
from app.vision import Detection, ONNXVehicleDetector, VehicleDetector


@pytest.fixture(scope="module")
def int8_detector() -> ONNXVehicleDetector:
    """Load the default INT8 ONNX model once on CPU for module tests."""
    return ONNXVehicleDetector(providers=["CPUExecutionProvider"])


def test_missing_onnx_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        ONNXVehicleDetector(weights_path="models/does_not_exist.onnx")


def test_empty_frame_raises_value_error(int8_detector: ONNXVehicleDetector) -> None:
    empty = np.array([], dtype=np.uint8)
    with pytest.raises(ValueError):
        int8_detector.detect_frame(empty)


def test_default_config_loads_best_int8_and_classes(int8_detector: ONNXVehicleDetector) -> None:
    assert int8_detector.weights_path.name == "best_int8.onnx"
    assert int8_detector.device == "cpu"
    assert set(int8_detector.class_names.values()) == set(VEHICLE_CLASSES)


def test_detect_frame_returns_list_and_latency(int8_detector: ONNXVehicleDetector) -> None:
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    detections, latency_ms = int8_detector.detect_frame(frame)
    assert isinstance(detections, list)
    assert isinstance(latency_ms, float)
    assert latency_ms >= 0.0


def test_int8_parity_with_pytorch_on_sample_ambulance(int8_detector: ONNXVehicleDetector) -> None:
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

    frame = cv2.imread(str(sample_img))
    assert frame is not None

    pt_det = VehicleDetector(weights_path="models/best.pt", device="cpu")
    pt_results, _ = pt_det.detect_frame(frame)
    ox_results, _ = int8_detector.detect_frame(frame)

    assert len(pt_results) >= 1
    assert len(ox_results) >= 1
    assert any(d.class_name == "ambulance" and d.is_emergency for d in pt_results)
    assert any(d.class_name == "ambulance" and d.is_emergency for d in ox_results)


def test_draw_detections_preserves_input_frame() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    detections = [
        Detection(
            class_id=4,
            class_name="fire_truck",
            confidence=0.90,
            bbox_xyxy=(40, 40, 220, 180),
            centroid=(130, 110),
            is_emergency=True,
        )
    ]
    annotated = ONNXVehicleDetector.draw_detections(frame, detections)
    assert annotated.shape == frame.shape
    assert np.array_equal(frame, np.zeros((240, 320, 3), dtype=np.uint8))
    assert not np.array_equal(annotated, frame)


def test_process_video_synthetic_mp4(tmp_path: Path, int8_detector: ONNXVehicleDetector) -> None:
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

    stats = int8_detector.process_video(video_in, output_path=video_out, max_frames=3)
    assert stats["frames_processed"] == 3
    assert stats["avg_latency_ms"] >= 0.0
    assert stats["avg_fps"] >= 0.0
    assert video_out.exists() and video_out.stat().st_size > 0
