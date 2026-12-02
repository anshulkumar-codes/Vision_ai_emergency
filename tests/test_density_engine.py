"""Unit and integration tests for the Shapely ROI Density Engine."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from app.core.config import BASE_DIR
from app.density import (
    CongestionLevel,
    ROIDensityEngine,
    ROIZone,
    load_roi_zones_config,
)
from app.vision import Detection, ONNXVehicleDetector


def _make_det(
    class_name: str,
    bbox: tuple[int, int, int, int],
    class_id: int = 0,
    confidence: float = 0.9,
    is_emergency: bool = False,
) -> Detection:
    x1, y1, x2, y2 = bbox
    return Detection(
        class_id=class_id,
        class_name=class_name,
        confidence=confidence,
        bbox_xyxy=bbox,
        centroid=((x1 + x2) // 2, (y1 + y2) // 2),
        is_emergency=is_emergency,
    )


def _square_engine(membership_mode: str = "intersection") -> ROIDensityEngine:
    # 100x100 square ROI covering (100, 100) to (200, 200) -> area = 10,000 px^2
    zone = ROIZone(
        roi_id="test_lane",
        intersection_id="test_int",
        lane_name="Test Lane",
        points=((100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)),
        normalized=False,
    )
    return ROIDensityEngine(
        roi_zones=[zone],
        low_threshold=0.25,
        high_threshold=0.50,
        default_roi_id="test_lane",
        membership_mode=membership_mode,  # type: ignore[arg-type]
    )


def test_load_default_roi_zones_config() -> None:
    zones, low_max, medium_max = load_roi_zones_config()
    assert "8th_and_Main_ZoneA" in zones
    assert "8th_and_Main_ZoneB" in zones
    assert low_max == pytest.approx(0.25)
    assert medium_max == pytest.approx(0.50)

    zone_a = zones["8th_and_Main_ZoneA"]
    poly_640 = zone_a.to_pixel_polygon(640, 640)
    poly_1280 = zone_a.to_pixel_polygon(1280, 720)
    assert poly_640.area > 0
    assert poly_1280.area > poly_640.area


def test_invalid_roi_zone_validation() -> None:
    with pytest.raises(ValueError):
        ROIZone("bad", "int", "Bad", points=((0.0, 0.0), (1.0, 1.0)), normalized=True)

    with pytest.raises(ValueError):
        ROIZone(
            "oob",
            "int",
            "OutOfBounds",
            points=((0.0, 0.0), (1.5, 0.0), (1.0, 1.0)),
            normalized=True,
        )

    engine = _square_engine()
    with pytest.raises(KeyError):
        engine.get_zone("missing_zone")


def test_exact_shapely_intersection_density_math() -> None:
    engine = _square_engine()
    frame_shape = (400, 400, 3)

    # Box of 50x50 completely inside 100x100 ROI -> 2500 / 10000 = 0.25 (MEDIUM)
    det_inside = _make_det("car", (110, 110, 160, 160))
    res = engine.evaluate_lane([det_inside], frame_shape)

    assert res.roi_area_px == pytest.approx(10000.0)
    assert res.occupied_area_px == pytest.approx(2500.0)
    assert res.density_score == pytest.approx(0.25)
    assert res.density_percentage == pytest.approx(25.0)
    assert res.congestion_level == CongestionLevel.MEDIUM
    assert res.vehicle_count == 1
    assert res.emergency_detected is False
    assert res.vehicle_counts_by_class == {"car": 1}


def test_partial_overlap_and_outside_box_handling() -> None:
    engine = _square_engine()
    frame_shape = (400, 400, 3)

    # Box (50, 100, 150, 200): overlaps left half of ROI -> 50x100 = 5000 / 10000 = 0.50 (HIGH)
    partial_box = _make_det("truck", (50, 100, 150, 200), class_id=2)
    # Box completely outside ROI -> must contribute 0 area and not count
    outside_ambulance = _make_det("ambulance", (0, 0, 80, 80), class_id=3, is_emergency=True)

    res = engine.evaluate_lane([partial_box, outside_ambulance], frame_shape)
    assert res.occupied_area_px == pytest.approx(5000.0)
    assert res.density_score == pytest.approx(0.50)
    assert res.congestion_level == CongestionLevel.HIGH
    assert res.vehicle_count == 1
    assert res.emergency_detected is False


def test_centroid_membership_mode_filters_edge_overlap() -> None:
    engine = _square_engine(membership_mode="centroid")
    frame_shape = (400, 400, 3)

    # Box (50, 100, 140, 200): centroid is (95, 150) -> OUTSIDE ROI x>=100
    edge_overlap = _make_det("car", (50, 100, 140, 200))
    res = engine.evaluate_lane([edge_overlap], frame_shape)
    assert res.vehicle_count == 0
    assert res.density_score == pytest.approx(0.0)
    assert res.congestion_level == CongestionLevel.LOW


def test_clamps_overlapping_boxes_and_skips_degenerate_boxes() -> None:
    engine = _square_engine()
    frame_shape = (400, 400, 3)

    dets = [
        _make_det("bus", (100, 100, 200, 200), class_id=1),  # 100%
        _make_det("car", (100, 100, 200, 150), class_id=0),  # +50% -> raw 1.5
        _make_det("car", (120, 120, 120, 140), class_id=0),  # degenerate zero-width
    ]
    res = engine.evaluate_lane(dets, frame_shape)
    assert res.raw_density_score == pytest.approx(1.5)
    assert res.density_score == pytest.approx(1.0)
    assert res.density_percentage == pytest.approx(100.0)
    assert res.congestion_level == CongestionLevel.HIGH
    assert res.vehicle_count == 2


def test_emergency_vehicle_detection_inside_roi() -> None:
    engine = _square_engine()
    dets = [
        _make_det("car", (105, 105, 125, 125), class_id=0),
        _make_det("ambulance", (130, 130, 170, 170), class_id=3, is_emergency=True),
        _make_det("fire_truck", (175, 120, 195, 160), class_id=4, is_emergency=True),
    ]
    res = engine.evaluate_lane(dets, (400, 400, 3))
    assert res.emergency_detected is True
    assert res.emergency_count == 2
    assert res.emergency_vehicle_types == ("ambulance", "fire_truck")
    assert res.density_score == pytest.approx(0.28)
    assert res.congestion_level == CongestionLevel.MEDIUM


def test_congestion_level_thresholds() -> None:
    engine = _square_engine()
    assert engine.classify_congestion(0.0) == CongestionLevel.LOW
    assert engine.classify_congestion(0.249) == CongestionLevel.LOW
    assert engine.classify_congestion(0.25) == CongestionLevel.MEDIUM
    assert engine.classify_congestion(0.499) == CongestionLevel.MEDIUM
    assert engine.classify_congestion(0.50) == CongestionLevel.HIGH
    assert engine.classify_congestion(1.0) == CongestionLevel.HIGH


def test_evaluate_all_lanes_and_overlay_rendering() -> None:
    engine = ROIDensityEngine()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dets = [_make_det("ambulance", (200, 220, 440, 420), class_id=3, is_emergency=True)]

    results = engine.evaluate_all_lanes(dets, frame.shape, intersection_id="8th_and_Main")
    assert set(results.keys()) == {"8th_and_Main_ZoneA", "8th_and_Main_ZoneB"}
    assert results["8th_and_Main_ZoneA"].emergency_detected is True

    rendered = engine.draw_all_rois_overlay(frame, results)
    assert rendered.shape == frame.shape
    assert np.array_equal(frame, np.zeros((480, 640, 3), dtype=np.uint8))
    assert not np.array_equal(rendered, frame)

    with pytest.raises(ValueError):
        engine.draw_roi_overlay(np.array([], dtype=np.uint8), engine.get_zone())


def test_integration_onnx_detector_with_roi_density_engine() -> None:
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

    detector = ONNXVehicleDetector(providers=["CPUExecutionProvider"])
    engine = ROIDensityEngine()

    detections, _ = detector.detect_frame(frame)
    density = engine.evaluate_lane(detections, frame.shape, roi_id="8th_and_Main_ZoneA")

    assert density.vehicle_count >= 1
    assert density.emergency_detected is True
    assert "ambulance" in density.emergency_vehicle_types
    assert 0.0 < density.density_score <= 1.0
