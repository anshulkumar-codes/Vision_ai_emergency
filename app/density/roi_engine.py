"""ROI polygon configuration, Shapely area density math, and overlay helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np
from shapely.geometry import Point, Polygon, box as shapely_box

from app.core.config import DEFAULT_ROI_ID, ROI_ZONES_CONFIG_PATH, load_app_config
from app.vision.base import Detection


class CongestionLevel(str, Enum):
    """Categorical lane congestion level derived from density fill score."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass(frozen=True, slots=True)
class ROIZone:
    """Lane Region-of-Interest polygon specification."""

    roi_id: str
    intersection_id: str
    lane_name: str
    points: tuple[tuple[float, float], ...]
    normalized: bool = False

    def __post_init__(self) -> None:
        if len(self.points) < 3:
            raise ValueError(f"ROIZone '{self.roi_id}' must have at least 3 vertices.")
        if self.normalized:
            for x, y in self.points:
                if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                    raise ValueError(
                        f"Normalized ROI '{self.roi_id}' point ({x}, {y}) must be within [0.0, 1.0]."
                    )

    def to_pixel_points(self, frame_width: int, frame_height: int) -> np.ndarray:
        """Return polygon vertices in integer pixel coordinates of shape (N, 2)."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(f"Invalid frame dimensions: {frame_width}x{frame_height}")

        if self.normalized:
            pts = [(x * frame_width, y * frame_height) for x, y in self.points]
        else:
            pts = [(float(x), float(y)) for x, y in self.points]
        return np.asarray(np.round(pts), dtype=np.int32)

    def to_pixel_polygon(self, frame_width: int, frame_height: int) -> Polygon:
        """Build and validate a Shapely Polygon scaled to (frame_width, frame_height)."""
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError(f"Invalid frame dimensions: {frame_width}x{frame_height}")

        if self.normalized:
            coords = [(float(x) * frame_width, float(y) * frame_height) for x, y in self.points]
        else:
            coords = [(float(x), float(y)) for x, y in self.points]

        polygon = Polygon(coords)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_valid or polygon.area <= 0.0:
            raise ValueError(f"ROIZone '{self.roi_id}' produced an invalid or zero-area polygon.")
        return polygon


@dataclass(frozen=True, slots=True)
class LaneDensityResult:
    """Density, congestion, and emergency status computed for one ROI lane."""

    roi_id: str
    intersection_id: str
    lane_name: str
    density_score: float
    raw_density_score: float
    density_percentage: float
    congestion_level: CongestionLevel
    vehicle_count: int
    emergency_count: int
    emergency_detected: bool
    emergency_vehicle_types: tuple[str, ...]
    roi_area_px: float
    occupied_area_px: float
    detections_in_roi: tuple[Detection, ...]
    vehicle_counts_by_class: dict[str, int]


def load_roi_zones_config(
    config_path: Path = ROI_ZONES_CONFIG_PATH,
) -> tuple[dict[str, ROIZone], float, float]:
    """Load ROI zone definitions and congestion thresholds from YAML."""
    import yaml

    if not config_path.exists():
        raise FileNotFoundError(f"ROI zones config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    thresholds = raw.get("density_thresholds", {})
    low_max = float(thresholds.get("low_max", 0.25))
    medium_max = float(thresholds.get("medium_max", 0.50))

    zones: dict[str, ROIZone] = {}
    for roi_id, entry in (raw.get("roi_zones") or {}).items():
        points = tuple((float(pt[0]), float(pt[1])) for pt in entry["points"])
        zones[str(roi_id)] = ROIZone(
            roi_id=str(roi_id),
            intersection_id=str(entry.get("intersection_id", "8th_and_Main")),
            lane_name=str(entry.get("lane_name", roi_id)),
            points=points,
            normalized=bool(entry.get("normalized", False)),
        )

    if not zones:
        raise ValueError(f"No ROI zones defined in {config_path}")

    return zones, low_max, medium_max


class ROIDensityEngine:
    """Calculates lane queue density and emergency presence using Shapely geometry."""

    def __init__(
        self,
        roi_zones: dict[str, ROIZone] | Sequence[ROIZone] | None = None,
        roi_config_path: str | Path | None = None,
        low_threshold: float | None = None,
        high_threshold: float | None = None,
        default_roi_id: str | None = None,
        membership_mode: Literal["intersection", "centroid"] = "intersection",
    ) -> None:
        if membership_mode not in ("intersection", "centroid"):
            raise ValueError(f"Unsupported membership_mode: {membership_mode!r}")

        app_cfg = load_app_config()
        project_cfg = app_cfg.get("project", {})
        signal_cfg = app_cfg.get("signal_controller", {})

        self.default_roi_id = default_roi_id or str(project_cfg.get("default_roi_id", DEFAULT_ROI_ID))
        self.membership_mode = membership_mode

        cfg_low = 0.25
        cfg_high = float(signal_cfg.get("density_extension_threshold", 0.50))

        if roi_zones is not None:
            if isinstance(roi_zones, dict):
                self._zones = dict(roi_zones)
            else:
                self._zones = {z.roi_id: z for z in roi_zones}
        else:
            cfg_path = Path(roi_config_path) if roi_config_path is not None else ROI_ZONES_CONFIG_PATH
            self._zones, cfg_low, cfg_medium = load_roi_zones_config(cfg_path)
            if high_threshold is None:
                cfg_high = cfg_medium

        if not self._zones:
            raise ValueError("ROIDensityEngine requires at least one ROIZone.")

        self.low_threshold = float(low_threshold if low_threshold is not None else cfg_low)
        self.high_threshold = float(high_threshold if high_threshold is not None else cfg_high)
        if not (0.0 <= self.low_threshold <= self.high_threshold <= 1.0):
            raise ValueError(
                f"Invalid congestion thresholds: low={self.low_threshold}, high={self.high_threshold}"
            )

    def list_zone_ids(self) -> list[str]:
        """Return all configured ROI zone IDs."""
        return list(self._zones.keys())

    def get_zone(self, roi_id: str | None = None) -> ROIZone:
        """Retrieve a configured ROIZone by ID (defaults to `default_roi_id`)."""
        target_id = roi_id or self.default_roi_id
        if target_id not in self._zones:
            available = ", ".join(sorted(self._zones.keys()))
            raise KeyError(f"Unknown ROI zone '{target_id}'. Available: [{available}]")
        return self._zones[target_id]

    def classify_congestion(self, density_score: float) -> CongestionLevel:
        """Map a normalized density score [0.0, 1.0] to LOW, MEDIUM, or HIGH."""
        if density_score >= self.high_threshold:
            return CongestionLevel.HIGH
        if density_score >= self.low_threshold:
            return CongestionLevel.MEDIUM
        return CongestionLevel.LOW

    def evaluate_lane(
        self,
        detections: Sequence[Detection],
        frame_shape: tuple[int, ...],
        roi_id: str | None = None,
    ) -> LaneDensityResult:
        """Compute D_lane = SUM(Area(BBox_i ∩ ROI_zone)) / Area(ROI_zone) for one lane."""
        if len(frame_shape) < 2:
            raise ValueError(f"frame_shape must have at least (height, width), got {frame_shape}")

        frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
        zone = self.get_zone(roi_id)
        roi_polygon = zone.to_pixel_polygon(frame_width, frame_height)
        roi_area = float(roi_polygon.area)

        occupied_area = 0.0
        in_roi: list[Detection] = []
        counts_by_class: dict[str, int] = {}
        emergency_types: list[str] = []

        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            if x2 <= x1 or y2 <= y1:
                continue

            bbox_poly = shapely_box(float(x1), float(y1), float(x2), float(y2))
            intersection_area = float(bbox_poly.intersection(roi_polygon).area)

            if self.membership_mode == "centroid":
                cx, cy = det.centroid
                is_member = bool(roi_polygon.covers(Point(float(cx), float(cy))))
            else:
                is_member = intersection_area > 0.0

            if not is_member:
                continue

            in_roi.append(det)
            occupied_area += intersection_area
            counts_by_class[det.class_name] = counts_by_class.get(det.class_name, 0) + 1
            if det.is_emergency and det.class_name not in emergency_types:
                emergency_types.append(det.class_name)

        raw_score = occupied_area / roi_area if roi_area > 0.0 else 0.0
        clamped_score = min(1.0, max(0.0, raw_score))
        congestion = self.classify_congestion(clamped_score)
        emergency_count = sum(1 for det in in_roi if det.is_emergency)

        return LaneDensityResult(
            roi_id=zone.roi_id,
            intersection_id=zone.intersection_id,
            lane_name=zone.lane_name,
            density_score=round(clamped_score, 4),
            raw_density_score=round(raw_score, 4),
            density_percentage=round(clamped_score * 100.0, 2),
            congestion_level=congestion,
            vehicle_count=len(in_roi),
            emergency_count=emergency_count,
            emergency_detected=emergency_count > 0,
            emergency_vehicle_types=tuple(emergency_types),
            roi_area_px=round(roi_area, 2),
            occupied_area_px=round(occupied_area, 2),
            detections_in_roi=tuple(in_roi),
            vehicle_counts_by_class=counts_by_class,
        )

    def evaluate_all_lanes(
        self,
        detections: Sequence[Detection],
        frame_shape: tuple[int, ...],
        intersection_id: str | None = None,
    ) -> dict[str, LaneDensityResult]:
        """Evaluate density across all configured ROI zones (optionally filtered by intersection)."""
        results: dict[str, LaneDensityResult] = {}
        for zone_id, zone in self._zones.items():
            if intersection_id is not None and zone.intersection_id != intersection_id:
                continue
            results[zone_id] = self.evaluate_lane(detections, frame_shape, roi_id=zone_id)
        return results

    @staticmethod
    def draw_roi_overlay(
        frame: np.ndarray,
        zone: ROIZone,
        result: LaneDensityResult | None = None,
        alpha: float = 0.25,
    ) -> np.ndarray:
        """Render the lane ROI polygon and live density/priority telemetry onto a BGR frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        frame_h, frame_w = frame.shape[:2]
        pts = zone.to_pixel_points(frame_w, frame_h).reshape((-1, 1, 2))

        if result is not None and result.emergency_detected:
            color = (0, 0, 255)
        elif result is not None and result.congestion_level == CongestionLevel.HIGH:
            color = (0, 100, 255)
        elif result is not None and result.congestion_level == CongestionLevel.MEDIUM:
            color = (0, 215, 255)
        else:
            color = (0, 200, 0)

        alpha = max(0.0, min(1.0, float(alpha)))
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color)
        annotated = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2)

        if result is not None:
            hud_text = (
                f"{zone.roi_id} | Density: {result.density_percentage:.1f}% "
                f"({result.congestion_level.value}) | Vehicles: {result.vehicle_count}"
            )
            if result.emergency_detected:
                types_str = ", ".join(result.emergency_vehicle_types).upper()
                hud_text += f" | PRIORITY: {types_str}"
        else:
            hud_text = f"{zone.roi_id} ({zone.lane_name})"

        anchor_x = max(10, int(np.min(pts[:, 0, 0])))
        anchor_y = max(24, int(np.min(pts[:, 0, 1])) - 10)
        cv2.putText(
            annotated,
            hud_text,
            (anchor_x, anchor_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        return annotated

    def draw_all_rois_overlay(
        self,
        frame: np.ndarray,
        results: dict[str, LaneDensityResult] | None = None,
        alpha: float = 0.25,
    ) -> np.ndarray:
        """Render all configured ROI polygons onto a BGR frame."""
        annotated = frame.copy()
        for zone_id, zone in self._zones.items():
            res = results.get(zone_id) if results is not None else None
            annotated = self.draw_roi_overlay(annotated, zone, result=res, alpha=alpha)
        return annotated
