"""PyTorch YOLO vehicle detection and annotation module."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
from typing import Iterable

import numpy as np
import torch

from app.core.config import VEHICLE_CLASSES
from app.vision.base import BaseVehicleDetector, Detection

# Keep Ultralytics settings in temp dir so restricted environments stay writable.
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "Ultralytics"))
from ultralytics import YOLO  # noqa: E402


class VehicleDetector(BaseVehicleDetector):
    """Wrapper around Ultralytics YOLO with automatic GPU/CPU selection."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        input_size: int | None = None,
        device: str | None = None,
        allowed_classes: Iterable[str] | None = VEHICLE_CLASSES,
    ) -> None:
        self._init_common_config(
            weights_path=weights_path,
            default_config_key="pytorch_weights",
            default_fallback_weights="models/best.pt",
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            input_size=input_size,
            allowed_classes=allowed_classes,
        )
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

        if not self.weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {self.weights_path}")

        self.model = YOLO(str(self.weights_path))
        self.class_names: dict[int, str] = {
            int(idx): str(name) for idx, name in self.model.names.items()
        }

    def detect_frame(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """Run object detection on a single BGR frame and return (detections, latency_ms)."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        start_time = time.perf_counter()
        results = self.model.predict(
            source=frame,
            imgsz=self.input_size,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            return detections, latency_ms

        boxes = results[0].boxes
        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)

        for xyxy, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            class_name = self.class_names.get(int(cls_id), str(cls_id))
            if self.allowed_classes is not None and class_name not in self.allowed_classes:
                continue

            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            detections.append(
                Detection(
                    class_id=int(cls_id),
                    class_name=class_name,
                    confidence=float(conf),
                    bbox_xyxy=(x1, y1, x2, y2),
                    centroid=(cx, cy),
                    is_emergency=class_name in self.emergency_classes,
                )
            )

        return detections, latency_ms
