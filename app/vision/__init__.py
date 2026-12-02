"""Computer vision detection and ONNX inference module."""

from app.vision.base import BaseVehicleDetector, Detection
from app.vision.detector import VehicleDetector
from app.vision.onnx_detector import ONNXVehicleDetector

__all__ = [
    "BaseVehicleDetector",
    "Detection",
    "ONNXVehicleDetector",
    "VehicleDetector",
]
