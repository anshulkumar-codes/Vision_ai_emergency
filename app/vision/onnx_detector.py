"""ONNX Runtime YOLO vehicle detection and preprocessing/NMS module."""

from __future__ import annotations

import ast
from pathlib import Path
import time
from typing import Iterable, Sequence

import cv2
import numpy as np
import onnxruntime as ort

from app.core.config import VEHICLE_CLASSES
from app.vision.base import BaseVehicleDetector, Detection


def letterbox_image(
    image: np.ndarray,
    target_size: int,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad an image to (target_size, target_size) preserving aspect ratio."""
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / orig_h, target_size / orig_w)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = (
        cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if (new_w, new_h) != (orig_w, orig_h)
        else image
    )

    dw = (target_size - new_w) / 2.0
    dh = (target_size - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    return padded, scale, (dw, dh)


def preprocess_frame(frame: np.ndarray, input_size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Convert a BGR frame into a NCHW float32 tensor normalized to [0, 1]."""
    padded, scale, pad = letterbox_image(frame, input_size)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1))
    blob = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
    return blob[np.newaxis, ...], scale, pad


class ONNXVehicleDetector(BaseVehicleDetector):
    """High-speed ONNX Runtime wrapper for exported YOLO models (FP32 or INT8)."""

    def __init__(
        self,
        weights_path: str | Path | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        input_size: int | None = None,
        providers: Sequence[str] | None = None,
        num_threads: int | None = None,
        allowed_classes: Iterable[str] | None = VEHICLE_CLASSES,
    ) -> None:
        self._init_common_config(
            weights_path=weights_path,
            default_config_key="onnx_model",
            default_fallback_weights="models/best_int8.onnx",
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            input_size=input_size,
            allowed_classes=allowed_classes,
        )

        if not self.weights_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.weights_path}")

        available = ort.get_available_providers()
        if providers is not None:
            selected_providers = [p for p in providers if p in available]
            if not selected_providers:
                selected_providers = ["CPUExecutionProvider"]
        elif "CUDAExecutionProvider" in available:
            selected_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            selected_providers = ["CPUExecutionProvider"]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if num_threads is not None and num_threads > 0:
            sess_options.intra_op_num_threads = int(num_threads)

        self.session = ort.InferenceSession(
            str(self.weights_path),
            sess_options=sess_options,
            providers=selected_providers,
        )
        self.providers = self.session.get_providers()
        self.device = "cuda:0" if "CUDAExecutionProvider" in self.providers else "cpu"

        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.output_name = self.session.get_outputs()[0].name

        if input_size is None and isinstance(model_input.shape[2], int):
            self.input_size = int(model_input.shape[2])

        self.class_names = self._load_class_names()

    def _load_class_names(self) -> dict[int, str]:
        meta = self.session.get_modelmeta().custom_metadata_map
        raw_names = meta.get("names")
        if raw_names:
            try:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, (list, tuple)):
                    return {idx: str(name) for idx, name in enumerate(parsed)}
            except (ValueError, SyntaxError):
                pass
        return {idx: name for idx, name in enumerate(VEHICLE_CLASSES)}

    def detect_frame(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """Run ONNX Runtime inference on a single BGR frame and return (detections, latency_ms)."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty or None.")

        orig_h, orig_w = frame.shape[:2]
        start_time = time.perf_counter()

        blob, scale, (dw, dh) = preprocess_frame(frame, self.input_size)
        raw_output = self.session.run([self.output_name], {self.input_name: blob})[0]
        detections = self._postprocess(raw_output, orig_w, orig_h, scale, dw, dh)

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return detections, latency_ms

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        dw: float,
        dh: float,
    ) -> list[Detection]:
        """Decode YOLOv8 ONNX output tensor (1, 4+C, N) into Detection objects."""
        preds = np.squeeze(raw_output, axis=0)
        if preds.ndim != 2:
            return []

        # Ultralytics YOLOv8 ONNX outputs shape (4 + nc, num_boxes); transpose to (num_boxes, 4 + nc).
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] <= 4:
            return []

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Convert center-xywh to top-left xywh in letterbox coordinates; offset by class_id for class-aware NMS.
        x_tl = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5
        y_tl = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5
        w_arr = boxes_cxcywh[:, 2]
        h_arr = boxes_cxcywh[:, 3]

        class_offset = class_ids.astype(np.float32) * float(self.input_size * 2)
        nms_boxes = np.stack([x_tl + class_offset, y_tl + class_offset, w_arr, h_arr], axis=1).tolist()
        nms_scores = confidences.astype(float).tolist()

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            nms_scores,
            score_threshold=self.conf_threshold,
            nms_threshold=self.iou_threshold,
        )
        if len(indices) == 0:
            return []

        detections: list[Detection] = []
        for idx in np.asarray(indices).reshape(-1):
            cls_id = int(class_ids[idx])
            class_name = self.class_names.get(cls_id, str(cls_id))
            if self.allowed_classes is not None and class_name not in self.allowed_classes:
                continue

            bx = float(x_tl[idx])
            by = float(y_tl[idx])
            bw = float(w_arr[idx])
            bh = float(h_arr[idx])

            x1 = int(round(max(0.0, min(float(orig_w), (bx - dw) / scale))))
            y1 = int(round(max(0.0, min(float(orig_h), (by - dh) / scale))))
            x2 = int(round(max(0.0, min(float(orig_w), (bx + bw - dw) / scale))))
            y2 = int(round(max(0.0, min(float(orig_h), (by + bh - dh) / scale))))
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=float(confidences[idx]),
                    bbox_xyxy=(x1, y1, x2, y2),
                    centroid=(cx, cy),
                    is_emergency=class_name in self.emergency_classes,
                )
            )

        return detections
