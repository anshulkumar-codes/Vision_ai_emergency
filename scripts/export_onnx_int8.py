"""Export FP32 YOLOv8 ONNX weights to static INT8 ONNX with dataset calibration."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / ".yolo_config").resolve()))

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from app.core.config import DATA_DIR, DEFAULT_INPUT_SIZE, MODELS_DIR
from app.vision.onnx_detector import preprocess_frame

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("export_onnx_int8")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class YOLOCalibrationDataReader(CalibrationDataReader):
    """Calibration image feeder matching ONNXVehicleDetector preprocessing."""

    def __init__(self, image_paths: list[Path], input_name: str, input_size: int) -> None:
        self.image_paths = image_paths
        self.input_name = input_name
        self.input_size = input_size
        self._iterator = iter(self.image_paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        for path in self._iterator:
            frame = cv2.imread(str(path))
            if frame is not None and frame.size > 0:
                blob, _, _ = preprocess_frame(frame, self.input_size)
                return {self.input_name: blob}
        return None

    def rewind(self) -> None:
        self._iterator = iter(self.image_paths)


def collect_calibration_images(calib_dir: Path, limit: int) -> list[Path]:
    """Gather up to `limit` evenly spaced images from `calib_dir`."""
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration directory not found: {calib_dir}")

    all_images = sorted(
        p for p in calib_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_images:
        raise RuntimeError(f"No calibration images found in: {calib_dir}")

    if limit <= 0 or len(all_images) <= limit:
        return all_images

    step = len(all_images) / limit
    return [all_images[int(i * step)] for i in range(limit)]


def find_tail_decode_nodes(model_path: Path) -> list[str]:
    """Identify YOLOv8 detection head decode nodes to keep in FP32 for box accuracy."""
    model = onnx.load(str(model_path))
    excluded: list[str] = []
    for node in model.graph.node:
        name = node.name
        if (
            "/model.22/dfl/" in name
            or "/model.22/Slice" in name
            or "/model.22/Sub" in name
            or "/model.22/Add" in name
            or "/model.22/Div" in name
            or "/model.22/Concat" in name
            or "/model.22/Mul_2" in name
            or "/model.22/Sigmoid" in name
            or name.endswith(".2/Conv")
        ):
            excluded.append(name)
    return excluded


def copy_onnx_metadata(src_path: Path, dst_path: Path) -> None:
    """Preserve Ultralytics metadata_props (class names, imgsz, stride) in quantized model."""
    src_model = onnx.load(str(src_path))
    dst_model = onnx.load(str(dst_path))
    del dst_model.metadata_props[:]
    for prop in src_model.metadata_props:
        copied = dst_model.metadata_props.add()
        copied.key = prop.key
        copied.value = prop.value
    onnx.save(dst_model, str(dst_path))


def export_int8(
    input_onnx: Path,
    output_onnx: Path,
    calib_dir: Path,
    calib_samples: int = 150,
    input_size: int = DEFAULT_INPUT_SIZE,
    quant_format: str = "qdq",
    op_types: Iterable[str] | None = None,
) -> Path:
    """Quantize an FP32 YOLOv8 ONNX graph to static INT8 and validate the output."""
    if not input_onnx.exists():
        raise FileNotFoundError(f"Source ONNX model not found: {input_onnx}")

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    calib_images = collect_calibration_images(calib_dir, calib_samples)
    logger.info("Using %d calibration images from %s", len(calib_images), calib_dir)

    src_model = onnx.load(str(input_onnx))
    input_name = src_model.graph.input[0].name
    excluded_nodes = find_tail_decode_nodes(input_onnx)
    logger.info("Excluding %d tail detection-head nodes from INT8 quantization.", len(excluded_nodes))

    fmt = QuantFormat.QDQ if quant_format.lower() == "qdq" else QuantFormat.QOperator

    with tempfile.TemporaryDirectory() as tmp_dir:
        pre_path = Path(tmp_dir) / "preprocessed.onnx"
        logger.info("Running ONNX shape inference & pre-processing...")
        quant_pre_process(str(input_onnx), str(pre_path), skip_symbolic_shape=False)

        reader = YOLOCalibrationDataReader(calib_images, input_name=input_name, input_size=input_size)
        logger.info("Running static INT8 quantization (format=%s)...", fmt.name)
        quantize_static(
            model_input=str(pre_path),
            model_output=str(output_onnx),
            calibration_data_reader=reader,
            quant_format=fmt,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=list(op_types) if op_types is not None else None,
            nodes_to_exclude=excluded_nodes,
            calibrate_method=CalibrationMethod.MinMax,
            per_channel=True,
            reduce_range=False,
        )

    copy_onnx_metadata(input_onnx, output_onnx)
    quantized_model = onnx.load(str(output_onnx))
    onnx.checker.check_model(quantized_model)

    fp32_mb = input_onnx.stat().st_size / (1024 * 1024)
    int8_mb = output_onnx.stat().st_size / (1024 * 1024)
    logger.info(
        "Exported INT8 ONNX model to %s (%.2f MB -> %.2f MB, %.2fx smaller).",
        output_onnx,
        fp32_mb,
        int8_mb,
        fp32_mb / int8_mb if int8_mb > 0 else 0.0,
    )
    return output_onnx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export FP32 YOLOv8 ONNX to static INT8 ONNX.")
    parser.add_argument("--input", type=Path, default=MODELS_DIR / "best.onnx")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "best_int8.onnx")
    parser.add_argument("--calib-dir", type=Path, default=DATA_DIR / "processed" / "images" / "val")
    parser.add_argument("--calib-samples", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=DEFAULT_INPUT_SIZE)
    parser.add_argument("--format", choices=["qdq", "qoperator"], default="qdq")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_int8(
        input_onnx=args.input,
        output_onnx=args.output,
        calib_dir=args.calib_dir,
        calib_samples=args.calib_samples,
        input_size=args.imgsz,
        quant_format=args.format,
    )


if __name__ == "__main__":
    main()
