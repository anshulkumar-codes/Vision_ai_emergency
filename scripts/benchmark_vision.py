"""Benchmark PyTorch (CPU/GPU) and ONNX Runtime (FP32/INT8) vision detectors."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import onnxruntime as ort
import torch

from app.core.config import DATA_DIR, MODELS_DIR
from app.vision import ONNXVehicleDetector, VehicleDetector
from app.vision.base import BaseVehicleDetector
from app.vision.onnx_detector import preprocess_frame


def benchmark_detector(
    name: str,
    detector: BaseVehicleDetector,
    frames: list[np.ndarray],
    warmup: int = 5,
    runs: int = 30,
) -> dict[str, float | str]:
    """Measure end-to-end detect_frame latency and throughput (FPS)."""
    for i in range(warmup):
        detector.detect_frame(frames[i % len(frames)])

    latencies: list[float] = []
    for i in range(runs):
        _, ms = detector.detect_frame(frames[i % len(frames)])
        latencies.append(ms)

    arr = np.asarray(latencies, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    median_ms = float(np.median(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "name": name,
        "device": detector.device,
        "mean_ms": mean_ms,
        "median_ms": median_ms,
        "p95_ms": p95_ms,
        "min_ms": float(np.min(arr)),
        "fps": fps,
    }


def benchmark_ort_session_only(onnx_path: Path, frames: list[np.ndarray], warmup: int = 5, runs: int = 30) -> float:
    """Measure raw ONNX Runtime session.run latency without pre/post-processing."""
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    blobs = [preprocess_frame(f, 640)[0] for f in frames]

    for i in range(warmup):
        sess.run([output_name], {input_name: blobs[i % len(blobs)]})

    times = []
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run([output_name], {input_name: blobs[i % len(blobs)]})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def evaluate_test_parity(
    frames: list[np.ndarray],
    pt_det: BaseVehicleDetector,
    fp32_det: BaseVehicleDetector,
    int8_det: BaseVehicleDetector,
) -> None:
    """Compare detection counts and emergency-class agreement across all test images."""
    counts = {"pt": 0, "fp32": 0, "int8": 0}
    emerg = {"pt": 0, "fp32": 0, "int8": 0}
    int8_vs_pt_emerg_agree = 0

    for frame in frames:
        d_pt, _ = pt_det.detect_frame(frame)
        d_fp32, _ = fp32_det.detect_frame(frame)
        d_int8, _ = int8_det.detect_frame(frame)

        counts["pt"] += len(d_pt)
        counts["fp32"] += len(d_fp32)
        counts["int8"] += len(d_int8)

        e_pt = any(d.is_emergency for d in d_pt)
        e_fp32 = any(d.is_emergency for d in d_fp32)
        e_int8 = any(d.is_emergency for d in d_int8)
        emerg["pt"] += int(e_pt)
        emerg["fp32"] += int(e_fp32)
        emerg["int8"] += int(e_int8)
        if e_pt == e_int8:
            int8_vs_pt_emerg_agree += 1

    n = len(frames)
    print(f"\n=== TEST SET PARITY ({n} images) ===")
    print(f"Total detections -> PyTorch: {counts['pt']}, ONNX FP32: {counts['fp32']}, ONNX INT8: {counts['int8']}")
    print(f"Emergency frames -> PyTorch: {emerg['pt']}/{n}, ONNX FP32: {emerg['fp32']}/{n}, ONNX INT8: {emerg['int8']}/{n}")
    print(f"INT8 vs PyTorch emergency-flag agreement: {int8_vs_pt_emerg_agree}/{n} ({100.0 * int8_vs_pt_emerg_agree / n:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Vision AI detectors.")
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    test_dir = DATA_DIR / "processed" / "images" / "test"
    image_paths = sorted(test_dir.glob("*"))
    frames = [cv2.imread(str(p)) for p in image_paths]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise RuntimeError(f"No readable images found in {test_dir}")

    print(f"Available ORT providers: {ort.get_available_providers()}")
    print(f"PyTorch CUDA available: {torch.cuda.is_available()}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

    pt_path = MODELS_DIR / "best.pt"
    fp32_path = MODELS_DIR / "best.onnx"
    int8_path = MODELS_DIR / "best_int8.onnx"

    detectors: list[tuple[str, BaseVehicleDetector]] = []
    if torch.cuda.is_available():
        detectors.append(("PyTorch best.pt (GPU)", VehicleDetector(weights_path=pt_path, device="cuda:0")))
    detectors.append(("PyTorch best.pt (CPU)", VehicleDetector(weights_path=pt_path, device="cpu")))
    detectors.append(("ONNX best.onnx FP32 (CPU)", ONNXVehicleDetector(weights_path=fp32_path, providers=["CPUExecutionProvider"])))
    detectors.append(("ONNX best_int8.onnx INT8 (CPU)", ONNXVehicleDetector(weights_path=int8_path, providers=["CPUExecutionProvider"])))

    if "CUDAExecutionProvider" in ort.get_available_providers():
        detectors.append(("ONNX best.onnx FP32 (GPU)", ONNXVehicleDetector(weights_path=fp32_path, providers=["CUDAExecutionProvider"])))
        detectors.append(("ONNX best_int8.onnx INT8 (GPU)", ONNXVehicleDetector(weights_path=int8_path, providers=["CUDAExecutionProvider"])))

    print(f"\n=== END-TO-END LATENCY & FPS ({args.runs} runs, {args.warmup} warmup) ===")
    bench_sample = frames[:20]
    results = [benchmark_detector(label, det, bench_sample, warmup=args.warmup, runs=args.runs) for label, det in detectors]
    for res in results:
        print(
            f"{res['name']:32s} | dev={res['device']:6s} | "
            f"mean={res['mean_ms']:6.2f} ms | median={res['median_ms']:6.2f} ms | "
            f"p95={res['p95_ms']:6.2f} ms | {res['fps']:6.2f} FPS"
        )

    fp32_raw = benchmark_ort_session_only(fp32_path, bench_sample, warmup=args.warmup, runs=args.runs)
    int8_raw = benchmark_ort_session_only(int8_path, bench_sample, warmup=args.warmup, runs=args.runs)
    print("\n=== RAW ORT SESSION FORWARD PASS (CPU, excluding pre/post-processing) ===")
    print(f"best.onnx (FP32):      {fp32_raw:.2f} ms ({1000.0 / fp32_raw:.2f} FPS)")
    print(f"best_int8.onnx (INT8): {int8_raw:.2f} ms ({1000.0 / int8_raw:.2f} FPS)")

    pt_ref = detectors[0][1]
    fp32_ref = next(d for name, d in detectors if "FP32 (CPU)" in name)
    int8_ref = next(d for name, d in detectors if "INT8 (CPU)" in name)
    evaluate_test_parity(frames, pt_ref, fp32_ref, int8_ref)


if __name__ == "__main__":
    main()
