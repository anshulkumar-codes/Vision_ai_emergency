"""Train YOLOv8 / YOLO11 model on emergency vehicle dataset."""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import shutil
import sys
import time

# Ensure workspace root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ultralytics config directory inside workspace to avoid restricted AppData paths
os.environ.setdefault("YOLO_CONFIG_DIR", str((PROJECT_ROOT / ".yolo_config").resolve()))

import torch
from ultralytics import YOLO

from app.core.config import DATA_DIR, MODELS_DIR, VEHICLE_CLASSES, load_app_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("train")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLO model on the Vision AI Emergency Vehicle dataset."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="models/yolov8n.pt",
        help="Base model checkpoint or architecture (e.g. models/yolov8n.pt, models/yolo11n.pt, yolov8n.pt).",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="configs/dataset.yaml",
        help="Path to dataset configuration YAML file.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs (default: 50).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Batch size (default: 16, optimized for 6GB VRAM).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Input image resolution (default: 640).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="0" if torch.cuda.is_available() else "cpu",
        help="Device to run on (e.g. '0', 'cpu').",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="DataLoader worker count (default: 2 for Windows stability).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default="runs/train",
        help="Project directory for training artifacts.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="emergency_yolov8",
        help="Name of the training run.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs without validation improvement (default: 15).",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.01,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        default=True,
        help="Automatically export best weights to ONNX upon completion.",
    )
    parser.add_argument(
        "--copy-best",
        action="store_true",
        default=True,
        help="Copy best.pt to models/best.pt for application use.",
    )
    return parser.parse_args()


def resolve_model_path(model_arg: str) -> str:
    path = Path(model_arg)
    if path.exists():
        return str(path.resolve())
    # Check in models dir
    in_models = MODELS_DIR / model_arg
    if in_models.exists():
        return str(in_models.resolve())
    return model_arg


def run_training(args: argparse.Namespace) -> None:
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset config not found at: {data_path}")

    model_source = resolve_model_path(args.model)
    logger.info("Initializing YOLO model with source: %s", model_source)
    model = YOLO(model_source)

    logger.info("Hardware status:")
    logger.info("  PyTorch version: %s", torch.__version__)
    logger.info("  CUDA available: %s", torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("  Device: %s", torch.cuda.get_device_name(0))
        logger.info("  Allocated VRAM: %.2f MB", torch.cuda.memory_allocated() / (1024**2))
    logger.info("Training parameters:")
    logger.info("  Dataset: %s", data_path)
    logger.info("  Epochs: %d", args.epochs)
    logger.info("  Batch size: %d", args.batch)
    logger.info("  Image size: %d", args.imgsz)
    logger.info("  Device: %s", args.device)
    logger.info("  Workers: %d", args.workers)
    logger.info("  Patience: %d", args.patience)

    start_time = time.time()
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        lr0=args.lr0,
        save=True,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )
    elapsed_time = time.time() - start_time
    logger.info("Training completed in %.2f minutes (%.2f seconds).", elapsed_time / 60, elapsed_time)

    # Determine best checkpoint path
    train_dir = Path(args.project) / args.name
    best_pt = train_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = Path(results.save_dir) / "weights" / "best.pt"

    if best_pt.exists():
        logger.info("Found best checkpoint at: %s", best_pt)
        if args.copy_best:
            target_pt = MODELS_DIR / "best.pt"
            shutil.copy2(best_pt, target_pt)
            logger.info("Copied best weights to: %s", target_pt)

        # Validate on test set if available
        logger.info("Evaluating best model on test set...")
        best_model = YOLO(str(best_pt))
        val_metrics = best_model.val(data=str(data_path), split="test", imgsz=args.imgsz, device=args.device)
        logger.info("Test Evaluation Results:")
        logger.info("  mAP50: %.4f", val_metrics.box.map50)
        logger.info("  mAP50-95: %.4f", val_metrics.box.map)

        if args.export_onnx:
            logger.info("Exporting best model to ONNX...")
            try:
                onnx_path = best_model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)
                logger.info("Exported ONNX model to: %s", onnx_path)
                if args.copy_best:
                    target_onnx = MODELS_DIR / "best.onnx"
                    shutil.copy2(onnx_path, target_onnx)
                    logger.info("Copied best ONNX model to: %s", target_onnx)
            except Exception as exc:
                logger.warning("ONNX export encountered an issue: %s", exc)
    else:
        logger.warning("Could not find best.pt at %s", best_pt)


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
