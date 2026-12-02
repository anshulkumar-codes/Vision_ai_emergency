"""Prepare, validate, remap, and split YOLO datasets into data/processed."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import sys
from typing import Iterable

import yaml

# Allow running directly via `python scripts/prepare_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import DATA_DIR, VEHICLE_CLASSES  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_ALIASES: dict[str, str] = {
    "car": "car",
    "cars": "car",
    "sedan": "car",
    "suv": "car",
    "van": "car",
    "taxi": "car",
    "hatchback": "car",
    "coupe": "car",
    "others": "car",
    "bus": "bus",
    "buses": "bus",
    "coach": "bus",
    "truck": "truck",
    "trucks": "truck",
    "lorry": "truck",
    "pickup": "truck",
    "semi": "truck",
    "ambulance": "ambulance",
    "ambulances": "ambulance",
    "fire_truck": "fire_truck",
    "fire-truck": "fire_truck",
    "firetruck": "fire_truck",
    "fire truck": "fire_truck",
    "fire_engine": "fire_truck",
    "fire engine": "fire_truck",
    "fireengine": "fire_truck",
}

CANONICAL_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(VEHICLE_CLASSES)}


@dataclass(frozen=True, slots=True)
class DatasetSample:
    """Pair of an image file and its optional YOLO label file."""

    source_tag: str
    image_path: Path
    label_path: Path | None


def normalize_class_name(raw_name: str) -> str | None:
    """Map raw class name variations to one of the 5 canonical VEHICLE_CLASSES."""
    cleaned = raw_name.strip().lower().replace("_", " ")
    if cleaned in CLASS_ALIASES:
        return CLASS_ALIASES[cleaned]
    underscored = cleaned.replace(" ", "_")
    return CLASS_ALIASES.get(underscored)


def parse_source_class_map(source_dir: Path) -> dict[int, int]:
    """Read source data.yaml or classes.txt and return {source_id: canonical_id}."""
    yaml_candidates = [source_dir / "data.yaml", source_dir / "dataset.yaml"]
    for yaml_path in yaml_candidates:
        if yaml_path.exists():
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            raw_map: dict[int, str] = {}
            if isinstance(names, dict):
                raw_map = {int(k): str(v) for k, v in names.items()}
            elif isinstance(names, list):
                raw_map = {idx: str(v) for idx, v in enumerate(names)}
            return _build_id_map(raw_map)

    classes_txt = source_dir / "classes.txt"
    if classes_txt.exists():
        lines = [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        return _build_id_map({idx: name for idx, name in enumerate(lines)})

    raise FileNotFoundError(
        f"No data.yaml, dataset.yaml, or classes.txt found in source directory: {source_dir}"
    )


def _build_id_map(raw_map: dict[int, str]) -> dict[int, int]:
    id_map: dict[int, int] = {}
    for src_id, raw_name in raw_map.items():
        canonical = normalize_class_name(raw_name)
        if canonical is not None:
            id_map[int(src_id)] = CANONICAL_TO_ID[canonical]
    return id_map


def discover_samples(source_dir: Path) -> list[DatasetSample]:
    """Locate image/label pairs across standard or Roboflow/YOLO directory layouts."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    samples: list[DatasetSample] = []
    source_tag = source_dir.name.replace(" ", "_")

    for img_path in sorted(source_dir.rglob("*")):
        if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        label_path = _find_matching_label(img_path)
        samples.append(
            DatasetSample(
                source_tag=source_tag,
                image_path=img_path,
                label_path=label_path,
            )
        )
    return samples


def _find_matching_label(img_path: Path) -> Path | None:
    """Resolve matching .txt label file for an image in YOLO directory layouts."""
    same_dir = img_path.with_suffix(".txt")
    if same_dir.exists():
        return same_dir

    parts = list(img_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == "images":
            label_parts = parts[:idx] + ["labels"] + parts[idx + 1 :]
            candidate = Path(*label_parts).with_suffix(".txt")
            if candidate.exists():
                return candidate
            break
    return None


def validate_and_remap_label_file(
    label_path: Path | None,
    id_map: dict[int, int],
) -> tuple[list[str], Counter[str], int]:
    """Validate YOLO bbox rows and remap source class IDs to canonical 0..4 IDs."""
    remapped_lines: list[str] = []
    class_counts: Counter[str] = Counter()
    skipped_rows = 0

    if label_path is None or not label_path.exists():
        return remapped_lines, class_counts, skipped_rows

    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            skipped_rows += 1
            continue

        try:
            src_cls = int(float(parts[0]))
            xc, yc, w, h = (float(val) for val in parts[1:5])
        except ValueError:
            skipped_rows += 1
            continue

        if src_cls not in id_map:
            skipped_rows += 1
            continue

        # Clamp tiny rounding overshoot and reject invalid geometries.
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        w = min(max(w, 0.0), 1.0)
        h = min(max(h, 0.0), 1.0)
        if w <= 0.0 or h <= 0.0:
            skipped_rows += 1
            continue

        target_cls = id_map[src_cls]
        class_counts[VEHICLE_CLASSES[target_cls]] += 1
        remapped_lines.append(f"{target_cls} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    return remapped_lines, class_counts, skipped_rows


def split_items(
    items: list[tuple[DatasetSample, list[str]]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[tuple[DatasetSample, list[str]]]]:
    """Deterministically shuffle and split items into train, val, and test."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def prepare_datasets(
    source_dirs: Iterable[Path],
    output_dir: Path = DATA_DIR / "processed",
    train_ratio: float = 0.80,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    seed: int = 42,
    keep_unlabeled: bool = False,
) -> dict[str, object]:
    """Merge, remap, validate, and write train/val/test YOLO dataset splits."""
    valid_items: list[tuple[DatasetSample, list[str]]] = []
    class_counts: Counter[str] = Counter()
    skipped_rows = 0
    dropped_empty = 0

    for src in source_dirs:
        id_map = parse_source_class_map(src)
        samples = discover_samples(src)
        for sample in samples:
            remapped, counts, skipped = validate_and_remap_label_file(sample.label_path, id_map)
            skipped_rows += skipped
            if not remapped and not keep_unlabeled:
                dropped_empty += 1
                continue
            class_counts.update(counts)
            valid_items.append((sample, remapped))

    splits = split_items(valid_items, train_ratio, val_ratio, test_ratio, seed)

    for split_name, split_entries in splits.items():
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for idx, (sample, lines) in enumerate(split_entries):
            unique_stem = f"{sample.source_tag}_{idx:06d}_{sample.image_path.stem}"
            dst_img = img_out_dir / f"{unique_stem}{sample.image_path.suffix.lower()}"
            dst_lbl = lbl_out_dir / f"{unique_stem}.txt"
            shutil.copy2(sample.image_path, dst_img)
            dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    return {
        "total_images": len(valid_items),
        "dropped_empty_images": dropped_empty,
        "skipped_label_rows": skipped_rows,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "class_counts": {name: class_counts.get(name, 0) for name in VEHICLE_CLASSES},
    }


def verify_processed_dataset(processed_dir: Path = DATA_DIR / "processed") -> dict[str, object]:
    """Validate structure, matching labels, bbox ranges, and class counts in data/processed."""
    split_counts: dict[str, int] = {}
    class_counts: Counter[str] = Counter()
    invalid_lines = 0
    missing_labels = 0

    for split in ("train", "val", "test"):
        img_dir = processed_dir / "images" / split
        lbl_dir = processed_dir / "labels" / split
        if not img_dir.exists() or not lbl_dir.exists():
            raise FileNotFoundError(f"Missing processed split directory: {split}")

        images = [p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        split_counts[split] = len(images)

        for img_path in images:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing_labels += 1
                continue
            for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    invalid_lines += 1
                    continue
                try:
                    cls_id = int(parts[0])
                    xc, yc, w, h = (float(v) for v in parts[1:])
                except ValueError:
                    invalid_lines += 1
                    continue
                if not (0 <= cls_id < len(VEHICLE_CLASSES)):
                    invalid_lines += 1
                    continue
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    invalid_lines += 1
                    continue
                class_counts[VEHICLE_CLASSES[cls_id]] += 1

    return {
        "split_counts": split_counts,
        "missing_labels": missing_labels,
        "invalid_lines": invalid_lines,
        "class_counts": {name: class_counts.get(name, 0) for name in VEHICLE_CLASSES},
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare and verify YOLO 5-class traffic & emergency dataset."
    )
    parser.add_argument(
        "--source",
        nargs="+",
        type=Path,
        help="One or more raw YOLO dataset directories under data/raw/.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "processed",
        help="Processed dataset output directory (default: data/processed).",
    )
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--keep-unlabeled", action="store_true")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing data/processed dataset without copying.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.verify_only:
        report = verify_processed_dataset(args.output)
        print("Processed dataset verification:", report)
        return 0 if report["missing_labels"] == 0 and report["invalid_lines"] == 0 else 1

    if not args.source:
        parser.error("Provide --source <dir1> [<dir2> ...] or use --verify-only.")

    summary = prepare_datasets(
        source_dirs=args.source,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        keep_unlabeled=args.keep_unlabeled,
    )
    print("Dataset preparation summary:", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
