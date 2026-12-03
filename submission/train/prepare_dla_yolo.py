"""Convert normalized ISOFT DLA JSON annotations into a YOLO detection dataset.

The kit's DLA ``bbox`` values are normalized ``[x0, y0, x1, y1]`` coordinates
in the inclusive 0--1000 page space.  YOLO expects normalized
``class cx cy width height`` values, so page-pixel ``width``/``height`` are
deliberately *not* used for box conversion.  Source data is read only.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path


LABELS = ("title", "heading", "text", "list", "table", "image", "formula")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def find_image(images_dir: Path, stem: str) -> Path:
    for suffix in IMAGE_SUFFIXES:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No image for annotation {stem!r} in {images_dir}")


def yolo_rows(annotation: dict, annotation_path: Path) -> list[str]:
    """Return YOLO rows from one page without converting via pixel dimensions."""
    if not isinstance(annotation, dict):
        raise ValueError(f"{annotation_path}: annotation is not an object")
    blocks = annotation.get("blocks")
    if not isinstance(blocks, list):
        raise ValueError(f"{annotation_path}: blocks is not a list")
    rows = []
    for number, block in enumerate(blocks, 1):
        if not isinstance(block, dict):
            raise ValueError(f"{annotation_path}: blocks[{number}] is not an object")
        label = block.get("label")
        if label not in LABEL_TO_ID:
            raise ValueError(f"{annotation_path}: blocks[{number}] has unsupported label {label!r}")
        bbox = block.get("bbox")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)):
            raise ValueError(f"{annotation_path}: blocks[{number}] has invalid bbox")
        x0, y0, x1, y1 = (float(value) for value in bbox)
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            raise ValueError(f"{annotation_path}: blocks[{number}] has non-finite bbox values")
        if not (0.0 <= x0 < x1 <= 1000.0 and 0.0 <= y0 < y1 <= 1000.0):
            raise ValueError(f"{annotation_path}: blocks[{number}] bbox must be normalized 0--1000 xyxy")
        # [0, 1000] xyxy -> [0, 1] center/width/height for YOLO.
        center_x = (x0 + x1) / 2000.0
        center_y = (y0 + y1) / 2000.0
        box_width = (x1 - x0) / 1000.0
        box_height = (y1 - y0) / 1000.0
        rows.append(
            f"{LABEL_TO_ID[label]} {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}"
        )
    return rows


def convert_split(data_root: Path, split: str, output: Path) -> int:
    source_images, source_json = data_root / split / "images", data_root / split / "dla"
    if not source_images.is_dir() or not source_json.is_dir():
        raise FileNotFoundError(f"Expected {source_images} and {source_json}")
    image_out, label_out = output / "images" / split, output / "labels" / split
    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)
    annotations = sorted(source_json.glob("*.json"))
    if not annotations:
        raise FileNotFoundError(f"No DLA JSON files in {source_json}")
    for json_path in annotations:
        with json_path.open(encoding="utf-8") as handle:
            rows = yolo_rows(json.load(handle), json_path)
        image_path = find_image(source_images, json_path.stem)
        shutil.copy2(image_path, image_out / image_path.name)
        (label_out / f"{json_path.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
    return len(annotations)


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=project_root / "data")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "dla_yolo")
    args = parser.parse_args()
    output = args.output.resolve()
    train_count = convert_split(args.data_root.resolve(), "train", output)
    val_count = convert_split(args.data_root.resolve(), "val", output)
    yaml_path = output / "data.yaml"
    yaml_path.write_text(
        "path: " + output.as_posix() + "\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {name}\n" for i, name in enumerate(LABELS)), encoding="utf-8")
    print(f"Converted {train_count} train and {val_count} val pages to {output}")
    print(f"Dataset config: {yaml_path}")


if __name__ == "__main__":
    main()
