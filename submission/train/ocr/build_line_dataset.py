"""Build an OCR line-crop dataset from the kit's matching PDF/JPG pages.

The kit names both assets with the same page key, e.g. ``156785734_1.pdf``
and ``156785734_1.jpg``.  PDF text is the label source; the JPG is always
the crop source.  This keeps the training appearance identical to inference.

Example (small, inspectable pilot)::

    python submission/train/ocr/build_line_dataset.py --source-split train --max-pages 8

The output is intentionally outside the submission package:
``data/<split>/ocr_lines``.  Re-running replaces only that output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PageTransform:
    """Map an unrotated MuPDF page coordinate into the supplied JPG pixels."""

    rotation_matrix: fitz.Matrix
    rendered_width: int
    rendered_height: int
    image_width: int
    image_height: int

    def rect_to_pixels(self, rect: fitz.Rect) -> tuple[int, int, int, int]:
        # Text extraction coordinates are unrotated.  rotation_matrix accounts
        # for the PDF crop box and /Rotate; rendered dimensions then account for
        # arbitrary JPG scale (the usual kit images are a 200-dpi render).
        mapped = rect * self.rotation_matrix
        x0 = mapped.x0 * self.image_width / self.rendered_width
        y0 = mapped.y0 * self.image_height / self.rendered_height
        x1 = mapped.x1 * self.image_width / self.rendered_width
        y1 = mapped.y1 * self.image_height / self.rendered_height
        return (round(x0), round(y0), round(x1), round(y1))


def json_line(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False) + "\n"


def output_split(page_key: str, val_ratio: float) -> str:
    """Stable split based on document id, so sibling pages never leak."""
    document_id = page_key.rsplit("_", 1)[0]
    bucket = int(hashlib.sha256(document_id.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if bucket % 10_000 < round(val_ratio * 10_000) else "train"


def text_lines(page: fitz.Page) -> Iterable[tuple[fitz.Rect, str]]:
    """Yield PDF lines without normalising whitespace or punctuation."""
    # ``TEXT_PRESERVE_WHITESPACE`` avoids silently collapsing labels such as
    # numbered lists and spaced units.  Span joining preserves exactly what the
    # PDF text layer supplies for a visual line.
    data = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    for block in data["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            yield fitz.Rect(line["bbox"]), text


def clamp_and_pad(
    box: tuple[int, int, int, int], width: int, height: int, pad_x: int, pad_y: int
) -> tuple[int, int, int, int] | None:
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    x1, y1 = min(width, x1 + pad_x), min(height, y1 + pad_y)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def build(args: argparse.Namespace) -> dict[str, int]:
    source = ROOT / "data" / args.source_split
    pdf_dir, image_dir = source / "pdf", source / "images"
    output = Path(args.output) if args.output else source / "ocr_lines"
    output = output.resolve()
    if output.exists():
        shutil.rmtree(output)
    (output / "train" / "images").mkdir(parents=True)
    (output / "val" / "images").mkdir(parents=True)
    (output / "overlays").mkdir()

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if args.max_pages:
        pdfs = pdfs[: args.max_pages]
    manifest_path, excluded_path = output / "manifest.jsonl", output / "excluded.jsonl"
    report: dict[str, Any] = {
        "source_split": args.source_split,
        "requested_pages": len(pdfs),
        "key_rule": "PDF stem == JPG stem (one PDF page and one JPG per key)",
        "pages": [],
    }
    counts = {"pages": 0, "lines": 0, "excluded": 0, "train": 0, "val": 0}

    with manifest_path.open("w", encoding="utf-8") as manifest, excluded_path.open("w", encoding="utf-8") as excluded:
        for pdf_path in pdfs:
            key, jpg_path = pdf_path.stem, image_dir / f"{pdf_path.stem}.jpg"
            page_report: dict[str, Any] = {"page_key": key, "pdf": str(pdf_path.relative_to(ROOT))}
            document: fitz.Document | None = None
            if not jpg_path.exists():
                excluded.write(json_line({"page_key": key, "reason": "missing_matching_jpg"}))
                report["pages"].append(page_report | {"status": "excluded", "reason": "missing_matching_jpg"})
                counts["excluded"] += 1
                continue
            try:
                document = fitz.open(pdf_path)
                if len(document) != 1:
                    raise ValueError(f"expected one page per key, found {len(document)}")
                page = document[0]
                # This is the exact coordinate system of a rasterized PDF after
                # its crop and rotation are applied.  JPG dimensions may differ
                # only by a uniform rendering scale.
                rendered = page.get_pixmap(matrix=fitz.Matrix(1, 1), alpha=False)
                with Image.open(jpg_path) as raw:
                    image = raw.convert("RGB")
                sx, sy = image.width / rendered.width, image.height / rendered.height
                if abs(sx - sy) > args.aspect_tolerance:
                    raise ValueError(f"jpg/pdf aspect mismatch: scale_x={sx:.6f}, scale_y={sy:.6f}")
                transform = PageTransform(page.rotation_matrix, rendered.width, rendered.height, image.width, image.height)
                page_report.update(
                    jpg=str(jpg_path.relative_to(ROOT)), pdf_render_px=[rendered.width, rendered.height],
                    jpg_px=[image.width, image.height], scale=[sx, sy], rotation=page.rotation,
                    cropbox=list(page.cropbox), status="ok",
                )
                overlay = image.copy()
                drawer = ImageDraw.Draw(overlay)
                accepted = 0
                for line_no, (bbox_pdf, text) in enumerate(text_lines(page)):
                    # Keep meaningful whitespace inside a label, but omit lines
                    # with no visible character at all.
                    if not text.strip():
                        excluded.write(json_line({"page_key": key, "line_index": line_no, "reason": "empty_or_whitespace_text", "text": text}))
                        counts["excluded"] += 1
                        continue
                    raw_box = transform.rect_to_pixels(bbox_pdf)
                    bbox_px = clamp_and_pad(raw_box, image.width, image.height, args.pad_x, args.pad_y)
                    if bbox_px is None:
                        excluded.write(json_line({"page_key": key, "line_index": line_no, "reason": "bbox_outside_jpg", "bbox_pdf": list(bbox_pdf), "bbox_px": list(raw_box), "text": text}))
                        counts["excluded"] += 1
                        continue
                    split = output_split(key, args.val_ratio)
                    filename = f"{key}__{line_no:04d}.png"
                    relative_image = Path(split) / "images" / filename
                    image.crop(bbox_px).save(output / relative_image)
                    record = {"page_key": key, "bbox_px": list(bbox_px), "image_path": relative_image.as_posix(), "text": text, "split": split}
                    manifest.write(json_line(record))
                    drawer.rectangle(bbox_px, outline=(255, 0, 0), width=max(1, args.overlay_width))
                    accepted += 1
                    counts["lines"] += 1
                    counts[split] += 1
                overlay.save(output / "overlays" / f"{key}.jpg", quality=92)
                page_report["lines"] = accepted
                counts["pages"] += 1
            except Exception as exc:  # retain page-level failure for auditing
                excluded.write(json_line({"page_key": key, "reason": "page_processing_error", "detail": str(exc)}))
                page_report.update(status="excluded", reason="page_processing_error", detail=str(exc))
                counts["excluded"] += 1
            finally:
                if document is not None:
                    document.close()
            report["pages"].append(page_report)
    report["counts"] = counts
    (output / "match_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-split", choices=("train", "val"), default="train")
    parser.add_argument("--output", help="output directory (default: data/<source-split>/ocr_lines)")
    parser.add_argument("--max-pages", type=int, help="process only the first N sorted page keys")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--pad-x", type=int, default=4, help="horizontal crop padding in JPG pixels")
    parser.add_argument("--pad-y", type=int, default=3, help="vertical crop padding in JPG pixels")
    parser.add_argument("--aspect-tolerance", type=float, default=0.01, help="max difference between x/y JPG scale")
    parser.add_argument("--overlay-width", type=int, default=2)
    args = parser.parse_args()
    if not 0 <= args.val_ratio < 1:
        parser.error("--val-ratio must be in [0, 1)")
    return args


if __name__ == "__main__":
    result = build(parse_args())
    print(json.dumps(result, ensure_ascii=False))
