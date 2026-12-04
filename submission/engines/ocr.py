from __future__ import annotations

import json
import re
from pathlib import Path


def _clean_line_text(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    if not cleaned or re.fullmatch(r"[-_=~.*·•]+", cleaned):
        return ""
    return cleaned


def _word_rows(hits):
    """Return CRAFT/EasyOCR hits grouped into visual rows, ordered left-to-right."""
    items = []
    for quad, text, confidence in hits:
        if not text or not quad:
            continue
        cleaned = _clean_line_text(text)
        if not cleaned:
            continue
        if confidence is not None and float(confidence) < 0.15 and len(cleaned) <= 1:
            continue
        xs, ys = zip(*quad)
        y_center = (max(ys) + min(ys)) / 2.0
        box_h = max(4.0, max(ys) - min(ys))
        items.append((y_center, box_h, min(xs), cleaned))

    rows = []
    for item in sorted(items, key=lambda value: (value[0], value[2])):
        if not rows:
            rows.append((item[0], item[1], [item]))
            continue
        prev_y, prev_h, prev_words = rows[-1]
        tol = max(6.0, 0.52 * min(item[1], prev_h))
        if abs(item[0] - prev_y) > tol:
            rows.append((item[0], item[1], [item]))
        else:
            new_cnt = len(prev_words) + 1
            new_y = (prev_y * len(prev_words) + item[0]) / new_cnt
            new_h = max(prev_h, item[1])
            rows[-1] = (new_y, new_h, prev_words + [item])
    return rows


def _lines(hits):
    rows = _word_rows(hits)
    out_lines = []
    for row in rows:
        ordered = sorted(row[2], key=lambda item: item[2])
        line = _clean_line_text(" ".join(word[3] for word in ordered))
        if line:
            out_lines.append(line)
    return "\n".join(out_lines)


def _markdown_table(hits):
    """Render CRAFT word boxes in y/x order as a rectangular GFM table."""
    rows = _word_rows(hits)
    if not rows:
        return ""

    # 각 단어의 대략적인 중심 x 좌표로 열 앵커를 묶음
    word_centers = []
    for row in rows:
        for word in row[2]:
            # word = (y_center, box_h, min_x, text)
            approx_x_center = word[2] + max(10.0, len(word[3]) * 6.0)
            word_centers.append(approx_x_center)

    if not word_centers:
        return ""

    col_tol = 35.0
    col_clusters = []
    for xc in sorted(word_centers):
        if not col_clusters or abs(xc - col_clusters[-1][-1]) > col_tol:
            col_clusters.append([xc])
        else:
            col_clusters[-1].append(xc)
    col_anchors = [sum(c) / len(c) for c in col_clusters]
    num_cols = max(1, len(col_anchors))

    grid = []
    for row in rows:
        row_cells = [""] * num_cols
        for word in sorted(row[2], key=lambda item: item[2]):
            xc = word[2] + max(10.0, len(word[3]) * 6.0)
            best_col = min(range(num_cols), key=lambda idx: abs(xc - col_anchors[idx]))
            val = _markdown_cell(_clean_line_text(word[3]))
            if not val:
                continue
            if row_cells[best_col]:
                row_cells[best_col] = f"{row_cells[best_col]} {val}".strip()
            else:
                row_cells[best_col] = val
        if any(cell for cell in row_cells):
            grid.append(row_cells)

    if not grid:
        return ""

    render = lambda r: "| " + " | ".join(r) + " |"
    return "\n".join([render(grid[0]), "| " + " | ".join(["---"] * num_cols) + " |", *map(render, grid[1:])])

def _markdown_cell(value: str) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"\s+", " ", str(value)).strip()
    return cleaned.replace("|", r"\|")

class OCR:
    def __init__(self, weights_dir, cfg):
        folder = Path(weights_dir).resolve()
        required = ("craft_mlt_25k.pth", "korean_g2_b2.pth", "korean_g2_b2_charset.json")
        missing = [name for name in required if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing packaged OCR file(s) in {folder}: {', '.join(missing)}")
        charset = json.loads((folder / "korean_g2_b2_charset.json").read_text(encoding="utf-8"))
        self.characters = charset.get("characters")
        if not isinstance(self.characters, str) or not self.characters:
            raise ValueError("korean_g2_b2_charset.json must contain a non-empty 'characters' string")

        import easyocr
        import torch
        from easyocr.recognition import get_recognizer

        # recognizer=False prevents a standard-model fallback/download. CRAFT
        # still loads from the packaged craft_mlt_25k.pth, then B2 is installed
        # with its exact CTC character table.
        self.reader = easyocr.Reader(
            ["ko", "en"], detect_network="craft", recognizer=False,
            model_storage_directory=str(folder), user_network_directory=str(folder),
            download_enabled=False, gpu=torch.cuda.is_available(), verbose=False,
        )
        dictionaries = {lang: str(Path(easyocr.__file__).resolve().parent / "dict" / f"{lang}.txt") for lang in ("ko", "en")}
        self.reader.recognizer, self.reader.converter = get_recognizer(
            "generation2", {"input_channel": 1, "output_channel": 256, "hidden_size": 256},
            self.characters, {}, dictionaries, str(folder / "korean_g2_b2.pth"),
            device=self.reader.device, quantize=False,
        )
        # recognize() suppresses characters outside lang_char. Keep every B2
        # logit decodable, including chars added during B2 fine-tuning.
        self.reader.character = self.characters
        self.reader.lang_char = self.characters

    def read(self, image, blocks):
        import numpy as np

        width, height = image.size
        out = {}
        for block in blocks or ():
            block_id = block.get("id")
            if not isinstance(block_id, str):
                continue
            text = ""
            bbox = block.get("bbox")
            if block.get("label") != "image" and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                left, top, right, bottom = (int(value) for value in bbox)
                crop_box = (max(0, left * width // 1000), max(0, top * height // 1000),
                            min(width, (right * width + 999) // 1000), min(height, (bottom * height + 999) // 1000))
                if crop_box[0] < crop_box[2] and crop_box[1] < crop_box[3]:
                    hits = self.reader.readtext(np.asarray(image.crop(crop_box).convert("L")), detail=1, paragraph=False)
                    text = _markdown_table(hits) if block.get("label") == "table" else _lines(hits)
            out[block_id] = text
        return out