"""Offline CRAFT + B2 korean_g2 OCR engine.

The harness-facing interface stays ``OCR.read(image, blocks) -> {id: text}``.
CRAFT detects text only inside the supplied DLA block crops; B2 recognises the
detected text using its packaged expanded character table.
"""
from __future__ import annotations

import json
from pathlib import Path


def _word_rows(hits):
    """Return CRAFT/EasyOCR hits grouped into visual rows, ordered left-to-right."""
    items = []
    for quad, text, _confidence in hits:
        if not text or not quad:
            continue
        xs, ys = zip(*quad)
        items.append(((max(ys) + min(ys)) / 2, max(1, max(ys) - min(ys)), min(xs), text))
    rows = []
    for item in sorted(items, key=lambda value: (value[0], value[2])):
        if not rows or abs(item[0] - rows[-1][0]) > .45 * min(item[1], rows[-1][1]):
            rows.append((item[0], item[1], [item]))
        else:
            center, height, words = rows[-1]
            rows[-1] = ((center * len(words) + item[0]) / (len(words) + 1), max(height, item[1]), words + [item])
    return rows


def _lines(hits):
    return "\n".join(" ".join(word[3] for word in sorted(row[2], key=lambda item: item[2])) for row in _word_rows(hits))


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").strip()


def _markdown_table(hits):
    """Render CRAFT word boxes in y/x order as a rectangular GFM table.

    CRAFT supplies text boxes, not semantic table-cell borders. Each detected
    word box is therefore a column candidate; rows are grouped by y coordinate
    and all rows padded to a common column count. This preserves visual row and
    column order while always yielding valid GFM.
    """
    rows = _word_rows(hits)
    if not rows:
        return ""
    cells = [[_markdown_cell(word[3]) for word in sorted(row[2], key=lambda item: item[2])] for row in rows]
    width = max(map(len, cells))
    cells = [row + [""] * (width - len(row)) for row in cells]
    render = lambda row: "| " + " | ".join(row) + " |"
    return "\n".join([render(cells[0]), "| " + " | ".join(["---"] * width) + " |", *map(render, cells[1:])])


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
