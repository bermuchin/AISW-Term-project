"""Shared EasyOCR korean_g2 CTC utilities for baseline, B1, and B2.

This module deliberately uses EasyOCR's generation-2 VGG recognizer instead
of a look-alike architecture.  Saved checkpoints retain the ``module.``
prefix expected by EasyOCR.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Iterable

import torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset


def baseline_characters() -> str:
    from easyocr.config import recognition_models
    return recognition_models["gen2"]["korean_g2"]["characters"]


def read_manifest(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def unsupported_characters(rows: Iterable[dict], characters: str) -> list[str]:
    known = set(characters)
    return sorted({char for row in rows for char in row["text"] if char not in known})


def character_hash(characters: str) -> str:
    return hashlib.sha256(characters.encode("utf-8")).hexdigest()


def make_model(num_classes: int) -> nn.Module:
    from easyocr.model.vgg_model import Model
    return Model(input_channel=1, output_channel=256, hidden_size=256, num_class=num_classes)


def _without_module_prefix(state: dict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((key.removeprefix("module."), value) for key, value in state.items())


def load_korean_g2(checkpoint: Path, characters: str, *, expand_prediction: bool) -> nn.Module:
    """Load original korean_g2; optionally append freshly initialised CTC rows.

    Class index 0 is CTC blank.  Because B2 appends characters after the exact
    B0 string, indices 0..1008 retain their original meaning.  Their Prediction
    weights *and biases* are copied explicitly; only appended rows keep their
    fresh Linear initialisation.
    """
    source = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = _without_module_prefix(source)
    old_classes = source["Prediction.weight"].shape[0]
    wanted_classes = len(characters) + 1
    if wanted_classes < old_classes or (wanted_classes != old_classes and not expand_prediction):
        raise ValueError("character list does not match korean_g2; B1 must use the original list")
    model = make_model(wanted_classes)
    non_prediction = OrderedDict((key, value) for key, value in source.items() if not key.startswith("Prediction."))
    model.load_state_dict(non_prediction, strict=False)
    with torch.no_grad():
        # The first old_classes rows include index 0 (the CTC blank).
        model.Prediction.weight[:old_classes].copy_(source["Prediction.weight"])
        model.Prediction.bias[:old_classes].copy_(source["Prediction.bias"])
    return model


class CTCConverter:
    def __init__(self, characters: str):
        self.characters = characters
        self.index = {char: i + 1 for i, char in enumerate(characters)}

    def encode(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([self.index[char] for text in texts for char in text], dtype=torch.long),
            torch.tensor([len(text) for text in texts], dtype=torch.long),
        )

    def decode(self, logits: torch.Tensor) -> list[str]:
        indices = logits.argmax(dim=2).transpose(0, 1).detach().cpu().tolist()
        decoded: list[str] = []
        for sequence in indices:
            previous, chars = -1, []
            for value in sequence:
                if value != 0 and value != previous:
                    chars.append(self.characters[value - 1])
                previous = value
            decoded.append("".join(chars))
        return decoded


class LineDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict]):
        self.root, self.rows = root, rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Image.Image, str]:
        row = self.rows[index]
        # Copy detaches the decoded pixels from the file handle before batching.
        with Image.open(self.root / row["image_path"]) as image:
            return image.convert("L").copy(), row["text"]


def collate_lines(img_h: int, img_w: int):
    from easyocr.recognition import AlignCollate
    image_collate = AlignCollate(imgH=img_h, imgW=img_w, keep_ratio_with_pad=True)

    def collate(batch: list[tuple[Image.Image, str]]) -> tuple[torch.Tensor, list[str]]:
        images, texts = zip(*batch)
        return image_collate(images), list(texts)

    return collate


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


@torch.inference_mode()
def evaluate(model: nn.Module, loader, converter: CTCConverter, device: torch.device) -> dict:
    model.eval()
    edits = chars = exact = rows = 0
    for images, targets in loader:
        logits = model(images.to(device), text=None).log_softmax(2).transpose(0, 1)
        predictions = converter.decode(logits)
        for target, prediction in zip(targets, predictions):
            edits += levenshtein(target, prediction)
            chars += len(target)
            exact += target == prediction
            rows += 1
    return {"rows": rows, "characters": chars, "edits": edits, "cer": edits / chars if chars else None,
            "exact_line_accuracy": exact / rows if rows else None}


def save_easyocr_checkpoint(path: Path, model: nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = model.module.state_dict() if isinstance(model, nn.DataParallel) else model.state_dict()
    torch.save(OrderedDict((f"module.{key}", value.detach().cpu()) for key, value in state.items()), path)
