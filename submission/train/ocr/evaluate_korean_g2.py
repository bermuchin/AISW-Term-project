"""Evaluate B0/B1/B2 CRNN checkpoints on the same manifest validation rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from korean_g2_ctc import (CTCConverter, LineDataset, baseline_characters, character_hash,
                            collate_lines, evaluate, load_korean_g2, read_manifest,
                            unsupported_characters)


ROOT = Path(__file__).resolve().parents[3]


def choose_device(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else "cpu" if value == "auto" else value)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "data/train/ocr_lines/manifest.jsonl")
    p.add_argument("--weights", type=Path, required=True, help="B0 korean_g2.pth or a B1/B2 checkpoint")
    p.add_argument("--charset", type=Path, help="charset JSON emitted by finetune_korean_g2.py (required for B2)")
    p.add_argument("--unsupported-only", action="store_true", help="score only rows containing a B0-unsupported character")
    p.add_argument("--max-samples", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--img-h", type=int, default=64)
    p.add_argument("--img-w", type=int, default=600)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", type=Path)
    args = p.parse_args()

    base = baseline_characters()
    chars = json.loads(args.charset.read_text(encoding="utf-8"))["characters"] if args.charset else base
    rows = [r for r in read_manifest(args.manifest) if r["split"] == "val"]
    if args.unsupported_only:
        rows = [r for r in rows if any(c not in base for c in r["text"])]
    if args.max_samples:
        rows = rows[:args.max_samples]
    root = args.manifest.parent
    device = choose_device(args.device)
    model = load_korean_g2(args.weights, chars, expand_prediction=len(chars) != len(base)).to(device)
    loader = DataLoader(LineDataset(root, rows), batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate_lines(args.img_h, args.img_w))
    result = evaluate(model, loader, CTCConverter(chars), device)
    result.update(weights=str(args.weights), charset_size=len(chars), charset_sha256=character_hash(chars),
                  unsupported_only=args.unsupported_only,
                  baseline_unsupported_characters=unsupported_characters(rows, base))
    # Windows legacy consoles cannot print several PDF-layer characters; the
    # persisted report remains UTF-8 while stdout stays portable.
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
