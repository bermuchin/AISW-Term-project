"""Fine-tune EasyOCR korean_g2 as B1 (fixed charset) or B2 (expanded charset)."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import CTCLoss
from torch.optim import AdamW
from torch.utils.data import DataLoader

from korean_g2_ctc import (CTCConverter, LineDataset, baseline_characters, character_hash,
                            collate_lines, evaluate, load_korean_g2, read_manifest,
                            save_easyocr_checkpoint, unsupported_characters)


ROOT = Path(__file__).resolve().parents[3]


def device_for(value: str) -> torch.device:
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else "cpu" if value == "auto" else value)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("b1", "b2"), required=True)
    p.add_argument("--manifest", type=Path, default=ROOT / "data/train/ocr_lines/manifest.jsonl")
    p.add_argument("--base-weights", type=Path, default=ROOT / "submission/weights/ocr/korean_g2.pth")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--max-train-samples", type=int, help="deterministic smoke-test cap")
    p.add_argument("--max-val-samples", type=int)
    p.add_argument("--img-h", type=int, default=64)
    p.add_argument("--img-w", type=int, default=600)
    p.add_argument("--max-label-length", type=int, default=120)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        p.error("epochs and batch-size must be positive")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    all_rows = read_manifest(args.manifest)
    base = baseline_characters()
    raw_train = [r for r in all_rows if r["split"] == "train"]
    added = unsupported_characters(raw_train, base) if args.variant == "b2" else []
    chars = base + "".join(added)
    known = set(chars)
    # B1's fixed converter cannot encode unsupported labels; report their count
    # rather than silently replacing/deleting their characters.
    train = [r for r in raw_train if all(c in known for c in r["text"]) and len(r["text"]) <= args.max_label_length]
    excluded = len(raw_train) - len(train)
    if args.max_train_samples:
        train = train[:args.max_train_samples]
    val = [r for r in all_rows if r["split"] == "val"]
    if args.max_val_samples:
        val = val[:args.max_val_samples]
    if not train:
        raise ValueError("no encodable training rows")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "charset.json").write_text(json.dumps({"variant": args.variant, "characters": chars,
        "added_characters": added, "sha256": character_hash(chars)}, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "dataset_summary.json").write_text(json.dumps({"raw_train_rows": len(raw_train),
        "used_train_rows": len(train), "excluded_train_rows": excluded, "added_character_count": len(added),
        "added_characters": added, "val_rows": len(val)}, ensure_ascii=False, indent=2), encoding="utf-8")

    device = device_for(args.device)
    model = load_korean_g2(args.base_weights, chars, expand_prediction=args.variant == "b2").to(device)
    converter = CTCConverter(chars)
    train_loader = DataLoader(LineDataset(args.manifest.parent, train), batch_size=args.batch_size, shuffle=True,
        num_workers=0, collate_fn=collate_lines(args.img_h, args.img_w))
    val_loader = DataLoader(LineDataset(args.manifest.parent, val), batch_size=args.batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_lines(args.img_h, args.img_w))
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    criterion = CTCLoss(blank=0, zero_infinity=True)
    log: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = batches = 0
        for images, texts in train_loader:
            targets, target_lengths = converter.encode(texts)
            images, targets = images.to(device), targets.to(device)
            logits = model(images, text=None).log_softmax(2).transpose(0, 1)
            input_lengths = torch.full((images.size(0),), logits.size(0), dtype=torch.long, device=device)
            loss = criterion(logits, targets, input_lengths, target_lengths.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_total += loss.item()
            batches += 1
        metrics = evaluate(model, val_loader, converter, device)
        entry = {"epoch": epoch, "train_ctc_loss": loss_total / batches, **metrics}
        log.append(entry)
        print(json.dumps(entry, ensure_ascii=False))
        save_easyocr_checkpoint(args.output_dir / "last.pth", model)
    (args.output_dir / "history.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
