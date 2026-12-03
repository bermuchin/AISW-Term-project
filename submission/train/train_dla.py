"""Fine-tune COCO-pretrained YOLO11n for the seven DLA classes at 1024px."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=here / "dla_yolo" / "data.yaml")
    parser.add_argument("--weights", type=Path, default=root / "submission" / "weights" / "dla" / "yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=-1, help="-1 chooses a GPU-safe batch size")
    parser.add_argument("--device", default=None, help="e.g. 0, cpu, or 0,1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=here / "runs")
    parser.add_argument("--name", default="yolo11n_dla")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.is_file():
        raise SystemExit(f"Dataset YAML not found: {args.data}. Run prepare_dla_yolo.py first.")
    if not args.weights.is_file():
        raise SystemExit(f"COCO checkpoint not found: {args.weights}")
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    train_args = dict(data=str(args.data.resolve()), imgsz=1024, epochs=args.epochs, batch=args.batch,
                      workers=args.workers, project=str(args.project.resolve()), name=args.name,
                      patience=args.patience, seed=args.seed, pretrained=True, exist_ok=True)
    if args.device is not None:
        train_args["device"] = args.device
    model.train(**train_args)  # data.yaml declares train for learning and val for validation.
    best = Path(model.trainer.best)
    if not best.is_file():
        raise RuntimeError(f"Ultralytics did not write best checkpoint: {best}")
    destination = args.weights.parent / "yolo11n_finetuned.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    print(f"Fine-tuned checkpoint copied to {destination}")


if __name__ == "__main__":
    main()
