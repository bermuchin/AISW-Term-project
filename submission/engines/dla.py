"""YOLO11 DLA engine. Keeps the harness-facing ``DLA.detect(image)`` API."""
from pathlib import Path
import math
import os


LABELS = ("title", "heading", "text", "list", "table", "image", "formula")


class DLA:
    def __init__(self, weights_dir, cfg):
        folder = Path(weights_dir).resolve()
        candidates = (folder / "yolo11n_finetuned.pt", folder / "best.pt", folder / "yolo11n.pt")
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"No YOLO checkpoint in {folder}; expected one of: " +
                                    ", ".join(candidate.name for candidate in candidates))
        os.environ["YOLO_OFFLINE"] = "1"
        from ultralytics import YOLO
        self.model = YOLO(str(path), task="detect")
        dla_cfg = cfg.get("dla", {}) if isinstance(cfg, dict) else {}
        self.confidence = float(dla_cfg.get("confidence", 0.25))

    def detect(self, image):
        width, height = image.size
        result = self.model.predict(image, imgsz=1024, conf=self.confidence, verbose=False)[0]
        names = result.names
        output = []
        for box in result.boxes:
            xyxy = box.xyxy[0].tolist()
            if len(xyxy) != 4 or not all(math.isfinite(value) for value in xyxy):
                continue
            class_id = int(box.cls.item())
            label = names.get(class_id) if isinstance(names, dict) else names[class_id]
            if label not in LABELS:
                continue
            x0, y0, x1, y1 = xyxy
            bbox = [
                max(0, min(1000, math.floor(x0 * 1000 / width))),
                max(0, min(1000, math.floor(y0 * 1000 / height))),
                max(0, min(1000, math.ceil(x1 * 1000 / width))),
                max(0, min(1000, math.ceil(y1 * 1000 / height))),
            ]
            if bbox[0] < bbox[2] and bbox[1] < bbox[3]:
                output.append({"label": label, "bbox": bbox})
        return output
