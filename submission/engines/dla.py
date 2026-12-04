"""YOLO11 DLA engine. Keeps the harness-facing ``DLA.detect(image)`` API."""
from pathlib import Path
import math
import os


LABELS = ("title", "heading", "text", "list", "table", "image", "formula")


def _box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _iou_and_ioa(a, b):
    inter_x0 = max(a[0], b[0])
    inter_y0 = max(a[1], b[1])
    inter_x1 = min(a[2], b[2])
    inter_y1 = min(a[3], b[3])
    if inter_x1 <= inter_x0 or inter_y1 <= inter_y0:
        return 0.0, 0.0
    inter = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
    area_a = _box_area(a)
    area_b = _box_area(b)
    union = area_a + area_b - inter
    iou = inter / union if union > 0 else 0.0
    min_area = min(area_a, area_b)
    ioa = inter / min_area if min_area > 0 else 0.0
    return iou, ioa


class DLA:
    def __init__(self, weights_dir, cfg):
        folder = Path(weights_dir).resolve()
        candidates = (folder / "yolo11n_finetuned.pt", folder / "best.pt", folder / "yolo11n.pt")
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"No YOLO checkpoint in {folder}; expected one of: "
                + ", ".join(candidate.name for candidate in candidates)
            )
        os.environ["YOLO_OFFLINE"] = "1"
        from ultralytics import YOLO

        self.model = YOLO(str(path), task="detect")
        dla_cfg = cfg.get("dla", {}) if isinstance(cfg, dict) else {}
        self.confidence = float(dla_cfg.get("confidence", 0.25))
        self.iou_threshold = float(dla_cfg.get("iou_threshold", 0.55))
        self.contain_threshold = float(dla_cfg.get("contain_threshold", 0.85))
        self.min_side = int(dla_cfg.get("min_side", 8))
        self.min_area = int(dla_cfg.get("min_area", 200))

    def detect(self, image):
        width, height = image.size
        if width <= 0 or height <= 0:
            return []

        result = self.model.predict(image, imgsz=1024, conf=self.confidence, verbose=False)[0]
        names = result.names
        candidates = []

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
            w_box = bbox[2] - bbox[0]
            h_box = bbox[3] - bbox[1]
            area = w_box * h_box

            if w_box < self.min_side or h_box < self.min_side or area < self.min_area:
                continue
            # 페이지 전체를 덮는 비정상 박스 필터링(이미지가 아닌 경우)
            if area > 930_000 and label != "image":
                continue

            conf = float(box.conf.item()) if getattr(box, "conf", None) is not None else 0.0
            candidates.append({"label": label, "bbox": bbox, "area": area, "conf": conf})

        # 신뢰도 높은 순으로 정렬 후 겹치는 중복 박스 제거
        candidates.sort(key=lambda item: (-item["conf"], -item["area"]))
        kept = []
        for item in candidates:
            duplicate = False
            for prev in kept:
                iou, ioa = _iou_and_ioa(item["bbox"], prev["bbox"])
                if iou >= self.iou_threshold or ioa >= self.contain_threshold:
                    duplicate = True
                    break
            if not duplicate:
                kept.append(item)

        return [{"label": item["label"], "bbox": item["bbox"]} for item in kept]