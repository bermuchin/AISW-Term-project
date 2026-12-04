"""도구 함수 (학생 구현). 함수 이름·인자·반환 형식은 바꾸지 마세요(harness/tools.py 가 검사합니다)."""
import re


def _clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # 마크다운 표 줄은 행 구조를 유지하면서 공백만 정돈
    if "|" in text and "\n" in text:
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                lines.append(re.sub(r"[ \t]+", " ", stripped))
        return "\n".join(lines).strip()

    cleaned_lines = []
    for line in text.splitlines():
        s = re.sub(r"[ \t]+", " ", line).strip()
        if s:
            cleaned_lines.append(s)
    return "\n".join(cleaned_lines).strip()


def detect_layout(ctx, image_id):
    if "layout" not in ctx.store:
        raw_boxes = ctx.dla.detect(ctx.image) or []
        boxes = sorted(
            raw_boxes,
            key=lambda b: (b["bbox"][1], b["bbox"][0], b["bbox"][3], b["bbox"][2]),
        )
        blocks = [
            {"id": f"b{i}", "label": b["label"], "bbox": b["bbox"]}
            for i, b in enumerate(boxes, 1)
        ]
        ctx.store["layout"] = {
            "page_index": ctx.page_index,
            "width": ctx.width,
            "height": ctx.height,
            "blocks": blocks,
        }
        ctx.store["index"] = {b["id"]: b for b in blocks}
        ctx.store["text"] = {}
    return ctx.store["layout"]


def run_ocr(ctx, image_id, ids):
    if not isinstance(ids, (list, tuple)):
        return {}
    index = ctx.store.get("index", {})
    cache = ctx.store.get("text", {})
    wanted = list(dict.fromkeys(i for i in ids if isinstance(i, str) and i in index))
    unseen = [index[i] for i in wanted if i not in cache]
    if unseen:
        raw_texts = ctx.ocr.read(ctx.image, unseen) or {}
        for k, v in raw_texts.items():
            cache[k] = _clean_text(v)
    return {i: cache.get(i, "") for i in wanted}