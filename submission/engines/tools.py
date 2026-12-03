"""도구 함수 (학생 구현). 함수 이름·인자·반환 형식은 바꾸지 마세요(harness/tools.py 가 검사합니다).

Qwen 이 detect_layout / run_ocr 를 호출하면 실행기가 아래 함수를 부르고, 반환값을 검사해 JSON 문자열로 대화에 넣습니다.
ctx (harness.tools.Ctx):
  ctx.image        쪽 이미지 (PIL.Image, RGB)
  ctx.page_index   원본 파일의 쪽 번호(0부터), ctx.width / ctx.height  이미지 픽셀 크기
  ctx.dla, ctx.ocr 학생 엔진(engines/dla.py 의 DLA, engines/ocr.py 의 OCR 객체)
  ctx.store        이 쪽 동안 유지되는 dict (예: detect_layout 결과를 저장해 두고 run_ocr 에서 사용)
"""

"""One Ctx and cache per page (owned by harness.tools.ToolRunner)."""


def detect_layout(ctx, image_id):
    if 'layout' not in ctx.store:
        boxes = sorted(ctx.dla.detect(ctx.image), key=lambda b: (b['bbox'][1], b['bbox'][0], b['bbox'][3], b['bbox'][2]))
        blocks = [dict(id=f'b{i}', label=b['label'], bbox=b['bbox']) for i, b in enumerate(boxes, 1)]
        ctx.store['layout'] = dict(page_index=ctx.page_index, width=ctx.width, height=ctx.height, blocks=blocks)
        ctx.store['index'] = {b['id']: b for b in blocks}
        ctx.store['text'] = {}
    return ctx.store['layout']


def run_ocr(ctx, image_id, ids):
    if not isinstance(ids, (list, tuple)):
        return {}
    index = ctx.store.get('index', {})
    cache = ctx.store.get('text', {})
    wanted = dict.fromkeys(i for i in ids if isinstance(i, str) and i in index)
    unseen = [index[i] for i in wanted if i not in cache]
    if unseen:
        cache.update(ctx.ocr.read(ctx.image, unseen))
    return {i: cache[i] for i in wanted}
