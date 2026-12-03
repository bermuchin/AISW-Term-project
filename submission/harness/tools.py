"""도구 정의. Qwen 이 부르는 함수 두 개와 반환값 검사·기록. 내부 구현은 수정 가능(파일 이름은 고정).
함수의 안쪽은 submission/engines/tools.py 에 있다. 실행기(run.py)는 그 함수를 부르고 반환값을 검사·기록해 대화에 넣는다.

  detect_layout(image_id) → {"page_index": int, "width": int, "height": int,
                             "blocks": [{"id": "b1", "label": "<라벨 7종>", "bbox": [x0, y0, x1, y1]}, ...]}   (bbox 0–1000 정수, id 유일)
  run_ocr(image_id, ids)  → {"b3": "글자", ...}   (detect_layout 이 준 id 만, 값은 문자열)
"""
import json
from PIL import Image

from .schema import LABELS

TOOLS = [
    {'type': 'function', 'function': {'name': 'detect_layout', 'description': '쪽 이미지의 쪽 정보(page_index, width, height)와 레이아웃 블록(id, label, bbox 0–1000)을 돌려준다.',
                                      'parameters': {'type': 'object', 'properties': {'image_id': {'type': 'string', 'description': '쪽 이미지 id'}}, 'required': ['image_id']}}},
    {'type': 'function', 'function': {'name': 'run_ocr', 'description': '지정한 블록들의 글자를 읽는다. {블록 id: 글자}를 돌려준다.',
                                      'parameters': {'type': 'object', 'properties': {'image_id': {'type': 'string'},
                                                                                     'ids': {'type': 'array', 'items': {'type': 'string'}, 'description': '읽을 블록 id 목록'}},
                                                     'required': ['image_id', 'ids']}}},
]
TOOL_NAMES = ('detect_layout', 'run_ocr')
J = lambda o: json.dumps(o, ensure_ascii=False, separators=(',', ':'))


class Ctx:
    """학생 도구 함수에 넘기는 쪽 정보. image(PIL), page_index, width, height, dla·ocr(학생 엔진), store(쪽마다 자유롭게 쓰는 dict)."""
    def __init__(self, key, path, page_index, dla, ocr):
        self.key, self.path, self.page_index, self.dla, self.ocr = key, path, page_index, dla, ocr
        self._im = None; self.store = {}
        self.width, self.height = Image.open(path).size

    @property
    def image(self):
        if self._im is None: self._im = Image.open(self.path).convert('RGB')
        return self._im


def check_layout(r, ctx):
    if not isinstance(r, dict): raise ValueError('detect_layout 은 dict 를 돌려줘야 함')
    for k in ('page_index', 'width', 'height'):
        if not isinstance(r.get(k), int): raise ValueError(f'detect_layout 반환에 정수 {k} 필요')
    B = r.get('blocks')
    if not isinstance(B, list): raise ValueError('detect_layout 반환에 blocks 배열 필요')
    seen, out = set(), []
    for b in B:
        i, lab, bb = b.get('id'), b.get('label'), b.get('bbox')
        if not (isinstance(i, str) and i[:1] == 'b' and i[1:].isdigit()) or i in seen: raise ValueError(f'블록 id 오류(b1, b2 … 유일): {i!r}')
        if lab not in LABELS: raise ValueError(f'라벨 오류: {lab!r}')
        if not (isinstance(bb, list) and len(bb) == 4 and all(isinstance(v, int) and 0 <= v <= 1000 for v in bb) and bb[0] < bb[2] and bb[1] < bb[3]):
            raise ValueError(f'bbox 오류(0–1000 정수, x0<x1, y0<y1): {i} {bb!r}')
        seen.add(i); out.append(dict(id=i, label=lab, bbox=bb))
    return dict(page_index=r['page_index'], width=r['width'], height=r['height'], blocks=out)


def check_ocr(r, known):
    if not isinstance(r, dict): raise ValueError('run_ocr 은 dict {id: 글자} 를 돌려줘야 함')
    return {i: ('' if t is None else str(t)) for i, t in r.items() if i in known}


class ToolRunner:
    """학생 도구 함수(tools 모듈)를 부르고, 반환값을 검사·기록해 대화용 문자열로 돌려준다(형식 고정)."""
    def __init__(self, tools_mod, dla, ocr, image_path, page_index):
        self.mod, self.dla, self.ocr, self.image_path, self.page_index = tools_mod, dla, ocr, image_path, page_index
        self.ctx, self.layout, self.texts = {}, {}, {}

    def _ctx(self, key):
        if key not in self.ctx: self.ctx[key] = Ctx(key, self.image_path(key), self.page_index(key), self.dla, self.ocr)
        return self.ctx[key]

    def end_batch(self):
        """한 묶음(batch)의 쪽들이 끝나면 쪽별 ctx(이미지·store)를 비운다. 같은 쪽의 store 는 그 쪽 대화가 끝날 때까지 유지된다."""
        self.ctx = {}

    def call(self, key, name, args):
        c = self._ctx(key)
        if name == 'detect_layout':
            r = check_layout(self.mod.detect_layout(c, key), c); self.layout[key] = r['blocks']
            return J(r)
        if name == 'run_ocr':
            ids = [i for i in (args.get('ids') if isinstance(args.get('ids'), list) else []) if isinstance(i, str)]
            known = {b['id'] for b in self.layout.get(key, [])}
            r = check_ocr(self.mod.run_ocr(c, key, ids), known); self.texts.setdefault(key, {}).update(r)
            return J(r)
        return J({'error': f'unknown tool {name}'})
