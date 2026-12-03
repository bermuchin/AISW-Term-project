"""ISOFT DLA 출력 JSON v1.0 검사 (외부 라이브러리 없이)."""
LABELS = ('title', 'heading', 'text', 'list', 'table', 'image', 'formula')
PAGE_KEYS = {'schema_version', 'page_index', 'width', 'height', 'blocks'}
BLOCK_KEYS = {'id', 'label', 'bbox', 'text', 'extensions'}


def check(page, ocr=True):
    """오류 목록을 돌려준다(빈 목록 = 통과)."""
    E = []
    if not isinstance(page, dict):
        return ['페이지가 객체가 아님']
    if set(page) != PAGE_KEYS:
        E.append(f'최상위 키는 {sorted(PAGE_KEYS)} 이어야 함: {sorted(page)}')
    if page.get('schema_version') != '1.0':
        E.append('schema_version 은 "1.0"')
    for k in ('page_index', 'width', 'height'):
        if not isinstance(page.get(k), int) or page.get(k) < (0 if k == 'page_index' else 1):
            E.append(f'{k} 정수 아님')
    seen = set()
    for i, b in enumerate(page.get('blocks') or []):
        w = f'blocks[{i}]'
        if not isinstance(b, dict):
            E.append(f'{w} 객체 아님'); continue
        if set(b) - BLOCK_KEYS:
            E.append(f'{w} 허용되지 않은 키 {sorted(set(b) - BLOCK_KEYS)}')
        bid = b.get('id')
        if not (isinstance(bid, str) and bid[:1] == 'b' and bid[1:].isdigit() and bid[1] != '0'):
            E.append(f'{w} id 형식(b1, b2 …) 아님: {bid!r}')
        elif bid in seen:
            E.append(f'{w} id 중복 {bid}')
        seen.add(bid)
        if b.get('label') not in LABELS:
            E.append(f'{w} label 오류 {b.get("label")!r}')
        bb = b.get('bbox')
        if not (isinstance(bb, list) and len(bb) == 4 and all(isinstance(v, int) and 0 <= v <= 1000 for v in bb) and bb[0] < bb[2] and bb[1] < bb[3]):
            E.append(f'{w} bbox 는 0–1000 정수 [x0,y0,x1,y1], x0<x1, y0<y1')
        if ocr and b.get('label') != 'image' and 'text' not in b:
            E.append(f'{w} image 외 블록에는 text 필요')
        if 'text' in b and b['text'] is not None and not isinstance(b['text'], str):
            E.append(f'{w} text 는 문자열 또는 null')
    if not isinstance(page.get('blocks'), list):
        E.append('blocks 는 배열')
    return E
