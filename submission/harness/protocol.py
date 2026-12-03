"""Task 1 대화 형식·도구 호출 해석·최종 답 해석. 내부 구현은 수정 가능(파일 이름은 고정).

최종 답 = Qwen 이 쓴 ISOFT DLA v1.0 쪽 JSON 한 개(그대로 저장·채점):
  {"schema_version":"1.0","page_index":…,"width":…,"height":…,"blocks":[{"id","label","bbox","text"}, …]}
  blocks 순서 = 읽기 순서. bbox 는 detect_layout 값, text 는 run_ocr 글자를 그대로 쓴다(채점기가 대조). image 블록은 text 없음.
"""
import json
import re

SYSTEM = ('너는 공문서 쪽 이미지를 구조화하는 도우미다. 이미지는 직접 볼 수 없고 도구로만 본다.\n'
          '1) detect_layout 으로 쪽 정보와 블록(id·라벨·bbox)을 받는다. 2) run_ocr 로 글이 있는 블록의 글자를 읽는다.\n'
          '3) 마지막에 ISOFT DLA v1.0 JSON 하나만 답한다: {"schema_version":"1.0","page_index":…,"width":…,"height":…,'
          '"blocks":[{"id":"b3","label":"title","bbox":[x0,y0,x1,y1],"text":"…"}, …]}\n'
          '- blocks 순서가 원문 읽기 순서다. 같은 내용을 겹쳐 잡은 블록은 하나만 남기고, 반복 로고·쪽 번호는 뺀다.\n'
          '- label 은 title, heading, text, list, table, image, formula 중 하나다. bbox 는 detect_layout 값, text 는 run_ocr 글자를 그대로 쓴다. image 블록에는 text 를 쓰지 않는다.')
MAX_TURNS = 6


def user_msg(key):
    return f'image_id: {key}\n이 쪽을 가이드라인 JSON으로 만들어라.'


def call_msg(name, args):
    return {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': name, 'arguments': args}}]}


HC = re.compile(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', re.S)          # Qwen3 (hermes JSON) 형식
THINK = re.compile(r'<think>.*?(?:</think>|$)', re.S)                       # 생각 모드 내용(끝나지 않은 것 포함)은 답으로 보지 않음


def parse_calls(text):
    out = []
    for body in HC.findall(THINK.sub('', text or '')):
        try:
            o = json.loads(body); a = o.get('arguments', {})
            if isinstance(a, str): a = json.loads(a)
            out.append((o['name'], a if isinstance(a, dict) else {}))
        except Exception:
            pass
    return out


def parse_final(text):
    """Qwen 의 최종 답에서 JSON 객체 하나를 꺼낸다(고치지 않고 그대로). 실패하면 None."""
    text = THINK.sub('', text or '')
    m = re.search(r'```(?:json)?\s*(\{.*\})\s*```', text, re.S) or re.search(r'(\{.*\})', text, re.S)
    if not m: return None
    try:
        o = json.loads(m.group(1))
    except Exception:
        return None
    return o if isinstance(o, dict) else None
