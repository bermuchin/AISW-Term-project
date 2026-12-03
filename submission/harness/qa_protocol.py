"""Task 2 (Document QA) 대화 형식과 답 해석. 내부 구현은 수정 가능(파일 이름은 고정).

입력  question.json  {"qid": "...", "key": "<쪽 key>", "question": "..."}
      + Task 1 출력 JSON (outputs/<split>/<key>.json, 학생 시스템이 만든 v1.0 쪽 JSON)
출력  {"qid": "...", "answer": "<짧은 답>", "evidence": ["b7", ...]}   ← evidence 는 그 Task 1 JSON 의 블록 id
정답  (채점용, 비공개) {"qid", "key", "answer", "aliases": [...], "evidence": [{"bbox": [x0,y0,x1,y1], "label"}], "type", "source"}
Qwen 이 받는 것: 시스템 프롬프트 + (Task 1 JSON 전체 + 질문). 도구 없음. 최종 답은 JSON 한 개 {"answer": "...", "evidence": [...]}.
"""
import json
import re

QA_SYSTEM = ('너는 공문서 한 쪽의 구조화 JSON 을 읽고 질문에 답하는 도우미다.\n'
             '입력: ISOFT DLA v1.0 쪽 JSON(blocks 순서 = 읽기 순서, 블록마다 id·label·bbox·text)과 질문.\n'
             '출력: JSON 하나만 답한다: {"answer": "<짧은 답>", "evidence": ["<근거 블록 id>", ...]}\n'
             '- answer 는 문서에 적힌 표현 그대로 짧게 쓴다(문장 말고 값·이름·기간 등).\n'
             '- evidence 에는 답이 적힌 블록의 id 를 쓴다. 답이 문서에 없으면 {"answer": "", "evidence": []}.')


def qa_user_msg(page, question):
    return 'JSON:\n' + json.dumps(page, ensure_ascii=False, separators=(',', ':')) + '\n\n질문: ' + question


def parse_qa(text):
    text = re.sub(r'<think>.*?(?:</think>|$)', '', text or '', flags=re.S)
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.S) or re.search(r'(\{.*\})', text, re.S)
    try:
        o = json.loads(m.group(1)) if m else None
    except Exception:
        o = None
    if not isinstance(o, dict):
        return dict(answer='', evidence=[], parse_ok=False)
    ev = o.get('evidence') if isinstance(o.get('evidence'), list) else []
    return dict(answer=str(o.get('answer') or ''), evidence=[e for e in ev if isinstance(e, str)], parse_ok=True)
