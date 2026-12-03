"""Task 2 실행 (qa2.sh 가 부름, 파일 이름·인자·출력 양식 고정, 내부 구현은 수정 가능).

  python -m harness.run_qa --questions <질문 jsonl> --task1 <쪽 JSON 폴더> --out <출력 폴더>
  질문 한 줄 = {"qid", "key", "question"}, 쪽 JSON = <task1>/<key>.json

예시 구현: 질문마다 쪽 JSON + 질문을 Qwen 에 넣어 답 JSON 을 받는다.
→ <out>/answers.jsonl  {"qid","answer","evidence"} 질문마다 한 줄 (+ trace.jsonl, run_info.json)
"""
import argparse
import json
import os
import sys
import time

from .agent import Agent, system_prompt
from .qa_protocol import QA_SYSTEM, parse_qa, qa_user_msg


def read_questions(qf):
    if qf.endswith('.jsonl'):
        return [json.loads(l) for l in open(qf, encoding='utf-8') if l.strip()]
    o = json.load(open(qf, encoding='utf-8'))
    return o if isinstance(o, list) else [o]


def run(sub, questions, task1, out):
    Q = read_questions(questions)
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(sub, 'submission.json'), encoding='utf-8'))
    if sub not in sys.path: sys.path.insert(0, sub)
    t0 = time.time()
    agent = Agent(sub, 'qa')
    system = system_prompt(sub, 'qa', QA_SYSTEM)
    bs = agent.batch_size
    res, trace = [], []
    for i in range(0, len(Q), bs):
        batch = Q[i:i + bs]; msgs = []
        for q in batch:
            f = os.path.join(task1, q['key'] + '.json')
            page = json.load(open(f, encoding='utf-8')) if os.path.exists(f) else dict(schema_version='1.0', page_index=0, width=1, height=1, blocks=[])
            msgs.append([{'role': 'system', 'content': system}, {'role': 'user', 'content': qa_user_msg(page, q['question'])}])
        try:
            outs = agent.generate(msgs, [])
        except Exception as e:
            outs = [''] * len(batch); print('agent error', repr(e)[:200], flush=True)
        for q, o in zip(batch, outs):
            p = parse_qa(o); res.append(dict(qid=q['qid'], answer=p['answer'], evidence=p['evidence']))
            trace.append(dict(qid=q['qid'], key=q['key'], parse_ok=p['parse_ok'], raw=(o or '')[:1000]))
    with open(os.path.join(out, 'answers.jsonl'), 'w', encoding='utf-8') as f:
        for r in res: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    with open(os.path.join(out, 'trace.jsonl'), 'w', encoding='utf-8') as f:
        for r in trace: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    info = dict(questions=len(Q), total_sec=round(time.time() - t0, 1), format_ok=sum(t['parse_ok'] for t in trace),
                student_id=cfg.get('student_id'), name=cfg.get('name'), adapter=agent.adapter,
                custom_system_prompt=system != QA_SYSTEM, agent_config=agent.config)
    json.dump(info, open(os.path.join(out, 'run_info.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--questions', required=True); ap.add_argument('--task1', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    run(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(a.questions), os.path.abspath(a.task1), os.path.abspath(a.out))
