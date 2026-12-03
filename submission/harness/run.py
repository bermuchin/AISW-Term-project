"""Task 1 실행 (qa1.sh 가 부름, 파일 이름·인자·출력 양식 고정, 내부 구현은 수정 가능).

  python -m harness.run --images <jpg 폴더> --out <출력 폴더> [--limit N]
  입력 <images>/<key>.jpg (PDF 한 쪽, key = <문서 id>_<쪽 번호>, 쪽 번호 = page_index)

예시 구현: 쪽마다 Qwen 대화 루프(detect_layout → run_ocr 도구 호출)를 돌리고, Qwen 이 쓴 최종 v1.0 JSON 을 그대로 저장한다.
→ <out>/<key>.json (Qwen 이 쓴 쪽 JSON, 최종 답을 못 내면 파일 없음), <out>/trace.jsonl (도구 호출·반환값 기록, 디버깅용), <out>/run_info.json
DLA·OCR·도구 함수는 submission/engines/{dla,ocr,tools}.py.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import traceback

from .agent import Agent, system_prompt
from .protocol import MAX_TURNS, SYSTEM, call_msg, parse_calls, parse_final, user_msg
from .tools import TOOLS, ToolRunner


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_engines(sub):
    cfg = json.load(open(os.path.join(sub, 'submission.json'), encoding='utf-8'))
    if sub not in sys.path: sys.path.insert(0, sub)
    eng = os.path.join(sub, 'engines'); w = lambda k: os.path.join(sub, 'weights', k)
    dla = load_module(os.path.join(eng, 'dla.py'), 'sub_dla').DLA(w('dla'), cfg)
    ocr = load_module(os.path.join(eng, 'ocr.py'), 'sub_ocr').OCR(w('ocr'), cfg)
    tools = load_module(os.path.join(eng, 'tools.py'), 'sub_tools')
    return cfg, dla, ocr, tools


def page_index(key):
    """쪽 key = <문서 id>_<쪽 번호>. 쪽 번호가 page_index 다."""
    return int(key.rsplit('_', 1)[1])


def run(sub, images, out, limit=None):
    keys = sorted(f[:-4] for f in os.listdir(images) if f.endswith('.jpg'))
    if limit: keys = keys[:limit]
    if not keys: sys.exit(f'{images} 에 쪽 이미지(.jpg)가 없습니다.')
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    cfg, dla, ocr, tools = load_engines(sub)
    agent = Agent(sub, 'task1'); t_load = time.time() - t0
    tr = ToolRunner(tools, dla, ocr, lambda k: os.path.join(images, k + '.jpg'), page_index)
    system = system_prompt(sub, 'task1', SYSTEM)
    bs = agent.batch_size
    traces = []
    for s0 in range(0, len(keys), bs):
        st = [dict(key=k, msgs=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user_msg(k)}],
                   calls=[], final=None, done=False, raw=[], errors=[], t=time.time()) for k in keys[s0:s0 + bs]]
        for turn in range(MAX_TURNS):
            act = [s for s in st if not s['done']]
            if not act: break
            try:
                outs = agent.generate([s['msgs'] for s in act], TOOLS)
            except Exception as e:
                for s in act: s['errors'].append('agent: ' + repr(e)[:300]); s['done'] = True
                traceback.print_exc(); break
            for s, text in zip(act, outs):
                s['raw'].append(text)
                cs = parse_calls(text)
                if not cs:
                    s['final'] = parse_final(text); s['done'] = True; continue
                for name, args in cs:
                    args = dict(args); args['image_id'] = s['key']          # 쪽 하나에 대화 하나: image_id 는 실행기가 고정
                    s['calls'].append(dict(name=name, args=args)); s['msgs'].append(call_msg(name, args))
                    try:
                        res = tr.call(s['key'], name, args)
                    except Exception as e:
                        res = json.dumps({'error': f'{name} 실패: {e!r}'[:300]}, ensure_ascii=False); s['errors'].append(f'{name}: ' + repr(e)[:300])
                    s['msgs'].append({'role': 'tool', 'content': res})
        for s in st:
            k = s['key']
            if s['final'] is not None:
                json.dump(s['final'], open(os.path.join(out, k + '.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            elif os.path.exists(os.path.join(out, k + '.json')):
                os.remove(os.path.join(out, k + '.json'))
            traces.append(dict(key=k, calls=[c['name'] for c in s['calls']], call_args=s['calls'], final_ok=s['final'] is not None,
                               layout=tr.layout.get(k, []), ocr_texts=tr.texts.get(k, {}), errors=s['errors'], turns=len(s['raw']),
                               raw_last=(s['raw'][-1] if s['raw'] else '')[-2000:], sec=round(time.time() - s['t'], 2)))
        tr.end_batch()
        print(f'[task1] {min(s0 + bs, len(keys))}/{len(keys)} {round(time.time() - t0)}s', flush=True)
    with open(os.path.join(out, 'trace.jsonl'), 'w', encoding='utf-8') as f:
        for t in traces: f.write(json.dumps(t, ensure_ascii=False) + '\n')
    info = dict(pages=len(keys), student_id=cfg.get('student_id'), name=cfg.get('name'), load_sec=round(t_load, 1), total_sec=round(time.time() - t0, 1),
                sec_per_page=round((time.time() - t0 - t_load) / len(keys), 2), final_json=sum(t['final_ok'] for t in traces),
                adapter=agent.adapter, custom_system_prompt=system != SYSTEM, agent_config=agent.config)
    json.dump(info, open(os.path.join(out, 'run_info.json'), 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', required=True); ap.add_argument('--out', required=True); ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    run(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(a.images), os.path.abspath(a.out), a.limit)
