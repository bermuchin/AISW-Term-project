"""Put in submission/train/. Build a conservative Task 1 LoRA smoke dataset."""
import argparse
import json
import sys
from pathlib import Path

SUB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUB))
from harness.agent import system_prompt, load_config
from harness.protocol import SYSTEM, call_msg, user_msg
from harness.run import load_engines, page_index
from harness.tools import ToolRunner


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--images', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit', type=int, default=24)
    a = p.parse_args()
    if a.limit < 1:
        p.error('--limit must be positive')
    images = sorted(a.images.glob('*.jpg'))[:a.limit]
    if not images:
        p.error('no .jpg input pages')
    _, dla, ocr, tools = load_engines(str(SUB))
    runner = ToolRunner(tools, dla, ocr, lambda k: str(a.images / (k + '.jpg')), page_index)
    system = system_prompt(str(SUB), 'task1', SYSTEM)
    thinking = load_config(str(SUB), 'task1')['enable_thinking']
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + '.tmp')
    counts = dict(pages=0, empty_layout=0, missing_ocr=0, examples=0)
    try:
        with tmp.open('w', encoding='utf-8') as f:
            for path in images:
                k = path.stem
                try:
                    args1 = {'image_id': k}
                    layout_raw = runner.call(k, 'detect_layout', args1)
                    layout = json.loads(layout_raw)
                    blocks = layout['blocks']
                    if not blocks:
                        counts['empty_layout'] += 1
                    ids = [b['id'] for b in blocks if b['label'] != 'image']
                    args2 = {'image_id': k, 'ids': ids}
                    ocr_raw = runner.call(k, 'run_ocr', args2)
                    texts = json.loads(ocr_raw)
                    if any(i not in texts for i in ids):
                        counts['missing_ocr'] += 1
                    page = {'schema_version': '1.0', **layout}
                    page['blocks'] = [dict(b) if b['label'] == 'image' else
                                      dict(b, text=texts.get(b['id'])) for b in blocks]
                    m0 = [{'role': 'system', 'content': system},
                          {'role': 'user', 'content': user_msg(k)}]
                    c1, c2 = call_msg('detect_layout', args1), call_msg('run_ocr', args2)
                    m1 = m0 + [c1, {'role': 'tool', 'content': layout_raw}]
                    m2 = m1 + [c2, {'role': 'tool', 'content': ocr_raw}]
                    final = {'role': 'assistant', 'content': json.dumps(page, ensure_ascii=False, separators=(',', ':'))}
                    for stage, prompt, target in [('layout', m0, c1), ('ocr', m1, c2), ('final', m2, final)]:
                        row = dict(key=k, stage=stage, prompt=prompt, completion=[target],
                                   enable_thinking=thinking, target_policy='tool_copy_smoke_only')
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                        counts['examples'] += 1
                    counts['pages'] += 1
                finally:
                    runner.end_batch()
                    runner.layout.pop(k, None)
                    runner.texts.pop(k, None)
        tmp.replace(a.out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == '__main__':
    main()
