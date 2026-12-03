"""Qwen 에이전트: Qwen3-0.6B + 어댑터로 "다음 응답 텍스트"를 만든다. 내부 구현은 수정 가능(파일 이름은 고정).

이 예시에서 쓰는 파일 (모두 submission/ 안, 없으면 기본값):
  weights/agent/            Task 1 어댑터 (PEFT/LoRA, adapter_config.json). 없으면 기반 Qwen 그대로.
  weights/agent/qa/         Task 2 어댑터 (선택). 없으면 Task 1 어댑터를 그대로 쓴다.
  prompts/system.txt        Task 1 시스템 프롬프트 (선택). 없으면 harness/protocol.py 의 SYSTEM.
  prompts/qa_system.txt     Task 2 시스템 프롬프트 (선택). 없으면 harness/qa_protocol.py 의 QA_SYSTEM.
  agent_config.json         생성 설정 (선택). {"task1": {...}, "qa": {...}}, 항목은 아래 SETTINGS. 적지 않은 항목은 DEFAULTS.
기반 모델은 환경변수 AISW_QWEN 의 Qwen3-0.6B.
"""
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 이 예시가 agent_config.json 에서 읽는 항목: 이름 → (형식, 최솟값, 최댓값). 범위가 None 이면 제한 없음.
SETTINGS = {
    'enable_thinking':      (bool, None, None),   # Qwen3 생각 모드. 켜면 <think>…</think> 도 max_new_tokens 안에서 생성됨
    'do_sample':            (bool, None, None),   # False = 탐욕 생성
    'temperature':          (float, 0.0, 5.0),
    'top_p':                (float, 0.0, 1.0),
    'top_k':                (int, 0, 1000),
    'min_p':                (float, 0.0, 1.0),
    'repetition_penalty':   (float, 0.5, 3.0),
    'no_repeat_ngram_size': (int, 0, 100),
    'num_beams':            (int, 1, 4),
    'length_penalty':       (float, -5.0, 5.0),
    'max_new_tokens':       (int, 1, None),       # 최댓값은 MAX_NEW_TOKENS_CAP
    'batch_size':           (int, 1, 32),         # 한 번에 생성하는 쪽(문항) 수
    'seed':                 (int, 0, None),       # do_sample 일 때 재현용
}
DEFAULTS = {
    'task1': dict(enable_thinking=False, do_sample=False, max_new_tokens=6144, batch_size=8, seed=0),
    'qa':    dict(enable_thinking=False, do_sample=False, max_new_tokens=512, batch_size=8, seed=0),
}
MAX_NEW_TOKENS_CAP = {'task1': 16384, 'qa': 4096}
CONFIG_FILE = 'agent_config.json'


def _read(path):
    if not os.path.isfile(path): return None
    t = open(path, encoding='utf-8').read().strip()
    return t or None


def adapter_dir(sub, task):
    """그 Task 에 쓸 어댑터 폴더 (없으면 None)."""
    cands = [os.path.join(sub, 'weights', 'agent', 'qa')] if task == 'qa' else []
    cands.append(os.path.join(sub, 'weights', 'agent'))
    for d in cands:
        if os.path.isfile(os.path.join(d, 'adapter_config.json')): return d
    return None


def system_prompt(sub, task, default):
    return _read(os.path.join(sub, 'prompts', 'qa_system.txt' if task == 'qa' else 'system.txt')) or default


def load_config(sub, task):
    """submission/agent_config.json 의 그 Task 설정을 검사해 기본값과 합친다. 잘못된 항목은 오류."""
    cfg = dict(DEFAULTS[task])
    path = os.path.join(sub, CONFIG_FILE)
    if not os.path.isfile(path): return cfg
    try:
        allc = json.load(open(path, encoding='utf-8'))
    except Exception as e:
        raise ValueError(f'{CONFIG_FILE} 이 올바른 JSON 이 아님: {e}')
    if not isinstance(allc, dict) or set(allc) - set(DEFAULTS):
        raise ValueError(f'{CONFIG_FILE} 는 {{"task1": {{…}}, "qa": {{…}}}} 형식이어야 함')
    c = allc.get(task) or {}
    if not isinstance(c, dict): raise ValueError(f'{CONFIG_FILE} 의 "{task}" 는 객체여야 함')
    for k, v in c.items():
        if k not in SETTINGS: raise ValueError(f'{CONFIG_FILE} "{task}": 쓸 수 없는 항목 {k!r} (가능: {", ".join(SETTINGS)})')
        typ, lo, hi = SETTINGS[k]
        if k == 'max_new_tokens': hi = MAX_NEW_TOKENS_CAP[task]
        if typ is bool:
            ok = isinstance(v, bool)
        elif typ is int:
            ok = isinstance(v, int) and not isinstance(v, bool)
        else:
            ok = isinstance(v, (int, float)) and not isinstance(v, bool); v = float(v) if ok else v
        if not ok: raise ValueError(f'{CONFIG_FILE} "{task}": {k} 는 {typ.__name__} 여야 함 ({v!r})')
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ValueError(f'{CONFIG_FILE} "{task}": {k}={v} 범위 밖 ({lo}–{hi if hi is not None else ""})')
        cfg[k] = v
    return cfg


class Agent:
    def __init__(self, sub, task):
        assert task in DEFAULTS
        self.task = task
        self.config = load_config(sub, task)
        base = os.environ.get('AISW_QWEN') or 'Qwen/Qwen3-0.6B'
        self.tok = AutoTokenizer.from_pretrained(base); self.tok.padding_side = 'left'
        cuda = torch.cuda.is_available()
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else torch.float32
        m = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
        self.adapter = adapter_dir(sub, task)
        if self.adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, self.adapter)
        self.m = m.to('cuda' if cuda else 'cpu').eval()
        self.eos = [self.tok.convert_tokens_to_ids('<|im_end|>'), self.tok.eos_token_id]
        self.batch_size = self.config['batch_size']
        self.max_new_tokens = self.config['max_new_tokens']
        self.gen = {k: v for k, v in self.config.items() if k not in ('enable_thinking', 'batch_size', 'seed')}
        if self.config['do_sample']: torch.manual_seed(self.config['seed'])

    @torch.no_grad()
    def generate(self, batch_messages, tools):
        txt = [self.tok.apply_chat_template(ms, tools=tools or None, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=self.config['enable_thinking'])
               for ms in batch_messages]
        x = self.tok(txt, return_tensors='pt', padding=True, add_special_tokens=False).to(self.m.device)
        o = self.m.generate(**x, **self.gen, num_return_sequences=1, eos_token_id=self.eos, pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(o[:, x['input_ids'].shape[1]:], skip_special_tokens=True)
