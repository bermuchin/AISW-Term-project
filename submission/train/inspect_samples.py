import json
import os
import sys
from pathlib import Path
from transformers import AutoTokenizer

sys.path.insert(0, "submission/train")
import check_task1_tokens as c

tok = AutoTokenizer.from_pretrained(os.environ["AISW_QWEN"], trust_remote_code=True)
lines = Path("outputs/sft/task1_smoke.jsonl").read_text(encoding="utf-8").splitlines()

print("HAS_TOOLS:", getattr(c, "TOOLS", None) is not None)
for i, line in enumerate(lines[:3]):
    r = json.loads(line)
    kwargs = dict(
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=r.get("enable_thinking", False),
    )
    if getattr(c, "TOOLS", None) is not None:
        kwargs["tools"] = c.TOOLS
    rendered = tok.apply_chat_template(r["prompt"] + r["completion"], **kwargs)
    print(f"\n=== IDX {i} (stage={r.get('stage')}, len={len(rendered)}) ===")
    print(rendered[-800:])