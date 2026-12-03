import json
import os
import sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

SUB = Path("submission").resolve()
sys.path.insert(0, str(SUB))

from harness.agent import load_config


def _to_id_list(encoded):
    if hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def main(jsonl_path: str, model_path: str):
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    default_thinking = load_config(str(SUB), "task1").get("enable_thinking", False)

    rows = [
        json.loads(line)
        for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    total_lens, prompt_lens, target_lens = [], [], []
    by_stage = {}
    prefix_mismatches = 0
    missing_tool_call = []

    for idx, r in enumerate(rows):
        thinking = r.get("enable_thinking", default_thinking)
        prompt_msgs = r["prompt"]
        full_msgs = r["prompt"] + r["completion"]

        p_raw = tok.apply_chat_template(
            prompt_msgs,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        f_raw = tok.apply_chat_template(
            full_msgs,
            tokenize=True,
            add_generation_prompt=False,
            enable_thinking=thinking,
        )

        prompt_ids = _to_id_list(p_raw)
        full_ids = _to_id_list(f_raw)

        p_len = len(prompt_ids)
        f_len = len(full_ids)
        t_len = max(0, f_len - p_len)

        if full_ids[:p_len] != prompt_ids:
            prefix_mismatches += 1

        labels = [-100] * p_len + full_ids[p_len:]
        masked_count = sum(1 for x in labels if x == -100)
        unmasked_ids = [x for x in labels if x != -100]
        target_decoded = tok.decode(unmasked_ids, skip_special_tokens=False)

        if r.get("stage") in ("layout", "ocr") and (
            "<tool_call>" not in target_decoded or "</tool_call>" not in target_decoded
        ):
            missing_tool_call.append((idx, r.get("key"), r.get("stage"), target_decoded[:200]))

        total_lens.append(f_len)
        prompt_lens.append(p_len)
        target_lens.append(t_len)
        by_stage.setdefault(r.get("stage", "unknown"), []).append(f_len)

        if idx < 3:
            print(f"\n--- Sample {idx} (key={r.get('key')}, stage={r.get('stage')}) ---")
            print(
                f"prompt_len={p_len}, target_len={t_len}, total_len={f_len}, "
                f"masked(-100)={masked_count}, unmasked_labels={len(unmasked_ids)}"
            )
            print("TARGET (unmasked):", target_decoded)

    def stats(arr):
        a = np.array(arr)
        return dict(
            count=int(len(a)),
            min=int(a.min()),
            median=int(np.median(a)),
            p95=int(np.percentile(a, 95)),
            max=int(a.max()),
        )

    print("\n=== Length Summary (No Truncation) ===")
    print("total :", stats(total_lens))
    print("prompt:", stats(prompt_lens))
    print("target:", stats(target_lens))
    for st, vals in by_stage.items():
        print(f"stage[{st}]:", stats(vals))

    print("\n=== Integrity Checks ===")
    print("prefix_mismatches:", prefix_mismatches)
    print("missing_tool_call_in_tool_stages:", len(missing_tool_call))
    for item in missing_tool_call[:5]:
        print("  ->", item)


if __name__ == "__main__":
    model = os.environ.get("AISW_QWEN", "Qwen/Qwen3-0.6B")
    main("outputs/sft/task1_smoke.jsonl", model)