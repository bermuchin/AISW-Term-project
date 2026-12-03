import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SUB = Path(__file__).resolve().parents[1]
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


class Task1SFTDataset(Dataset):
    def __init__(self, jsonl_path: Path, tok, default_thinking: bool, max_seq_len: int):
        self.samples = []
        rows = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for r in rows:
            thinking = r.get("enable_thinking", default_thinking)
            prompt_msgs = r["prompt"]
            full_msgs = r["prompt"] + r["completion"]

            p_ids = _to_id_list(
                tok.apply_chat_template(
                    prompt_msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                )
            )
            f_ids = _to_id_list(
                tok.apply_chat_template(
                    full_msgs,
                    tokenize=True,
                    add_generation_prompt=False,
                    enable_thinking=thinking,
                )
            )

            p_len = min(len(p_ids), len(f_ids))
            labels = [-100] * p_len + f_ids[p_len:]

            # 길이가 max_seq_len을 초과하면 completion 끝부분이 남도록 앞부분을 자름
            if len(f_ids) > max_seq_len:
                overflow = len(f_ids) - max_seq_len
                f_ids = f_ids[overflow:]
                labels = labels[overflow:]

            if all(x == -100 for x in labels):
                continue

            self.samples.append(
                {
                    "input_ids": torch.tensor(f_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                }
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def make_collate_fn(pad_token_id: int):
    def collate(batch):
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            n = len(x["input_ids"])
            pad_n = max_len - n
            input_ids.append(
                torch.cat([x["input_ids"], torch.full((pad_n,), pad_token_id, dtype=torch.long)])
            )
            attention_mask.append(
                torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad_n, dtype=torch.long)])
            )
            labels.append(
                torch.cat([x["labels"], torch.full((pad_n,), -100, dtype=torch.long)])
            )
        return {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
            "labels": torch.stack(labels),
        }

    return collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-path", type=str, default=os.environ.get("AISW_QWEN", "Qwen/Qwen3-0.6B"))
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    default_thinking = load_config(str(SUB), "task1").get("enable_thinking", False)
    ds = Task1SFTDataset(args.data, tok, default_thinking, args.max_seq_len)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tok.pad_token_id),
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=dtype,
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model = model.to(device)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = math.ceil(len(loader) / args.grad_accum) * args.epochs
    print(
        f"Samples: {len(ds)} | Epochs: {args.epochs} | "
        f"Steps/epoch: ~{math.ceil(len(loader)/args.grad_accum)} | Total steps: {total_steps}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.train()
    global_step = 0
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        running_loss = 0.0
        step_losses = []
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            running_loss += outputs.loss.item()

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                avg_micro = running_loss / step
                step_losses.append(avg_micro)
                if global_step % 5 == 0 or step == len(loader):
                    max_mem_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    print(
                        f"epoch={epoch} step={global_step} micro_loss={outputs.loss.item():.4f} "
                        f"avg_loss={avg_micro:.4f} max_vram={max_mem_gb:.2f}GB"
                    )

        print(f"[Epoch {epoch} Done] mean_loss={sum(step_losses)/max(1, len(step_losses)):.4f}")

    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print(f"Saved LoRA adapter to: {args.output_dir}")


if __name__ == "__main__":
    main()