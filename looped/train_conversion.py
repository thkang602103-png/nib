"""
순환 깊이 변환 적응 학습 — LoRA 기반

설계:
  - 기반: Qwen2.5-1.5B-Instruct (28층) — 전주6/코어16/후주6
  - T=1에서 원본과 동일하므로 '반복 활용법'만 학습하면 됨
  - 배치마다 T를 {1,2,3}에서 샘플링 → 모든 T에서 동작하도록
  - LoRA(rank 32)를 qkvo+gate/up/down에 — 물리 모듈에만 부착되므로 반복 간 자동 공유
  - 데이터: GSM8K train CoT (completion-only loss)
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_model import build_schedule, restore_layers, partition_counts

def strip_calc(sol):
    import re
    return re.sub(r"<<[^>]*>>", "", sol)

def format_example(tok, q, sol):
    sol = strip_calc(sol)
    if "####" in sol:
        sol = sol.split("####")[0].strip() + "\nThe answer is " + sol.split("####")[1].strip()
    msgs = [
        {"role": "system", "content": "You are a careful math tutor. Solve step by step, then finish with exactly one line: 'The answer is <number>'."},
        {"role": "user", "content": q},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = prompt + sol + "<|im_end|>"
    return prompt, full

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_examples", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max_len", type=int, default=640)
    ap.add_argument("--t_max", type=int, default=3)
    ap.add_argument("--out", default="C:/Users/강/Desktop/agi12/looped/ckpt_lora")
    args = ap.parse_args()

    torch.manual_seed(0)
    random.seed(0)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False

    n_layers = len(model.model.layers)
    p, r, c = partition_counts(n_layers)
    print(f"layers {n_layers} → prelude {p} / core {r} / coda {c}")

    # LoRA — 반복 배치 전에 부착(물리 모듈에만 존재)
    lconf = LoraConfig(
        r=args.rank, lora_alpha=64, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lconf)
    model.print_trainable_parameters()

    # 데이터
    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = []
    for ex in ds.select(range(args.n_examples)):
        prompt, full = format_example(tok, ex["question"], ex["answer"])
        rows.append((prompt, full))

    # 토큰화 + loss 마스크
    def encode(row):
        prompt, full = row
        ids_prompt = tok(prompt, return_tensors="pt").input_ids[0]
        ids_full = tok(full, return_tensors="pt").input_ids[0][:args.max_len]
        labels = ids_full.clone()
        labels[:len(ids_prompt)] = -100
        return ids_full, labels

    print("tokenizing...")
    data = [encode(row) for row in rows]
    data = [d for d in data if len(d[0]) > 20]
    print(f"usable examples: {len(data)}")

    pad_id = tok.pad_token_id or tok.eos_token_id

    def collate(batch_rows):
        maxlen = max(len(ids) for ids, _ in batch_rows)
        input_ids, labels, attn = [], [], []
        for ids, lab in batch_rows:
            padlen = maxlen - len(ids)
            input_ids.append(torch.cat([ids, torch.full((padlen,), pad_id)]))
            labels.append(torch.cat([lab, torch.full((padlen,), -100)]))
            attn.append(torch.cat([torch.ones(len(ids), dtype=torch.long), torch.zeros(padlen, dtype=torch.long)]))
        return (torch.stack(input_ids).cuda(), torch.stack(labels).cuda(), torch.stack(attn).cuda())

    opt = torch.optim.AdamW((p_ for p_ in model.parameters() if p_.requires_grad), lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(data) / (args.batch * args.accum))
    total_steps = steps_per_epoch * args.epochs
    warmup = max(5, total_steps // 20)

    def lr_at(step):
        if step < warmup:
            return args.lr * step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1 + math.cos(math.pi * prog))

    import torch.nn as nn
    INNER = model.base_model.model.model if hasattr(model, "base_model") else model.model
    ORIG_LAYERS = list(INNER.layers)
    # layer_types 확장용 원본 스태시
    if hasattr(INNER.config, 'layer_types') and INNER.config.layer_types is not None:
        INNER.config._orig_layer_types = list(INNER.config.layer_types)

    model.gradient_checkpointing_enable()
    model.train()
    log = []
    step = 0
    t0 = time.time()
    orig_layers = list(model.base_model.model.model.layers) if hasattr(model, "base_model") else list(model.model.layers)

    for epoch in range(args.epochs):
        random.shuffle(data)
        batches = [data[i:i + args.batch] for i in range(0, len(data), args.batch)]
        acc_loss = 0.0
        for bi, batch_rows in enumerate(batches):
            # 배치마다 루프 수 샘플링
            T = random.choices([1, 2, 3], weights=[0.25, 0.5, 0.25])[0] if args.t_max >= 3 else random.choice([1, 2])
            schedule = ORIG_LAYERS[:p] + ORIG_LAYERS[p:p + r] * T + ORIG_LAYERS[p + r:p + r + c]
            INNER.layers = nn.ModuleList(schedule)
            INNER.config.num_hidden_layers = len(schedule)
            if hasattr(INNER.config, '_orig_layer_types'):
                lt = INNER.config._orig_layer_types
                INNER.config.layer_types = lt[:p] + lt[p:p + r] * T + lt[p + r:p + r + c]

            input_ids, labels, attn = collate(batch_rows)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn)
                logits = out.logits[:, :-1, :]
                tgt = labels[:, 1:]
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), ignore_index=-100)
                loss = loss / args.accum
            loss.backward()
            acc_loss += loss.item()
            # 다음 배치를 위해 원본 길이 복원은 불필요(매 배치 ORIG_LAYERS에서 재구성)

            if (bi + 1) % args.accum == 0:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    el = time.time() - t0
                    print(f"step {step}/{total_steps} | loss {acc_loss:.4f} | T={T} | {el:.0f}s | eta {(el/step)*(total_steps-step):.0f}s")
                    log.append({"step": step, "loss": acc_loss, "T": T})
                    acc_loss = 0.0

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_log.json"), "w") as f:
        json.dump({"log": log, "config": vars(args)}, f, indent=2)
    print("saved adapter to", args.out)

if __name__ == "__main__":
    main()
