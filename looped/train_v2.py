"""
E3: 변환 학습 v2 — EXP-004 레시피 이식 + 경계 동시 감독

핵심 개선:
  1. T=4 고정 스케줄 한 번의 forward에서 반복 경계(22/38/54/70층 출력)마다
     norm+head로 읽어 각각 CE — 가중치 공유라 k회 반복까지의 계산은 T와 무관하므로
     이 한 패스가 깊이 1/2/3/4 동시 학습과 동치. 최종 출력(코다 포함)도 채점.
  2. 데이터: 연쇄 산수(명시적 직렬 사슬) — 직답만 감독해 잠재 계산 강제.
     "Start with 17. Add 5. Multiply by 3. Subtract 8. What is the final result?"
  3. gradient checkpointing으로 깊이 76 백프롭 메모리를 12GB 내에 수용.
"""
import argparse
import json
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_model import build_schedule, restore_layers, partition_counts, effective_depth

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE = "cuda"


def gen_chain(rng, length):
    v = rng.randint(5, 50)
    steps = []
    for _ in range(length):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add":
            x = rng.randint(1, 40); v += x
            steps.append(f"Add {x}.")
        elif op == "sub":
            x = rng.randint(1, min(40, v - 1)) if v > 1 else 1
            v -= x
            steps.append(f"Subtract {x}.")
        else:
            x = rng.randint(2, 5)
            if v * x > 200000:
                x = 2
            v *= x
            steps.append(f"Multiply by {x}.")
    start = steps[0]
    q = f"Start with {rng.choice([v for v in [0]])}" # placeholder, replaced below
    return steps, v


def gen_problem(rng, length):
    v0 = rng.randint(5, 50)
    v = v0
    parts = [f"Start with {v0}."]
    for _ in range(length):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add":
            x = rng.randint(1, 40); v += x
            parts.append(f"Add {x}.")
        elif op == "sub":
            hi = min(40, max(1, v - 1))
            x = rng.randint(1, hi); v -= x
            parts.append(f"Subtract {x}.")
        else:
            x = rng.randint(2, 5)
            v *= x
            parts.append(f"Multiply by {x}.")
    parts.append("What is the final result?")
    return " ".join(parts), v


def gen_errfix(rng, length):
    """작업된 풀이의 첫 오류 단계 찾기. 무오류면 0. 협상/정제 구조 과제."""
    v0 = rng.randint(5, 50)
    v = v0
    steps = []
    for _ in range(length):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add":
            x = rng.randint(1, 40); v += x
            steps.append((f"Add {x}", v))
        elif op == "sub":
            hi = min(40, max(1, v - 1))
            x = rng.randint(1, hi); v -= x
            steps.append((f"Subtract {x}", v))
        else:
            x = rng.randint(2, 5); v *= x
            steps.append((f"Multiply by {x}", v))
    correct = rng.random() < 0.5
    err_step = 0 if correct else rng.randint(1, length)
    lines = [f"Start with {v0}."]
    for i, (txt, val) in enumerate(steps, 1):
        shown = val
        if i == err_step:
            shown = val + rng.choice([-3, -2, -1, 1, 2, 3])
        lines.append(f"Step {i}: {txt} -> {shown}.")
    lines.append("Which step number has the first wrong intermediate value? Answer 0 if all steps are correct.")
    return " ".join(lines), err_step


def build_example(tok, question, answer):
    msgs = [
        {"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
        {"role": "user", "content": question},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    completion = f"The answer is {answer}" + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    c_ids = tok(completion, add_special_tokens=False).input_ids
    input_ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    return input_ids, labels


def collate(examples, pad_id):
    maxlen = max(len(e[0]) for e in examples)
    input_ids, labels, attn = [], [], []
    for ids, lab in examples:
        pad = maxlen - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attn.append([1] * len(ids) + [0] * pad)
    return (torch.tensor(input_ids), torch.tensor(labels), torch.tensor(attn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--out", default="C:/Users/강/Desktop/agi12/looped/ckpt_v2")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--final_only", action="store_true")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--no_ckpt", action="store_true")
    ap.add_argument("--gsm8k", action="store_true")
    ap.add_argument("--errfix", action="store_true")
    args = ap.parse_args()

    rng = random.Random(1234)
    gsm_pool = None
    if args.gsm8k:
        from datasets import load_dataset
        gsm_pool = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", ""))
                    for ex in load_dataset("openai/gsm8k", "main", split="train")]
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=DEVICE)
    model.config.use_cache = False

    p, r, c = partition_counts(28)
    build_schedule(model, p, r, c, T=args.T, wrap_for_generation=False)

    lconf = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, bias="none",
                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                       "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lconf)
    if not args.no_ckpt:
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()
    model.print_trainable_parameters()

    # 반복 경계 인덱스: prelude p층 후 코어 r층씩 — hidden_states[p + r*k] (k=1..T)
    bounds = [p + r * k for k in range(1, args.T + 1)]
    print("supervision boundaries:", bounds, "| logical layers:", model.config.num_hidden_layers)

    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr)
    logf = open("C:/Users/강/Desktop/agi12/results/e3_log.jsonl", "w", encoding="utf-8")

    t0 = time.time()
    for step in range(1, args.steps + 1):
        length = rng.choice([2, 3, 4, 5])
        exs = []
        for _ in range(args.batch):
            if args.gsm8k:
                q, ans = gsm_pool[rng.randrange(len(gsm_pool))]
            elif args.errfix:
                q, ans = gen_errfix(rng, length + 1)
            else:
                q, ans = gen_problem(rng, length)
            exs.append(build_example(tok, q, ans))
        input_ids, labels, attn = [t.to(DEVICE) for t in collate(exs, tok.pad_token_id)]

        out = model(input_ids=input_ids, attention_mask=attn, output_hidden_states=True)
        hs = out.hidden_states  # tuple len = logical_layers+1
        norm = model.base_model.model.model.norm
        head = model.base_model.model.lm_head

        shift_labels = labels[:, 1:].contiguous()
        losses = []
        # 반복 경계 4곳 + 최종 출력(코다 포함) 채점
        for bi in bounds + [len(hs) - 1]:
            h = hs[bi]
            if bi != len(hs) - 1:
                h = norm(h)
            logits = head(h)[:, :-1, :]
            losses.append(F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                shift_labels.reshape(-1), ignore_index=-100))
        if args.final_only:
            loss = losses[-1]
        elif args.hybrid:
            bnd = torch.stack(losses[:-1]).mean()
            loss = 0.5 * bnd + 0.5 * losses[-1]
        else:
            loss = torch.stack(losses).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % 20 == 0 or step == 1:
            mem = torch.cuda.max_memory_allocated() / 1e9
            rec = {"step": step, "loss": round(loss.item(), 4),
                   "per_depth": [round(x.item(), 3) for x in losses],
                   "mem_gb": round(mem, 2), "sec": round(time.time() - t0, 1)}
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n"); logf.flush()
        if args.smoke and step >= 20:
            break

    model.save_pretrained(args.out)
    logf.close()
    print("saved adapter to", args.out, "| total", round((time.time() - t0) / 60, 1), "min")


if __name__ == "__main__":
    main()
