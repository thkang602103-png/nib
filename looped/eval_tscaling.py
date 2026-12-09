"""
순환 깊이 T-스케일링 평가

질문: 같은 가중치(메모리 고정)에서 반복 횟수 T를 늘리면 성능이 오르는가?
  - base: 원본 모델 (T=1과 동일 구조)
  - lora@T=1: 적응 학습 후 — LoRA 자체 효과 분리용
  - lora@T=2,3,4: 순환 깊이 스케일링
"""
import argparse
import json
import time

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_model import build_schedule, restore_layers, partition_counts, effective_depth
import sys
sys.path.insert(0, r"C:/Users/강/Desktop/agi12")
from particle_engine import extract_answer

def build_prompt(tok, question):
    msgs = [
        {"role": "system", "content": "You are a careful math tutor. Solve step by step, then finish with exactly one line: 'The answer is <number>'."},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def greedy_answer(model, tok, question, max_new_tokens=320):
    prompt = build_prompt(tok, question)
    ids = tok(prompt, return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    text = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    return extract_answer(text, strict=True) or extract_answer(text), text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default="C:/Users/강/Desktop/agi12/looped/ckpt_lora")
    ap.add_argument("--n_problems", type=int, default=30)
    ap.add_argument("--ts", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", ""))
                for ex in ds.select(range(args.n_problems))]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    report = {"config": vars(args), "results": {}}

    def run_eval(model, label):
        rows = []
        t0 = time.perf_counter()
        for q, gold in problems:
            pred, _ = greedy_answer(model, tok, q, args.max_new_tokens)
            rows.append({"gold": gold, "pred": pred, "ok": pred == gold})
        dt = time.perf_counter() - t0
        acc = sum(r["ok"] for r in rows) / len(rows)
        report["results"][label] = {"acc": acc, "wall_total": round(dt, 1), "rows": rows}
        print(f"[{label}] acc {acc:.3f} | {dt:.0f}s")

    n_layers = 28
    p, r, c = partition_counts(n_layers)

    # 1) 원본 base — T=1 기준선 + 적응 없는 반복의 자연 붕괴 곡선
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="cuda")
    model.eval()
    run_eval(model, "base_orig")
    for T in args.ts:
        if T == 1:
            continue
        saved = build_schedule(model, p, r, c, T=T, wrap_for_generation=True)
        depth = effective_depth(p, r, c, T)
        run_eval(model, f"base_T{T}_depth{depth}_noadapt")
        restore_layers(model, saved)

    # 2) LoRA 적용 모델 — T별
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map="cuda")
    lmodel = PeftModel.from_pretrained(base, args.adapter)
    lmodel = lmodel.merge_and_unload()  # 가중치에 병합 — 반복 배치와 무관하게 단순화
    lmodel.eval()
    del model
    torch.cuda.empty_cache()

    for T in args.ts:
        saved = build_schedule(lmodel, p, r, c, T=T, wrap_for_generation=True)
        depth = effective_depth(p, r, c, T)
        run_eval(lmodel, f"lora_T{T}_depth{depth}")
        restore_layers(lmodel, saved)

    fname = f"C:/Users/강/Desktop/agi12/results/tscaling{args.tag}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("saved", fname)

if __name__ == "__main__":
    main()
