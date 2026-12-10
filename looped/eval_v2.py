"""
E3 평가 — 깊이×사슬길이 교차표. 법칙의 예측:
  - 긴 사슬(6,8: 미학습)일수록 깊은 T가 더 필요 (직렬 의존 깊이 법칙)
  - 훈련 깊이 초과 T=6,8에서도 붕괴 없으면 흡수 상태 형성 (EXP-004 서명)
"""
import json
import random
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from looped_model import build_schedule, restore_layers, partition_counts
sys.path.insert(0, r"C:/Users/강/Desktop/agi12")
from particle_engine import extract_answer
from train_v2 import gen_problem

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
import os
ADAPTER = os.environ.get("E3_ADAPTER", "C:/Users/강/Desktop/agi12/looped/ckpt_v2")


def build_prompt(tok, question):
    msgs = [
        {"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def answer(model, tok, q):
    ids = tok(build_prompt(tok, q), return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=24, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    return extract_answer(text, strict=True) or extract_answer(text), text


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    lengths = [2, 3, 4, 5, 6, 8]
    rng = random.Random(999)  # 학습 스트림(rng 1234)과 분리된 홀드아웃
    evalset = {L: [gen_problem(rng, L) for _ in range(50)] for L in lengths}

    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()

    report = {"grid": {}}
    p, r, c = partition_counts(28)

    for T in [1, 2, 4, 6, 8]:
        saved = build_schedule(model, p, r, c, T=T, wrap_for_generation=True)
        for L in lengths:
            rows = []
            t0 = time.perf_counter()
            for q, gold in evalset[L]:
                pred, _ = answer(model, tok, q)
                rows.append({"gold": gold, "pred": pred, "ok": str(pred) == str(gold)})
            acc = sum(x["ok"] for x in rows) / len(rows)
            report["grid"][f"T{T}_L{L}"] = {"acc": acc, "rows": rows[:4]}
            print(f"T{T} L{L}: acc {acc:.2f}", flush=True)
        restore_layers(model, saved)

    fname = os.environ.get("E3_OUT", "C:/Users/강/Desktop/agi12/results/e3_grid.json")
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("saved", fname)


if __name__ == "__main__":
    main()
