"""
E1: 잠재 재귀 vs 토큰 사슬의 경쟁 검정

가설: CoT 허용 시 직렬 추론이 토큰으로 외재화되어 잠재 깊이 무반응.
      직답 강제(노트 금지) 시 외재화 불가 -> 깊이 반응이 출현해야 한다.

조건: direct(직답 강제) 프롬프트에서 lora 모델 T=1/2/4 + base T=1 참조.
판정: T 증가에 정확도 상승 = 첫 양의 깊이 신호 (언어 변환 모델에서).
"""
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

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "C:/Users/강/Desktop/agi12/looped/ckpt_lora"
N = 30


def build_direct_prompt(tok, question):
    msgs = [
        {"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps, no other text."},
        {"role": "user", "content": question},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def direct_answer(model, tok, question, max_new_tokens=48):
    prompt = build_direct_prompt(tok, question)
    ids = tok(prompt, return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    text = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    return extract_answer(text, strict=True) or extract_answer(text), text


def run_eval(model, tok, problems, label, report):
    rows = []
    t0 = time.perf_counter()
    for q, gold in problems:
        pred, text = direct_answer(model, tok, q)
        rows.append({"gold": gold, "pred": pred, "ok": pred == gold, "text": text[:200]})
    dt = time.perf_counter() - t0
    acc = sum(r["ok"] for r in rows) / len(rows)
    none_rate = sum(1 for r in rows if not r["pred"]) / len(rows)
    report["results"][label] = {"acc": acc, "none_rate": none_rate, "wall_total": round(dt, 1), "rows": rows}
    print(f"[{label}] acc {acc:.3f} | none {none_rate:.2f} | {dt:.0f}s", flush=True)


def main():
    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", ""))
                for ex in ds.select(range(N))]

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    report = {"config": {"n": N, "condition": "direct_answer_no_cot"}, "results": {}}
    p, r, c = partition_counts(28)

    # 참조: base T1 direct — 직답 강제의 기본 비용
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    model.eval()
    run_eval(model, tok, problems, "base_T1_direct", report)
    del model
    torch.cuda.empty_cache()

    # 본게임: lora 모델 T=1/2/4 direct
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    lmodel = PeftModel.from_pretrained(base, ADAPTER)
    lmodel = lmodel.merge_and_unload()
    lmodel.eval()

    for T in [1, 2, 4]:
        saved = build_schedule(lmodel, p, r, c, T=T, wrap_for_generation=True)
        depth = effective_depth(p, r, c, T)
        run_eval(lmodel, tok, problems, f"lora_T{T}_depth{depth}_direct", report)
        restore_layers(lmodel, saved)

    fname = "C:/Users/강/Desktop/agi12/results/e1_direct.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("saved", fname)


if __name__ == "__main__":
    main()
