"""GSM8K 직답 깊이 곡선 — 실전 이식 검정"""
import json, sys, os, torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from looped_model import build_schedule, restore_layers, partition_counts
sys.path.insert(0, r"C:/Users/강/Desktop/agi12")
from particle_engine import extract_answer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = os.environ.get("E3_ADAPTER", "C:/Users/강/Desktop/agi12/looped/ckpt_gsm")

def prompt(tok, q):
    msgs = [{"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
            {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def answer(model, tok, q):
    ids = tok(prompt(tok, q), return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    return extract_answer(text, strict=True) or extract_answer(text)

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", "")) for ex in ds.select(range(500))]
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    p, r, c = partition_counts(28)
    report = {}
    for T in [1, 2, 4, 8]:
        saved = build_schedule(model, p, r, c, T=T, wrap_for_generation=True)
        ok = 0; rows = []
        for q, gold in problems:
            pred = answer(model, tok, q)
            good = str(pred) == str(gold)
            ok += good; rows.append({"gold": gold, "pred": pred, "ok": good})
        acc = ok / len(problems)
        report[f"T{T}"] = {"acc": acc, "rows": rows[:5]}
        print(f"T{T}: acc {acc:.2f}", flush=True)
        restore_layers(model, saved)
    out = os.environ.get("E3_OUT", "C:/Users/강/Desktop/agi12/results/gsm8k_depth.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved", out)

if __name__ == "__main__":
    main()
