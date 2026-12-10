"""E4 평가 — 오류 검출 과제 깊이×사슬 교차표"""
import json, random, sys, os, time
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from looped_model import build_schedule, restore_layers, partition_counts
sys.path.insert(0, r"C:/Users/강/Desktop/agi12")
from particle_engine import extract_answer
from train_v2 import gen_errfix

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = os.environ.get("E3_ADAPTER", "C:/Users/강/Desktop/agi12/looped/ckpt_errfix")

def prompt(tok, q):
    msgs = [{"role": "system", "content": "Answer with ONLY the step number in exactly this format: 'The answer is <number>'. No explanation."},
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
    import sys as _s
    lengths = [int(x) for x in os.environ.get("E4_LENGTHS", "2,3,4,5,6").split(",")]
    rng = random.Random(777)
    evalset = {L: [gen_errfix(rng, L) for _ in range(50)] for L in lengths}
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    p, r, c = partition_counts(28)
    report = {"grid": {}}
    for T in [1, 2, 4, 6, 8]:
        saved = build_schedule(model, p, r, c, T=T, wrap_for_generation=True)
        for L in lengths:
            ok = sum(str(answer(model, tok, q)) == str(gold) for q, gold in evalset[L])
            acc = ok / len(evalset[L])
            report["grid"][f"T{T}_L{L}"] = {"acc": acc}
            print(f"T{T} L{L}: acc {acc:.2f}", flush=True)
        restore_layers(model, saved)
    out = os.environ.get("E3_OUT", "C:/Users/강/Desktop/agi12/results/e4_grid.json")
    json.dump(report, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("saved", out)

if __name__ == "__main__":
    main()
