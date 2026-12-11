"""기상 측정 — 수면 학습 전후 비교.
같은 GSM8K '테스트' 문제들을 base / base+LoRA로 풀고 행동 지표 비교:
  정답률, 정상종단, 검색오염, 반복, 파이썬 사용
"""
import sys, os, json
sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
torch.set_num_threads(2)

N_PROBLEMS = int(os.environ.get("EVAL_N", "8"))


def run_suite(model, tok, problems, eos_ids, extract, run_episode):
    rows = []
    for i, (q, gold) in enumerate(problems):
        ep = run_episode(model, tok, q, eos_ids)
        pred = extract(ep["body"])
        rows.append({
            "i": i, "verified": pred == gold, "pred": pred, "gold": gold,
            "terminated": ep["terminated"], "repetition": ep["repetition"],
            "has_search": "<search>" in ep["body"], "n_python": ep["n_python"],
        })
        print(f"  [{i}] 정답 {pred == gold} | 종단 {ep['terminated']} | "
              f"검색오염 {'<search>' in ep['body']} | 반복 {ep['repetition']} | py {ep['n_python']}", flush=True)
    return rows


def summarize(tag, rows):
    n = len(rows)
    s = {
        "정답률": sum(r["verified"] for r in rows) / n,
        "종단율": sum(r["terminated"] for r in rows) / n,
        "검색오염": sum(r["has_search"] for r in rows) / n,
        "반복": sum(r["repetition"] for r in rows) / n,
        "py사용": sum(1 for r in rows if r["n_python"] > 0) / n,
    }
    print(f"\n[{tag}] " + " | ".join(f"{k} {v*100:.0f}%" for k, v in s.items()), flush=True)
    return s


def main():
    import loopres
    from transformers import AutoModelForCausalLM
    from loopres.data import load_tokenizer
    from datasets import load_dataset
    from gen_episodes import find_ckpt, run_episode, extract_final_number

    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)

    eos_ids = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|endoftext|>"]:
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None:
            eos_ids.add(tid)

    # 테스트 스플릿 — 학습에 안 쓴 문제
    ds = load_dataset("openai/gsm8k", "main", split="test")
    import re as _re
    problems = []
    for i in range(N_PROBLEMS):
        item = ds[i]
        gold = int(_re.search(r"####\s*([\d,]+)", item["answer"]).group(1).replace(",", ""))
        problems.append((item["question"], gold))

    print(f"=== 기상 측정: 테스트 {N_PROBLEMS}문제 ===\n[1/2] base 모델", flush=True)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    model.config.steps = 3
    base_rows = run_suite(model, tok, problems, eos_ids, extract_final_number, run_episode)
    base_stats = summarize("base", base_rows)

    print(f"\n[2/2] base + sleep_lora_v1", flush=True)
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, os.path.join(os.path.dirname(os.path.abspath(__file__)), "sleep_lora_v1"))
    lora_rows = run_suite(model, tok, problems, eos_ids, extract_final_number, run_episode)
    lora_stats = summarize("base+LoRA", lora_rows)

    out = {"base": base_stats, "lora": lora_stats, "n": N_PROBLEMS,
           "base_rows": base_rows, "lora_rows": lora_rows}
    with open("morning_eval.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("\n저장: morning_eval.json", flush=True)


if __name__ == "__main__":
    main()
