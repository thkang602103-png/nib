"""NIB v0.1 정식 프로브 — MATH-500 소표본, 깊이 다이얼 정답률 곡선.

설계:
  - MATH-500에서 고정 12문제 (난이도 혼합, 레벨 균등)
  - steps {1,2,3} × 같은 문제 — 쌍 비교
  - 그리디 생성 (재현성), max_new 2048
  - 배치 생성으로 처리량 확보
  - 측정: 정답률, 생성 토큰 수, 벽시계, tok/s
판정: steps가 오를수록 정답률이 오르면 깊이 다이얼 가치 확인.
"""
import sys, os, time, json, re, random

sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")

import torch
torch.set_num_threads(2)

import loopres  # 등록 필수
from transformers import AutoModelForCausalLM
from loopres.data import chat_prompt, load_tokenizer
from datasets import load_dataset

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_math500_sampled.json")
N_PROBLEMS = 12
MAX_NEW = 4096
BATCH = 6


def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError


def extract_boxed(text):
    """마지막 \\boxed{...} 내용 추출 (중첩 괄호 처리)."""
    idx = text.rfind("\\boxed")
    if idx == -1:
        return None
    i = text.find("{", idx)
    if i == -1:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j].strip()
    return None


def norm(a):
    if a is None:
        return ""
    return re.sub(r"\s+", "", str(a)).replace("\\!", "").replace(",", "").replace("$", "").replace("\\%", "%")


def main():
    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    trained_steps = model.config.steps
    print(f"loaded. trained steps={trained_steps}", flush=True)

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    random.seed(0)
    # 난이도 균등 표본: 레벨별로 고르게
    by_level = {}
    for i, r in enumerate(ds):
        by_level.setdefault(r["level"], []).append(i)
    picks = []
    per = N_PROBLEMS // len(by_level)
    for lv in sorted(by_level):
        random.shuffle(by_level[lv])
        picks += by_level[lv][:per]
    rows = [ds[i] for i in sorted(picks)]
    print(f"problems: {len(rows)} (levels: {sorted(set(r['level'] for r in rows))})", flush=True)

    prompts = [chat_prompt(tok, [{"role": "user", "content": r["problem"]}]) for r in rows]

    results = {}
    for steps in [2, 3]:
        model.config.steps = steps
        res = []
        t0_all = time.time()
        for bstart in range(0, len(rows), BATCH):
            batch_prompts = prompts[bstart:bstart + BATCH]
            enc = tok(batch_prompts, add_special_tokens=False, return_tensors="pt", padding=True).to("cuda")
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**enc, do_sample=True, temperature=0.6, top_p=0.95, max_new_tokens=MAX_NEW,
                                     pad_token_id=tok.pad_token_id)
            dt = time.time() - t0
            for k in range(len(batch_prompts)):
                out_ids = gen[k][enc.input_ids.shape[1]:]
                # 패딩 트림
                out_ids = out_ids[out_ids != tok.pad_token_id]
                text = tok.decode(out_ids, skip_special_tokens=True)
                res.append({
                    "text_tail": text[-400:],
                    "boxed": extract_boxed(text),
                    "n_tokens": int(len(out_ids)),
                    "gen_len_limited": len(out_ids) >= MAX_NEW,
                })
            print(f"steps={steps} batch {bstart//BATCH+1}: {dt:.0f}s", flush=True)
            # 즉시 저장 — 죽어도 데이터 생존
            results[str(steps)] = res
            with open(OUT, "w") as f:
                json.dump({"meta": {"n": len(rows), "max_new": MAX_NEW}, "results": results,
                           "answers": [r["answer"] for r in rows],
                           "levels": [r["level"] for r in rows]}, f)
        print(f"steps={steps} total {time.time()-t0_all:.0f}s", flush=True)

    # 집계
    print("\n=== 정답률 (greedy, n=12) ===")
    for steps in [2, 3]:
        res = results[str(steps)]
        gold = [r["answer"] for r in rows]
        correct = sum(1 for k, r in enumerate(res)
                      if norm(r["boxed"]) and norm(r["boxed"]) == norm(gold[k]))
        avg_tok = sum(r["n_tokens"] for r in res) / len(res)
        print(f"steps={steps}: {correct}/{len(res)} correct, avg {avg_tok:.0f} tokens", flush=True)


if __name__ == "__main__":
    main()
