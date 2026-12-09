"""
GSM8K 평가 하니스 — 단일 그리디 vs 병렬 self-consistency 비교

측정 항목:
  1) baseline: 그리디 단일 스트림 정확도 + 벽시계
  2) parallel: N개 병렬 샘플 + 다수결 정확도 + 벽시계
핵심 질문: 정확도 향상 폭 대비 벽시계 증가가 얼마나 작은가?
(이상적: 정확도는 오르고 벽시계는 거의 동일 — 공짜 병렬성)
"""
import argparse
import json
import time
from collections import Counter

import torch
from datasets import load_dataset

from parallel_engine import ParallelEngine, extract_answer

def majority(answers):
    answers = [a for a in answers if a is not None]
    return Counter(answers).most_common(1)[0][0] if answers else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_problems", type=int, default=50)
    ap.add_argument("--n_streams", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--q_batch", type=int, default=5, help="한 번에 처리할 문제 수(문제당 n_streams씩 확장되므로 총 배치=q_batch*n_streams)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", ""))
                for ex in ds.select(range(args.n_problems))]

    engine = ParallelEngine(args.model)
    results = {"model": args.model, "n_streams": args.n_streams, "temperature": args.temperature,
               "n_problems": args.n_problems, "config": vars(args), "rows": []}

    # --- 1) baseline: 그리디 단일 스트림 ---
    t0 = time.perf_counter()
    correct_greedy = 0
    for i in range(0, len(problems), args.q_batch):
        chunk = problems[i:i + args.q_batch]
        grouped, _ = engine.generate([q for q, _ in chunk], n_streams=1,
                                     max_new_tokens=args.max_new_tokens, temperature=0.0)
        for (q, gold), texts in zip(chunk, grouped):
            pred = extract_answer(texts[0])
            ok = pred == gold
            correct_greedy += ok
            results["rows"].append({"q": q[:60], "gold": gold, "greedy_pred": pred, "greedy_ok": ok})
    greedy_time = time.perf_counter() - t0

    # --- 2) parallel: N스트림 + 다수결 ---
    t0 = time.perf_counter()
    correct_par = 0
    q_batch_par = max(1, args.q_batch * 8 // max(1, args.n_streams))  # 총 배치 크기 유사하게
    for i in range(0, len(problems), q_batch_par):
        chunk = problems[i:i + q_batch_par]
        grouped, _ = engine.generate([q for q, _ in chunk], n_streams=args.n_streams,
                                     max_new_tokens=args.max_new_tokens,
                                     temperature=args.temperature, top_p=0.95)
        for (q, gold), texts in zip(chunk, grouped):
            answers = [extract_answer(t) for t in texts]
            pred = majority(answers)
            ok = pred == gold
            correct_par += ok
            row = results["rows"][len([r for r in results['rows'] if 'par_pred' in r])]
            row["par_pred"] = pred
            row["par_ok"] = ok
            row["n_distinct_answers"] = len(set(a for a in answers if a))
    par_time = time.perf_counter() - t0

    results["greedy_acc"] = correct_greedy / len(problems)
    results["parallel_acc"] = correct_par / len(problems)
    results["greedy_time_s"] = round(greedy_time, 1)
    results["parallel_time_s"] = round(par_time, 1)
    results["time_overhead_ratio"] = round(par_time / max(greedy_time, 0.01), 3)

    print("\n===== 결과 =====")
    print(f"greedy single : acc {results['greedy_acc']:.3f} | {greedy_time:.1f}s")
    print(f"parallel x{args.n_streams} : acc {results['parallel_acc']:.3f} | {par_time:.1f}s")
    print(f"벽시계 오버헤드: {results['time_overhead_ratio']:.2f}x | 정확도 변화: {results['parallel_acc'] - results['greedy_acc']:+.3f}")

    fname = f"results/gsm8k_{args.n_streams}streams{args.tag}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"saved {fname}")

if __name__ == "__main__":
    main()
