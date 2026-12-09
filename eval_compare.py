"""
비교 벤치마크: greedy vs naive best-of-N vs PFPR(파티클 필터링+조기종료)
동일 문제 세트, 정확도 + 벽시계 + 스텝 수 측정
"""
import argparse
import json
import time

import torch
from datasets import load_dataset

from particle_engine import PFPR, extract_answer

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n_problems", type=int, default=30)
    ap.add_argument("--n_streams", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", ""))
                for ex in ds.select(range(args.offset, args.offset + args.n_problems))]

    eng = PFPR(args.model)
    report = {"config": vars(args), "modes": {}}

    # --- greedy 기준선: temperature=0, 스트림 1개 ---
    rows = []
    t0 = time.perf_counter()
    for q, gold in problems:
        r = eng.solve(q, n_streams=1, max_new_tokens=args.max_new_tokens, temperature=0.0, top_p=1.0, mode="bon")
        ok = r["winner"] == gold
        rows.append({"gold": gold, "pred": r["winner"], "ok": ok, "steps": r["steps_taken"], "wall": r["wall_s"]})
    dt = time.perf_counter() - t0
    report["modes"]["greedy"] = {
        "acc": sum(r["ok"] for r in rows) / len(rows),
        "wall_total": round(dt, 1), "mean_steps": sum(r["steps"] for r in rows) / len(rows),
        "rows": rows,
    }
    print(f"[greedy] acc {report['modes']['greedy']['acc']:.3f} | {dt:.0f}s | mean steps {report['modes']['greedy']['mean_steps']:.0f}")

    # --- naive best-of-N ---
    rows = []
    t0 = time.perf_counter()
    for q, gold in problems:
        r = eng.solve(q, n_streams=args.n_streams, max_new_tokens=args.max_new_tokens,
                      temperature=args.temperature, mode="bon", consensus_after=10**9)  # 조기종료 비활성
        ok = r["winner"] == gold
        rows.append({"gold": gold, "pred": r["winner"], "ok": ok, "steps": r["steps_taken"], "wall": r["wall_s"]})
    dt = time.perf_counter() - t0
    report["modes"]["bon"] = {
        "acc": sum(r["ok"] for r in rows) / len(rows),
        "wall_total": round(dt, 1), "mean_steps": sum(r["steps"] for r in rows) / len(rows),
        "rows": rows,
    }
    print(f"[bon x{args.n_streams}] acc {report['modes']['bon']['acc']:.3f} | {dt:.0f}s | mean steps {report['modes']['bon']['mean_steps']:.0f}")

    # --- PFPR ---
    rows = []
    t0 = time.perf_counter()
    for q, gold in problems:
        r = eng.solve(q, n_streams=args.n_streams, max_new_tokens=args.max_new_tokens,
                      temperature=args.temperature, mode="pfpr")
        ok = r["winner"] == gold
        rows.append({"gold": gold, "pred": r["winner"], "ok": ok, "steps": r["steps_taken"], "wall": r["wall_s"]})
    dt = time.perf_counter() - t0
    report["modes"]["pfpr"] = {
        "acc": sum(r["ok"] for r in rows) / len(rows),
        "wall_total": round(dt, 1), "mean_steps": sum(r["steps"] for r in rows) / len(rows),
        "rows": rows,
    }
    print(f"[pfpr x{args.n_streams}] acc {report['modes']['pfpr']['acc']:.3f} | {dt:.0f}s | mean steps {report['modes']['pfpr']['mean_steps']:.0f}")

    fname = f"C:/Users/강/Desktop/agi12/results/compare{args.tag}.json"
    with open(fname, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("saved", fname)

if __name__ == "__main__":
    main()
