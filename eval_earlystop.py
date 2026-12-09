"""
엔진 최종 실측: BoN ± 조기 합의 종료 — 정확도 유지하며 벽시계 절감되는가
"""
import json
import time

from datasets import load_dataset
from particle_engine import PFPR

def run(eng, problems, n_streams, use_early_stop, label):
    rows = []
    t0 = time.perf_counter()
    for q, gold in problems:
        r = eng.solve(q, n_streams=n_streams, max_new_tokens=320, temperature=0.8,
                      mode="bon", consensus_after=96 if use_early_stop else 10**9)
        rows.append({"gold": gold, "pred": r["winner"], "ok": r["winner"] == gold,
                     "steps": r["steps_taken"], "wall": r["wall_s"]})
    dt = time.perf_counter() - t0
    acc = sum(x["ok"] for x in rows) / len(rows)
    ms = sum(x["steps"] for x in rows) / len(rows)
    print(f"[{label}] acc {acc:.3f} | total {dt:.0f}s | mean steps {ms:.0f}")
    return {"acc": acc, "wall_total": round(dt, 1), "mean_steps": ms, "rows": rows}

def main():
    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = [(ex["question"], ex["answer"].split("####")[-1].strip().replace(",", ""))
                for ex in ds.select(range(30))]
    eng = PFPR()
    out = {}
    out["bon_noearly"] = run(eng, problems, 16, False, "bon x16 no-earlystop")
    out["bon_early"] = run(eng, problems, 16, True, "bon x16 + earlystop")
    with open(r"C:/Users/강/Desktop/agi12/results/earlystop.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("saved results/earlystop.json")

if __name__ == "__main__":
    main()
