"""EXP-A: 자가 깊이 조절 — 답 안정화 기반 조기 종료 시뮬레이션.

각 문제를 T1~T8로 전부 풀고(그리디), 깊이별 답 행렬을 저장.
사후에 정지 규칙들을 시뮬레이션:
  fixed-T : 기준선
  stable-k: a_k == a_{k-1} (연속 일치) 처음 만족 시 종료
성공 기준: fixed-T4급 정확도를 더 적은 총 반복으로 달성 +
           쉬운 문제(L2)는 얕게, 어려운 문제(L16)는 깊게 자동 배분.
"""
import json, os, random, sys, time
import torch

torch.set_num_threads(2)
try:
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from looped_model import build_schedule, restore_layers, partition_counts
sys.path.insert(0, r"C:/Users/강/Desktop/agi12")
from particle_engine import extract_answer
from train_v2 import gen_errfix

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = os.environ.get("E3_ADAPTER", "C:/Users/강/Desktop/agi12/looped/ckpt_errfix")
LENGTHS = [int(x) for x in os.environ.get("E4_LENGTHS", "2,12,16").split(",")]
N = int(os.environ.get("ADA_N", "50"))
DEPTHS = list(range(1, 9))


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


def simulate(matrix, golds):
    """matrix[problem][T-1] = 답. 정지 규칙 시뮬레이션."""
    def acc_fixed(T):
        return sum(str(m[T - 1]) == str(g) for m, g in zip(matrix, golds)) / len(matrix)

    def sim_stable(k_need):
        correct, iters = 0, []
        for m, g in zip(matrix, golds):
            chosen, used = m[-1], len(m)  # 기본: 끝까지
            run = 1
            for i in range(1, len(m)):
                if str(m[i]) == str(m[i - 1]):
                    run += 1
                    if run >= k_need:
                        chosen, used = m[i], i + 1
                        break
                else:
                    run = 1
            correct += str(chosen) == str(g)
            iters.append(used)
        return correct / len(matrix), sum(iters) / len(iters), iters

    res = {"fixed": {f"T{T}": acc_fixed(T) for T in DEPTHS}, "rules": {}}
    for k in (2, 3):
        a, mean_it, iters = sim_stable(k)
        res["rules"][f"stable-{k}"] = {"acc": a, "mean_iters": mean_it, "iters": iters}
    return res


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rng = random.Random(777)
    evalset = {L: [gen_errfix(rng, L) for _ in range(N)] for L in LENGTHS}
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    p, r, c = partition_counts(28)

    out = {}
    for L in LENGTHS:
        golds = [g for _, g in evalset[L]]
        matrix = [[None] * len(DEPTHS) for _ in range(len(golds))]
        for ti, T in enumerate(DEPTHS):
            saved = build_schedule(model, p, r, c, T=T, wrap_for_generation=True)
            t0 = time.time()
            for pi, (q, _) in enumerate(evalset[L]):
                matrix[pi][ti] = answer(model, tok, q)
            restore_layers(model, saved)
            print(f"L{L} T{T} done ({time.time()-t0:.0f}s)", flush=True)
        res = simulate(matrix, golds)
        out[f"L{L}"] = {"sim": res, "golds": golds, "matrix": matrix,
                        "fixed_iters": {f"T{T}": T for T in DEPTHS}}
        print(f"L{L} fixed: {res['fixed']}", flush=True)
        for name, rr in res["rules"].items():
            print(f"L{L} {name}: acc {rr['acc']:.2f} mean_iters {rr['mean_iters']:.1f}", flush=True)

    path = os.environ.get("ADA_OUT", "C:/Users/강/Desktop/agi12/results/adaptive_depth.json")
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
