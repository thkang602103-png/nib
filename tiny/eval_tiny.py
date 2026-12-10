"""NIB-tiny 깊이×사슬 교차표 평가 — 1.5B eval_v2.py의 축소판."""
import argparse
import json
import random
import re

import torch
torch.set_num_threads(2)

from tinymodel import TinyRecurrent, encode, decode, EOS
from train_tiny import gen_chain, gen_errfix, build_example


def extract_answer(ids, prompt_len):
    """생성된 답 영역에서 첫 정수 추출."""
    gen_ids = []
    for i in ids[prompt_len:]:
        if i == EOS:
            break
        gen_ids.append(i)
    text = bytes([i for i in gen_ids if i < 256]).decode("utf-8", errors="replace")
    m = re.search(r"-?\d+", text)
    return int(m.group()) if m else None, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt_tiny")
    ap.add_argument("--task", choices=["chain", "errfix"], default="chain")
    ap.add_argument("--addsub", action="store_true")
    ap.add_argument("--lengths", default="2,3,4,5,6,8")
    ap.add_argument("--depths", default="1,2,4,6,8")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    blob = torch.load(f"{args.ckpt}/tiny.pt", map_location=args.device, weights_only=False)
    cfg = blob["config"]
    model = TinyRecurrent(d=cfg["d"], n_core=cfg["n_core"]).to(args.device)
    model.load_state_dict(blob["model"])
    model.eval()

    gen = gen_errfix if args.task == "errfix" else gen_chain
    lengths = [int(x) for x in args.lengths.split(",")]
    depths = [int(x) for x in args.depths.split(",")]
    rng = random.Random(12345)  # 고정 시드 — 모델 간 비교 공정성

    grid = {}
    samples = []
    for L in lengths:
        if args.addsub and args.task == "chain":
            problems = [gen_chain(rng, L, ops=("add", "sub")) for _ in range(args.n)]
        else:
            problems = [gen(rng, L) for _ in range(args.n)]
        for T in depths:
            correct = 0
            for q, ans in problems:
                p_ids = encode(q + "\nA:")
                ids = torch.tensor([p_ids], device=args.device)
                out = model.generate(ids, T, max_new=16)
                pred, raw = extract_answer(out, len(p_ids))
                if pred == ans:
                    correct += 1
                if len(samples) < 8 and T == max(depths):
                    samples.append({"q": q[:120], "gold": ans, "pred": pred, "raw": raw[:40]})
            grid[f"T{T}_L{L}"] = correct / args.n
            print(f"T{T} L{L}: {correct/args.n:.2f}", flush=True)

    result = {"config": cfg, "grid": grid, "n": args.n, "samples": samples}
    out = args.out or f"{args.ckpt}/eval_grid.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"saved {out}", flush=True)

    # 요약표 출력
    print("\n     " + "  ".join(f"L{L}" for L in lengths))
    for T in depths:
        row = "  ".join(f"{grid[f'T{T}_L{L}']:.2f}" for L in lengths)
        print(f"T{T}  {row}")


if __name__ == "__main__":
    main()
