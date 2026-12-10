"""
NIB-tiny 학습 — 메커니즘 이터레이션 트랙.

1.5B 실험(train_v2.py)과 같은 과제(연쇄 산수/오류 검출), 같은 감독 설계를
~3M 백지 모델로 — 실험당 시간 3시간 -> 수십 분.

감독 모드 (1.5B 실험과 동일):
  --final_only : 최종 출력만 CE
  --per_step   : 모든 경기 경계 균등 CE
  --hybrid     : 경계 평균 50% + 최종 50% (NIB 표준 레시피 v1)
"""
import argparse
import json
import random
import time

import torch
import torch.nn.functional as F

# 게임 친화 모드: CPU 스레드 최소화 + 프로세스 우선순위 자체 하향
torch.set_num_threads(2)
try:
    import psutil, os
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

from tinymodel import TinyRecurrent, encode, PAD, EOS, param_count


# ---- 데이터 생성기 (looped/train_v2.py와 동일 로직, 토크나이저 독립) ----

def gen_chain(rng, length, ops=("add", "sub", "mul")):
    v0 = rng.randint(5, 50)
    v = v0
    parts = [f"Start with {v0}."]
    for _ in range(length):
        op = rng.choice(ops)
        if op == "add":
            x = rng.randint(1, 40); v += x
            parts.append(f"Add {x}.")
        elif op == "sub":
            hi = min(40, max(1, v - 1))
            x = rng.randint(1, hi); v -= x
            parts.append(f"Subtract {x}.")
        else:
            x = rng.randint(2, 5)
            v *= x
            parts.append(f"Multiply by {x}.")
    parts.append("What is the final result?")
    return " ".join(parts), v


def gen_errfix(rng, length):
    v0 = rng.randint(5, 50)
    v = v0
    steps = []
    for _ in range(length):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add":
            x = rng.randint(1, 40); v += x
            steps.append((f"Add {x}", v))
        elif op == "sub":
            hi = min(40, max(1, v - 1))
            x = rng.randint(1, hi); v -= x
            steps.append((f"Subtract {x}", v))
        else:
            x = rng.randint(2, 5); v *= x
            steps.append((f"Multiply by {x}", v))
    correct = rng.random() < 0.5
    err_step = 0 if correct else rng.randint(1, length)
    lines = [f"Start with {v0}."]
    for i, (txt, val) in enumerate(steps, 1):
        shown = val
        if i == err_step:
            shown = val + rng.choice([-3, -2, -1, 1, 2, 3])
        lines.append(f"Step {i}: {txt} -> {shown}.")
    lines.append("Which step number has the first wrong intermediate value? Answer 0 if all steps are correct.")
    return " ".join(lines), err_step


def build_example(question, answer):
    """프롬프트 + 답 숫자만 감독. 프롬프트는 -100 마스크."""
    p_ids = encode(question + "\nA:")
    c_ids = list(str(answer).encode("utf-8")) + [EOS]
    input_ids = p_ids + c_ids
    labels = [-100] * len(p_ids) + c_ids
    return input_ids, labels


def collate(examples):
    maxlen = max(len(e[0]) for e in examples)
    input_ids, labels = [], []
    for ids, lab in examples:
        pad = maxlen - len(ids)
        input_ids.append(ids + [PAD] * pad)
        labels.append(lab + [-100] * pad)
    return (torch.tensor(input_ids), torch.tensor(labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--task", choices=["chain", "errfix"], default="chain")
    ap.add_argument("--addsub", action="store_true")
    ap.add_argument("--len_lo", type=int, default=2)
    ap.add_argument("--len_hi", type=int, default=5)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--n_core", type=int, default=2)
    ap.add_argument("--out", default="ckpt_tiny")
    ap.add_argument("--final_only", action="store_true")
    ap.add_argument("--per_step", action="store_true")
    ap.add_argument("--hybrid", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = args.device
    gen = gen_errfix if args.task == "errfix" else gen_chain

    model = TinyRecurrent(d=args.d, n_core=args.n_core).to(dev)
    print(f"params: {param_count(model)/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = 200
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * (1.0 - s / args.steps) ** 0.5 if s < args.steps else 0.0
    )

    if args.smoke:
        args.steps = 20

    log = {"config": vars(args), "entries": []}
    t0 = time.time()
    loss_acc = {}
    for step in range(args.steps):
        length = rng.randint(args.len_lo, args.len_hi)
        if args.addsub and args.task == "chain":
            batch = [build_example(*gen_chain(rng, length, ops=("add", "sub"))) for _ in range(args.batch)]
        else:
            batch = [build_example(*gen(rng, length)) for _ in range(args.batch)]
        ids, labels = collate(batch)
        ids, labels = ids.to(dev), labels.to(dev)

        with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == "cuda")):
            outs = model.forward_all_depths(ids, args.T)
            losses = []
            for o in outs:
                losses.append(F.cross_entropy(
                    o[:, :-1].reshape(-1, o.size(-1)).float(),
                    labels[:, 1:].reshape(-1), ignore_index=-100))
            if args.final_only:
                loss = losses[-1]
            elif args.per_step:
                loss = torch.stack(losses).mean()
            else:  # hybrid가 기본: 경계 평균 0.5 + 최종 0.5
                loss = 0.5 * torch.stack(losses[:-1]).mean() + 0.5 * losses[-1] \
                    if len(losses) > 1 else losses[-1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        for k, l in enumerate(losses, 1):
            loss_acc.setdefault(k, []).append(l.item())
        if (step + 1) % 100 == 0 or step == 0:
            msg = " ".join(f"L{k}={sum(v[-100:])/len(v[-100:]):.3f}" for k, v in sorted(loss_acc.items()))
            print(f"step {step+1}/{args.steps} {msg} ({(time.time()-t0)/(step+1):.2f}s/it)", flush=True)
            log["entries"].append({"step": step + 1, "losses": {k: sum(v[-100:]) / len(v[-100:]) for k, v in sorted(loss_acc.items())}})

    import os
    os.makedirs(args.out, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": vars(args)}, os.path.join(args.out, "tiny.pt"))
    with open(os.path.join(args.out, "log.json"), "w") as f:
        json.dump(log, f)
    print(f"saved to {args.out} ({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
