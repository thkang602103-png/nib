"""아기 루프 LM 학습기 — fp16 / 1.58bit 대조 실험.

사용: python train_tinylm.py --bitnet 0|1 --steps 30000
설계:
  - 코퍼스 일부(200MB)를 미리 토큰화해 디스크 캐시 — 두 판이 같은 캐시 공유
  - 무작위 윈도우 샘플링, 경계 감독 (깊이 1~T 동시)
  - 주기적으로 같은 프롬프트를 깊이 1/2/3/4로 생성 → 성장+깊이효과 동시 관찰
"""
import sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn.functional as F

from bitnet_tiny import TinyLoopLM, param_count

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "TinyStoriesV2-GPT4-train.txt")
CACHE = os.path.join(HERE, "ids_cache.npy")
TOKJSON = os.path.join(HERE, "bpe8k.json")

PAD, BOS, EOS = 0, 1, 2
SEQ = 256
T_TRAIN = 4


def load_tokenizer():
    from tokenizers import Tokenizer
    return Tokenizer.from_file(TOKJSON)


def build_cache(tok, nbytes=200_000_000):
    """코퍼스 앞부분을 토큰화해 uint16 캐시로 저장."""
    if os.path.exists(CACHE):
        return np.load(CACHE)
    print("토큰 캐시 구축 중 (1~2분)...", flush=True)
    t0 = time.time()
    ids = []
    read = 0
    chunk = []
    with open(CORPUS, encoding="utf-8") as f:
        while read < nbytes:
            block = f.read(1_000_000)
            if not block:
                break
            read += len(block.encode("utf-8", errors="ignore"))
            # <|endoftext|>를 EOS 토큰으로 치환
            block = block.replace("<|endoftext|>", "\n<eos>\n")
            chunk.append(block)
    text = "".join(chunk)
    # 배치 인코딩 (줄 단위가 빠름) — EOS는 <|endoftext|>→<eos> 치환으로만 들어감
    # (줄마다 넣으면 EOS가 과다해져 모델이 즉사하는 버그였음)
    enc = tok.encode_batch(text.split("\n"))
    arrs = []
    for e in enc:
        a = np.array(e.ids, dtype=np.uint16)
        if len(a) > 4:
            arrs.append(a)
    allids = np.concatenate(arrs)
    np.save(CACHE, allids)
    print(f"캐시 완료: {len(allids)/1e6:.1f}M 토큰 ({time.time()-t0:.0f}초)", flush=True)
    return allids


def sample_batch(ids, B, L, device):
    starts = np.random.randint(0, len(ids) - L - 1, size=B)
    x = np.stack([ids[s:s + L] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitnet", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d", type=int, default=512)
    args = ap.parse_args()

    tag = "bit158" if args.bitnet else "fp16"
    outdir = os.path.join(HERE, f"ckpt_{tag}")
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "train.log")

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    tok = load_tokenizer()
    vocab = tok.get_vocab_size()
    ids = build_cache(tok)
    log(f"[{tag}] 캐시 {len(ids)/1e6:.0f}M 토큰, vocab {vocab}")

    device = "cuda"
    model = TinyLoopLM(vocab, d=args.d, bitnet=bool(args.bitnet)).to(device)
    log(f"파라미터: {param_count(model)/1e6:.1f}M (bitnet={args.bitnet})")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + np.cos(np.pi * min(s / args.steps, 1.0)))))

    PROMPT = "Once upon a time, there was a little girl named Lily."

    def demo(step):
        """깊이 1/2/4로 같은 프롬프트 생성 — 성장과 깊이 효과 동시 관찰."""
        enc = tok.encode(PROMPT)
        x = torch.tensor([enc.ids], device=device)
        lines = [f"--- step {step} 생성 샘플 ---"]
        for T in (1, 2, 4):
            out = model.generate(x.clone(), T=T, max_new=60)
            text = tok.decode(out[len(enc.ids):], skip_special_tokens=True)
            lines.append(f"[T{T}] {text[:150]}")
        log("\n".join(lines))

    model.train()
    t0 = time.time()
    loss_acc, loss_n = 0.0, 0
    depth_losses = [0.0] * T_TRAIN
    for step in range(args.steps):
        x = sample_batch(ids, args.batch, SEQ, device)
        inp, tgt = x[:, :-1], x[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outs = model.forward_all_depths(inp, T_TRAIN, PAD)
            loss = 0.0
            for k, lg in enumerate(outs):
                l = F.cross_entropy(lg.float().reshape(-1, vocab), tgt.reshape(-1),
                                    ignore_index=PAD)
                loss = loss + l / len(outs)
                depth_losses[k] += float(l)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_acc += float(loss)
        loss_n += 1

        if (step + 1) % 500 == 0:
            el = time.time() - t0
            dl = [f"{v / loss_n:.2f}" for v in depth_losses]
            log(f"step {step+1}/{args.steps} loss {loss_acc/loss_n:.3f} 깊이별 [{' '.join(dl)}] "
                f"({el/60:.1f}분, {args.batch*SEQ*(step+1)/el/1000:.0f}k tok/s)")
            loss_acc, loss_n = 0.0, 0
            depth_losses = [0.0] * T_TRAIN
        if (step + 1) % 5000 == 0:
            demo(step + 1)
            torch.save({"model": model.state_dict(), "args": vars(args)},
                       os.path.join(outdir, f"step{step+1}.pt"))
            model.train()

    demo(args.steps)
    torch.save({"model": model.state_dict(), "args": vars(args)},
               os.path.join(outdir, "final.pt"))
    log(f"완료 — {outdir}/final.pt")


if __name__ == "__main__":
    main()
