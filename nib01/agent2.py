"""NIB v0.2 에이전트 — 연속 디코드 버전. 재계산 없이 KV 캐시를 이어감.

v0.1과의 차이: 도구 실행 후 전체 대화를 다시 읽지 않고, 주입문 토큰만 이어서 처리.
수동 디코드 루프 — 토큰 단위 통제, 나중에 추측 디코딩의 토대.
"""
import sys, os, re, json, time, threading, io
import urllib.request, urllib.parse

sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")

import torch
torch.set_num_threads(2)

SEARX = os.environ.get("SEARX_URL", "http://127.0.0.1:8888")
MAX_SEARCH_CHARS = 2200
MAX_PYOUT_CHARS = 1500
MAX_ROUNDS = 8

# v0.1과 동일한 프롬프트 재사용
from agent import SYSTEM_PROMPT, run_python, run_search  # noqa: E402


def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError


def sample_next(logits, temperature=0.6, top_p=0.95):
    logits = logits.float() / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = cumsum - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    idx = torch.multinomial(sorted_probs, 1)
    return sorted_idx.gather(-1, idx)[0]


def main():
    import loopres  # 등록
    from transformers import AutoModelForCausalLM
    from loopres.data import load_tokenizer

    question = sys.argv[1] if len(sys.argv) > 1 else "RTX 4070 SUPER의 VRAM은 몇 GB인가? 그리고 그것의 제곱근을 파이썬으로 계산해줘."
    steps = int(os.environ.get("NIB_STEPS", "3"))

    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    model.config.steps = steps
    print(f"[NIB v0.2] steps={steps} 연속디코드 | 질문: {question[:80]}", flush=True)

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()

    eos_ids = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|endoftext|>"]:
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None:
            eos_ids.add(tid)

    t_start = time.time()
    # 프리필 1회 — 이후 재계산 없음
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    next_logits = out.logits[0, -1]
    prefill_len = ids.shape[1]
    print(f"[프리필 {prefill_len} 토큰 완료]", flush=True)

    gen_text = ""
    n_generated = 0
    n_injected = 0
    rounds = 0

    def feed(token_ids):
        """토큰들을 캐시에 이어서 처리 — 마지막 로짓 반환."""
        nonlocal past
        t = torch.tensor([token_ids], device="cuda", dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=t, past_key_values=past, use_cache=True)
        past = out.past_key_values
        return out.logits[0, -1]

    while rounds < MAX_ROUNDS and (prefill_len + n_generated + n_injected) < 14500:
        # 디코드 — 도구 닫힘 또는 EOS까지
        piece_ids = []
        hit_tool = False
        hit_eos = False
        for _ in range(1100):
            nxt = int(sample_next(next_logits).item())
            piece_ids.append(nxt)
            n_generated += 1
            if nxt in eos_ids:
                hit_eos = True
                break
            tail = tok.decode(piece_ids[-15:], skip_special_tokens=True)
            if "</search>" in tail or "</python>" in tail:
                hit_tool = True
                break
            logits_in = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
            with torch.no_grad():
                out = model(input_ids=logits_in, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_logits = out.logits[0, -1]

        piece = tok.decode(piece_ids, skip_special_tokens=False)
        gen_text += piece
        print(piece, end="", flush=True)

        if hit_eos or not hit_tool:
            break
        rounds += 1
        m = re.search(r"<(search|python)>(.*?)</\1>", piece, re.S)
        if not m:
            break
        kind, payload = m.group(1), m.group(2).strip()
        print(f"\n\n[도구 실행: {kind}] {payload[:100]}", flush=True)
        result = run_search(payload) if kind == "search" else run_python(payload)
        print(f"[도구 결과 {len(result)}자]", flush=True)

        inject = f"\n<output>\n{result}\n</output>\n"
        inj_ids = tok.encode(inject, add_special_tokens=False)
        n_injected += len(inj_ids)
        next_logits = feed(inj_ids)  # 주입문만 처리 — 재계산 없음

    dt = time.time() - t_start
    print(f"\n\n=== 완료: 생성 {n_generated} + 주입 {n_injected} 토큰, {dt:.0f}초, {n_generated/max(dt,1):.1f} tok/s(생성분) ===", flush=True)


if __name__ == "__main__":
    main()
