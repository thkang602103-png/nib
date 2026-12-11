"""수면 학습 1단계 — 각성: GSM8K 에피소드 생성기.

밤새 에이전트가 파이썬 도구로 수학 문제를 풀고, 정답 검증된 궤적만 남긴다.
STaR/기각-샘플링의 데이터 생산기. 에피소드마다 즉시 jsonl 추가 — 추락해도 생존.
"""
import sys, os, re, json, time
sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
torch.set_num_threads(2)

from agent import SYSTEM_PROMPT, run_python

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "episodes.jsonl")
MAX_ROUNDS = 6
MAX_TOKENS_PER_ROUND = 700
BUDGET_TOTAL = 13000
TEMP = 0.6

MATH_PROMPT = SYSTEM_PROMPT + """

For math word problems: think through the problem, use <python> for ALL calculations, then end with 'The answer is X' where X is the final number. NEVER use <search> for math problems - no external facts are needed."""


def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError


def sample_next(logits, temperature=TEMP, top_p=0.95):
    logits = logits.float() / temperature
    probs = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = cumsum - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum()
    idx = torch.multinomial(sorted_probs, 1)
    return sorted_idx.gather(-1, idx)[0]


def extract_final_number(text):
    """마지막 구간에서 숫자 추출 — 'The answer is X' 우선, 없으면 마지막 숫자."""
    m = re.findall(r"answer is[^\d\-]*(-?[\d,]+(?:\.\d+)?)", text, re.I)
    if m:
        return m[-1].replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text[-200:])
    return nums[-1].replace(",", "") if nums else None


def repetition_detected(text):
    tail = text.replace(" ", "")[-300:]
    if len(tail) < 60:
        return False
    chunk = tail[-30:]
    return tail.count(chunk) >= 3


def run_episode(model, tok, question, eos_ids):
    """연속 디코드 에피소드 — 전체 텍스트와 메타데이터 반환."""
    msgs = [{"role": "system", "content": MATH_PROMPT}, {"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    prompt_text = text

    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    next_logits = out.logits[0, -1]

    body = ""
    n_generated = n_injected = 0
    n_python = 0
    terminated = False
    repetition = False

    def feed(token_ids):
        nonlocal past
        t = torch.tensor([token_ids], device="cuda", dtype=torch.long)
        with torch.no_grad():
            out = model(input_ids=t, past_key_values=past, use_cache=True)
        past = out.past_key_values
        return out.logits[0, -1]

    for rnd in range(MAX_ROUNDS):
        piece_ids = []
        hit_tool = hit_eos = False
        for _ in range(MAX_TOKENS_PER_ROUND):
            nxt = int(sample_next(next_logits).item())
            piece_ids.append(nxt)
            n_generated += 1
            if nxt in eos_ids:
                hit_eos = True
                break
            tail = tok.decode(piece_ids[-15:], skip_special_tokens=True)
            if "</python>" in tail:
                hit_tool = True
                break
            t_in = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
            with torch.no_grad():
                out = model(input_ids=t_in, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_logits = out.logits[0, -1]
        piece = tok.decode(piece_ids, skip_special_tokens=False)
        body += piece
        if repetition_detected(body):
            repetition = True
            break
        if hit_eos:
            terminated = True
            break
        if not hit_tool:
            break
        m = re.search(r"<python>(.*?)</python>", piece, re.S)
        if not m:
            break
        n_python += 1
        result = run_python(m.group(1).strip())
        inject = f"\n<output>\n{result}\n</output>\n"
        body += inject
        inj_ids = tok.encode(inject, add_special_tokens=False)
        n_injected += len(inj_ids)
        if ids.shape[1] + n_generated + n_injected > BUDGET_TOTAL:
            break
        next_logits = feed(inj_ids)

    # 반복 오염 차단: 첫 </think> 이후는 절단
    cut = body.find("</think>")
    if cut != -1:
        body = body[: cut + len("</think>")]
    return {
        "prompt_text": prompt_text,
        "body": body,
        "n_generated": n_generated,
        "n_python": n_python,
        "terminated": terminated,
        "repetition": repetition,
    }


def main():
    import loopres
    from transformers import AutoModelForCausalLM
    from loopres.data import load_tokenizer
    from datasets import load_dataset
    import random

    n_target = int(os.environ.get("NIB_EPISODES", "400"))
    start_idx = int(os.environ.get("NIB_START", "0"))

    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    model.config.steps = 3
    print(f"[수면학습 각성] target {n_target} episodes from #{start_idx}", flush=True)

    eos_ids = {tok.eos_token_id}
    for t in ["<|im_end|>", "<|endoftext|>"]:
        tid = tok.convert_tokens_to_ids(t)
        if tid is not None:
            eos_ids.add(tid)

    ds = load_dataset("openai/gsm8k", "main", split="train")
    random.seed(42)
    order = list(range(len(ds)))
    random.shuffle(order)

    done_problems = set()
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8") as f:
            for line in f:
                try:
                    done_problems.add(json.loads(line)["idx"])
                except Exception:
                    pass
    print(f"이미 완료: {len(done_problems)}", flush=True)

    stats = {"n": 0, "verified": 0, "terminated": 0, "python_used": 0}
    f_out = open(OUT, "a", encoding="utf-8")
    for count, idx in enumerate(order):
        if idx in done_problems:
            continue
        if stats["n"] >= n_target:
            break
        row = ds[idx]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        t0 = time.time()
        try:
            ep = run_episode(model, tok, row["question"], eos_ids)
        except Exception as e:
            print(f"#{idx} 에러: {type(e).__name__} {str(e)[:100]}", flush=True)
            continue
        final_num = extract_final_number(ep["body"])
        try:
            verified = final_num is not None and abs(float(final_num) - float(gold)) < 1e-4
        except (ValueError, TypeError):
            verified = False
        rec = {
            "idx": idx, "question": row["question"], "gold": gold,
            "body": ep["body"], "final_num": final_num, "verified": verified,
            "n_python": ep["n_python"], "terminated": ep["terminated"],
            "repetition": ep["repetition"], "n_generated": ep["n_generated"], "has_search": "<search>" in ep["body"],
            "wall": round(time.time() - t0, 1),
        }
        f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f_out.flush()
        stats["n"] += 1
        stats["verified"] += int(verified)
        stats["terminated"] += int(ep["terminated"])
        stats["python_used"] += int(ep["n_python"] > 0)
        if stats["n"] % 10 == 0:
            print(f"[{stats['n']}] 검증 {stats['verified']} 종단 {stats['terminated']} 파이썬 {stats['python_used']} | 방금 {rec['wall']}s", flush=True)

    f_out.close()
    print(f"완료: {stats}", flush=True)


if __name__ == "__main__":
    main()
