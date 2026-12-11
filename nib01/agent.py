"""NIB v0.1 에이전트 — 사고 중 도구를 쓰는 깊은 사고 모델.

도구:
  <search>질의</search>   → SearXNG 검색 + 상위 페이지 본문 추출
  <python>코드</python>   → 파이썬 실행, stdout 반환

루프: 생성 → 닫힘 태그 감지 시 중단 → 도구 실행 → <output> 삽입 → 생성 재개
제한: 라운드 수와 총 토큰 예산으로 — 컨텍스트 16k 안에서 놀아야 함.
"""
import sys, os, re, json, time, threading, io
import urllib.request, urllib.parse

sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")

import torch
torch.set_num_threads(2)

SEARX = os.environ.get("SEARX_URL", "http://127.0.0.1:8888")
MAX_SEARCH_CHARS = 2200   # 검색 결과 주입 총량 제한 (토큰 예산)
MAX_PYOUT_CHARS = 1500
MAX_ROUNDS = 8

SYSTEM_PROMPT = """You are a careful researcher with real tools. You think step by step.

CRITICAL: The tools actually execute. When you write a tool call, real code runs or a real internet search happens, and you receive genuine results.

EXAMPLE of correct tool use — if asked "what is the population of Lyon times 3":
<search>population of Lyon France</search>
then you receive: <output>[city data...] Lyon population: 522,000</output>
then you write: <python>print(522000 * 3)</python>
and receive: <output>1566000</output>
then you answer: The population of Lyon is about 522,000, so times 3 it is 1,566,000.

RULES:
1. NEVER write example text like "your query" or "your code" inside tool tags — write the ACTUAL query or ACTUAL code.
2. For ANY fact about the real world (specs, dates, news, prices, people), you MUST use <search>first — your memory is unreliable and often wrong. Do not trust your memory for facts.
2b. Search results MIX similar but different things (e.g. RTX 4070 vs 4070 SUPER vs 4070 Ti SUPER are DIFFERENT products with DIFFERENT specs). Trust only facts that multiple sources agree on, and only for the EXACT thing asked.
3. For ANY calculation, use <python>print(...)</python> with real numbers — never compute in your head.
4. Tool format exactly: <search>actual query words</search> or <python>actual python code</python>
5. When you have all results, give the final answer in the user's language."""


# ---------- 도구 실행 ----------

def run_python(code: str) -> str:
    """제한된 파이썬 실행 — stdout 캡처. 로컬 모델 코드이므로 간이 샌드박스."""
    result = {}

    def _exec():
        buf = io.StringIO()
        g = {"__builtins__": __builtins__, "math": __import__("math")}
        old = sys.stdout
        try:
            sys.stdout = buf
            exec(code, g)
        except Exception as e:
            buf.write(f"[error] {type(e).__name__}: {e}")
        finally:
            sys.stdout = old
        result["out"] = buf.getvalue()

    t = threading.Thread(target=_exec, daemon=True)
    t.start()
    t.join(timeout=20)
    if t.is_alive():
        return "[error] execution timeout (20s)"
    out = result.get("out", "")
    return out[:MAX_PYOUT_CHARS] if out.strip() else "[no output — print() 하세요]"


def fetch_page(url: str) -> str:
    try:
        import trafilatura
        html = urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=12
        ).read().decode("utf-8", errors="ignore")
        text = trafilatura.extract(html, include_tables=True, favor_recall=True) or ""
        return text.strip()
    except Exception:
        return ""


def run_search(query: str) -> str:
    """스니펫 중심 설계: 8개 출처의 스니펫을 주 증거로 (교차 검증 구조),
    상위 2개 페이지 본문은 보조로 병렬 추출 — 실패해도 스니펫은 살아있음."""
    try:
        url = f"{SEARX}/search?q={urllib.parse.quote_plus(query)}&format=json"
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.load(r)
    except Exception as e:
        return f"[search error] {e}"
    results = data.get("results", [])
    if not results:
        return "[no results]"

    # 개체별 재순위화: 쿼리의 숫자/모델명과 다른 모델명이 제목에 있으면 강등
    import re as _re
    qtokens = set(_re.findall(r"\d+[a-zA-Z]*|\b\w{4,}\b", query.lower()))
    def score(r):
        title = (r.get("title") or "").lower()
        nums_in_q = set(_re.findall(r"\d{3,}", query.lower()))
        nums_in_t = set(_re.findall(r"\d{3,}", title))
        foreign = len(nums_in_t - nums_in_q)  # 쿼리에 없는 숫자(다른 모델)
        shared = len(qtokens & set(_re.findall(r"\w+", title)))
        return shared - 3 * foreign
    results = sorted(results, key=score, reverse=True)
    # 중복 스니펫 제거
    seen, dedup = set(), []
    for r in results:
        key = (r.get("content") or "")[:80]
        if key not in seen:
            seen.add(key)
            dedup.append(r)
    results = dedup

    # 1) 스니펫 다수결 — 출처별로 번호를 매겨 제시
    lines = ["Search results (multiple sources — cross-check them, watch for different products/topics being mixed):"]
    for i, r in enumerate(results[:8], 1):
        snip = (r.get("content") or "").strip().replace("\n", " ")
        if snip:
            lines.append(f"[{i}] {r.get('title','')}: {snip[:250]}")

    # 2) 상위 2개 본문 보조 — 병렬 추출, 짧게
    from concurrent.futures import ThreadPoolExecutor
    links = [r.get("url", "") for r in results[:2]]
    with ThreadPoolExecutor(2) as ex:
        bodies = list(ex.map(fetch_page, links))
    budget = 700
    for r, body in zip(results[:2], bodies):
        if len(body) > 200 and budget > 0:
            piece = body[:budget]
            lines.append(f"\n[detail from {r.get('title','')[:50]}]\n{piece}")
            budget -= len(piece)
    return "\n".join(lines)[:MAX_SEARCH_CHARS + 600]


# ---------- 생성 루프 ----------

class ToolStop:
    """닫힘 태그 토큰열 감지용 — 매 스텝 꼬리 검사."""
    def __init__(self, tok):
        self.seqs = []
        for tag in ["</search>", "</python>"]:
            ids = tok.encode(tag, add_special_tokens=False)
            self.seqs.append(ids)

    def check(self, ids_tail):
        for seq in self.seqs:
            n = len(seq)
            if len(ids_tail) >= n and list(ids_tail[-n:]) == seq:
                return True
        return False


def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError


def main():
    import loopres  # 등록
    from transformers import AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
    from loopres.data import load_tokenizer

    question = sys.argv[1] if len(sys.argv) > 1 else "RTX 4070 SUPER의 VRAM은 몇 GB인가? 그리고 그것의 제곱근을 파이썬으로 계산해줘."
    steps = int(os.environ.get("NIB_STEPS", "3"))

    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    model.config.steps = steps
    print(f"[NIB v0.1] steps={steps}, 질문: {question[:80]}", flush=True)

    class Stopper(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            tail = tok.decode(input_ids[0][-12:], skip_special_tokens=True)
            return "</search>" in tail or "</python>" in tail

    stopper = StoppingCriteriaList([Stopper()])

    msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    total_new = 0
    t_start = time.time()

    for rnd in range(MAX_ROUNDS):
        inputs = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        prompt_len = inputs.input_ids.shape[1]
        budget = 15000 - prompt_len
        if budget < 300:
            print("[예산 소진 — 강제 종단]", flush=True)
            break
        with torch.no_grad():
            gen = model.generate(**inputs, do_sample=True, temperature=0.6, top_p=0.95,
                                 max_new_tokens=min(1200, budget),
                                 stopping_criteria=stopper,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        new_ids = gen[0][prompt_len:]
        piece = tok.decode(new_ids, skip_special_tokens=False)
        total_new += len(new_ids)
        print(piece, end="", flush=True)

        # 도구 호출이 EOS보다 앞에 있으면 도구 우선
        m = re.search(r"<(search|python)>(.*?)</\1>", piece, re.S)
        im_end = piece.find("<|im_end|>")
        if im_end != -1 and (not m or im_end < m.start()):
            break
        if not m:
            # 도구 없이 멈춤 — 최종 답으로 간주하거나 계속
            if len(new_ids) < 1150:
                break
            text += piece
            continue
        piece = piece[: m.end()]  # 첫 도구 호출 직후까지만 — 그 뒤 각본은 버림
        kind, payload = m.group(1), m.group(2).strip()
        print(f"\n\n[도구 실행: {kind}] {payload[:100]}", flush=True)
        if kind == "search":
            out = run_search(payload)
        else:
            out = run_python(payload)
        print(f"[도구 결과 {len(out)}자]", flush=True)
        # 생성문에 결과를 이어붙임 — 종단 특수토큰은 제거하고 계속
        piece_clean = piece.replace(tok.eos_token or "", "").replace("<|im_end|>", "")
        text += piece_clean + f"\n<output>\n{out}\n</output>\n"

    dt = time.time() - t_start
    print(f"\n\n=== 완료: {total_new} 토큰 생성, {dt:.0f}초, {total_new/max(dt,1):.1f} tok/s ===", flush=True)


if __name__ == "__main__":
    main()
