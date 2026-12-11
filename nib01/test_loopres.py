"""NIB v0.1 첫 테스트 — LoopRes-Qwen3-1.7B 다운로드 검증 + 깊이 다이얼 동작 확인.

질문들:
  1. 로드/생성이 되는가
  2. steps(루프 횟수)를 바꾸면 출력이 달라지는가 — 다이얼의 존재
  3. 토큰/초 속도 측정 — 12GB 실용성
  4. 우리 errfix 과제에서 깊이 반응이 보이는가 (소표본 프로브)
"""
import sys, os, time, random, json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("nib01", "LoopRes"))
sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")

import torch
torch.set_num_threads(2)

import loopres  # 등록 필수
from transformers import AutoModelForCausalLM
from loopres.data import chat_prompt, load_tokenizer

sys.path.insert(0, r"C:\Users\강\Desktop\agi12\looped")
sys.path.insert(0, r"C:\Users\강\Desktop\agi12")

CKPT = os.environ.get("LOOPRES_CKPT", "")


def find_ckpt():
    if CKPT:
        return CKPT
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError("checkpoint not downloaded yet")


def main():
    ckpt = find_ckpt()
    print("checkpoint:", ckpt)
    tok = load_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    cfg_steps = getattr(model.config, "steps", None)
    print(f"loaded. trained steps={cfg_steps}, params={sum(p.numel() for p in model.parameters())/1e9:.2f}B")

    def ask(q, steps=None, max_new=2048, sample=True):
        if steps is not None:
            model.config.steps = steps
        text = chat_prompt(tok, [{"role": "user", "content": q}])
        inputs = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, do_sample=sample, temperature=0.6, top_p=0.95,
                                 max_new_tokens=max_new, pad_token_id=tok.pad_token_id or tok.eos_token_id)
        dt = time.time() - t0
        out_ids = gen[0][inputs.input_ids.shape[1]:]
        n = len(out_ids)
        return tok.decode(out_ids, skip_special_tokens=True), n / max(dt, 1e-9), dt

    # 1) 기본 생성 테스트
    q = "What is 17 + 25 * 3? Think briefly and give the final number."
    ans, tps, dt = ask(q, steps=cfg_steps, max_new=512)
    print(f"\n[기본 생성, steps={cfg_steps}] {tps:.1f} tok/s")
    print(ans[:600])

    # 2) 깊이 다이얼 — 같은 문제, steps 변화
    print("\n[깊이 다이얼 테스트]")
    for s in [1, 2, 3, 4]:
        try:
            ans, tps, dt = ask("Compute step by step: start with 5, add 7, multiply by 2, subtract 3. Final answer?", steps=s, max_new=400, sample=False)
            tail = ans.strip().replace("\n", " ")[-120:]
            print(f"steps={s}: {tps:.1f} tok/s | ...{tail}")
        except Exception as e:
            print(f"steps={s}: ERROR {e}")

    print("\nvram MB:", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
