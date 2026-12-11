"""속도 벤치 — baseline vs torch.compile, steps=3, 배치1 디코딩.

측정: 프롬프트 처리 후 순수 디코드 구간의 tok/s (150토큰 x 2회)
검증: 컴파일 후에도 일관된 텍스트가 나오는가
"""
import sys, os, time, json

sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")

import torch
torch.set_num_threads(2)

import loopres
from transformers import AutoModelForCausalLM
from loopres.data import chat_prompt, load_tokenizer

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_compile.json")


def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError


def measure(model, tok, prompt_text, n_tokens=150, tag=""):
    inputs = tok(prompt_text, add_special_tokens=False, return_tensors="pt").to("cuda")
    res = []
    for rep in range(2):
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**inputs, do_sample=False, max_new_tokens=n_tokens,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        torch.cuda.synchronize()
        dt = time.time() - t0
        n = gen.shape[1] - inputs.input_ids.shape[1]
        res.append((n, dt, n / max(dt, 1e-9)))
        print(f"  [{tag}] rep{rep}: {n} tokens in {dt:.1f}s = {n/max(dt,1e-9):.1f} tok/s", flush=True)
    text = tok.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return res, text


def main():
    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()
    model.config.steps = 3
    q = chat_prompt(tok, [{"role": "user", "content": "Explain in a few sentences why the sky is blue, then compute 17*23."}])
    out = {"steps": 3}

    print("=== baseline 측정 (1회는 warmup 겸) ===", flush=True)
    base, base_text = measure(model, tok, q, tag="base")
    out["baseline"] = [r[2] for r in base]
    out["baseline_text_head"] = base_text[:200]

    print("\n=== torch.compile 시도 (reduce-overhead) — 첫 컴파일은 수 분 소요 ===", flush=True)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        model.forward = torch.compile(model.forward, mode="reduce-overhead", dynamic=True)
        t0 = time.time()
        comp, comp_text = measure(model, tok, q, tag="compiled")
        out["compile_walltime"] = time.time() - t0
        out["compiled"] = [r[2] for r in comp]
        out["compiled_text_head"] = comp_text[:200]
    except Exception as e:
        out["compile_error"] = f"{type(e).__name__}: {str(e)[:500]}"
        print("compile failed:", out["compile_error"], flush=True)

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("\nsaved:", OUT, flush=True)
    if "compiled" in out:
        print(f"속도비: base {out['baseline'][-1]:.1f} → compiled {out['compiled'][-1]:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
