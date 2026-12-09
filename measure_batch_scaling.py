"""
핵심 전제 검증: RTX 4070 SUPER 12GB에서 배치 크기별 디코딩 처리량 측정

가설: 메모리 대역폭 바운드 구간에서는 배치를 늘려도 스트림당 속도가 거의 유지된다
     (= 병렬 추론의 한계비용이 0에 가까운 '공짜 병렬성 구간'이 존재한다)

측정: batch_size in [1,2,4,8,16,32,64]마다 고정 토큰 수 생성, 벽시계 측정
산출: 스트림당 tok/s, 총 처리량(aggregate tok/s), 배치 대비 시간 비율
"""
import json
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GEN_TOKENS = 128
PROMPT = "다음 수학 문제를 단계별로 풀어라: 철수는 사과 23개를 가지고 있었다. 5개를 먹고 12개를 더 샀다. 사과는 몇 개인가?\n\n"

def measure(model, tokenizer, batch_size, device="cuda"):
    prompts = [PROMPT] * batch_size
    tok = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    # warmup
    with torch.no_grad():
        model.generate(**tok, max_new_tokens=8, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**tok, max_new_tokens=GEN_TOKENS, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    per_stream = GEN_TOKENS / dt
    return {
        "batch": batch_size,
        "wall_s": round(dt, 3),
        "tok_per_s_per_stream": round(per_stream, 1),
        "aggregate_tok_per_s": round(per_stream * batch_size, 1),
        "time_ratio_vs_b1": None,  # filled later
    }

def main():
    print(f"torch {torch.__version__}, cuda {torch.version.cuda}, gpu {torch.cuda.get_device_name(0)}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="cuda"
    )
    model.eval()
    results = []
    for bs in [1, 2, 4, 8, 16, 32, 64]:
        r = measure(model, tokenizer, bs)
        results.append(r)
        print(f"batch {bs:3d}: {r['wall_s']:.2f}s | stream {r['tok_per_s_per_stream']:.1f} tok/s | total {r['aggregate_tok_per_s']:.0f} tok/s")
    base = results[0]["wall_s"]
    for r in results:
        r["time_ratio_vs_b1"] = round(r["wall_s"] / base, 3)
    # 공짜 병렬성 지표: 배치 N에서 벽시계가 배치1의 몇 배인가. 1.0에 가까울수록 공짜.
    with open(r"C:\Users\강\Desktop\agi12\results\batch_scaling.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nsaved results/batch_scaling.json")
    print("\n배치 | 벽시계 비율 | 총처리량 배율")
    for r in results:
        print(f"{r['batch']:4d} | {r['time_ratio_vs_b1']:7.2f}x | {r['aggregate_tok_per_s'] / results[0]['aggregate_tok_per_s']:6.1f}x")

if __name__ == "__main__":
    main()
