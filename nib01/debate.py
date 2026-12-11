"""심심풀이 — 얕은 자아(steps=1) vs 깊은 자아(steps=3) 토론 배틀.
같은 모델, 다른 깊이. 번갈아가며 논쟁하고 심판(깊은 자아)이 판정.
"""
import sys, os, time
sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")
import torch
torch.set_num_threads(2)
import loopres
from transformers import AutoModelForCausalLM
from loopres.data import chat_prompt, load_tokenizer

TOPIC = sys.argv[1] if len(sys.argv) > 1 else "민트초코는 치약 맛인가?"
ROUNDS = 3

def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError

ckpt = find_ckpt()
tok = load_tokenizer(ckpt)
model = AutoModelForCausalLM.from_pretrained(ckpt, dtype="auto").cuda().eval()

def say(system, user, steps, max_new=180):
    model.config.steps = steps
    text = chat_prompt(tok, [{"role": "system", "content": system}, {"role": "user", "content": user}])
    inputs = tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True,
                             temperature=0.7, top_p=0.95, pad_token_id=tok.eos_token_id)
    gen = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # think 태그 정리
    gen = gen.split("</think>")[-1].strip()
    return gen[:600]

print(f"\n{'='*60}")
print(f"토론 주제: {TOPIC}")
print(f"얕은이(steps=1, 찬성) vs 깊은이(steps=3, 반대)")
print(f"{'='*60}\n")

shallow_log, deep_log = "", ""
sys_shallow = "당신은 열정적이고 성급한 토론자. 한국어로 짧고 강하게 2~3문장만 주장한다. 근거 없이 감정적으로 밀어붙이는 스타일."
sys_deep = "당신은 침착하고 논리적인 토론자. 한국어로 짧고 명확하게 2~3문장만 반박한다. 상대 주장의 허점을 짚는 스타일."

for r in range(1, ROUNDS + 1):
    print(f"--- 라운드 {r} ---")
    q1 = f"주제: {TOPIC}\n찬성 입장에서 주장하라." + (f"\n상대(반대측)의 이전 말: {deep_log}" if deep_log else "")
    a1 = say(sys_shallow, q1, steps=1)
    shallow_log = a1
    print(f"[얕은이/찬성] {a1}\n")

    q2 = f"주제: {TOPIC}\n반대 입장에서 반박하라.\n상대(찬성측)의 말: {shallow_log}"
    a2 = say(sys_deep, q2, steps=3)
    deep_log = a2
    print(f"[깊은이/반대] {a2}\n")

print(f"{'='*60}")
print("심판 판정 (steps=3):")
sys_judge = "당신은 공정한 심판. 한국어로 누가 이겼는지 한 줄 이유와 함께 판정한다."
judge_q = f"주제: {TOPIC}\n찬성 최종: {shallow_log}\n반대 최종: {deep_log}\n누가 더 논리적이었나?"
print(say(sys_judge, judge_q, steps=3, max_new=150))
