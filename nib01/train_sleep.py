"""수면 학습 2단계 — 공고화: 검증된 에피소드로 LoRA SFT.

설계 (문헌 근거):
  - 검증된 에피소드만 (STaR/기각샘플링)
  - <output> 주입 토큰은 손실 마스킹 (Search-R1의 retrieved token masking)
  - 단순하게 — 트릭 없이 (JustRL)
  - LoRA: 형식/종단은 얕은 적응 (SLM 스키마 준수 문헌)
"""
import sys, os, re, json, math
sys.path.insert(0, r"C:\Users\강\Desktop\agi12\LoopRes")

import torch
torch.set_num_threads(2)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sleep_lora_v1")
EPISODES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "episodes.jsonl")
MAX_LEN = 2048


def find_ckpt():
    base = os.path.expanduser(r"~\.cache\huggingface\hub\models--oahzxl--LoopRes-Qwen3-1.7B\snapshots")
    for d in os.listdir(base):
        p = os.path.join(base, d)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "config.json")):
            return p
    raise FileNotFoundError


INJ_RE = re.compile(r"(\n<output>\n.*?\n</output>\n)", re.S)


def build_example(tok, rec):
    """에피소드 → (input_ids, labels). 프롬프트와 주입분은 -100."""
    # 프롬프트 재구성 — 생성시와 동일한 채팅 템플릿
    from gen_episodes import MATH_PROMPT
    msgs = [{"role": "system", "content": MATH_PROMPT}, {"role": "user", "content": rec["question"]}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt_ids = tok.encode(prompt, add_special_tokens=False)

    body = rec["body"]
    parts = INJ_RE.split(body)
    ids, labels = list(prompt_ids), [-100] * len(prompt_ids)
    for i, part in enumerate(parts):
        if not part:
            continue
        seg = tok.encode(part, add_special_tokens=False)
        ids += seg
        is_injection = (i % 2 == 1)  # split 교대: 홀수가 주입분
        labels += ([-100] * len(seg)) if is_injection else list(seg)
    ids, labels = ids[:MAX_LEN], labels[:MAX_LEN]
    return ids, labels


def load_data(tok):
    recs = []
    with open(EPISODES, encoding="utf-8") as f:
        for line in f:
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    good = [r for r in recs if r.get("verified") and not r.get("repetition") and not r.get("has_search") and r.get("terminated")]
    partial = [r for r in recs if r.get("verified") and not r.get("repetition") and r not in good]
    print(f"총 {len(recs)} 중 최상급 {len(good)} (종단+검증+무검색), 차급 {len(partial)}", flush=True)
    use = good if len(good) >= 50 else good + partial
    examples = []
    for r in use:
        try:
            ids, labels = build_example(tok, r)
            n_supervised = sum(1 for x in labels if x != -100)
            if n_supervised > 30:
                examples.append({"input_ids": ids, "labels": labels})
        except Exception:
            pass
    print(f"학습 예제 {len(examples)}개", flush=True)
    return examples


def main():
    import loopres
    from transformers import AutoModelForCausalLM
    from loopres.data import load_tokenizer
    from peft import LoraConfig, get_peft_model

    ckpt = find_ckpt()
    tok = load_tokenizer(ckpt)
    model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda()
    model.config.steps = 3
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lcfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    examples = load_data(tok)
    if len(examples) < 20:
        print("데이터 부족 — 중단", flush=True)
        return

    pad_id = tok.pad_token_id or tok.eos_token_id

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            n = len(b["input_ids"])
            pad = maxlen - n
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            attn.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn),
        }

    from torch.utils.data import DataLoader
    dl = DataLoader(examples, batch_size=1, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    epochs = 2
    accum = 8
    steps_total = (len(dl) // accum) * epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps_total, 10))

    print(f"학습 시작: {len(examples)}개 x {epochs}epoch, accum {accum}", flush=True)
    model.train()
    step = 0
    loss_acc, loss_n = 0.0, 0
    t0 = __import__("time").time()
    for ep in range(epochs):
        for i, batch in enumerate(dl):
            batch = {k: v.cuda() for k, v in batch.items()}
            out = model(**batch)
            (out.loss / accum).backward()
            loss_acc += float(out.loss)
            loss_n += 1
            if (i + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0:
                    print(f"step {step}/{steps_total} loss {loss_acc/max(loss_n,1):.3f} ({(__import__('time').time()-t0)/60:.1f}분)", flush=True)
                    loss_acc, loss_n = 0.0, 0

    os.makedirs(OUT_DIR, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    print(f"저장 완료: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
