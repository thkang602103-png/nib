"""
병렬 추론 엔진 v1 — 공짜 병렬성 활용 self-consistency

핵심 아이디어: 배치1 디코딩은 VRAM 대역폭 바운드라 GPU 연산유닛이 유휴.
배치 N개 병렬 샘플링의 벽시계가 배치1과 거의 같다면(전제 검증 실험),
N개 독립 추론 사슬 + 다수결 투표를 '공짜'로 얻을 수 있다.
"""
import re
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_answer(text):
    """GSM8K 스타일 답 추출: 'The answer is X' 또는 #### X 또는 마지막 숫자"""
    m = re.findall(r"answer is[^\d\-]*(-?[\d,]+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return m[-1].replace(",", "")
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "")
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None

class ParallelEngine:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtype, device_map="cuda"
        )
        self.model.eval()
        self.device = "cuda"

    def build_prompt(self, question):
        msgs = [
            {"role": "system", "content": "You are a careful math tutor. Solve step by step, then finish with exactly one line: 'The answer is <number>'."},
            {"role": "user", "content": question},
        ]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(self, questions, n_streams=1, max_new_tokens=256, temperature=0.0, top_p=1.0):
        """각 질문을 n_streams개 병렬 샘플링. 반환: 텍스트 리스트의 리스트 [q][s], 벽시계."""
        prompts = []
        for q in questions:
            prompts.extend([self.build_prompt(q)] * n_streams)
        tok = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.model.generate(
            **tok,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            use_cache=True,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = out[:, tok.input_ids.shape[1]:]
        texts = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
        grouped = [texts[i * n_streams:(i + 1) * n_streams] for i in range(len(questions))]
        return grouped, dt

    def solve_majority(self, question, n_streams=16, max_new_tokens=256, temperature=0.8):
        """한 문제: N개 병렬 사슬 생성 후 다수결"""
        grouped, dt = self.generate([question], n_streams=n_streams,
                                    max_new_tokens=max_new_tokens, temperature=temperature)
        answers = [extract_answer(t) for t in grouped[0]]
        answers = [a for a in answers if a is not None]
        if not answers:
            return None, dt, []
        winner = Counter(answers).most_common(1)[0][0]
        return winner, dt, answers
