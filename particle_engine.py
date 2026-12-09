"""
엔진 v2.1 — 파티클 필터링 병렬 추론 (PFPR) + 조기 합의 종료

벽시계는 스텝 수에 비례하고 배치 크기와 무관(공짜 병렬성 구간)하므로:
  - naive best-of-N: 모든 사슬을 캡까지 생성 → 스텝 낭비
  - PFPR: 선택 압력으로 스텝당 품질 향상 + 합의 형성 시 조기 종료 → 스텝 절약

모드:
  bon  : 리샘플링 없음, 전원 EOS 또는 캡까지 (공정 비교용 기준선)
  pfpr : k토큰마다 하위 제거·상위 복제 + 조기 합의 종료
"""
import re
import time
from collections import Counter

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

def extract_answer(text, strict=False):
    """strict=True면 'The answer is X' / #### 패턴만 인정"""
    m = re.findall(r"answer is[^\d\-]*?(-?[\d][\d,]*(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    m = re.findall(r"####\s*(-?[\d][\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").rstrip(".")
    if strict:
        return None
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None

def repetition_ratio(ids_list):
    if len(ids_list) < 16:
        return 0.0
    grams = [tuple(ids_list[i:i + 8]) for i in range(len(ids_list) - 8)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)

class PFPR:
    def __init__(self, model_name="Qwen/Qwen2.5-1.5B-Instruct"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map="cuda"
        )
        self.model.eval()
        self.device = "cuda"
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if gen_eos:
            self.eos_ids = set(gen_eos if isinstance(gen_eos, (list, tuple)) else [gen_eos])
        else:
            self.eos_ids = {self.tokenizer.eos_token_id}

    def build_prompt(self, question):
        msgs = [
            {"role": "system", "content": "You are a careful math tutor. Solve step by step, then finish with exactly one line: 'The answer is <number>'."},
            {"role": "user", "content": question},
        ]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _vote_lineage(self, finished_with_lineage):
        """계통당 1표: 같은 조상에서 갈라진 복제본들은 하나의 독립 표본으로만 집계.
        계통 내에서는 엄격 답이 있으면 그것을 대표로."""
        by_lineage = {}
        for ids, lin in finished_with_lineage:
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            a_strict = extract_answer(text, strict=True)
            a_loose = extract_answer(text, strict=False)
            by_lineage.setdefault(lin, []).append((a_strict, a_loose))
        votes = []
        for lin, entries in by_lineage.items():
            stricts = [a for a, _ in entries if a]
            looses = [b for _, b in entries if b]
            if stricts:
                votes.append(Counter(stricts).most_common(1)[0][0])
            elif looses:
                votes.append(Counter(looses).most_common(1)[0][0])
        winner = Counter(votes).most_common(1)[0][0] if votes else None
        return winner, votes, []

    def _vote(self, final_ids):
        """완료 사슬의 엄격 답 우선, 없으면 전체 폴백"""
        strict_votes, loose_votes = [], []
        for ids in final_ids:
            text = self.tokenizer.decode(ids, skip_special_tokens=True)
            a_strict = extract_answer(text, strict=True)
            a_loose = extract_answer(text, strict=False)
            if a_strict:
                strict_votes.append(a_strict)
            elif a_loose:
                loose_votes.append(a_loose)
        pool = strict_votes if strict_votes else loose_votes
        winner = Counter(pool).most_common(1)[0][0] if pool else None
        return winner, strict_votes, loose_votes

    @torch.no_grad()
    def solve(self, question, n_streams=16, max_new_tokens=320, temperature=0.8, top_p=0.95,
              checkpoint_every=32, prune_frac=0.5, rep_weight=3.0, mode="pfpr",
              consensus_after=96, consensus_frac=0.6, consensus_min_done=6, verbose=False):
        t0 = time.perf_counter()
        prompt = self.build_prompt(question)
        tok = self.tokenizer([prompt], return_tensors="pt").to(self.device)

        out = self.model(**tok, use_cache=True)
        cache = out.past_key_values
        cache.batch_repeat_interleave(n_streams)
        next_logits = out.logits[:, -1, :].expand(n_streams, -1).contiguous().float()

        gen_ids = [[] for _ in range(n_streams)]
        lineage = list(range(n_streams))   # 각 스트림의 원조(조상) id — 복제 시 조상 계승
        sum_logp = torch.zeros(n_streams, device=self.device)
        n_tokens = torch.zeros(n_streams, device=self.device)
        alive = torch.ones(n_streams, dtype=torch.bool, device=self.device)
        finished = []   # (토큰 ids, lineage) 튜플
        steps_taken = 0

        for step in range(max_new_tokens):
            steps_taken = step + 1
            logits = next_logits / max(temperature, 1e-5)
            probs = F.softmax(logits, dim=-1)
            if top_p < 1.0:
                sp, si = torch.sort(probs, descending=True, dim=-1)
                cum = torch.cumsum(sp, dim=-1)
                sp = sp.masked_fill(cum - sp > top_p, 0.0)
                sp = sp / sp.sum(dim=-1, keepdim=True)
                pick = torch.multinomial(sp, 1).squeeze(-1)
                cur_token = si.gather(-1, pick.unsqueeze(-1)).squeeze(-1)
            else:
                cur_token = torch.multinomial(probs, 1).squeeze(-1)
            if cur_token.dim() == 0:
                cur_token = cur_token.unsqueeze(0)
            cur_token = torch.where(alive, cur_token,
                                    torch.full_like(cur_token, self.tokenizer.pad_token_id))

            logp = torch.log_softmax(next_logits, dim=-1)
            token_logp = logp.gather(-1, cur_token.unsqueeze(-1)).squeeze(-1)
            sum_logp += torch.where(alive, token_logp, torch.zeros_like(token_logp))
            n_tokens += alive.float()

            is_eos = torch.zeros_like(alive)
            for e in self.eos_ids:
                is_eos |= cur_token == e
            for i in range(n_streams):
                if alive[i]:
                    gen_ids[i].append(int(cur_token[i].item()))
            newly = alive & is_eos
            for i in torch.nonzero(newly).squeeze(-1).tolist():
                finished.append((list(gen_ids[i]), lineage[i]))
            alive = alive & ~is_eos

            if not alive.any():
                break

            # --- 조기 합의 종료 ---
            if (step + 1) >= consensus_after and (step + 1) % 16 == 0 and len(finished) >= consensus_min_done:
                fin_lin = {}
                for ids, lin in finished:
                    fin_lin.setdefault(lin, []).append(ids)
                votes = []
                for lin, idlists in fin_lin.items():
                    vv = [extract_answer(self.tokenizer.decode(ids, skip_special_tokens=True), strict=True) for ids in idlists]
                    vv = [x for x in vv if x]
                    if vv:
                        votes.append(Counter(vv).most_common(1)[0][0])
                votes = [v for v in votes if v]
                if votes:
                    top, cnt = Counter(votes).most_common(1)[0]
                    if cnt / len(votes) >= consensus_frac:
                        if verbose:
                            print(f"  early stop@{step+1}: consensus '{top}' {cnt}/{len(votes)}")
                        break

            # --- 파티클 리샘플링 ---
            if mode == "pfpr" and (step + 1) % checkpoint_every == 0 and step + 1 < max_new_tokens:
                alive_idx = torch.nonzero(alive).squeeze(-1)
                if alive_idx.numel() > 1:
                    scores = torch.full((n_streams,), float("-inf"), device=self.device)
                    for i in alive_idx.tolist():
                        mean_lp = (sum_logp[i] / max(n_tokens[i].item(), 1)).item()
                        rep = repetition_ratio(gen_ids[i])
                        scores[i] = mean_lp - rep_weight * rep
                    k_keep = max(1, int(round(alive_idx.numel() * (1 - prune_frac))))
                    topk = torch.topk(scores[alive_idx], k_keep).indices
                    survivors = alive_idx[topk].tolist()
                    new_order = list(survivors)
                    # 다양성 보존: 복제는 서로 다른 조상을 우선 순회
                    uniq_lineage_donors = []
                    seen_lin = set()
                    for s in survivors:
                        if lineage[s] not in seen_lin:
                            uniq_lineage_donors.append(s); seen_lin.add(lineage[s])
                    donors = uniq_lineage_donors if len(uniq_lineage_donors) >= 2 else survivors
                    j = 0
                    while len(new_order) < n_streams:
                        new_order.append(donors[j % len(donors)])
                        j += 1
                    idx_tensor = torch.tensor(new_order, dtype=torch.long, device=self.device)
                    cache.batch_select_indices(idx_tensor)
                    gen_ids = [list(gen_ids[i]) for i in new_order]
                    lineage = [lineage[i] for i in new_order]
                    sum_logp = sum_logp[idx_tensor]
                    n_tokens = n_tokens[idx_tensor]
                    alive = torch.ones(n_streams, dtype=torch.bool, device=self.device)
                    if verbose:
                        print(f"  ckpt@{step+1}: alive {alive_idx.numel()} → keep {k_keep}, refill {n_streams}")

            out = self.model(input_ids=cur_token.unsqueeze(-1), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[:, -1, :].float()

        # 미완료 사슬도 수집
        for i in range(n_streams):
            if alive[i]:
                finished.append((list(gen_ids[i]), lineage[i]))
        winner, strict_votes, loose_votes = self._vote_lineage(finished)
        dt = time.perf_counter() - t0
        return {
            "winner": winner, "n_finished": len(finished),
            "strict_votes": strict_votes, "loose_votes": loose_votes,
            "steps_taken": steps_taken, "wall_s": round(dt, 2),
        }
