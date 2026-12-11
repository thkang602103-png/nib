"""말하는 아기 루프 모델 — fp16 / 1.58bit(ternary) 두 판 대조 실험용.

설계:
  - tiny/tinymodel.py의 재귀 구조 계승: 전주/공유코어(T회 반복)/후주
  - 경계 감독: 매 반복 경계에서 읽기 — 깊이 1~T 동시 학습
  - BitLinear: absmean 스케일 삼진화 {-1,0,+1} + STE (BitNet b1.58 방식)
  - 커스텀 어텐션 (SDPA 사용) — qkv가 BitLinear로 교체 가능해야 하므로
  - BPE 8k 토크나이저 (바이트 아님 — 언어 학습 효율)

대조 실험 질문:
  Q1. 1.58bit에서도 깊이 다이얼이 살아있는가?
  Q2. 공유 코어 반복 시 양자화 오차의 '복리' 누적으로 깊이 효과가 빨리 죽는가?
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BitLinear(nn.Module):
    """1.58bit 선형층 — 가중치 삼진화, absmean 스케일, STE로 역전파."""

    def __init__(self, din, dout, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dout, din))
        self.bias = nn.Parameter(torch.zeros(dout)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x):
        w = self.weight
        scale = w.abs().mean().clamp(min=1e-5)
        wq = (w / scale).round().clamp(-1, 1) * scale
        w_ste = w + (wq - w).detach()  # 순전파는 삼진, 역전파는 원본으로
        return F.linear(x, w_ste, self.bias)


def linear(bitnet, din, dout, bias=False):
    return BitLinear(din, dout, bias) if bitnet else nn.Linear(din, dout, bias)


class Block(nn.Module):
    def __init__(self, d, heads, bitnet=False, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.d = d
        self.hd = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = linear(bitnet, d, 3 * d)
        self.proj = linear(bitnet, d, d)
        self.n2 = nn.LayerNorm(d)
        self.up = linear(bitnet, d, d * mlp_ratio)
        self.down = linear(bitnet, d * mlp_ratio, d)

    def forward(self, x, key_padding_mask=None):
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # SDPA는 패딩 마스크를 bool attn_mask로 — causal과 결합
        attn_mask = None
        if key_padding_mask is not None:
            keep = (~key_padding_mask).unsqueeze(1).unsqueeze(1)  # B,1,1,L
            causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril().unsqueeze(0).unsqueeze(0)
            attn_mask = keep & causal
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           is_causal=(attn_mask is None))
        a = a.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(a)
        x = x + self.down(F.gelu(self.up(self.n2(x))))
        return x


class TinyLoopLM(nn.Module):
    """전주 n_pre + 공유 코어 n_core(T회 반복) + 후주 n_post 언어모델."""

    def __init__(self, vocab, d=512, heads=8, n_pre=1, n_core=2, n_post=1,
                 max_len=512, bitnet=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.pre = nn.ModuleList([Block(d, heads, bitnet) for _ in range(n_pre)])
        self.core = nn.ModuleList([Block(d, heads, bitnet) for _ in range(n_core)])
        self.post = nn.ModuleList([Block(d, heads, bitnet) for _ in range(n_post)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.bitnet = bitnet
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward_all_depths(self, ids, T, pad_id=0):
        """매 반복 경계의 로짓 전부 반환 — [logits_k for k in 1..T]."""
        B, L = ids.shape
        x = self.emb(ids) + self.pos.weight[:L].unsqueeze(0)
        kpm = ids == pad_id
        for blk in self.pre:
            x = blk(x, key_padding_mask=kpm)
        outs = []
        for k in range(T):
            for blk in self.core:
                x = blk(x, key_padding_mask=kpm)
            outs.append(self.head(self.norm(x)))
        for blk in self.post:
            x = blk(x, key_padding_mask=kpm)
        outs[-1] = self.head(self.norm(x))
        return outs

    @torch.no_grad()
    def generate(self, ids, T, max_new=100, temperature=0.8, top_p=0.95,
                 eos_id=2, pad_id=0):
        self.eval()
        for _ in range(max_new):
            logits = self.forward_all_depths(ids[:, -512:], T, pad_id)[-1]
            nxt_logits = logits[0, -1] / max(temperature, 1e-4)
            # top-p 샘플링
            probs = F.softmax(nxt_logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            mask = cum - sp > top_p
            sp[mask] = 0
            sp = sp / sp.sum()
            nxt = si[torch.multinomial(sp, 1).item()].item()
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
            if nxt == eos_id:
                break
        return ids[0].tolist()


def param_count(model):
    return sum(p.numel() for p in model.parameters())
