"""
NIB-tiny: 메커니즘 이터레이션 트랙용 소형 재귀 트랜스포머.

설계 원칙:
  - 1.5B 변환 모델의 구조를 축소 복제: 전주/코어(공유, 반복)/후주
  - 바이트 레벨 토크나이저(vocab 256+3) — 토크나이저 의존 제거
  - 경계 감독: 코어 반복 k회 끝날 때마다 norm+head로 읽어 CE — 가중치 공유라
    한 번의 T=4 패스가 깊이 1~4 동시 학습과 동치 (train_v2와 동일 논리)
  - 파라미터 ~3M — CPU에서도 스모크 가능, GPU에서는 실험당 수십 분
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

PAD, BOS, EOS = 256, 257, 258
VOCAB = 259


def encode(text, eos=True):
    ids = [BOS] + list(text.encode("utf-8"))
    return ids + [EOS] if eos else ids


def decode(ids):
    return bytes([i for i in ids if i < 256]).decode("utf-8", errors="replace")


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d * mlp_ratio), nn.GELU(), nn.Linear(d * mlp_ratio, d)
        )

    def forward(self, x, key_padding_mask=None):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False,
                         key_padding_mask=key_padding_mask,
                         attn_mask=self._causal(x.size(1), x.device))
        x = x + a
        x = x + self.mlp(self.n2(x))
        return x

    @staticmethod
    def _causal(n, device):
        return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)


class TinyRecurrent(nn.Module):
    """전주 n_pre층 + 코어 n_core층(T번 반복, 가중치 공유) + 후주 n_post층."""

    def __init__(self, d=256, heads=8, n_pre=1, n_core=2, n_post=1, max_len=640):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d)
        self.pre = nn.ModuleList([Block(d, heads) for _ in range(n_pre)])
        self.core = nn.ModuleList([Block(d, heads) for _ in range(n_core)])
        self.post = nn.ModuleList([Block(d, heads) for _ in range(n_post)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB, bias=False)
        self.head.weight = self.emb.weight  # 가중치 묶음
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def run_core(self, x, iters, kpm):
        for _ in range(iters):
            for blk in self.core:
                x = blk(x, key_padding_mask=kpm)
        return x

    def forward_all_depths(self, ids, T, pad_id=PAD):
        """T회 반복까지 한 패스로 돌리며 매 반복 경계의 로짓을 전부 반환.
        반환: [logits_k for k in 1..T] — logits_k는 k회 반복 시점의 읽기."""
        B, L = ids.shape
        x = self.emb(ids) + self.pos.weight[:L].unsqueeze(0)
        kpm = ids == pad_id
        for blk in self.pre:
            x = blk(x, key_padding_mask=kpm)
        outs = []
        for k in range(T):
            x = self.run_core(x, 1, kpm)
            outs.append(self.head(self.norm(x)))
        for blk in self.post:
            x = blk(x, key_padding_mask=kpm)
        outs[-1] = self.head(self.norm(x))  # 최종은 후주까지 통과한 읽기로 교체
        return outs

    @torch.no_grad()
    def generate(self, ids, T, max_new=24, pad_id=PAD):
        """깊이 T로 그리디 생성. ids: (1, L) 프롬프트."""
        self.eval()
        for _ in range(max_new):
            logits = self.forward_all_depths(ids, T, pad_id)[-1]
            nxt = logits[0, -1].argmax().item()
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
            if nxt == EOS:
                break
        return ids[0].tolist()


def param_count(model):
    return sum(p.numel() for p in model.parameters())
