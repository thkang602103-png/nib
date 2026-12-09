"""
순환 깊이 변환 — 코어 유틸리티

핵심 아이디어:
  dense 모델의 레이어를 [전주 P][코어 R][후주 C]로 나누고, 코어를 T회 반복 배치.
  같은 모듈 객체를 반복 참조하므로 가중치 공유는 자동 — 메모리 증가 0.
  T=1이면 원본과 정확히 동일한 계산(제로 비용 초기화).

  학습(캐시 미사용): 반복 참조만으로 충분.
  생성(캐시 사용): 각 논리 위치가 고유 layer_idx로 캐시 슬롯을 써야 하므로
                  LogicalLayer 래퍼로 순차 실행 중 인덱스를 치환.
"""
import torch
import torch.nn as nn

def partition_counts(n_layers, prelude_frac=0.2, coda_frac=0.2):
    p = max(1, round(n_layers * prelude_frac))
    c = max(1, round(n_layers * coda_frac))
    r = n_layers - p - c
    return p, r, c

class LogicalLayer(nn.Module):
    """물리 레이어를 공유하되 캐시용 layer_idx만 논리 위치로 치환하는 래퍼.
    실행이 엄밀히 순차적이므로 mutation은 안전. gradient checkpointing의
    재계산도 이 forward를 통과하므로 재계산 시에도 동일하게 치환됨."""
    def __init__(self, physical_layer, logical_idx):
        super().__init__()
        self.physical = physical_layer
        self.logical_idx = logical_idx

    def forward(self, *args, **kwargs):
        attn = self.physical.self_attn
        orig = attn.layer_idx
        attn.layer_idx = self.logical_idx
        try:
            return self.physical(*args, **kwargs)
        finally:
            attn.layer_idx = orig

def build_schedule(model, n_prelude, n_core, n_coda, T, wrap_for_generation=False):
    """model.model.layers를 순환 스케줄로 재구성. 원본 물리 레이어 리스트를 반환(복원용)."""
    layers = model.model.layers
    orig = list(layers)
    physical = orig[:n_prelude] + orig[n_prelude:n_prelude + n_core] + orig[n_prelude + n_core:n_prelude + n_core + n_coda]
    if len(physical) != len(orig):
        # 후주 범위를 벗어나면 잘라냄 — 원본 순서 보존이 목적이므로 전체 사용이 원칙
        pass
    schedule = []
    logical_i = 0
    for lay in orig[:n_prelude]:
        schedule.append((lay, logical_i)); logical_i += 1
    core_layers = orig[n_prelude:n_prelude + n_core]
    for _ in range(T):
        for lay in core_layers:
            schedule.append((lay, logical_i)); logical_i += 1
    for lay in orig[n_prelude + n_core:n_prelude + n_core + n_coda]:
        schedule.append((lay, logical_i)); logical_i += 1

    if wrap_for_generation:
        new_layers = nn.ModuleList([LogicalLayer(lay, li) for lay, li in schedule])
    else:
        new_layers = nn.ModuleList([lay for lay, _ in schedule])
    model.model.layers = new_layers
    model.config.num_hidden_layers = len(new_layers)
    # transformers v5는 논리 위치 인덱스로 layer_types를 조회 — 스케줄 길이에 맞게 재구성
    if hasattr(model.config, "layer_types") and model.config.layer_types is not None:
        lt = list(model.config.layer_types)
        if not hasattr(model.config, "_orig_layer_types"):
            model.config._orig_layer_types = list(lt)
        type_schedule = lt[:n_prelude] + lt[n_prelude:n_prelude + n_core] * T + lt[n_prelude + n_core:n_prelude + n_core + n_coda]
        model.config.layer_types = type_schedule
    return orig  # 복원용 원본 리스트

def restore_layers(model, orig):
    model.model.layers = nn.ModuleList(orig)
    model.config.num_hidden_layers = len(orig)
    if hasattr(model.config, "_orig_layer_types"):
        model.config.layer_types = list(model.config._orig_layer_types)

def effective_depth(n_prelude, n_core, n_coda, T):
    return n_prelude + n_core * T + n_coda
