# N.I.B. — Note-free Iterative Brain

12GB VRAM에서 깊이 탄성 추론: 사전학습 LM의 순환 변환 + 경계 감독으로 첫 양의 깊이 스케일링 재현.

- **EXPERIMENTS.md** — 실험 로그 (채점 설계가 깊이 반응 형태를 결정한다는 법칙)
- **REPORT.md** — 공짜 병렬성 실측, 파티클 필터링 음성 결과, DEPR 아키텍처
- **CROSS_PROJECT_SYNTHESIS.md** — recursive-reasoner/local-rag와의 이론 통합
- 재현 명령은 EXPERIMENTS.md 말미 참조

## NIB01 — 도구 쓰는 깊은 사고 에이전트 (2026-12-11~)

LoopRes-Qwen3-1.7B(1.7B, 루프 깊이 다이얼 steps=1~3 내장)를 로컬에서 구동하는 두 번째 단계.

- **nib01/agent.py, agent2.py** — 검색(SearXNG 자가호스팅)+파이썬 실행 도구 에이전트.
  연속 디코드(KV 캐시 재사용)로 도구 라운드 재계산 제거.
  검색 v2: JS 챌린지로 닫힌 웹 대신 스니펫 다수결 설계 — 환각(16GB/40.96GB)→정답(12GB) 교정 실증.
- **nib01/probe_math500.py** — 깊이 단조 효과 로컬 확인 (그리디 2k: steps 1,2는 반복 붕괴 0/10 → 3은 3/10).
  얕은 깊이의 실패는 문자 반복 루프, 깊은 깊이는 그리디에서도 붕괴 없음 — 결정적 디코딩 가능성 시사.
- **수면 학습 v0.3** (gen_episodes.py → train_sleep.py):
  밤새 GSM8K 800 에피소드 생성(검증 473, 59%) → 검증+무오염 상급 114개로 LoRA SFT.
  Search-R1식 주입 토큰 손실 마스킹. 주요 오염원: 가짜 `<search>` 상호작용 자작(67%).
- **nib01/eval_sleep.py** — 기상 측정: 테스트 스플릿 전후 행동 비교(정답률/종단/검색오염/반복).
- **LITERATURE_SCAN_NIB01.md** — 42편 스캔 (수면학습/GenPRM/open-rs/RAT/추측디코딩).

## tinylm — 말하는 아기 루프 모델, fp16 vs 1.58bit 대조 실험

- **tinylm/** — 17M 백지 재귀 LM(TinyStories). 깊이 다이얼을 태생부터 내장.
  질문: 삼진 양자화 오차가 공유 코어 반복에서 복리로 쌓일 때 깊이 효과는 살아남는가.
  fp16 판: 41분에 유창한 단순 영어 도달, 깊이별 손실 [1.54→1.47] 단조 — 17M에서도 깊이 효과 존재.
