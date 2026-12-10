#!/bin/bash
# tiny 트랙 배치1: 채점 설계 3자 대결의 소형 재현 (chain 과제)
cd "C:/Users/강/Desktop/agi12/tiny"

echo "=== 1/6 hybrid ==="
python train_tiny.py --hybrid --steps 8000 --out ckpt_hyb 2>&1 | tail -2

echo "=== 2/6 final-only ==="
python train_tiny.py --final_only --steps 8000 --out ckpt_fin 2>&1 | tail -2

echo "=== 3/6 per-step ==="
python train_tiny.py --per_step --steps 8000 --out ckpt_per 2>&1 | tail -2

echo "=== 4/6 eval hybrid ==="
python eval_tiny.py --ckpt ckpt_hyb --n 30 2>&1 | tail -10

echo "=== 5/6 eval final-only ==="
python eval_tiny.py --ckpt ckpt_fin --n 30 2>&1 | tail -10

echo "=== 6/6 eval per-step ==="
python eval_tiny.py --ckpt ckpt_per --n 30 2>&1 | tail -10

echo "=== TINY BATCH1 DONE ==="
