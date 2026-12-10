#!/bin/bash
cd "C:/Users/강/Desktop/agi12/tiny"

echo "=== 1/4 final-only 30k ==="
python train_tiny.py --final_only --addsub --steps 30000 --out ckpt_fin30k 2>&1 | tail -1

echo "=== 2/4 per-step 30k ==="
python train_tiny.py --per_step --addsub --steps 30000 --out ckpt_per30k 2>&1 | tail -1

echo "=== 3/4 eval final-only ==="
python eval_tiny.py --ckpt ckpt_fin30k --addsub --n 50 --depths 1,2,4,6,8 --lengths 2,3,4,5 2>&1 | tail -7

echo "=== 4/4 eval per-step ==="
python eval_tiny.py --ckpt ckpt_per30k --addsub --n 50 --depths 1,2,4,6,8 --lengths 2,3,4,5 2>&1 | tail -7

echo "=== TINY BATCH2 DONE ==="
