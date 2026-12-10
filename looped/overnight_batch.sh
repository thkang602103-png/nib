#!/bin/bash
cd "C:/Users/강/Desktop/agi12/looped"
R="C:/Users/강/Desktop/agi12/results"

echo "=== 1/5 final-only 15k ==="
python train_v2.py --final_only --steps 15000 --out ckpt_f15k 2>&1 | tail -1
cp "$R/e3_log.jsonl" "$R/e3_log_finalonly15k.jsonl"

echo "=== 2/5 hybrid 15k ==="
python train_v2.py --hybrid --steps 15000 --out ckpt_hybrid 2>&1 | tail -1
cp "$R/e3_log.jsonl" "$R/e3_log_hybrid.jsonl"

echo "=== 3/5 eval per-step (n=50) ==="
E3_ADAPTER="C:/Users/강/Desktop/agi12/looped/ckpt_v2long" E3_OUT="$R/e3_grid_perstep_n50.json" python eval_v2.py 2>&1 | tail -1

echo "=== 4/5 eval final-only-15k (n=50) ==="
E3_ADAPTER="C:/Users/강/Desktop/agi12/looped/ckpt_f15k" E3_OUT="$R/e3_grid_final15k_n50.json" python eval_v2.py 2>&1 | tail -1

echo "=== 5/5 eval hybrid (n=50) ==="
E3_ADAPTER="C:/Users/강/Desktop/agi12/looped/ckpt_hybrid" E3_OUT="$R/e3_grid_hybrid_n50.json" python eval_v2.py 2>&1 | tail -1

echo "=== BATCH DONE ==="
