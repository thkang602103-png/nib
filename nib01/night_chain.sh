#!/bin/bash
# 밤샘 연쇄: 생성 완료 대기 → 학습 자동 시작
cd /c/Users/강/Desktop/agi12/nib01
while true; do
  alive=$(powershell -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'gen_episodes' } | Measure-Object | Select-Object -ExpandProperty Count" 2>/dev/null | tr -d '\r ')
  if [ "$alive" = "0" ]; then break; fi
  sleep 300
done
echo "[$(date)] 생성 종료 감지 — 학습 시작" >> night_chain.log
python train_sleep.py > train_sleep.log 2>&1
echo "[$(date)] 학습 완료" >> night_chain.log
