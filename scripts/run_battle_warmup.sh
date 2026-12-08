#!/usr/bin/env bash
# 启动战斗热身训练（阶段1）。
# 产出：checkpoints/battle_warmup/best.pt（供阶段2完整爬塔训练加载）
set -uo pipefail

cd "$(dirname "$0")/.."

CKPT="checkpoints/battle_warmup"
LOG="/tmp/battle_warmup.log"

echo "启动战斗热身训练（阶段1）..."
echo "  检查点: $CKPT"
echo "  日志:   $LOG"
echo ""

PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m src.training.run_battle_warmup \
    --iterations 300 \
    --self-play 32 \
    --n-sims 25 \
    --ckpt-dir "$CKPT" \
    --device auto \
    --seed 0 2>&1 | tee "$LOG"
