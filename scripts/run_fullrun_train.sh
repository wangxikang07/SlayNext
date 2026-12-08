#!/usr/bin/env bash
# 启动完整爬塔训练（阶段2）。
# 依赖：checkpoints/battle_warmup/best.pt（阶段1热身训练产出）
set -uo pipefail

cd "$(dirname "$0")/.."

WARMUP="checkpoints/battle_warmup_v3/best.pt"
CKPT="checkpoints/fullrun_v3"
LOG="/tmp/fullrun_train.log"

if [ ! -f "$WARMUP" ]; then
    echo "缺少热身模型: $WARMUP"
    echo "请先运行阶段1: bash scripts/run_battle_warmup.sh"
    exit 1
fi

echo "启动完整爬塔训练（阶段2）..."
echo "  热身模型: $WARMUP"
echo "  检查点:   $CKPT"
echo "  日志:     $LOG"
echo "  监控:     bash watch_fullrun.sh $LOG"
echo ""

PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m src.training.run_fullrun \
    --iterations 200 \
    --self-play 8 \
    --train-steps 32 \
    --battle-n-sims 20 \
    --eval-every 5 \
    --eval-runs 10 \
    --pretrain "$WARMUP" \
    --ckpt-dir "$CKPT" \
    --device auto \
    --seed 0 2>&1 | tee "$LOG"
