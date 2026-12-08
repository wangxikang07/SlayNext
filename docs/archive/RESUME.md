# 恢复清单（2026-11-02 00:15 宿舍断电暂停）

## 停在哪

- **vol7 链已手动停止**（`jobrun kill --name vol7`），无 python 进程残留，训练锁已清理。
- vol7 c1 只跑了 **320 局 / 5 个 batch**（23:41 → 00:12），`--ckpt-every 40`（= 2560 局）所以**还没落过 checkpoint**。
  ⇒ **没有丢失任何训练成果**，c1 明天从头重跑，起点仍是 `scratch/vol4/c5/latest_{macro,battle}.pt`（43.33 那块）。
- 为什么停：笔记本在电池上（`PowerOnline: False`），RTX 4060 被锁在 **555 MHz / 3105**（pstate P4，10.9 W），
  [BATTLE] 每步 **604 ms** vs 插电时 **46 ms**，吞吐 **434 局/小时** vs **8,784 局/小时**（20 倍）。

## 恢复步骤（按顺序）

1. **插上电源**，然后确认真的恢复了：
   ```powershell
   (Get-CimInstance -Namespace root\wmi -ClassName BatteryStatus).PowerOnline   # 必须是 True
   nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,pstate --format=csv           # sm 应回到 ~2000+，pstate P0/P2
   ```
   若 `clocks.sm` 仍在 555，训练会白烧 20 倍时间 —— 先别启动。
2. 启动 vol7（幂等：会从 vol4/c5 起，5 块 × 5000 局 keys=0，每块 600 种子评测）：
   ```bash
   cd /c/made_in_AI/slay
   .venv/Scripts/python.exe scripts/jobrun.py launch --name vol7 --class train --bash scripts/chains/chain_vol7.sh
   .venv/Scripts/python.exe scripts/jobrun.py status
   ```
3. 起完 30 秒内确认「只有一个训练器」且吞吐正常：
   ```bash
   .venv/Scripts/python.exe scripts/jobrun.py health
   grep -E '^\[STEP' scratch/vol7/c1.log | tail -1     # batch ~18s / g/h ~8000 才算正常
   ```

## 断电期间没做完的（按优先级）

1. `tools/card_value_audit.py --dose`：分层剂量-反应（1/2/3+ 张），纯离线，验证攻击饱和。
2. 角色覆盖量特征（attack/block 覆盖单位、0.7 衰减、按幕归一）信息量离线测试。
3. 待用户确认：给 `[RUN]` 加 per-card 取用率遥测（改 `slay_next/training/train_coevolution.py`，下一块生效）。
