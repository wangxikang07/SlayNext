# RL 训练指南

本项目的训练方法是 **策略网络 + MCTS**（AlphaZero 风格），逆向重写为 Python Gymnasium 环境。

## 核心思路

1. **环境**：`StsBattleEnv`（`src/sts_env/`），每秒 ~1700 局
2. **决策**：MCTS 在战斗状态树上搜索，利用转移确定性 + rollout 到终局获得真实胜负信号
3. **网络**：`StsNet` 策略头（动作概率）+ 价值头（胜率估计），<1M 参数
4. **学习**：自对弈 → MCTS 访问分布作为策略目标 → 策略/价值联合训练

## 完整爬塔训练（两阶段）

完整爬塔从零训练分两阶段，因为纯随机 battle head 打不过任何怪，AI 会卡死在第一层：

### 阶段 1：战斗热身

用 `RunNet` 结构在单怪战斗上训练 battle head（含药水使用），直到高胜率：

```bash
.venv/Scripts/python.exe -m src.training.run_battle_warmup \
  --iterations 300 --self-play 32 --n-sims 25 \
  --ckpt-dir checkpoints/battle_warmup --device auto --seed 0
```

产出 `checkpoints/battle_warmup/best.pt`（RunNet 结构）。

### 阶段 2：完整爬塔

加载热身权重，联合训练 meta 决策 + 战斗：

```bash
.venv/Scripts/python.exe -m src.training.run_fullrun \
  --iterations 200 --self-play 8 --battle-n-sims 20 \
  --pretrain checkpoints/battle_warmup/best.pt \
  --ckpt-dir checkpoints/fullrun_v2 --device auto
```

### 监控

```bash
bash watch_fullrun.sh /tmp/fullrun_train.log
```

显示胜率、平均楼层、战斗胜率、损失。

## 完整爬塔环境要素

- **卡牌**：33 张（Ironclad 基础+扩展），战斗 66 动作（卡牌 + 药水 + 结束回合）
- **药水**：11 种（火/爆炸/毒/恐惧/虚弱/格挡/力量/敏捷/迅捷/能量/血），战斗中可用
- **遗物**：40 种（含起始 BurningBlood）
- **地图**：15 行 × 7 列 + Boss，房间类型（战斗/精英/商店/休息/事件/宝箱）
- **奖励**：卡牌 3 选 1、精英遗物、Boss 遗物
- **状态编码**：512 维（核心属性 + 卡牌构成 + 遗物 one-hot + 药水 one-hot + 地图 + 事件 + 商店）
- **奖励塑形**：通关+1、死亡-1、推楼层+0.01、保血+0.05*（血量比例-0.5）、获遗物+0.2

## 运行训练

```bash
# 基础战斗训练（小卡牌集 vs 单个弱怪）
.venv/Scripts/python.exe -m src.training.run --iterations 50 --self-play 16

# 指定卡组与怪物
.venv/Scripts/python.exe -m src.training.run \
  --deck "Strike_R:4,Defend_R:4,Bash:2" \
  --monster LouseNormal \
  --n-sims 50 \
  --iterations 100
```

## 关键参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--n-sims` | 30 | 每次决策 MCTS 模拟次数，越高越强但越慢 |
| `--self-play` | 16 | 每次迭代自对弈局数 |
| `--train-steps` | 32 | 每次迭代训练步数 |
| `--iterations` | 50 | 总迭代次数 |
| `--device` | auto | cuda / cpu |

## 训练监督

`src/training/monitor.py` 提供实时监控：

- **metrics.csv**：迭代/局数/胜率/loss 记录
- **dashboard.md**：人类可读训练看板（胜率条形图）
- **告警**：
  - ⚠ STALL：胜率连续 5 次评估持平
  - ⚠ REGRESSION：胜率比最佳掉 15%+
  - 🎯 MILESTONE：胜率跨越 30/50/70/85/90/95%

## 检查点

- `checkpoints/best.pt`：最佳胜率模型
- `checkpoints/iter_N.pt`：定期存档
- `checkpoints/final.pt`：训练结束

## 阶段 2 首训目标

- 卡组：`Strike_R:4, Defend_R:4, Bash:2`（10 张基础牌）
- 对手：LouseNormal（红虱，10-15 HP，有卷缩护盾）
- 目标：对战简单敌人胜率 > 80%（greedy 评估）
