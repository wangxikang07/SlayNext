# 杀戮尖塔 AI 设计文档

日期：2026-08-11
状态：已获用户批准

## 目标

在本机训练一个能自主玩《杀戮尖塔》（Slay the Spire, StS）的专有 AI，从逆向游戏关键代码开始，构建训练环境与 RL 训练管线，最终制作成 Mod 使其可在真实游戏中运行。

游戏目录：`D:\SteamLibrary\steamapps\common\SlayTheSpire`

## 已确认的架构决策

| 维度 | 决策 |
|------|------|
| 训练环境 | 逆向 → 重写为 Python Gymnasium 环境 |
| 训练范围 | 分阶段：先战斗，后完整爬塔 |
| RL 方法 | 策略网络 + MCTS（蒙特卡洛树搜索） |
| 逆向/Mod | CFR 反编译 + Java 重写 Mod（ONNX 导出策略嵌入） |

## 本机环境基线

- 游戏：Java 版 `desktop-1.0.jar`（365MB），自带 jre、mts-launcher.jar（ModTheSpire）
- Java：JDK 8（另装 JDK 22）；游戏 JAR 内置 jre
- Python：3.14.2（pip 指向 Python 3.8，环境混乱，需独立 venv 3.11/3.12）
- GPU：NVIDIA RTX 4060 Laptop 8GB，CUDA Driver 13.2，PyTorch 未安装
- 需安装：CFR 反编译器、PyTorch（CUDA wheel）、Gymnasium、ONNX Runtime

## 整体架构

```
C:\made_in_AI\slay\
├── tools\decompile\          # 逆向工具（CFR 下载、反编译脚本、规则提取）
├── decompiled\               # 反编译源码（聚焦核心包，11k 类只逆重点）
├── src\sts_env\              # Python Gymnasium 战斗环境
│   ├── cards\                # 卡牌实现（Ironclad）
│   ├── actions\              # 动作引擎（攻击/技能/能力/格挡判定）
│   ├── powers\               # 增益减益状态
│   ├── monsters\             # 敌人 AI（从反编译源码移植）
│   ├── relics\               # 遗物（阶段4）
│   └── env.py                # Gymnasium 主环境
├── src\training\             # RL 训练
│   ├── model.py              # 策略+价值网络（PyTorch）
│   ├── mcts.py               # 蒙特卡洛树搜索
│   ├── train.py              # 自对弈训练循环
│   ├── evaluate.py           # 基准评估（对随机/固定策略）
│   └── monitor\              # 训练监控看板
├── tools\export\             # ONNX 导出
├── mod\                      # Java Mod（BaseMod+ModTheSpire）
└── docs\plans\               # 设计文档与计划
```

## 逆向工程设计

1. 下载 CFR 反编译器（单 jar，Java 8 可跑）
2. 反编译 `desktop-1.0.jar` 到 `decompiled/`
3. 聚焦逆向子系统（按优先级）：
   - 战斗核心：`actions/` 攻击/技能动作、伤害计算、格挡机制
   - 卡牌定义：Ironclad 全部卡牌（`cards/red/`）+ 基础牌
   - 敌人 AI：`monsters/`（一二幕普通怪、精英、Boss 的意图/行为模式）
   - 增益减益：`powers/` 关键 Power 的实现逻辑
   - 奖励/事件/遗物（阶段 4）
4. 每逆向完一个子系统，产出规则文档 `docs/rules/`，作为 Python 移植规范与一致性测试依据

## Python 战斗环境

- Gymnasium 环境 `StsBattleEnv`，动作空间：打出某张牌+目标选择，或结束回合
- 状态：手牌、抽牌堆、弃牌堆、能量、HP、格挡、增益减益、敌人意图、回合数
- 确定性转移 + 受控 RNG（洗牌、伤害浮动）
- 速度优化：批量向量化模拟，目标每秒数千局
- 验证：每个逆向规则写单元测试，用反编译源码交叉验证

## RL 训练（策略网络 + MCTS）

- 输入：编码后的战场状态（卡牌特征、敌人特征、Power 特征）
- 网络：多头策略头（牌选择+目标选择）+ 价值头，规模适配 8GB 显存（<10M 参数）
- MCTS：利用转移确定性，rollout 到终局获得真实胜负信号，不依赖奖励塑形
- 训练循环：自对弈生成 → 策略提升 → 评估 → 存档
- 里程碑监控见下

## Mod 部署

- 训练策略网络导出 ONNX → 嵌入 Java Mod
- Mod 用 BaseMod + ModTheSpire 框架，ONNX Runtime Java 推理
- Mod 拦截游戏状态 → 编码 → MCTS+网络推理 → 执行最优动作
- 放入 `mods/` 文件夹，通过 `mts-launcher.jar` 启动

## 训练监督方案

1. 训练时持续输出关键指标：胜率、平均回合、血量损失、loss 曲线
2. 定期跑基准评估（对固定策略/随机策略的战斗测试）
3. 设置检查点告警：指标不升或过拟合时记录
4. 用后台任务持续监控长训练，关键里程碑到达时汇报

## 阶段划分与里程碑

| 阶段 | 内容 | 里程碑 |
|------|------|--------|
| P0 | 环境搭建、CFR 下载、JAR 反编译 | 反编译源码可用 |
| P1a | 逆向战斗核心规则 | docs/rules/ 规则文档 |
| P1b | 战斗环境 MVP + 规则验证 | 环境正确可运行 |
| P2 | 训练管线（网络+MCTS），小卡牌集首训 | 对战简单敌人胜率 > 80% |
| P3 | 完整战斗（全 Ironclad 卡、精英、Boss） | 全卡环境稳定训练 |
| P4 | Meta 层（选卡、路线、遗物、商店、事件） | 可完整爬塔 |
| P5 | ONNX 导出 + Java Mod + 游戏内实机 | 真人可加载 Mod |

## 风险与对策

1. Python 版本冲突：系统 3.14.2 但 PyTorch 支持有限（≤3.12），pip 指向 3.8 → 安装独立 Python 3.11/3.12 或 uv，建 venv
2. RTX 4060 8GB：限制模型规模与批大小，战斗层足够
3. CUDA 13.2 驱动较新：需匹配 PyTorch CUDA wheel（或回退 CPU 训练小模型）
4. 规则一致性：用反编译源码交叉验证 + 单元测试兜底
