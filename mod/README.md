# STS AI Mod

让训练好的 AI 在真正的《杀戮尖塔》里自动玩游戏的 Mod。

## 架构

```
mod/
├── src/main/java/com/stsai/
│   ├── STSAIMod.java          # Mod 入口（BaseMod PostInitialize）
│   ├── ONNXInference.java     # ONNX Runtime 推理封装
│   ├── StateEncoder.java      # 游戏状态 → 512 维向量（与 Python 环境一致）
│   └── AIBattleController.java # 每帧 hook，决策并执行动作
├── src/main/resources/
│   ├── ModTheSpire.json       # Mod 元数据
│   └── ai_model.onnx          # 训练好的策略网络
├── lib/                       # 需手动放入游戏/工作坊 jar
│   ├── desktop-1.0.jar
│   ├── BaseMod.jar
│   └── ModTheSpire.jar
└── build.gradle
```

## 工作流程

1. 训练好模型后导出 ONNX：`python -m tools.export.export_onnx --ckpt checkpoints/battle_v2/final.pt --out mod/src/main/resources/ai_model.onnx`
2. 构建并部署：`bash mod/build_mod.sh`（编译 → 校验 class=Java8 → 打包 → 部署到游戏 mods/ → JRE8 冒烟测试）
3. 实时监控 AI 决策：`bash mod/watch_stsai.sh`（tail 游戏日志，过滤 `[STS-AI]` 决策行和异常）
4. 从 Steam 创意工坊下载 **BaseMod** 和 **ModTheSpire**，jar 放 `mod/lib/`
5. 启动：用 Steam 启动游戏（或直接运行 `mts-launcher.jar`）
6. 把生成的 jar 放到游戏 `mods/` 目录，用 `mts-launcher.jar` 启动

## ⚠️ Java 8 兼容性（关键）

游戏自带 JRE 8（class major 52）。JDK 22 的 `javac` 默认产出 major 66，
**必须**加 `--release 8` 编译，否则游戏报 `UnsupportedClassVersionError`。
已排除的 Java 9+ API：
- `InputStream.readAllBytes()` → 改用 `ByteArrayOutputStream` 手动读
- `build_mod.sh` 已固化这些约束并自动校验 class 版本

## 状态编码对齐

`StateEncoder` 的输出必须与 Python `StsBattleEnv._encode_state()` 一致：
- 玩家 5 特征（HP/maxHP/格挡/能量/回合）
- 12 个 Power 槽
- 10 手牌 × 5 特征
- 3 牌堆大小
- 5 敌人 × 5 特征
- 动作：card_idx×5+target_idx，slot 50 = 结束回合

修改 Python 环境时需同步更新 StateEncoder。
