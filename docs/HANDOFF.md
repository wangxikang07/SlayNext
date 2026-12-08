# HANDOFF —— 此刻的交接（新会话第一件事读这里）

> **一句话**：新会话先读本文件 + [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)（唯一现状真源）+ [`docs/README.md`](file:///c:/made_in_AI/slay/docs/README.md) + [`docs/plans/2026-11-27-epoch11-all-monsters-ascension.md`](file:///c:/made_in_AI/slay/docs/plans/2026-11-27-epoch11-all-monsters-ascension.md)，再 `git log --oneline -15`。  
> **最后更新**：2026-12-07 23:30（**Epoch 16 (`SIM_VERSION = "epoch16-fidelity-flywheel"`, `UNIFIED_WIRE_BYTES = 17804`, 13 公开 / 0 `priv` ONNX) 已启动纯 `A20 碎心` Stage 1 专项训练（[`configs/recipes/epoch16_a20_heart_s1.json`](file:///c:/made_in_AI/slay/configs/recipes/epoch16_a20_heart_s1.json)）：首夜自 `Arm B0 (step 4205)` 在 WSL2 跑 `439` 步至 [`checkpoints/epoch16_a20_heart_s1/latest_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch16_a20_heart_s1/latest_unified.pt)（`step=4644, 4.89M 步, 782.9 dec/s, skip_nf=0`）。`N=200` 摸底对比显示 `k=3` `Act1` `+10.5pp`（`74%→84.5%`）、均层 `+1.625`（`30.60→32.225`）并获首个 Stage 1 A20 碎心（`1/200`）；`k=0` 红/蓝钥匙分别从 `9%/0%` 解锁至 `93.5%/79.5%` 并首次自然进 Act 4（`3/200`），但绿钥匙仍仅 `9.0%` 导致过度牺牲 Act 1/2 遗物/锻造（`k0 Act2 21%` vs `k3 30.5%`）。新面板 [`data/eval_seeds_400_e16_a20_heart.json`](file:///c:/made_in_AI/slay/data/eval_seeds_400_e16_a20_heart.json)（400 种子）保持未花。** 详见 [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md) §25 与 [`docs/gate-panel.md`](file:///c:/made_in_AI/slay/docs/gate-panel.md)。）

---

## 0. 三十秒现状快照

- **仓库与分支**：`C:/made_in_AI/slay`，仅保留两条分支 `feat/epoch9-full-overhaul`（HEAD）与 `master`，当前现役纪元 **`SIM_VERSION = "epoch16-fidelity-flywheel"`**（`UNIFIED_WIRE_BYTES = 17804`；`VOCAB_SIZE = 1024`；ONNX 严格 **13 公开 / 0 `priv` 输入**；13 个 JNI 导出符号含 V4 `0x53545334` 尾迹与 `RefBaseline`；支持 `STSAI_IS_TREE_PUB_RES_TERMINAL=1` 与 `STSAI_IS_TREE_GATE_TEMP`）。
- **现役训练管线与 Epoch 16 新模块**：`slay_next/training/train_unified.py` + 模型工厂 [`slay_next/models/factory.py`](file:///c:/made_in_AI/slay/slay_next/models/factory.py)（支持 `v1` [`slay_next/models/v1/`](file:///c:/made_in_AI/slay/slay_next/models/v1/__init__.py) 与 `v2` [`slay_next/models/v2/`](file:///c:/made_in_AI/slay/slay_next/models/v2/__init__.py) `UnifiedNetV2`：QK-RMSNorm / SwiGLU / 2-Query PMA / Cross-Attn A/B / CandCrossAttn）、Wave A 飞轮经验池（`ppo_reservoirs.py` `death_backtrack` + Frontier + `MacroVine v2` MPO/`L_pair`/BT/`t0_cv`）、Wave B 规范基线（`factored_cv` `p_win * (1 + dv)` + 51-bin `[0, 4]` HL + 31-bin `dv` `[-0.45, +0.45]`）与 Wave C 干净 3 阶段蒸馏（[`tools/distill_unified_v2.py`](file:///c:/made_in_AI/slay/tools/distill_unified_v2.py) + [`configs/recipes/epoch16_waveC_v2_rl.json`](file:///c:/made_in_AI/slay/configs/recipes/epoch16_waveC_v2_rl.json)）。
- **核心检查点对照**：
  - **Epoch 13 首个 45m 验证检查点**：`checkpoints/epoch13_v1_45m/latest_unified.pt`（自 `epoch12_retest_winner` 升至 `1024/use_pw_mv=True` + Kickstart `0.10` 续训 353 步；ONNX `13` 公开输入 `sha256=756df0f1031ad625...`）：`N=1,000` A0–A20 **`PURE 38.987±0.508`（vs `start_e13 38.174`: `+0.813±0.440, z=+1.85`）** / `IS-Tree(32) 40.127±0.500`（`-0.183±0.441` 噪声内）。
  - **Epoch 12/13 离线多进阶/碎心基线检查点**：`checkpoints/epoch12_retest_winner/latest_unified.pt`（`epoch13` 零漂移升格版 `checkpoints/start_e13/latest_unified.pt`，当前盘上旧 9 输入 Jar 为 `epoch12-retest-winner-384-vres`）：`epoch13 N=1,000` `IS-Tree(32) 40.310±0.496`（`Act-3 43.9% / Heart 102`）/ `PURE 38.174±0.510`。
  - **既有实机 A5 稳健基线检查点**：`checkpoints/epoch12_champ/latest_unified.pt`（`256/4` FiLM，离线 `N=1,000` `40.332 / 64 hrt`，实机 `v3_clean[:25]` A5 `Search 39.88 / Pure 40.00`）。

---

## 1. 当前基准坐标系（当前最新仿真尺子为 `epoch16-fidelity-flywheel`，下表保留历史基线记录，严禁跨纪元 / 跨面板直接相减）

| 权重 / 实验 | 尺子 (`SIM_VERSION`) & 难度 | 面板 | `PURE` 均层 / 胜率 (碎心) | `IS-Tree(32)` 均层 / 胜率 (碎心) | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`epoch10_v1_overhaul`** (`best_pure`) | **`epoch11`** · **A0** | 150 种子 (Panel A+B) | `47.65±0.63` / `69.3%` (`0`) | **`48.29±0.58`** / **`76.7%`** (`0`) | `Δ=+0.64±0.66`, `2.35ms` |
| **`epoch10_v1_overhaul`** (`best_pure`) | **`epoch11`** · **A5** | 150 种子 (Panel A+B) | `43.53±0.97` / `54.7%` (`0`) | **`44.11±0.96`** / **`57.3%`** (`0`) | Panel A `45.63` / B `41.08`, `2.53ms` |
| **`epoch10_v1_overhaul`** (`best_pure`) | **`epoch11`** · **A10** | 150 种子 (Panel A+B) | `38.39±1.17` / `37.3%` (`0`) | **`39.75±1.16`** / **`45.3%`** (`0`) | `Δ=+1.35±0.73`, `2.84ms` |
| **`epoch10_heart_v2`** (`latest`) | **`epoch11`** · **A0** (`keys=0`) | 100 种子 Panel A | `46.64±1.34` / `43.0%` (`17`, `17%`) | **`48.49±1.15`** / **`45.0%`** (`21`, **`21.0%`**) | Act-4 `47.0%`, `Δ=+1.85±1.01` |
| **`epoch10_heart_v2`** (`latest`) | **`epoch11`** · **A5** (`keys=0`) | 100 种子 Panel A | `41.36±1.54` / `23.0%` (`6`, `6%`) | **`43.72±1.43`** / **`36.0%`** (`10`, **`10.0%`**) | Act-4 `25.0%`, `Δ=+2.36±1.12` (`34/16/50`) |
| `epoch10_v1_overhaul` (Steam 50 种子) | `epoch10` · A0 (`keys=0`) | 50 种子 (`v3_clean`) | `46.64±1.30` / `62.0%` (`0%`) | `45.96±1.42` / `62.0%` (`0%`) | 历史实机参考 |
| `epoch10_v1_overhaul` (Steam A5 探针) | `epoch10` · **A5** (`keys=0`) | 25 种子 (`v3_clean` 前 25) | `39.16±2.58` / `28.0%` (`0%`) | `38.96±2.54` / `32.0%` (`0%`) | `50/50` 确认 `asc=5` |
| **`epoch10-v2-heart` (Steam A0)** | `epoch10` · **A0** (`keys=0`) | **25 种子 (`v3_clean` 前 25)** | **`47.76` / `40%` Act4 / `4.0%` (`1/25`)** | **`49.04` / `36%` Act4 / `8.0%` (`2/25`)** | **合计 `3/50` 实机 F56 碎心** |
| `epoch11-v2-heart-w0` (Steam A5 Wave 0) | **`epoch11`** · **A5** (`keys=0`) | 25 种子 (`v3_clean` 前 25) | `34.08±3.39` / `a2 44%` / `a3 32%` (`0%`) | `34.96±2.91` / `a2 40%` / `a3 28%` (`0%`) | 旧 V2 `mode=0` 叶，`S-P=+0.88±3.84` |
| `epoch11-v2-heart-w1` (Steam A5 Wave 1) | `epoch11` · **A5** (`keys=0`) | 25 种子 (`v3_clean` 前 25) | `32.24±3.30` / `a2 36%` / `a3 28%` (`0%`) | `37.60±3.15` / `a2 52%` / `a3 40%` (`16%` Heart) | `W1-W0 Search +2.64±1.26`, `S-P=+5.36±3.92` |
| **`epoch12_w2/stage1` (Sim A0)** | **`epoch12`** · **A0** (`keys=0`) | **200 种子 (202801+302801)** | `49.36` / `H=16.5%` | **`50.38` / `Win 52.0%` / `Heart 18.0% (36/200)`** | `A2 92%`, `A3 76%`, `H\|A4 42.9%`, `S-P=+1.02±0.38` |
| **`epoch12_w2/stage1` (Sim A5)** | **`epoch12`** · **A5** (`keys=0`) | **200 种子 (202801+302801)** | `41.99` / `H=7.5%` | **`43.23` / `Win 31.5%` / `Heart 9.5% (19/200)`** | `A1 90.5%`, `A2 70%`, `H\|A4 36.5%`, `S-P=+1.23±0.57` |
| **`epoch12-w2-stage1-a5` (Steam A5 Wave 2)** | **`epoch12`** · **A5** (`keys=0`) | **25 种子 (`v3_clean` 前 25)** | `33.28±2.93` / `a2 36%` / `a3 16%` (`0%`) | **`42.56±2.28` / `a1 96%` / `a2 72%` / `a3 44%` / `Heart 4.0% (1/25 F56)`** | **`S-P=+9.28±3.77 (p=0.0137)`, vs W0 `+7.60±3.58`, Sim-to-Real `0.67`层!** |
| **`epoch12_champ` (Sim A0–A20, FiLM)** | **`epoch12`** · **A0/A5/A10/A15/A20** | **各 200 种子 (共 1000 局)** | `48.65 / 42.48 / 38.88 / 35.47 / 26.29` | **`49.99(H20%) / 44.43 / 40.88 / 37.15(W22%) / 28.38`** | 5 阶均层 `+0.85`，A0 碎心 `16→20%`，A10/15/20 `+1.38~+1.75` |
| **`epoch12-champ-w5-fast13-a5` (Steam A5 Wave 5)** | **`epoch12`** · **A5** (`keys=0`, GPU+13x) | **25 种子 (`v3_clean` 前 25)** | **`40.00±2.84` / `a2 60%` / `a3 36%` / `a4 16%`** | **`39.88±3.06` / `a3 44%` / `a4 20%` / `Heart 4.0% (1/25 F56)`** | **Pure `+6.72` 层；13 实例 50 局仅 `7.4` 分钟，GPU 服务 `132,594` 帧 `0` 错** |
| **`epoch14_a10_long` (`best_pure`, 基线)** | **`epoch16`** · **A10** (`keys=0`) | 100 种子 Panel A | `36.05±1.36` / `16.0%` (`0`) | `35.78±1.34` / `18.0%` (`1`) | `Act3 23%/21%`, `S-P=-0.27±0.79` |
| **`epoch16_waveC_v2_rl` (`best_pure`)** | **`epoch16`** · **A10** (`keys=0`) | **Panel A 100 / 未见 200** | `36.20` (`23%`) / `34.24` (`13%`) | **`37.70` (`27%`) / 对齐 `38.13` (`20.5%`, 旧 `35.51`)** | 未见 200 对齐：`S-P=+3.90±0.68 (z=+5.69, p=0.0015)` |
| **`epoch16-wavec-v2-a10` (Steam A10 Search)** | **`epoch16`** · **A10** (`keys=0`, GPU+13x) | **50 种子 (`e14_a10` 前 50)** | 待测 (`--calibrate` 单臂) | **`37.54±1.86` / `a1 84%` / `a2 46%` / `a3 26.0% (13/50)` (`0`)** | **单臂 search 标定；13 实例 GPU 服务 `397,715` 帧 `0` 错 `p50=9.10ms`** |
| **`epoch16_spirenet_7h` (`latest`, Sim A10)** | **`epoch16`** · **A10** (`keys=0`) | **Panel A 100 / 未见 200** | `38.66` (`21%`) / `34.97` (`12%`) | **`40.02` (`24%`) / 对齐 `37.63` (`16.5%`, 旧 `36.19`)** | **未见 200 对齐：`S-P=+2.66±0.58 (z=+4.56, p=0.0225)`** |
| **`epoch16-spirenet-7h-a10` (Steam A10 Dual)** | **`epoch16`** · **A10** (`keys=0`, GPU+13x) | **50 种子 (`e16_a10` 前 50)** | **`34.86±1.69` / `a2 34%` / `a3 14.0%`** | **`41.94±1.36` / `a1 98%` / `a2 64%` / `a3 22.0% (11/50)` (`0`)** | **`S-P=+7.08±1.60 (z=+4.41)`, `McNemar_a2 p=0.000061`, GPU `0` 错** |
| **`epoch16_spirenet_a10_dirA` (`best_pure`, Sim A10)** | **`epoch16`** · **A10** (`keys=0`) | **未见 400 (`eval200+sealed200`)** | **`37.69 / 38.96` (合池 `22.3%`)** | **对齐 `39.12 / 40.45` / 分层 `40.25 / 40.66` (`32.5%`)** | **合池 400 分层 `30.2%` vs `s7h 19.3% (p=0.0001)`, vs 平推 `+0.67 (z=+2.00)`** |
| **`epoch16-spirenet-a10-dirA` (Steam A10 Dual)** | **`epoch16`** · **A10** (`keys=0`, GPU+13x) | **50 种子 (`e16_a10` 后 50)** | **`38.18±1.60` / `a2 44%` / `a3 20.0% (10/50)`** | **`39.98±1.63` / `a1 92%` / `a2 56%` / `a3 26.0% (13/50)` (`0`)** | **`S-P=+1.80±0.86 (z=+2.08, p=0.0371)`, Pure vs `s7h +3.32`; 分层 `38.36 (26.0%)`** |
| **`epoch16_ab_reward_arm0_ctrl` (`latest`, 保留 shaping)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_1200[:600]` (`N=600`)** | **`38.910±0.499` / `a2 53.67%` / `win 26.33%`** | **`40.638±0.480` / `a1 94.83%` / `a2 58.83%` / `win 32.67%`** | **修复 `R²` 门控 +300 步 (`3.81M` 步)；vs `dirA` `+0.623±0.500 (z=+1.25)`；A/B 胜出保留 shaping** |
| **`epoch16_ab_reward_arm1_trueobj` (`latest`, 去 shaping)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_1200[:600]` (`N=600`)** | `37.848±0.521` / `a2 49.33%` / `win 24.00%` | `39.395±0.515` / `a1 91.17%` / `a2 55.33%` / `win 33.00%` | **vs Arm 0 `-1.243±0.521 (z=-2.387, p=0.0170)`, Act1 `-3.67pp (p=0.0026)` ⇒ 按预注册否决** |
| **`epoch16_ab_routeA_ctrl` (`latest`, step `3905`)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_1200[600:1200]` (`N=600`)** | `39.143±0.500` / `a2 53.33%` / `win 27.00%` | **`41.425±0.471` / `a1 95.00%` / `a2 62.33%` / `win 37.17%`** | **新 A10 离线基线 (`Tree-Pure +2.28`, `within_act_tau 0.5801`, `Combat S-P=+1.48 HP`)** |
| **`epoch16_ab_routeA_truevpub` (`latest`, Route A `eps=0.20`)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_1200[600:1200]` (`N=600`)** | **`39.572±0.482` / `a2 53.50%` / `win 29.83%`** | `40.757±0.464` / `a1 94.67%` / `a2 57.33%` / `win 33.17%` | **vs A0: `PURE +0.428`, `IS-Tree -0.668 (z=-1.37)`, `Act2 -5.00pp (p=0.0267)`, `within_act_tau 0.4695` ⇒ 纯 MC 未晋升** |
| **`epoch16_ab_routeA_ctrl` (`Start`, step `3905`)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_600_e16_routeA15` (`N=600`)** | `39.238±0.518` / `a2 55.33%` / `win 31.00%` | `40.935±0.498` / `a1 93.17%` / `a2 61.00%` / `win 38.67%` | **Route A 1.5 配对起点 (`within_act_tau 0.5800`, `Combat S-P=+1.66 HP z=2.56`)** |
| **`epoch16_ab_routeA15_ctrl` (`Arm B0`, step `4205`)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_600_e16_routeA15` (`N=600`)** | `39.432±0.513` / `a2 56.00%` / `win 32.33%` | **`41.158±0.492` / `a1 94.50%` / `a2 62.17%` / `win 38.67%`** | **vs Start: `IS-Tree +0.223 (z=+0.44 n.s.)`, `within_act_tau 0.5305`** |
| **`epoch16_ab_routeA15_truevpub` (`Arm B1`, Level 1.5 step `4205`)** | **`epoch16`** · **A10** (`keys=0`) | **`eval_seeds_600_e16_routeA15` (`N=600`)** | `39.050±0.528` / `a2 54.17%` / **`win 35.17%`** | `40.750±0.511` / `a1 92.50%` / `a2 60.50%` / **`win 39.67%`** | **Macro `within_act_tau 0.6257 / v_pub_tau 0.6661 / pair_acc 0.8379`; vs B0 `IS-Tree -0.408 (z=-0.76 n.s.)` ⇒ 未替代均层基线** |
| **`epoch16_ab_routeA15_ctrl` (`Arm B0`, A20 摸底)** | **`epoch16`** · **A20** (`k=0 / k=3`) | **`202901..203100` (`N=200`)** | `29.200` / `a1 69%` / `a2 27.5%` / `w 5.5%` | `31.425 (k0)` / `30.600 (k3)` (`a1 78/74%`, `a4 0/3%`, `hrt 0/0`) | **A20 基线摸底：`S=0.0%` 零自然进 Act 4，Act 2 + Act 3 双 Boss 为主漏斗** |
| **`epoch16_ab_routeA15_truevpub` (`Arm B1`, A20 摸底)** | **`epoch16`** · **A20** (`k=0 / k=3`) | **`202901..203100` (`N=200`)** | `27.895` / `a1 66.5%` / `a2 21.5%` / `w 5.0%` | `30.115 (k0)` / `30.070 (k3)` (`a4 0/4.5%`, **`hrt 0/2 [1.0%]`**) | **零训练 A20 `k=3` 已有 `2/200` 碎心（Act4 进 9 胜 2），`k=0` 仍 `S=0.0%`** |
| **`epoch16_a20_heart_s1` (`latest`, step `4644`)** | **`epoch16`** · **A20** (`k=0 / k=3`) | **`202901..203100` (`N=200`)** | `28.115` / `a1 74.5%` / `a4 1.0% (2)` / `w 0%` | `29.245 (k0)` / **`32.225 (k3, a1 84.5%, hrt 1)`** | **`k=0` 解锁红 `93.5%` / 蓝 `79.5%` 与自然 Act4 (`3/200`)，绿 `9.0%` 卡壳** |

---

## 2. 已落地核心成果与后续可选方向

### 本轮 Waves 0–5 + 实机低内存化全量成果
1. **Wave 1 (`f19bba1`)**：V3 `CombatRunContext` + 实机 `bossKey` 修复默认 ON；Wave 1B/1C 保持 opt-in。
2. **Wave 2 (`07b73b0`)**：`epoch12-arch-and-potions` 22 槽 `Shop`/`DeckSelect` + `FruitJuice`/`BloodPotion` 战外药水默认 ON；实机 A5 Search 冲至 `42.56` (`S-P=+9.28, p=0.0137`) 与首次 A5 F56 碎心。
3. **Wave 3 (`03ba308` + `3dcf9d9`)**：Gate W3-B (`N=400`) 证伪商店背包（保持 opt-in `0`）并晋升 **幕级 3 钥匙 Map DP (`MAP_KEY_BONUS=1.5f`)** 为默认；Gate W3-A (`N=100`) 证伪 `--macro-vine-to-boss`（A5 `-2.27`、吞吐 `-24.5%`，保持 opt-in）；`enable_dag=False` 保持默认。
4. **Wave 4 (`c6126c1`)**：Gate W4 (`N=100` × 5 阶) 证实 **Wave 4A 零漂移 Ascension FiLM (`--use-asc-film --asc-bucket-norm`)** 彻底打破多进阶混训互毁（vs 无 FiLM：A0 `+1.80`, A10 Pure `+3.56`）；否决 `--reanalyze-every` 保持 opt-in；20 分钟 Champion 集中训练（`checkpoints/epoch12_champ/latest_unified.pt`）在 1000 未见种子 A0–A20 均层 `+0.85`、A0 碎心 `20.0% (40/200)`、A15 胜率 `13.5%→22.0%`。
5. **Wave 5 (`7de381c` + `3dcf9d9`)**：本地 `127.0.0.1` 共享 PyTorch CUDA 微批推理服务（`scripts/gpu_infer_server.py`，启动自动校验 FP32/BF16 与 Jar ONNX 数值一致 + `<200ms` 自动平滑降级 CPU ORT）+ **4 层实机内存瘦身**（`-Xms128m -Xmx640m -XX:ParallelGCThreads=2`、Unified 模式跳过 3 个遗留 ORT 会话、GPU 模式延迟加载 CPU ORT、`800×450` 小窗 + 跳过 368 路 OpenAL 音效）+ 修复 `CombatAgentDriver` 默认自动启用 `IS-Tree V3`。13 并发实机压测：**`132,594` 帧 `avg_batch=8.77` `p50=14.34ms` `0` 错误**，单实例 Private RAM `-48%`（`4.81→2.51 GB`），50 局双臂仅 **`7.4` 分钟**（`13.3×` 提速）。

### 下一步待运行（Epoch 16 Direction A 实机验真与 Direction B 扩展）
1. **Direction A 5h 长训 + 离线 400 种子 / 实机双臂验收（全部完成）**：[`best_pure_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch16_spirenet_a10_dirA/best_pure_unified.pt) 已取代 `epoch16_spirenet_7h` 部署至 `stsai-mod.jar`（`epoch16-spirenet-a10-dirA`），实机 50 局达到 **`Search 39.98 [26.0%]` / `Pure 38.18 [20.0%]` (`S-P=+1.80±0.86, z=+2.08`)**，独立封存 200 种子分层 `32/64/96` 达到 **`40.66 / Win 32.5%`**。
2. **奖励双缺陷修复与 `N=600` 单因素 A/B（已完成，`218363c`）**：修复 `--shaping-end-scale` 误衰 `act3_clear_bonus` 与 `factored_cv_alpha` 绝对 RMSE 塌缩为分 Act 条件方差 `within-Act R²` 门控；实证 **Arm 0（保留 shaping + `within-Act R²` 门控，`checkpoints/epoch16_ab_reward_arm0_ctrl/latest_unified.pt`）** 在 `N=600` 达 **`40.64 / Win 32.67%`**（`Macro pair_acc 84.00%`），而 **Arm 1（shaping 归零）** 因 Act 1 失血（`91.17% vs 94.83%, p=0.0026`）被预注册门槛否决（`-1.243±0.521, z=-2.387`）。
3. **Route A Level 1 受控 A/B（已完成，`dbb4606`）**：已实施三端解耦 `V_pub` 与相对 Bellman `dv`；`eval_seeds_1200[600:1200]`（`N=600`）证实无自举 0/1 MC `true_terminal` `V_pub`（**Arm A1**, `eps=0.20`）虽治好 Act 1 失血与 `PURE`（`39.572 [29.83%]` vs `A0 39.143 [27.00%]`），但高方差纯 MC 目标使 `ema_vmacro_r2`（`0.496→0.191`）与 `Macro Bench within_act_tau`（`0.5801→0.4695`）下降，导致 `IS-Tree(32)` 跌至 `40.757 [33.17%]`（`Act2 -5.00pp, p=0.0267`）。**晋升控制臂 `checkpoints/epoch16_ab_routeA_ctrl/latest_unified.pt`（step `3905`，`IS-Tree(32) 41.425±0.471 [Win 37.17%]`）为新 A10 离线基线**。
4. **Route A Level 1.5 受控 A/B（已完成，`ecfaa85` / `5ee1f06` / `b4b5e68`）**：引入 `ema_net` 自举 `TD(λ)`、`MacroVine` CRN 真实奖励反事实对与 `101` 桶最大熵指数先验后，`data/eval_seeds_600_e16_routeA15.json`（`N=600`）证实 **Arm B1**（step `4205`）将 Macro Bench `within_act_tau` 提升至 `0.6257`（`v_pub_tau 0.6661`, `pair_acc 0.8379`）且胜率最高（`PURE 35.17% / IS-Tree 39.67%`），但 Act 1 失利（`-2.00pp`）使 `IS-Tree(32)` 均层（`40.750±0.511`）仍略低于 `Arm B0`（`41.158±0.492, Δ=-0.408±0.541, z=-0.755`）与 `Start`（`40.935±0.498, Δ=-0.185, z=-0.359`），三臂均层差均在噪声带内（`|z|<1`），**暂不晋升 `Arm B1` 替代 A10 均层基线**。
5. **A20 碎心 Stage 1（进行中，`step 4206..4644`, commit `73ac726`）**：已通过 Gate 0 并完成首夜限时 439 步（`k=3` `Act1 +10.5pp, avg +1.625, hrt=1`；`k=0` 红蓝钥匙 `93.5%/79.5%` 并首次自然进 Act 4，绿钥匙仍 `9.0%`）。
   - **明日接续策略**：不要直接盲续高 `key_shaping`（否则无绿钥匙局仍交 Act 1/2 蓝红税）：先将 `--scaffold-keys-mix` 中 **`mode=5`（缺绿）与 `mode=0` 比例上调、或将 `map` 探索/Map 路径绿钥匙课程加权**，并以 `--resume checkpoints/epoch16_a20_heart_s1/latest_unified.pt` 跑完剩余 Stage 1 -> 再进 Stage 2（`key_shaping_bonus=0.0`）并在未花面板 [`data/eval_seeds_400_e16_a20_heart.json`](file:///c:/made_in_AI/slay/data/eval_seeds_400_e16_a20_heart.json) 验收。
   - 如直接接续当前 Stage 1 配方（WSL2）：`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ~/.venvs/slay/bin/python -u slay_next/training/train_unified.py --recipe configs/recipes/epoch16_a20_heart_s1.json --resume checkpoints/epoch16_a20_heart_s1/latest_unified.pt`

---

## 3. 关键操作命令与已知踩坑

### 3.1 Windows & WSL2 常用命令
- **PowerShell 5.1 语法注意**：Windows PowerShell 5.1 **不支持 `&&`**，请使用 `; if ($LASTEXITCODE -eq 0) { ... }`。
- **构建与同步 Rust 引擎**：
  - Windows（6 `.pyd` + 2 `.dll`）：`.venv\Scripts\python.exe scripts\build_engine.py`
  - WSL2（独立仓库拷贝 `~/slay` 的 `.so`）：`wsl -e bash -lc "cd ~/slay && /home/wang/.venvs/slay/bin/python3 scripts/build_engine.py"`
  - WSL2 运行任何训练/评测前**必须**使用 `/home/wang/.venvs/slay/bin/python3`（系统 `/usr/bin/python3` 无 torch 与 `.so`），并先核验 `assert_engine_matches("wsl_preflight")`。
- **导出 & 部署 UnifiedNet ONNX 至 Steam 客户端**：
  - 注意 `scripts/deploy_model.py` 在 `--skip-export` 下也会跳过 `export_unified_onnx`，且 `--ckpt` 默认指向不存在的旧路径。部署纯 UnifiedNet 时：先调用 `export_unified_onnx` + `check_unified_onnx_contract` 导出并验证 `mod/src/main/resources/unified_model.onnx`（严格 13 公开输入 / 0 `priv`），再运行 `.venv\Scripts\python.exe scripts\deploy_model.py --tag <TAG> --unified-ckpt <PT_PATH> --skip-export`。
- **离线评估与实机门测**：
  - 离线：`python tools/eval_is_tree.py --ckpt <PT> --seed-base 202801 --seeds 100 --sims 32`
  - 实机双臂（支持 `--ascension N` 与 `--seed-offset K`）：`.venv\Scripts\python.exe scripts\real_gate.py --dual --seeds data/gate_seeds_50_v3_clean.json [--ascension 5] [--seed-offset 25] 50 8 <TAG>`（务必先确认 RTX 4060 无 WSL2 训练任务占用，且温度 `< 80°C`，防止 Dell G15 在 85°C 触发 30W 降频墙）。
- **全量回归与提交门禁**：
  - `cd slay_next\rust_engine; cargo test --release`
  - `.venv\Scripts\python.exe -m pytest tests -q`（**禁止在仓库根直接跑 `pytest`**，须指定 `tests`）
  - `.venv\Scripts\python.exe scripts\precommit.py`

### 3.2 权威文档指针
- [`AGENTS.md`](file:///c:/made_in_AI/slay/AGENTS.md) / [`GEMINI.md`](file:///c:/made_in_AI/slay/GEMINI.md) — 工程铁律与踩坑手册
- [`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md) — 系统实时状态唯一真源
- [`docs/PROJECT_HISTORY.md`](file:///c:/made_in_AI/slay/docs/PROJECT_HISTORY.md) — 全量演进史、定量演进表与经典负面结果
- [`docs/README.md`](file:///c:/made_in_AI/slay/docs/README.md) — 文档总索引与 Git 分支/卫生审计
- [`docs/gate-panel.md`](file:///c:/made_in_AI/slay/docs/gate-panel.md) — 种子面板防复花登记处
- [`docs/plans/2026-12-01-epoch13-backlog-memo.md`](file:///c:/made_in_AI/slay/docs/plans/2026-12-01-epoch13-backlog-memo.md) — Epoch 13+ 无损吞吐/编译优化 & 铁甲缺失药水/遗物/无色卡补齐备忘录
