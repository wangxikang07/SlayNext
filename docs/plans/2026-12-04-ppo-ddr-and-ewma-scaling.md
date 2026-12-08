# Epoch 16 PPO 外步长 / DDR 诊断、内循环解耦与 PPO-EWMA 实施计划

> **制定日期**：2026-12-04  
> **参考论文**：Beukman et al. (2026), *Preventing Learning Stagnation in PPO by Scaling to 1 Million Parallel Environments* (`arXiv:2603.06009v2`)  
> **关联现状与基座**：[`docs/STATE.md`](file:///c:/made_in_AI/slay/docs/STATE.md)（`SIM_VERSION = "epoch16-fidelity-flywheel"`）、[`docs/plans/2026-12-01-epoch13-backlog-memo.md`](file:///c:/made_in_AI/slay/docs/plans/2026-12-01-epoch13-backlog-memo.md)  
> **For Antigravity / Claude:** 可按本计划逐 Task（先写失败测试 → 最小实现 → 单测/冒烟门禁 → 提交）执行，也可委派子代理分 Task 推进。

**Goal:** 在不触动 Rust 引擎、Java Mod、ONNX 13 公开输入契约及 8GB RTX 4060 显存红线的前提下，将论文的「外循环步长 / DDR 缩放与 `PPO-EWMA` 解耦」方法作为 100% Opt-in 机制落地到 `train_unified.py` 与 `unified_ppo.py`，并以预注册同墙钟（iso-wall）消融和曲线 AUC 验证其对 `epoch16` 长训平台的突破效果。

**Architecture:** 分三层递进落地：① 在 `unified_ppo.py` 与 `train_unified.py` 注入零行为变更的外循环诊断遥测（`ddr`、`clip_frac`、`outer_disp_ratio`），区分「外步长过大原地震荡」与「结构/特征瓶颈」；② 修复并解耦 `--batch-stage-schedule` 对 `grad_accum` 和 `1/M` 学习率的绑定（提供论文推荐的 `keep_inner_steps` 选项），并暴露 `--clip-eps` / `--clip-eps-end` 零计算开销退火；③ 复用 `train_unified.py` 已创建的 `eval_net`/`ema_net` 实例实现按优化步更新的 `PPO-EWMA`（论文 Eq. 4），在不追加编译图与采样预算的情况下提升后期 DDR。

**Tech Stack:** Python 3, PyTorch (`torch.compile` / Triton / BF16), `HybridMuonAdam` ([`slay_next/training/muon.py`](file:///c:/made_in_AI/slay/slay_next/training/muon.py)), `UnifiedNet v1/v2` ([`slay_next/models/factory.py`](file:///c:/made_in_AI/slay/slay_next/models/factory.py)), `pytest`, [`scripts/precommit.py`](file:///c:/made_in_AI/slay/scripts/precommit.py), [`tools/eval_is_tree.py`](file:///c:/made_in_AI/slay/tools/eval_is_tree.py), [`tools/eval_component_benches.py`](file:///c:/made_in_AI/slay/tools/eval_component_benches.py), [`scripts/real_gate.py`](file:///c:/made_in_AI/slay/scripts/real_gate.py)。

---

## 一、 工程约束与非目标（红线与边界）

1. **100% Opt-in 向后兼容**：所有新增 CLI 参数默认值必须严格保持既有行为不变：
   - `--batch-stage-inner-mode` 默认 `"legacy_scale_accum"`
   - `--clip-eps` 默认 `0.2`，`--clip-eps-end` 默认 `-1.0`（关闭退火）
   - `--ppo-ewma-com` 默认 `0.0`（关闭 `PPO-EWMA`）
   - `--outer-disp-window` 默认 `20`（仅只读遥测，不影响任何训练梯度）
2. **三端与契约零改动**：不修改 `SIM_VERSION`（维持 `epoch16-fidelity-flywheel`）、`UNIFIED_WIRE_BYTES`（`17804`）、`VOCAB_SIZE`（`1024`）、Rust 引擎、Java Mod 与 ONNX `13` 公开 / `0` `priv` 导出契约。
3. **不做的反模式（结合 SlayNext 硬件与算法特征）**：
   - **不盲扩 `k_envs`**：当前单机瓶颈是 PPO 反传而非 Rust 采样（[`epoch14_a10_long/metrics.jsonl`](file:///c:/made_in_AI/slay/checkpoints/epoch14_a10_long/metrics.jsonl) 实测 `ppo_ms ≈ 4.0–7.1s` vs `roll_ms ≈ 0.96–1.72s`），维持 `k_envs=512`，外批缩放统一靠 `target_decisions` 累积多局完成。
   - **不破坏 `_ppo_loss_core` 既有 28 元返回签名**：[`tests/test_lossless_speedup_parity.py`](file:///c:/made_in_AI/slay/tests/test_lossless_speedup_parity.py#L581-L631) 直接解包 `res_zero[-1]` 校验 `v_res_loss`，新诊断值须通过静态关键字 `return_diag: bool = False` 隔离。
   - **不把 `PPO-EWMA` 裁剪强加给蒸馏/监督项**：`tree_loss`、`reanalyze_loss`、`fact_loss`、`ks_kl_loss`、`v_loss` 与 `hl_loss` 保持原样，Eq. (4) 仅替换 `L_CLIP` 的 `pi_per`。
   - **守住 RTX 4060 8GB WDDM 悬崖**：WSL2 下所有冒烟与长训必须维持 `peak_vram_gb < 4.5 GB`、`skip_nf == 0`、`nvidia-smi` 温度 `< 80°C`；每项改动必须标明 `dec/s` 价格。

---

## 二、 风险矩阵与文件改动总览

| 模块 / 文件 | 改动内容 | 风险等级 | 守卫 / 回归覆盖 |
| :--- | :--- | :---: | :--- |
| [`slay_next/training/unified_ppo.py`](file:///c:/made_in_AI/slay/slay_next/training/unified_ppo.py) | `ddr`、`clip_frac`、可选 `PPO-EWMA`（`prox_ema` / `prox_ref_net` / Eq. 4 `L_CLIP` / `prox_kl`）、`return_diag` 静态分支 | **中** | `test_ppo_ddr_ewma.py` + `test_lossless_speedup_parity.py` |
| [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py) | 新增 CLI 参数与 `validate_train_args` 守卫、`OuterDisplacementTracker`、`--batch-stage-inner-mode`、`--clip-eps` 退火、`prox_ema` 生命周期与断点续训持久化、`metrics.jsonl` 字段 | **中** | `test_train_unified_arg_guards.py` + `test_ppo_ddr_ewma.py` + `precommit.py` |
| [`tests/test_ppo_ddr_ewma.py`](file:///c:/made_in_AI/slay/tests/test_ppo_ddr_ewma.py) | 新建：覆盖 `DDR` / `clip_frac` / `outer_disp_ratio` 精确数值、`keep_inner_steps` 步数/LR、Eq. (4) 数学恒等与独立更新、checkpoint 断点续训、`v1/v2` 与 compile 一致性 | **低** | `pytest tests -q` |
| [`tests/test_train_unified_arg_guards.py`](file:///c:/made_in_AI/slay/tests/test_train_unified_arg_guards.py) | 扩充新参数的 Fail-Fast 组合校验（含 `async1` + `--ppo-ewma-com > 0` 拦截、`clip_eps_end` 越界拦截） | **低** | `pytest tests -q` |

---

## 三、 详细实施步骤（Test-First Bite-Sized Tasks）

### Task 1: 外循环震荡与 DDR 诊断遥测（`ddr`, `clip_frac`, `outer_disp_ratio`）

**目标**：在不改变任何梯度与参数更新的前提下，补充观测「外步长相对噪声比（DDR）」与「跨步权重净位移比」，以便在现有 `epoch16` 训练中直接识别是否存在论文 Fig 2/3 描述的局部最优震荡（thrashing）。

**Files:**
- Modify: [`slay_next/training/unified_ppo.py`](file:///c:/made_in_AI/slay/slay_next/training/unified_ppo.py#L1002-L1438), [`slay_next/training/unified_ppo.py`](file:///c:/made_in_AI/slay/slay_next/training/unified_ppo.py#L1495-L2468)
- Modify: [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L1767-L1922), [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L2462-L2900)
- Test: [`tests/test_ppo_ddr_ewma.py`](file:///c:/made_in_AI/slay/tests/test_ppo_ddr_ewma.py)

#### Step 1: 先写失败测试（验证 `ddr`、`clip_frac` 与 `OuterDisplacementTracker` 语义）

创建 `tests/test_ppo_ddr_ewma.py`：

```python
"""Tests for outer-loop DDR/thrashing telemetry, inner-step batch scaling, clip schedule, and PPO-EWMA."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.models.unified_net import UnifiedConfig, UnifiedNet
from slay_next.training.muon import HybridMuonAdam
from slay_next.training.unified_ppo import (
    OuterDisplacementTracker,
    update_unified_ppo,
)


def _make_synthetic_ppo_batch(net: UnifiedNet, n: int = 32, seed: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tok_ints = np.zeros((n, 36, 4), dtype=np.int32)
    tok_ints[:, 0, 0] = 1
    tok_feats = rng.normal(0.0, 0.25, size=(n, 36, 36)).astype(np.float32)
    pool_ids = np.zeros((n, 5, 48), dtype=np.int32)
    pool_feats = np.zeros((n, 5, 48, 4), dtype=np.float32)
    pool_counts = np.zeros((n, 5), dtype=np.float32)
    cand_refs = np.zeros((n, 76, 4), dtype=np.int32)
    cand_feats = rng.normal(0.0, 0.25, size=(n, 76, 36)).astype(np.float32)
    cand_mask = np.zeros((n, 76), dtype=np.float32)
    cand_mask[:, :4] = 1.0
    mode = np.ones((n,), dtype=np.int32)
    dec_type = np.zeros((n,), dtype=np.int32)
    pw_ints = np.zeros((n, 32, 2), dtype=np.int32)
    pw_feats = np.zeros((n, 32, 4), dtype=np.float32)
    mv_ints = np.zeros((n, 16, 2), dtype=np.int32)
    mv_feats = np.zeros((n, 16, 8), dtype=np.float32)
    priv_feats = np.zeros((n, 64), dtype=np.float32)

    dev_in = {
        "tok_ints": torch.from_numpy(tok_ints).long(),
        "tok_feats": torch.from_numpy(tok_feats),
        "pool_ids": torch.from_numpy(pool_ids).long(),
        "pool_feats": torch.from_numpy(pool_feats),
        "pool_counts": torch.from_numpy(pool_counts),
        "cand_refs": torch.from_numpy(cand_refs).long(),
        "cand_feats": torch.from_numpy(cand_feats),
        "cand_mask": torch.from_numpy(cand_mask),
        "mode": torch.from_numpy(mode).long(),
        "decision_type": torch.from_numpy(dec_type).long(),
        "pw_ints": torch.from_numpy(pw_ints).long(),
        "pw_feats": torch.from_numpy(pw_feats),
        "mv_ints": torch.from_numpy(mv_ints).long(),
        "mv_feats": torch.from_numpy(mv_feats),
        "priv_feats": torch.from_numpy(priv_feats),
    }
    net.eval()
    with torch.no_grad():
        out = net(dev_in, hl_detach=True, use_priv=True)
        lp = torch.log_softmax(out["logits"].float(), dim=-1)
    actions = rng.integers(0, 4, size=(n,), dtype=np.int64)
    old_lp = lp.numpy()[np.arange(n), actions].astype(np.float32)
    adv = rng.normal(0.0, 1.0, size=(n,)).astype(np.float32)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    return {
        "tok_ints": tok_ints,
        "tok_feats": tok_feats,
        "pool_ids": pool_ids,
        "pool_feats": pool_feats,
        "pool_counts": pool_counts,
        "cand_refs": cand_refs,
        "cand_feats": cand_feats,
        "cand_mask": cand_mask,
        "mode": mode,
        "decision_type": dec_type,
        "pw_ints": pw_ints,
        "pw_feats": pw_feats,
        "mv_ints": mv_ints,
        "mv_feats": mv_feats,
        "priv_feats": priv_feats,
        "actions": actions,
        "old_log_probs": old_lp,
        "advantages": adv,
        "returns": rng.uniform(0.2, 1.2, size=(n,)).astype(np.float32),
        "pub_returns": rng.uniform(0.2, 1.2, size=(n,)).astype(np.float32),
        "aux_targets": np.zeros((n, 2), dtype=np.float32),
        "fh_targets": np.zeros((n, 4), dtype=np.float32),
        "is_reanalyze": np.zeros((n,), dtype=np.float32),
    }


def test_ddr_clip_frac_and_outer_disp_tracker() -> None:
    cfg = UnifiedConfig(d_model=64, n_layers=1, n_heads=2, d_ff=128, vocab_size=1024, use_proto_pool=False)
    net = UnifiedNet(cfg)
    opt = HybridMuonAdam(net, adam_lr=5e-4, muon_lr=1e-3, min_dim=32, device="cpu")
    batch = _make_synthetic_ppo_batch(net, n=32, seed=11)
    stats = update_unified_ppo(
        net,
        opt,
        batch,
        device=torch.device("cpu"),
        minibatch=16,
        grad_accum=1,
        epochs=2,
        use_bf16=False,
        mask_trivial_policy=True,
        seed=3,
    )
    assert "ddr" in stats and np.isfinite(stats["ddr"]) and stats["ddr"] > 0.0
    assert "clip_frac" in stats and 0.0 <= stats["clip_frac"] <= 1.0
    assert "nontrivial_decisions" in stats and abs(stats["nontrivial_decisions"] - 32.0) < 1e-6

    # Synthetic thrashing vs monotonic drift in OuterDisplacementTracker
    p = torch.nn.Parameter(torch.zeros(4))
    trk_osc = OuterDisplacementTracker([p], window=4)
    for k in range(4):
        with torch.no_grad():
            p.add_(torch.tensor([1.0, 0.0, 0.0, 0.0]) if k % 2 == 0 else torch.tensor([-1.0, 0.0, 0.0, 0.0]))
        ratio_osc = trk_osc.record_step([p], step_disp=1.0)
    assert ratio_osc < 1e-6

    trk_mono = OuterDisplacementTracker([p], window=4)
    for _ in range(4):
        with torch.no_grad():
            p.add_(torch.tensor([1.0, 0.0, 0.0, 0.0]))
        ratio_mono = trk_mono.record_step([p], step_disp=1.0)
    assert abs(ratio_mono - 1.0) < 1e-6
```

#### Step 2: 运行测试确认失败

Run: `.venv\Scripts\python.exe -m pytest tests\test_ppo_ddr_ewma.py -v`  
Expected: `FAIL`（`ImportError: cannot import name 'OuterDisplacementTracker'`）

#### Step 3: 最小实现

1. **在 `slay_next/training/unified_ppo.py` 新增 `OuterDisplacementTracker`**：
   - 初始化维护 `window: int`、`anchor_cpu`（追踪参数快照）、`sum_outer_disp` 与 `count`。
   - `record_step(params, step_disp)`：每步累加 `step_disp`，并在满足 `count % window == 0` 时计算 `||theta_cur - anchor_cpu||_2 / max(sum_outer_disp, 1e-12)`，随即刷新 `anchor_cpu` 并清零累加器；窗口未满时也返回截至当前步的实时 `cur_net_disp / max(sum_outer_disp, 1e-12)`（若 `count == 0` 返回 `1.0`），保证每个外循环 step 在 `metrics.jsonl` 都有平滑可读的 `outer_disp_ratio`。
2. **在 `_ppo_loss_core` 中增加静态开关 `return_diag: bool = False`（置于签名末尾，默认 `False`）**：
   - 计算 `clip_per = ((ratio - 1.0).abs() > clip_eps).float()`，用 `nt_f` / `nt_denom` 求均值 `clip_frac`（当前默认标准 PPO 下 `prox_kl` 为 `0.0`；Task 3 接入 `PPO-EWMA` 时同步复用该诊断槽）。
   - `if return_diag: return (*base_28_tuple, clip_frac.detach(), prox_kl.detach())`；否则严格返回原 28 元组。
3. **在 `update_unified_ppo` 中统计并返回诊断字段**：
   - 在 `n == 0` 早退字典与正常返回字典补齐 `"ddr"`, `"clip_frac"`, `"prox_kl"`, `"nontrivial_decisions"`。
   - 统计实际运行的 `ep_ran` 轮数（注意 `max_approx_kl` 可能触发 early stop！不能死除 `epochs`，必须用 `ep_ran` 计算 `nontrivial_decisions = (c_nt_tot + m_nt_tot) / float(max(1, ep_ran))`）。
   - `ddr = nontrivial_decisions / max(abs(mean_kl), 1e-8)`。
4. **在 `train_unified.py` 挂载 `--outer-disp-window`（默认 `20`）与日志输出**：
   - 在 `_run_learner_step` 后调用 `outer_disp_tracker.record_step(...)`。
   - 在 `[UNIFIED]` 打印行增加 `ddr=... cf=... odr=...` 并在 `metrics.jsonl` `"event": "train"` 记录 `"ddr"`, `"clip_frac"`, `"outer_disp_ratio"`, `"nontrivial_decisions"`。

#### Step 4: 运行单测与回归确认通过

Run:
`.venv\Scripts\python.exe -m pytest tests\test_ppo_ddr_ewma.py tests\test_lossless_speedup_parity.py -v`  
Expected: `PASS`（既有 `res_zero[-1]` 断言与新测试全绿）。

#### Step 5: 提交（可选分任务提交）

```powershell
git add slay_next/training/unified_ppo.py slay_next/training/train_unified.py tests/test_ppo_ddr_ewma.py
git -c user.name="SlayNext Dev" -c user.email="dev@localhost" commit -m "feat(ppo): add DDR, clip_frac, and outer-step displacement diagnostics"
```

---

### Task 2: 解耦 `--batch-stage-schedule` 内循环缩放策略与 `--clip-eps` 退火调度

**目标**：直接修复 [`train_unified.py:2514-2520`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L2514-L2520) 把外循环 `target_decisions` 放大与内循环 `grad_accum` 放大及 `1/M` LR 衰减死绑的问题，落地论文 Section 5 推荐的 **`keep_inner_steps`**（固定内循环有效 minibatch 与 LR 曲线，让优化步数随外批同步增长），同时暴露 `--clip-eps` 与 `--clip-eps-end` 实现零额外计算开销的后期 DDR 提升。

**Files:**
- Modify: [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L1578-L1922), [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L2284-L2368), [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L2510-L2670)
- Modify: [`tests/test_train_unified_arg_guards.py`](file:///c:/made_in_AI/slay/tests/test_train_unified_arg_guards.py)
- Modify: [`tests/test_ppo_ddr_ewma.py`](file:///c:/made_in_AI/slay/tests/test_ppo_ddr_ewma.py)

#### Step 1: 编写失败测试（验证内循环缩放模式、clip 调度函数与参数守卫）

在 `tests/test_ppo_ddr_ewma.py` 与 `tests/test_train_unified_arg_guards.py` 追加：

```python
from slay_next.training.train_unified import _resolve_batch_stage_params, _scheduled_clip_eps

def test_batch_stage_inner_modes_and_clip_schedule() -> None:
    # 1. legacy_scale_accum: existing behavior (accum *= mult, lr_scale = 1/mult)
    td, ga, lr_s = _resolve_batch_stage_params(
        base_target_decisions=8192, base_grad_accum=2, eff_batch_mult=2, mode="legacy_scale_accum"
    )
    assert (td, ga, lr_s) == (16384, 4, 0.5)

    # 2. keep_inner_steps (Paper Sec 5 stability-first): accum fixed, lr_scale = 1.0 -> 2x optimizer steps
    td, ga, lr_s = _resolve_batch_stage_params(
        base_target_decisions=8192, base_grad_accum=2, eff_batch_mult=2, mode="keep_inner_steps"
    )
    assert (td, ga, lr_s) == (16384, 2, 1.0)

    # 3. sqrt_lr_accum (Paper App D compute-bound hybrid): accum *= mult, Adam/Muon lr *= sqrt(mult)
    td, ga, lr_s = _resolve_batch_stage_params(
        base_target_decisions=8192, base_grad_accum=2, eff_batch_mult=4, mode="sqrt_lr_accum"
    )
    assert (td, ga) == (32768, 8) and abs(lr_s - 2.0) < 1e-6

    # 4. clip_eps annealing
    assert abs(_scheduled_clip_eps(0.2, -1.0, 0.8) - 0.2) < 1e-9
    assert abs(_scheduled_clip_eps(0.2, 0.1, 0.0) - 0.2) < 1e-9
    assert abs(_scheduled_clip_eps(0.2, 0.1, 0.5) - 0.15) < 1e-9
    assert abs(_scheduled_clip_eps(0.2, 0.1, 1.0) - 0.1) < 1e-9
```

在 `tests/test_train_unified_arg_guards.py` 增加：
- `clip_eps <= 0` 或 `clip_eps_end == 0` 或 `clip_eps_end > clip_eps` 必须被 `validate_train_args` 拒绝。
- `batch_stage_inner_mode` 非法字符串必须被拒绝。

#### Step 2: 运行测试确认失败

Run: `.venv\Scripts\python.exe -m pytest tests\test_ppo_ddr_ewma.py tests\test_train_unified_arg_guards.py -v`  
Expected: `FAIL`（`ImportError: cannot import name '_resolve_batch_stage_params'`）

#### Step 3: 最小实现

1. 在 `slay_next/training/train_unified.py` 提取纯函数 `_resolve_batch_stage_params(...) -> tuple[int, int, float]` 与 `_scheduled_clip_eps(clip_start: float, clip_end: float, frac: float) -> float`：
   - `legacy_scale_accum`: `(base_td * m, base_ga * m, 1.0 / float(m))`
   - `keep_inner_steps`: `(base_td * m, base_ga, 1.0)`
   - `sqrt_lr_accum`: `(base_td * m, base_ga * m, math.sqrt(float(m)))`
2. 新增 CLI 参数：
   - `--batch-stage-inner-mode` (`choices=["legacy_scale_accum", "keep_inner_steps", "sqrt_lr_accum"]`, default `"legacy_scale_accum"`)
   - `--clip-eps` (`type=float, default=0.2`)
   - `--clip-eps-end` (`type=float, default=-1.0`, `< 0` 表示不退火)
3. 在 `_run_learner_step` 中将 `clip_eps_now = _scheduled_clip_eps(args.clip_eps, args.clip_eps_end, frac)` 传入 `update_unified_ppo(..., clip_eps=clip_eps_now)`，并替换 L2515–2517 为 `_resolve_batch_stage_params`；在 `grow_model` 重建 `opt`（L3086–3087）同步使用同一 `batch_lr_scale`。
4. 记录 `clip_eps` 到 `metrics.jsonl` 与 `provenance["knobs"]`，并在 `validate_train_args` 加入合法性检查。
5. 注意：`--batch-stage-inner-mode sqrt_lr_accum` 对 `Muon` 同样需谨慎，在文档与参数 help 中明确推荐优先使用 `keep_inner_steps`（论文 Section 5 Stability-First 方案）。

#### Step 4: 运行测试确认通过

Run: `.venv\Scripts\python.exe -m pytest tests\test_ppo_ddr_ewma.py tests\test_train_unified_arg_guards.py -v`  
Expected: `PASS`

#### Step 5: 提交

```powershell
git add slay_next/training/train_unified.py tests/test_ppo_ddr_ewma.py tests/test_train_unified_arg_guards.py
git -c user.name="SlayNext Dev" -c user.email="dev@localhost" commit -m "feat(ppo): decouple batch-stage inner scaling and add clip-eps schedule"
```

---

### Task 3: 实现 `PPO-EWMA` 近端信任域解耦（论文 Eq. 4，零额外编译图复用）

**目标**：在不大幅膨胀 `target_decisions`（从而不牺牲 8GB RTX 4060 总更新步数）的前提下，实现论文 Section 2.2 / Appendix B / Appendix E.2 的 `PPO-EWMA`，把重要性采样分母（$\pi_{\theta_{\text{behaviour}}}$）与信任域参考策略（$\theta_{\text{prox}}$）解耦。

**架构关键点（低显存 + 零额外编译图设计）**：
- 在 `train_unified.py` 中，`eval_net`（当 `ema_kl_coef > 0` 时与 `ema_net` 为同一对象）在 `_prepass_policy_dists` 完成后、整个 PPO epoch 循环期间处于**完全闲置状态**；仅在之后的 `reanalyze`（L2563/L2731）或 `_evaluate_across_ascensions`（L2931）前才会被 `ema.sync_to(eval_net)` 覆写。
- 因此只需新增一个轻量的 `prox_ema = EMAModel(net, decay=com/(com+1))` 参数影子字典（约 `~50MB`），并在 `update_unified_ppo` 内**直接复用 `prox_ref_net = eval_net`**：
  - 每个优化窗口起点（`mb_i % accum == 0`）调用 `prox_ema.sync_to(prox_ref_net)`（使用既有 `torch._foreach_copy_` 零分配原位拷贝）；
  - 当 `accum > 1`（例如 `UnifiedNetV2` 的 `mb=768, accum=3`）时，同一优化窗口内 $\theta_{\text{prox}}$ 不变，每个 microbatch 用 `prox_ref_net(mb, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)`（若 `cur_len < mb_size` 与 `eff_drop_last=False` 则填充至编译桶尺寸或切齐，确保命中已编译的 `eval_blocks` 而不触发重编译）拿到 `prox_lp_mb`；
  - 每次 `guarded_opt_step` 成功（`not skipped`）后立即调用 `prox_ema.update(net)`（按优化步更新 `COM`）。
- Checkpoints 同步持久化 `"prox_ema"` 与 `"prox_ema_updates"`；`--resume` 时若旧权重无 `"prox_ema"`，则以当前 `net` 初始化且 `updates=0`（利用 `EMAModel.update` 内置的 `(updates-1)/(updates+2)` 平滑热身，避免冷锚冲击）。

**Files:**
- Modify: [`slay_next/training/unified_ppo.py`](file:///c:/made_in_AI/slay/slay_next/training/unified_ppo.py#L1002-L1438), [`slay_next/training/unified_ppo.py`](file:///c:/made_in_AI/slay/slay_next/training/unified_ppo.py#L1495-L2468)
- Modify: [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L1386-L1510), [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L1578-L1922), [`slay_next/training/train_unified.py`](file:///c:/made_in_AI/slay/slay_next/training/train_unified.py#L2204-L3120)
- Modify: [`tests/test_ppo_ddr_ewma.py`](file:///c:/made_in_AI/slay/tests/test_ppo_ddr_ewma.py), [`tests/test_train_unified_arg_guards.py`](file:///c:/made_in_AI/slay/tests/test_train_unified_arg_guards.py)

#### Step 1: 编写失败测试（数学恒等性、解耦行为、辅助头不被截断、断点保存/恢复）

在 `tests/test_ppo_ddr_ewma.py` 追加：

```python
from slay_next.training.unified_ppo import EMAModel, _ppo_loss_core


def test_ppo_ewma_identity_with_standard_ppo_when_prox_equals_behavior() -> None:
    """When prox_lp == old_lp and ewma_is_clip <= 0, decoupled PPO-EWMA must match standard PPO bit-for-bit."""
    torch.manual_seed(0)
    B, C = 16, 6
    logits = torch.randn(B, C, requires_grad=True)
    logits_ref = logits.detach().clone().requires_grad_(True)
    cm = torch.ones(B, C)
    act = torch.randint(0, C, (B,))
    old_lp = torch.log_softmax(logits.detach(), dim=-1).gather(1, act.unsqueeze(-1)).squeeze(-1) - 0.12
    adv = torch.randn(B)
    hl_edges = torch.linspace(-1.5, 3.5, 52)
    zero_v = torch.zeros(B)
    common = (
        torch.zeros(B), torch.zeros(B), torch.zeros(B), torch.zeros(B),
        None, None, torch.zeros(B, 2), None, None,
        act, old_lp, adv, zero_v, zero_v, torch.zeros(B, 2), torch.zeros(B, 4),
        cm, torch.zeros(B, dtype=torch.long),
        None, None, None, None, None, None,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        hl_edges, 0.25, -1.5, 3.5,
        0.2, 0.0, 0.0, 0.0, 0.0, 0.0,
        torch.tensor(0.01), torch.tensor(0.02),
        0.0, 0.0, 0.0, False, True,
    )
    out_std = _ppo_loss_core(logits_ref, *common, return_diag=True)
    out_ewma = _ppo_loss_core(logits, *common, prox_lp_mb=old_lp.clone(), ewma_is_clip=0.0, return_diag=True)
    assert torch.allclose(out_std[0], out_ewma[0], atol=1e-6)
    out_std[0].backward()
    out_ewma[0].backward()
    assert torch.allclose(logits_ref.grad, logits.grad, atol=1e-6)


def test_ppo_ewma_updates_prox_ema_per_optimizer_step_and_preserves_v2() -> None:
    from slay_next.models.factory import build_unified_model

    for arch in ("v1", "v2"):
        cfg = UnifiedConfig(
            arch_version=arch, d_model=64, n_layers=1, n_heads=2, d_ff=128,
            vocab_size=1024, use_proto_pool=False,
        )
        net = build_unified_model(cfg)
        ref_net = build_unified_model(cfg)
        opt = HybridMuonAdam(net, adam_lr=5e-4, muon_lr=1e-3, min_dim=32, device="cpu")
        prox_ema = EMAModel(net, decay=0.95)
        batch = _make_synthetic_ppo_batch(net, n=32, seed=19)
        stats = update_unified_ppo(
            net, opt, batch, device=torch.device("cpu"),
            minibatch=16, grad_accum=1, epochs=1, use_bf16=False, seed=5,
            prox_ema=prox_ema, prox_ref_net=ref_net, ewma_is_clip=5.0,
        )
        assert prox_ema.updates == 2  # 32 / 16 = 2 optimizer steps
        assert np.isfinite(stats["policy_loss"]) and np.isfinite(stats["prox_kl"])
```

在 `tests/test_train_unified_arg_guards.py` 增加：
- `validate_train_args(_base_args(pipeline="async1", ppo_ewma_com=128.0))` 必须返回报错（`async1` 已有行为策略陈旧与 V-trace 机制，暂禁止与 `PPO-EWMA` 混用）。
- `ppo_ewma_com < 0` 或 `ppo_ewma_is_clip < 0` 必须报错。

#### Step 2: 运行测试确认失败

Run: `.venv\Scripts\python.exe -m pytest tests\test_ppo_ddr_ewma.py tests\test_train_unified_arg_guards.py -v`  
Expected: `FAIL`（`_ppo_loss_core` 尚未接收 `prox_lp_mb` 等关键字参数）

#### Step 3: 最小实现

1. **修改 `slay_next/training/unified_ppo.py` `_ppo_loss_core`**：
   - 在尾部新增关键字可选参数：`prox_lp_mb: torch.Tensor | None = None`, `ewma_is_clip: float = 0.0`, `return_diag: bool = False`。
   - 当 `prox_lp_mb is not None` 时：
     ```python
     prox_log_ratio = (new_lp - prox_lp_mb.float()).clamp(-20.0, 20.0)
     prox_ratio = torch.exp(prox_log_ratio)
     is_log_ratio = (prox_lp_mb.float() - old_lp_t).clamp(-20.0, 20.0)
     is_weight = torch.exp(is_log_ratio)
     if float(ewma_is_clip) > 0.0:
         is_weight = is_weight.clamp(max=float(ewma_is_clip))
     is_weight = is_weight.detach()
     surr1 = is_weight * prox_ratio * adv_t
     surr2 = is_weight * prox_ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t
     pi_per = -torch.min(surr1, surr2)
     prox_kl_per = (prox_ratio - 1.0) - prox_log_ratio
     clip_per = ((prox_ratio - 1.0).abs() > clip_eps).float()
     ```
   - 注意 `approx_kl` 仍基于 `ratio = exp(new_lp - old_lp_t)`（对行为策略的总偏移，保障 `max_approx_kl` 物理含义不变），同时通过 `prox_kl` 单独监控相对 $\theta_{\text{prox}}$ 的偏移。
2. **修改 `slay_next/training/unified_ppo.py` `update_unified_ppo`**：
   - 新增参数 `prox_ema: EMAModel | None = None`, `prox_ref_net: Any | None = None`, `ewma_is_clip: float = 5.0`。
   - 若开启 `prox_ema` 且 `prox_ref_net is not None`：
     - 每个优化窗口首 microbatch（`mb_i % accum == 0`）执行 `prox_ema.sync_to(prox_ref_net)` 与 `prox_ref_net.eval()`；
     - 在 `torch.inference_mode()` + `amp_enabled` 下前向 `prox_ref_net(mb, hl_detach=True, use_priv=False, compute_aux=False, compute_values=False)` 并取 `act_t` 对应的 `prox_lp_mb`；
     - 在 `guarded_opt_step` 成功后（`not skipped`）调用 `prox_ema.update(net)`。
   - 汇总返回 `prox_kl` 与 `clip_frac`。
3. **修改 `slay_next/training/train_unified.py`**：
   - 新增 `--ppo-ewma-com`（float, default `0.0`）与 `--ppo-ewma-is-clip`（float, default `5.0`）。
   - 若 `ppo_ewma_com > 0.0`：按 `beta_prox = com / (com + 1.0)` 初始化 `prox_ema = EMAModel(net, decay=beta_prox)`；`--resume` 时加载 `blob.get("prox_ema")`（若缺失则保持冷启 `updates=0`）；在 `_save_checkpoint` / `_AsyncCheckpointSaver.save` 中持久化 `"prox_ema"` 与 `"prox_ema_updates"`；在 `grow_model`（L3100 附近）同步按 `grow_model` 扩维 `prox_ema`。
   - 传入 `prox_ref_net=eval_net`（已在 L2209 确保构造且在 `_configure_torch_compile` 编译完成）。
   - 在 `validate_train_args` 校验 `--ppo-ewma-com >= 0`、`--ppo-ewma-is-clip >= 0`、禁止 `--pipeline async1` 与 `--ppo-ewma-com > 0` 同时开启。

#### Step 4: 运行全套 Python 测试与 `torch.compile` 数值等价测试

Run:
`.venv\Scripts\python.exe -m pytest tests\test_ppo_ddr_ewma.py tests\test_train_unified_arg_guards.py tests\test_lossless_speedup_parity.py tests\test_unified_net_v2.py -v`  
Expected: `PASS`

#### Step 5: 提交

```powershell
git add slay_next/training/unified_ppo.py slay_next/training/train_unified.py tests/test_ppo_ddr_ewma.py tests/test_train_unified_arg_guards.py
git -c user.name="SlayNext Dev" -c user.email="dev@localhost" commit -m "feat(ppo): implement decoupled PPO-EWMA proximal anchor reusing eval_net"
```

---

### Task 4: 五级门禁回归 + WSL2 RTX 4060 Triton `compile=on` 吞吐/显存定标

**目标**：验证全部改动通过工程五级门禁，并严格量化 `keep_inner_steps` 与 `PPO-EWMA` 在真实 WSL2 RTX 4060 Triton `compile=on` 下的 `dec/s`、`peak_vram_gb`、`skip_nf` 与显存安全边际（必须 `< 4.5 GB`）。

**Steps:**
1. **Windows 提交前五级门禁**：
   ```powershell
   .venv\Scripts\python.exe scripts\precommit.py
   ```
   Expected: 6/6 全绿（6 `.pyd` 一致、`cargo test --release` 0 失败、`pytest tests -q` 全绿、`javac --release 8` 通过、`GoldenParityRunner` 100%）。

2. **同步代码到 WSL2 `~/slay` 并核对 `.so` 自检**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\sync_wsl_repo.ps1 -Direction to-wsl
   wsl -e bash -lc "cd ~/slay && /home/wang/.venvs/slay/bin/python3 -c 'from slay_next.engine_version import assert_engine_matches; assert_engine_matches(\"wsl_preflight\"); print(\"OK\")'"
   ```

3. **WSL2 Triton 160s 冒烟定标（开跑前核查 GPU 温度 `< 80°C` 且无实机 `gpu_infer_server`）**：
   - 对照 1（`v2` + `keep_inner_steps` + `clip-eps-end 0.1`）：
     ```bash
     /home/wang/.venvs/slay/bin/python3 slay_next/training/train_unified.py \
       --recipe configs/recipes/epoch16_waveC_v2_rl.json \
       --ckpt-dir scratch/smoke_e16_ddr_keepinner \
       --max-wall-sec 160 --eval-every 0 --save-every 20 --pool-every 0 \
       --batch-stage-schedule 0.25:2 --batch-stage-inner-mode keep_inner_steps \
       --clip-eps 0.2 --clip-eps-end 0.1
     ```
   - 对照 2（`v2` + `PPO-EWMA COM=256`）：
     ```bash
     /home/wang/.venvs/slay/bin/python3 slay_next/training/train_unified.py \
       --recipe configs/recipes/epoch16_waveC_v2_rl.json \
       --ckpt-dir scratch/smoke_e16_ddr_ewma \
       --max-wall-sec 160 --eval-every 0 --save-every 20 --pool-every 0 \
       --ppo-ewma-com 256 --ppo-ewma-is-clip 5.0
     ```
   - **验收硬门槛**：
     - 两路均必须 `skip_nf == 0`、`peak_vram_gb < 4.5 GB`、零 `TorchDynamo` 连续重编译；
     - 在 `ddr` / `clip_frac` / `outer_disp_ratio` 打印正常；
     - 记录并入档对照 2 相对对照 1 的 `dec/s` 吞吐代价（若 `PPO-EWMA` 导致 `v2` 吞吐下降超过 `25%`，在 Task 5 中只保留给 `v1` 或调整测试时长分配以保证同墙钟公平）。

---

### Task 5: Epoch 16 预注册同墙钟受控消融与实机门测验收

**严格执行 `AGENTS.md` 与 `epoch13-backlog-memo.md` §三纪律**：不以 `<15m` 短窗下结论；正式 A/B 采用同起点、同 `epoch16-fidelity-flywheel` 规则尺子、3–8 小时同墙钟（`max_wall_sec=10800..21600`）+ 学习曲线 AUC + 封存留出集 + 实机配对检验。

1. **实验臂设计（先从统一基座起点跑通，避免混变量）**：
   - 可在 Wave B (`v1`, 起点 [`checkpoints/epoch14_a10_long/best_pure_unified.pt`](file:///c:/made_in_AI/slay/checkpoints/epoch14_a10_long/best_pure_unified.pt)) 或 Wave C (`v2`, 起点 Stage 1 `stage1_v2.pt`) 上选定同一条线跑 4 臂（每臂均设 `--pool-every 50 --pool-min-gap 50`）：
     - **`Arm 0 (Ctrl)`**：既有默认配方（`legacy_scale_accum`, `clip_eps=0.2`, `ppo_ewma_com=0`）。
     - **`Arm 1 (KeepInner)`**：`--batch-stage-inner-mode keep_inner_steps`（`bm=2` 时不放大 `grad_accum`、不做 `1/M` 缩 LR，实打实把优化步数翻倍）。
     - **`Arm 2 (ClipAnneal)`**：`Arm 1` + `--clip-eps 0.2 --clip-eps-end 0.1`（零算力代价在后半程压低外步长、抬高 DDR）。
     - **`Arm 3 (PPO-EWMA)`**：`--batch-stage-inner-mode keep_inner_steps --ppo-ewma-com 256 --ppo-ewma-is-clip 5.0`（依据 Task 4 的 `dec/s` 定价决定是否纳入同墙钟主对照）。
   - **主判据（预注册 Go/No-Go）**：
     - 过程诊断：观察 `metrics.jsonl` 中后半程 `ddr`、`clip_frac`、`outer_disp_ratio` 是否实质消除高位横盘震荡。
     - 学习曲线 AUC：对各臂 `pool/step_*.pt` 在 `Panel A+B`（`N=150`, A10）跑 [`tools/eval_is_tree.py`](file:///c:/made_in_AI/slay/tools/eval_is_tree.py) 比较 `PURE` 与 `IS-Tree(32)` 曲线 AUC 与双组件基准 [`tools/eval_component_benches.py`](file:///c:/made_in_AI/slay/tools/eval_component_benches.py)（`Combat Bench` 省血 / 胜率 + `Macro Bench` Regret / Top-1）。
     - **一次性的 Sealed Holdout 终检**：仅对胜出候选与 `Arm 0` 在独立未见 A10 面板（如 `N=1,000` 新生面板或未花过的 [`data/sealed_holdout_e14_a10_200.json`](file:///c:/made_in_AI/slay/data/sealed_holdout_e14_a10_200.json) / 新 `make_gate_seeds.py` 面板）做一次最终配对评估，严格按模板汇报 `Δ = +X.XXX ± Y.YYY, z = ±Z.ZZ, W/L/T = a/b/c, McNemar p = ...`，对 `|z| < 1.96` 禁止使用「显著/突破」措辞。

2. **实机部署与双臂门测（胜出臂晋级）**：
   - 使用 [`scripts/deploy_model.py`](file:///c:/made_in_AI/slay/scripts/deploy_model.py) 导出并校验 `13` 公开 / `0` `priv` ONNX 契约与 `buildinfo.properties`。
   - 确保 WSL2 训练完全退出且 GPU 温度 `< 80°C` 后运行至少 100 局同面板双臂实机门测：
     ```powershell
     .venv\Scripts\python.exe scripts\real_gate.py --dual --gpu-server --gpu-bf16 --seeds data\gate_seeds_100_e14_a10.json --ascension 10 100 13 <TAG>
     ```
   - （注：若 `data/gate_seeds_100_e14_a10.json` 已在先前基线用过，按 [`docs/gate-panel.md`](file:///c:/made_in_AI/slay/docs/gate-panel.md) 纪律另行 `scripts/make_gate_seeds.py` 生成未花过的 100–200 种子新面板配对测试 `Arm 0` vs `Winner`。）

---

## 四、 远期延伸（仅当迁至 24GB 云 GPU / 原生 Linux 时）

若按 [`docs/plans/2026-12-01-epoch13-backlog-memo.md`](file:///c:/made_in_AI/slay/docs/plans/2026-12-01-epoch13-backlog-memo.md) 将 8–24 小时过夜长训迁至 24GB 级单卡（脱离 8GB WDDM `~4.5 GB` 悬崖）：
1. 可直接启用多段高外批调度 `--batch-stage-schedule 0.35:2,0.70:4 --batch-stage-inner-mode keep_inner_steps`（等价把 `target_decisions` 从 `8,192 -> 16,384 -> 32,768`）；
2. 若需进一步加速过夜墙钟而内循环步数过多，改用 `--batch-stage-inner-mode sqrt_lr_accum` 或扩大固定 `minibatch` 并保留 `PPO-EWMA`（`--ppo-ewma-com 512~1024`），逼近论文 Fig 8 描述的「随预算递增同步提高 DDR」最佳收敛轨线。
