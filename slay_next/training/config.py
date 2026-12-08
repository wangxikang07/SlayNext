"""Training configuration, CLI parser, preset application, and provenance persistence."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MACRO_HP_MODES = ("level", "delta", "none")
MACRO_REWARD_MODES = ("telescope", "floor50")

# The 2.10x arm of 2026-10-31 (docs/plans/2026-10-31-training-throughput.md §8.10).
FAST_PRESET = {
    "workers": 48,
    "batch": 64,
    "policy_server": "cuda",
    "policy_window_ms": 0.5,
    "policy_max_batch": 96,
    "eval_every": 2048,
}

# Epoch 6 throughput + quality + self-stabilizing 5-pillar preset.
# 128-game benchmark (post-fix): 48x1 vs 16x4 -> 190.8s vs 145.2s wall, +95.8s vs +36.2s startup,
# batch-2 26.7s (8,629 g/h) vs 28.3s (8,141 g/h) steady-state, crossover ~1,950+ games.
EPOCH6_PRESET = {
    "workers": 48,
    "envs_per_worker": 1,
    "batch": 64,
    "policy_server": "cuda",
    "policy_window_ms": 0.5,
    "policy_max_batch": 96,
    "eval_every": 2048,
    "async_eval": True,
    "replay_save_every_evals": 2,
    "counterfactual_data": "_disabled_",
    "macro_hp_mode": "delta",
    "macro_is_ratio": True,
    "macro_epochs": 4,
    "macro_replay": 16,
    "macro_explore": "symmetric",
    "macro_explore_eps": 0.12,
    "macro_explore_min": 0.03,
    "macro_entropy": 0.015,
    "macro_entropy_min": 0.005,
    "macro_target_kl": 0.05,
    "macro_critic_loss": "hl_gauss",
    "macro_act_clear_bonus": 0.30,
    "macro_replay_age_halflife": 4000.0,
    "macro_replay_act3_boost": 3.0,
    "macro_campfire_gauge_coef": 0.002,
    "macro_card_gauge_coef": 0.005,
    "macro_seed_group_size": 4,
    "macro_grpo_coef": 0.5,
    "macro_aux_head_coef": 0.05,
    "deck_cf_coef": 0.03,
    "deck_cf_update_every": 256,
    "heart_curriculum_phase": "off",
    "per_age_halflife": 4000.0,
    "cf_priority": 3.0,
    "battle_amp_dtype": "bf16",
    "battle_explore_temp": 0.60,
    "battle_explore_top_p": 0.90,
    "battle_target_kl": 0.06,
    "battle_value_loss": "hl_gauss",
    "battle_boss_oversample": 3,
    "boss_sims_mult": 1.6,
    "playout_coevolve": True,
    "playout_nnue": True,
    "playout_lr": 1.5e-3,
    "playout_anchor_kl": 0.15,
    "search_root": "puct",
    "search_prior_tau": 1.6,
    "train_search_prior": "on",
    "adaptive_curriculum": True,
    "frontier_prob": 0.18,
    "sealed_confirm_sets": "data/confirm_seeds_100.json data/confirm_seeds_100_b.json",
    "swa_top_k": 3,
    "plateau_escape": True,
    "dagger_uncertain_prob": 0.25,
    "watchdog": True,
    "watchdog_rollback": True,
    "eval_rolling_seeds": False,
}

# P0 AlphaDefect-aligned pure on-policy large-batch PPO preset (Epoch 7 compatible: Act-3 clear focus).
PURE_PPO_PRESET = {
    "workers": 18,
    "envs_per_worker": 32,
    "batch": 128,
    "target_decisions_per_update": 131072,
    "policy_server": "cuda",
    "policy_window_ms": 0.5,
    "policy_max_batch": 512,
    "mcts_sims": 0,
    "eval_caliber_sims": 0,
    "eval_dynamic_search": False,
    "eval_lookahead": False,
    "train_search_prior": "off",
    "eval_search_prior": "off",
    "teacher_anneal": False,
    "teacher_prob_min": 0.0,
    "teacher_prob_act3": 0.0,
    "dagger_uncertain_prob": 0.0,
    "counterfactual_data": "_disabled_",
    "replay_buffer_size": 0,
    "battle_epochs": 3,
    "battle_batch_size": 1024,
    "battle_grad_accum": 8,
    "battle_amp": True,
    "battle_amp_dtype": "bf16",
    "battle_optimizer": "muon",
    "battle_lr": 3e-4,
    "battle_muon_lr": 2e-3,
    "battle_entropy": 0.025,
    "battle_target_kl": 0.0,
    "battle_value_loss": "hl_gauss",
    "battle_value_clip": 0.0,
    "battle_boss_oversample": 1,
    "battle_explore_temp": 1.0,
    "battle_explore_top_p": 1.0,
    "hl_detach": True,
    "macro_optimizer": "muon",
    "macro_lr": 3e-4,
    "macro_muon_lr": 2e-3,
    "macro_epochs": 3,
    "macro_is_ratio": True,
    "macro_clip_ratio": 0.2,
    "macro_critic_loss": "hl_gauss",
    "macro_entropy": 0.02,
    "macro_entropy_min": 0.015,
    "macro_target_kl": 0.0,
    "macro_explore": "none",
    "macro_explore_eps": 0.0,
    "macro_explore_min": 0.0,
    "macro_temp_max": 1.0,
    "macro_temp_min": 1.0,
    "macro_replay": 0,
    "macro_hp_mode": "delta",
    "macro_reward": "telescope",
    "macro_act_clear_bonus": 0.30,
    "macro_seed_group_size": 1,
    "macro_grpo_coef": 0.0,
    "macro_aux_head_coef": 0.0,
    "macro_campfire_gauge_coef": 0.0,
    "macro_card_gauge_coef": 0.0,
    "deck_cf_coef": 0.0,
    "lr_scheduler": "none",
    "lr_cosine": False,
    "ema_decay": 0.995,
    "playout_coevolve": False,
    "adaptive_curriculum": False,
    "plateau_escape": False,
    "frontier_prob": 0.0,
    "scaffold_act3_prob": 0.0,
    "scaffold_act4_prob": 0.0,
    "scaffold_elite_prob": 0.0,
    "scaffold_keys": 0,
    "heart_curriculum_phase": "off",
    "eval_every": 4096,
    "async_eval": True,
    "snapshot_pool_every": 10,
    "double_buffer": False,
    "watchdog": True,
    "watchdog_rollback": False,
    "eval_rolling_seeds": False,
}
PRESETS = {"fast": FAST_PRESET, "epoch6": EPOCH6_PRESET, "pure_ppo": PURE_PPO_PRESET}


@dataclass
class TrainConfig:
    """Typed container capturing every training hyperparameter and curriculum switch."""

    games: int = 30000
    preflight_surfaces: str = "warn"
    batch: int = 16
    workers: int = 16
    envs_per_worker: int = 1
    policy_server: str = "off"
    policy_max_batch: int = 48
    policy_window_ms: float = 2.0
    preset: str = "fast"
    macro_lr: float = 3e-4
    battle_lr: float = 1e-4
    battle_epochs: int = 3
    battle_batch_size: int = 512
    battle_amp: bool = True
    battle_amp_dtype: str = "bf16"
    mcts_sims: int = 50
    battle_search_value: str = "rollout"
    run_value_path: str = ""
    battle_search_temp: float = 0.0
    battle_search_horizon_turns: int = 2
    battle_search_horizon_steps: int = 12
    battle_search_dets: int = 3
    dump_final_obs: bool = False
    eval_every: int = 1024
    eval_caliber_sims: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    load_macro: str = ""
    load_battle: str = ""
    resume: bool = False
    replay_buffer_size: int = 25000
    macro_temp_max: float = 1.05
    macro_temp_min: float = 0.65
    macro_temp_period: int = 5000
    lr_scheduler: str = "sgdr"
    sgdr_period: int = 7000
    sgdr_warmup: int = 250
    sgdr_decay: float = 0.65
    sgdr_min_ratio: float = 0.1
    lr_cosine: bool = True
    log_file: str = ""
    events_file: str = ""
    no_events: bool = False
    counterfactual_data: str = "data/counterfactual_expert_trajectories.pt"
    teacher_anneal: bool = True
    teacher_prob_min: float = 0.20
    teacher_prob_act3: float = 0.45
    scaffold_act4_prob: float = 0.0
    campfire_cf_data: str = ""
    campfire_cf_coef: float = 0.0
    campfire_cf_min_adv: float = 1e-6
    act3_loadout_pool: str = ""
    act4_entry_hp: str = "full"
    macro_reward: str = "telescope"
    macro_hp_mode: str = "level"
    macro_hp_coef: float = 0.08
    macro_heart_potential: float = 0.0
    macro_key_potential: float = 0.0
    macro_deck_potential: str = ""
    macro_deck_potential_refit_every: int = 0
    macro_deck_potential_l2: float = 0.3
    macro_deck_potential_pool: list[str] | None = None
    macro_deck_phi_gate: str = "off"
    macro_explore: str = "legacy"
    macro_explore_eps: float = 0.15
    aux_act3_target: str = "clear"
    scaffold_act3_prob: float = 0.0
    act3_entry_pool: str = ""
    battle_boss_oversample: int = 1
    scaffold_elite_prob: float = 0.0
    macro_explore_ucb_beta: float = 0.0
    reset_campfire_action_bias: str = ""
    deck_log: str = ""
    macro_is_ratio: bool = False
    macro_clip_ratio: float = 0.2
    macro_epochs: int = 1
    macro_replay: int = 0
    macro_replay_steps: int = 20000
    macro_replay_act4_boost: float = 8.0
    macro_replay_heart_boost: float = 25.0
    macro_campfire_gauge_coef: float = 0.005
    macro_card_gauge_coef: float = 0.005
    champion_loadout: str = "relics"
    reward_report_every: int = 1
    scaffold_keys: int = 2
    scaffold_keys_decay_steps: list[int] = field(default_factory=lambda: [6000, 13000])
    scaffold_keys_gate: float | None = None
    scaffold_key_rotate_prob: float = 0.0
    scaffold_key_mode: str = "rotate"
    scaffold_keys_min_games: int = 1500
    best_sealed_floor: float = 0.0
    best_score: float | None = None
    eval_lookahead: bool = True
    ckpt_every: int = 0
    no_export: bool = False
    double_buffer: bool = False
    staleness: int = 1
    ckpt_dir: str = ""
    eval_dynamic_search: bool = True
    eval_rolling_seeds: bool = True
    sealed_test_set: str = "data/sealed_eval_seeds_100.json"
    caliber_seeds: str = "checkpoint"
    caliber_seed_base: int = 20261001
    caliber_seed_step: int = 7
    caliber_seed_count: int = 30
    per_age_halflife: float = 0.0
    cf_priority: float = 5.0
    async_eval: bool = False
    async_eval_workers: int = 0
    replay_save_every_evals: int = 2
    policy_compile: bool = False
    playout_coevolve: bool = False
    playout_nnue: bool = False
    playout_update_every: int = 512
    playout_lr: float = 2e-3
    playout_anchor_kl: float = 0.15
    battle_explore_temp: float = 1.0
    battle_explore_top_p: float = 1.0
    battle_target_kl: float = 0.0
    battle_value_loss: str = "mse"
    battle_value_clip: float = 0.0
    leaf_value_blend: float = 0.0
    leaf_truncate_turns: int = 6
    boss_sims_mult: float = 1.0
    search_root: str = "puct"
    search_prior_tau: float = 1.0
    gumbel_noise: float = 0.0
    deck_cf_coef: float = 0.0
    deck_cf_update_every: int = 128
    adaptive_curriculum: bool = False
    macro_entropy: float = 0.03
    macro_entropy_min: float = 0.008
    macro_explore_min: float = 0.03
    macro_target_kl: float = 0.0
    macro_critic_loss: str = "mse"
    macro_act_clear_bonus: float = 0.0
    macro_replay_age_halflife: float = 0.0
    macro_replay_act3_boost: float = 0.0
    frontier_prob: float = 0.0
    frontier_capacity: int = 64
    sealed_confirm_set: str = ""
    sealed_confirm_sets: str = ""
    swa_top_k: int = 0
    plateau_escape: bool = False
    dagger_uncertain_prob: float = 0.0
    watchdog: bool = False
    watchdog_rollback: bool = False
    watchdog_margin: float = 2.5
    train_search_prior: str = "on"
    eval_search_prior: str = "off"
    macro_seed_group_size: int = 1
    macro_grpo_coef: float = 0.0
    macro_aux_head_coef: float = 0.0
    heart_curriculum_phase: str = "off"
    target_decisions_per_update: int = 0
    battle_grad_accum: int = 1
    battle_entropy: float = 0.01
    battle_optimizer: str = "adam"
    macro_optimizer: str = "adam"
    battle_muon_lr: float = 0.0
    macro_muon_lr: float = 0.0
    hl_detach: bool = False
    ema_decay: float = 0.98
    snapshot_pool_every: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "TrainConfig":
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: getattr(args, k) for k in field_names if hasattr(args, k)}
        return cls(**kwargs)


def _default_load_macro(root_dir: Path) -> str:
    if (root_dir / "checkpoints" / "coevolution" / "best_macro.pt").exists():
        return "checkpoints/coevolution/best_macro.pt"
    if (root_dir / "checkpoints" / "coevolution" / "best_macro_76.pt").exists():
        return "checkpoints/coevolution/best_macro_76.pt"
    return "checkpoints/slaynext_macro/macro_step10048_eval37.8.pt"


def _default_load_battle(root_dir: Path) -> str:
    if (root_dir / "checkpoints" / "coevolution" / "best_battle.pt").exists():
        return "checkpoints/coevolution/best_battle.pt"
    if (root_dir / "checkpoints" / "coevolution" / "best_battle_76.pt").exists():
        return "checkpoints/coevolution/best_battle_76.pt"
    return "checkpoints/slaynext_fidelity14/slaynext_best.pt"


def build_parser(root_dir: Path = ROOT) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified Co-evolution Trainer (Pure Rust Engine)")
    parser.add_argument("--games", type=int, default=30000, help="Total co-evolution games")
    parser.add_argument("--preflight-surfaces", choices=("warn", "abort", "off"), default="warn",
                        help="Action when first-batch surface census finds an unpresented macro surface.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size of games per update")
    parser.add_argument("--workers", type=int, default=16, help="Worker processes")
    parser.add_argument("--envs-per-worker", type=int, default=1,
                        help="Concurrent RustFullRunEnv games stepped & batched per worker process")
    parser.add_argument("--policy-server", choices=("off", "cpu", "cuda"), default="off",
                        help="Share one batched battle-net forward across workers (off|cpu|cuda).")
    parser.add_argument("--policy-max-batch", type=int, default=48,
                        help="Largest batch per server forward (default 48).")
    parser.add_argument("--policy-window-ms", type=float, default=2.0,
                        help="How long the policy server waits for stragglers before forwarding (ms).")
    parser.add_argument("--preset", choices=("none", "fast", "epoch6", "pure_ppo"), default="fast",
                        help="Throughput/quality preset ('fast', 'epoch6', 'pure_ppo', or 'none'). Explicit flags always win.")
    parser.add_argument("--macro-lr", type=float, default=3e-4, help="Macro learning rate")
    parser.add_argument("--battle-lr", type=float, default=1e-4, help="Battle learning rate")
    parser.add_argument("--battle-epochs", type=int, default=3, help="Mini-batch epochs per battle update")
    parser.add_argument("--battle-batch-size", type=int, default=512, help="Mini-batch size for battle training")
    parser.add_argument("--battle-amp", action="store_true", default=True,
                        help="Enable autocast for battle PPO forward/backward (fp32 losses)")
    parser.add_argument("--no-battle-amp", action="store_false", dest="battle_amp")
    parser.add_argument("--battle-amp-dtype", type=str, default="bf16", choices=["fp16", "bf16"],
                        help="Autocast dtype for battle PPO")
    parser.add_argument("--mcts-sims", type=int, default=50, help="Base MCTS simulation count per combat turn")
    parser.add_argument("--battle-search-value", type=str, default="rollout",
                        choices=["rollout", "run_value", "rollout_flat"],
                        help="Leaf value for battle search (teacher and gate evaluator)")
    parser.add_argument("--run-value-path", type=str, default="",
                        help="Fitted RunValueNet payload (required by --battle-search-value run_value)")
    parser.add_argument("--battle-search-temp", type=float, default=0.0,
                        help="Softmax temperature over search Q values when building distillation target")
    parser.add_argument("--battle-search-horizon-turns", type=int, default=2,
                        help="Playout turn depth before learned-leaf scoring")
    parser.add_argument("--battle-search-horizon-steps", type=int, default=12)
    parser.add_argument("--battle-search-dets", type=int, default=3,
                        help="Determinizations for learned-leaf search")
    parser.add_argument("--dump-final-obs", action="store_true", default=False,
                        help="Dataset collection: record post-battle final obs on last step")
    parser.add_argument("--eval-every", type=int, default=1024, help="Eval interval in games")
    parser.add_argument("--eval-caliber-sims", type=int, default=0,
                        help="Search budget used for Gate evaluation (0 follows --mcts-sims)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--load-macro", default=_default_load_macro(root_dir))
    parser.add_argument("--load-battle", default=_default_load_battle(root_dir))
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoints in ckdir")
    parser.add_argument("--replay-buffer-size", type=int, default=25000, help="Max prioritized combat PER buffer size")
    parser.add_argument("--macro-temp-max", type=float, default=1.05, help="Peak macro cyclic temperature")
    parser.add_argument("--macro-temp-min", type=float, default=0.65, help="Trough macro cyclic temperature")
    parser.add_argument("--macro-temp-period", type=int, default=5000, help="Macro cyclic temperature period in games")
    parser.add_argument("--lr-scheduler", type=str, default="sgdr", choices=["sgdr", "cosine", "none"],
                        help="LR scheduler: sgdr, cosine, or none")
    parser.add_argument("--sgdr-period", type=int, default=7000, help="Decaying SGDR restart period in updates")
    parser.add_argument("--sgdr-warmup", type=int, default=250, help="Decaying SGDR linear warmup guard steps")
    parser.add_argument("--sgdr-decay", type=float, default=0.65, help="Decaying SGDR peak LR decay per cycle")
    parser.add_argument("--sgdr-min-ratio", type=float, default=0.1, help="Decaying SGDR minimum LR ratio")
    parser.add_argument("--lr-cosine", action="store_true", default=True, help="Enable LR annealing")
    parser.add_argument("--no-lr-cosine", action="store_false", dest="lr_cosine", help="Disable LR annealing")
    parser.add_argument("--log-file", type=str, default="", help="Path to dual log file")
    parser.add_argument("--events-file", type=str, default="", help="Structured telemetry JSONL output path")
    parser.add_argument("--no-events", action="store_true", help="Disable structured events JSONL telemetry")
    parser.add_argument("--counterfactual-data", type=str, default="data/counterfactual_expert_trajectories.pt",
                        help="Path to counterfactual expert combat replay dataset")
    parser.add_argument("--teacher-anneal", action="store_true", default=True, help="Enable teacher query annealing")
    parser.add_argument("--no-teacher-anneal", action="store_false", dest="teacher_anneal", help="Disable teacher annealing")
    parser.add_argument("--teacher-prob-min", type=float, default=0.20, help="Min teacher prob for Act 1-2")
    parser.add_argument("--teacher-prob-act3", type=float, default=0.45, help="Min teacher prob floor for Act 3+")
    parser.add_argument("--scaffold-act4-prob", type=float, default=0.0, help="Fraction of rollouts jumping directly to Act 4")
    parser.add_argument("--campfire-cf-data", type=str, default="", help="Paired counterfactual campfire hinge dataset")
    parser.add_argument("--campfire-cf-coef", type=float, default=0.0, help="Weight of counterfactual campfire hinge term")
    parser.add_argument("--campfire-cf-min-adv", type=float, default=1e-6, help="Min advantage threshold for campfire CF")
    parser.add_argument("--act3-loadout-pool", type=str, default="", help="Harvested Act-3 loadouts pool path")
    parser.add_argument("--act4-entry-hp", type=str, default="full", choices=["full", "harvested"],
                        help="Act-4 reverse curriculum entry HP mode")
    parser.add_argument("--macro-reward", type=str, default="telescope", choices=list(MACRO_REWARD_MODES),
                        help="Macro objective shape (telescope or floor50)")
    parser.add_argument("--macro-hp-mode", type=str, default="level", choices=list(MACRO_HP_MODES),
                        help="Macro HP reward term mode")
    parser.add_argument("--macro-hp-coef", type=float, default=0.08, help="Coefficient of macro HP term")
    parser.add_argument("--macro-heart-potential", type=float, default=0.0, help="PBRS heart potential coefficient")
    parser.add_argument("--macro-key-potential", type=float, default=0.0, help="Additive key-possession PBRS weight")
    parser.add_argument("--macro-deck-potential", default="", help="Path to fitted deck heart potential JSON")
    parser.add_argument("--macro-deck-potential-refit-every", type=int, default=0,
                        help="In-process refit interval for deck potential (0 disables)")
    parser.add_argument("--macro-deck-potential-l2", type=float, default=0.3, help="L2 weight for deck potential refit")
    parser.add_argument("--macro-deck-potential-pool", nargs="*", default=None, help="Extra champion pool files for refit")
    parser.add_argument("--macro-deck-phi-gate", default="off", choices=["off", "auto"],
                        help="Gate deck potential on online rank AUC (off or auto hysteresis)")
    parser.add_argument("--macro-explore", default="legacy", choices=["legacy", "symmetric", "none"],
                        help="Macro exploration schedule")
    parser.add_argument("--macro-explore-eps", type=float, default=0.15, help="Epsilon for symmetric macro exploration")
    parser.add_argument("--aux-act3-target", default="clear", choices=["clear", "act4"],
                        help="Meaning of Act-3 auxiliary survival target")
    parser.add_argument("--scaffold-act3-prob", type=float, default=0.0, help="Fraction of rollouts starting at Act 3")
    parser.add_argument("--act3-entry-pool", default="", help="Loadout pool for --scaffold-act3-prob")
    parser.add_argument("--battle-boss-oversample", type=int, default=1, help="Act-boss sample replication factor")
    parser.add_argument("--scaffold-elite-prob", type=float, default=0.0, help="MAP elite node diversion fraction")
    parser.add_argument("--macro-explore-ucb-beta", type=float, default=0.0, help="Count-based UCB bonus on macro logits")
    parser.add_argument("--reset-campfire-action-bias", default="", choices=["", "all", "recall"],
                        help="Zero stale campfire action one-hot weights on load")
    parser.add_argument("--deck-log", default="", help="Append-only JSONL log of Act-3-clear decks")
    parser.add_argument("--macro-is-ratio", action="store_true", default=False,
                        help="Use clipped importance-ratio surrogate for macro actor loss")
    parser.add_argument("--macro-clip-ratio", type=float, default=0.2, help="Clip range for --macro-is-ratio")
    parser.add_argument("--macro-epochs", type=int, default=1, help="Macro PPO passes per batch (requires --macro-is-ratio)")
    parser.add_argument("--macro-replay", type=int, default=0, help="Past macro trajectories re-sampled per update")
    parser.add_argument("--macro-replay-steps", type=int, default=20000, help="Step capacity of macro replay buffer")
    parser.add_argument("--macro-replay-act4-boost", type=float, default=8.0, help="Priority boost for Act-4 runs")
    parser.add_argument("--macro-replay-heart-boost", type=float, default=25.0, help="Priority boost for Heart wins")
    parser.add_argument("--macro-campfire-gauge-coef", type=float, default=0.005, help="Campfire gauge loss weight")
    parser.add_argument("--macro-card-gauge-coef", type=float, default=0.005, help="Card draft gauge loss weight")
    parser.add_argument("--champion-loadout", type=str, default="relics", choices=["relics", "full", "none"],
                        help="Champion annealing rollout loadout fidelity")
    parser.add_argument("--reward-report-every", type=int, default=1, help="Macro reward decomposition log cadence")
    parser.add_argument("--scaffold-keys", type=int, default=2, choices=[0, 1, 2, 3],
                        help="Initial pre-granted keys for scaffolding")
    parser.add_argument("--scaffold-keys-decay-steps", type=int, nargs="*", default=[6000, 13000],
                        help="Scheduled game milestones to step down scaffold keys")
    parser.add_argument("--scaffold-keys-gate", type=float, default=None,
                        help="Act 4 reach rate threshold for early scaffold key reduction")
    parser.add_argument("--scaffold-key-rotate-prob", type=float, default=0.0,
                        help="Rotation doping fraction for pinned scaffold key modes")
    parser.add_argument("--scaffold-key-mode", default="rotate", choices=["rotate", "no-ruby", "no-emerald", "no-sapphire"],
                        help="Which key is withheld when --scaffold-keys < 3")
    parser.add_argument("--scaffold-keys-min-games", type=int, default=1500, help="Min games before early scaffold key step-down")
    parser.add_argument("--best-sealed-floor", type=float, default=0.0, help="Initial 100-seed sealed baseline floor")
    parser.add_argument("--best-score", type=float, default=None, help="Explicit Gate 1 caliber baseline floor override")
    parser.add_argument("--eval-lookahead", action="store_true", default=True, help="Enable 1-Step Lookahead in Pure eval")
    parser.add_argument("--no-eval-lookahead", action="store_false", dest="eval_lookahead", help="Disable 1-Step Lookahead in Pure eval")
    parser.add_argument("--ckpt-every", type=int, default=0, help="Save latest checkpoints every N batches")
    parser.add_argument("--no-export", action="store_true", help="Do not overwrite production mod ONNX files")
    parser.add_argument("--double-buffer", action="store_true", default=False,
                        help="Overlap GPU PPO update with next CPU rollout batch")
    parser.add_argument("--no-double-buffer", action="store_false", dest="double_buffer",
                        help="Use synchronous actor-learner batching (default)")
    parser.add_argument("--staleness", type=int, default=1, metavar="S", help="Max staleness versions with --double-buffer")
    parser.add_argument("--ckpt-dir", type=str, default="", help="Checkpoint/output directory override")
    parser.add_argument("--eval-dynamic-search", action="store_true", default=True,
                        help="Run Track-2 dynamic-seed search diagnostic on eval")
    parser.add_argument("--no-eval-dynamic-search", action="store_false", dest="eval_dynamic_search")
    parser.add_argument("--eval-rolling-seeds", action="store_true", default=True,
                        help="Use dynamic rolling unseen seeds for Track 1 eval")
    parser.add_argument("--no-eval-rolling-seeds", action="store_false", dest="eval_rolling_seeds")
    parser.add_argument("--sealed-test-set", type=str, default="data/sealed_eval_seeds_100.json",
                        help="Path to independently sealed 100-seed benchmark set")
    parser.add_argument("--caliber-seeds", type=str, default="checkpoint", choices=["checkpoint", "independent"],
                        help="Seed population used for recorded best_score caliber")
    parser.add_argument("--caliber-seed-base", type=int, default=20261001, help="Base seed for independent caliber")
    parser.add_argument("--caliber-seed-step", type=int, default=7, help="Stride for independent caliber seeds")
    parser.add_argument("--caliber-seed-count", type=int, default=30, help="Count of independent caliber seeds")
    parser.add_argument("--per-age-halflife", type=float, default=0.0,
                        help="Half-life in games for combat PER weight decay (0 disables decay)")
    parser.add_argument("--cf-priority", type=float, default=5.0,
                        help="Initial PER priority assigned to static counterfactual trajectories")
    parser.add_argument("--async-eval", action="store_true", default=False,
                        help="Run periodic eval snapshot in background without blocking training steps")
    parser.add_argument("--no-async-eval", action="store_false", dest="async_eval")
    parser.add_argument("--async-eval-workers", type=int, default=0,
                        help="Worker processes inside background async eval ProcessPoolExecutor (0=auto)")
    parser.add_argument("--replay-save-every-evals", type=int, default=2,
                        help="Persist replay_buffer.pt async every N evals (1 saves every eval)")
    parser.add_argument("--policy-compile", action="store_true", default=False,
                        help="Enable optional torch.compile on PolicyServer battle models (with eager fallback)")
    parser.add_argument("--no-policy-compile", action="store_false", dest="policy_compile")
    parser.add_argument("--playout-coevolve", action="store_true", default=False,
                        help="Distill Act 2/3 Elite & Boss MCTS policies online into Rust playout weights")
    parser.add_argument("--no-playout-coevolve", action="store_false", dest="playout_coevolve")
    parser.add_argument("--playout-nnue", action="store_true", default=False,
                        help="Enable sparse card/boss/relic Mini-NNUE residual stacked onto Rust playout MLP")
    parser.add_argument("--no-playout-nnue", action="store_false", dest="playout_nnue")
    parser.add_argument("--playout-update-every", type=int, default=512, help="Games between playout distillation refreshes")
    parser.add_argument("--playout-lr", type=float, default=2e-3, help="AdamW LR for PlayoutCoEvolver")
    parser.add_argument("--playout-anchor-kl", type=float, default=0.15, help="Anchor KL penalty for PlayoutCoEvolver")
    parser.add_argument("--battle-explore-temp", type=float, default=1.0, help="Non-teacher combat sampling temperature")
    parser.add_argument("--battle-explore-top-p", type=float, default=1.0, help="Non-teacher combat nucleus top-p")
    parser.add_argument("--battle-target-kl", type=float, default=0.0, help="Track A battle PPO KL early-stop threshold (0 disables)")
    parser.add_argument("--battle-value-loss", type=str, default="mse", choices=["mse", "hl_gauss"],
                        help="Combat value head loss (mse or HL-Gauss categorical distributional)")
    parser.add_argument("--battle-value-clip", type=float, default=0.0,
                        help="Track A PPO value clipping radius in scalar V(s) units (0 disables)")
    parser.add_argument("--leaf-value-blend", type=float, default=0.0,
                        help="Blend weight for Rust LeafValueNnue on truncated rollouts (0 disables)")
    parser.add_argument("--leaf-truncate-turns", type=int, default=6,
                        help="Turn horizon before evaluating LeafValueNnue when --leaf-value-blend > 0")
    parser.add_argument("--boss-sims-mult", type=float, default=1.0, help="MCTS budget multiplier on Act 2/3 bosses")
    parser.add_argument("--search-root", type=str, default="puct", choices=["puct", "gumbel"],
                        help="Rust MCTS root search algorithm (puct or gumbel Sequential Halving)")
    parser.add_argument("--search-prior-tau", type=float, default=1.0,
                        help="Prior temperature softening tau (p^(1/tau), >1 flattens sharp priors)")
    parser.add_argument("--gumbel-noise", type=float, default=0.0,
                        help="Gumbel exploration noise scale at root during training (0 = deterministic)")
    parser.add_argument("--deck-cf-coef", type=float, default=0.0,
                        help="Counterfactual Deck-Delta fast-sim oracle supervision weight for CARD_REWARD/SHOP (0 disables)")
    parser.add_argument("--deck-cf-update-every", type=int, default=128,
                        help="Games between fast-sim counterfactual deck delta oracle evaluations")
    parser.add_argument("--adaptive-curriculum", action="store_true", default=False,
                        help="Enable closed-loop eval-anchored curriculum and auto-alpha protection")
    parser.add_argument("--no-adaptive-curriculum", action="store_false", dest="adaptive_curriculum")
    parser.add_argument("--macro-entropy", type=float, default=0.03, help="Initial macro policy entropy coefficient")
    parser.add_argument("--macro-entropy-min", type=float, default=0.008, help="Minimum annealed macro entropy coefficient")
    parser.add_argument("--macro-explore-min", type=float, default=0.03, help="Minimum annealed macro explore epsilon")
    parser.add_argument("--macro-target-kl", type=float, default=0.0, help="Macro PPO KL early-stop threshold (0 disables)")
    parser.add_argument("--macro-critic-loss", type=str, default="mse", choices=["mse", "huber", "hl_gauss"],
                        help="MacroCritic value regression loss (mse, huber, or hl_gauss)")
    parser.add_argument("--macro-act-clear-bonus", type=float, default=0.0,
                        help="Optional terminal boss-clear milestone bonus in macro_reward_terms")
    parser.add_argument("--macro-replay-age-halflife", type=float, default=0.0,
                        help="Age decay half-life (games) for MacroReplayBuffer sampling")
    parser.add_argument("--macro-replay-act3-boost", type=float, default=0.0,
                        help="Priority boost for Act-3-reaching runs in MacroReplayBuffer")
    parser.add_argument("--frontier-prob", type=float, default=0.0,
                        help="Fraction of training games spawned from harvested FrontierStateReservoir")
    parser.add_argument("--frontier-capacity", type=int, default=64, help="Per-bucket FrontierStateReservoir capacity")
    parser.add_argument("--sealed-confirm-set", type=str, default="",
                        help="Optional secondary sealed confirmation seed JSON for 2-stage Gate 2")
    parser.add_argument("--sealed-confirm-sets", type=str, default="",
                        help="Space/comma-separated confirmation seed JSON panels (e.g. 2x100 unbiased jury)")
    parser.add_argument("--swa-top-k", type=int, default=0,
                        help="Maintain Top-K stochastic weight averaged checkpoint candidate for Gate 2 confirmation")
    parser.add_argument("--plateau-escape", action="store_true", default=False,
                        help="Enable plateau escape detector (soft LR re-warmup + entropy/frontier/Boss sims pulse)")
    parser.add_argument("--no-plateau-escape", action="store_false", dest="plateau_escape")
    parser.add_argument("--dagger-uncertain-prob", type=float, default=0.0,
                        help="High-uncertainty Act 2/3 DAgger search query prob feeding Track B distillation")
    parser.add_argument("--watchdog", action="store_true", default=False, help="Enable online drift watchdog alerts & LR cooldown")
    parser.add_argument("--no-watchdog", action="store_false", dest="watchdog")
    parser.add_argument("--watchdog-rollback", action="store_true", default=False,
                        help="Allow automatic rollback to verified anchor after consecutive eval drops")
    parser.add_argument("--no-watchdog-rollback", action="store_false", dest="watchdog_rollback")
    parser.add_argument("--watchdog-margin", type=float, default=2.5, help="Floor drop margin below anchor triggering rollback")
    parser.add_argument("--train-search-prior", type=str, default="on", choices=["off", "on"],
                        help="Search prior switch for training teacher MCTS (decoupled from eval)")
    parser.add_argument("--eval-search-prior", type=str, default="off", choices=["off", "on"],
                        help="Search prior switch for eval workers (synced cleanly via eval_mode/caliber)")
    parser.add_argument("--macro-seed-group-size", type=int, default=1,
                        help="Repeat each training seed K times for same-seed paired macro GRPO centering (1=off)")
    parser.add_argument("--macro-grpo-coef", type=float, default=0.0,
                        help="Blend weight c for same-seed paired GRPO advantage (A=(1-c)*GAE+c*GRPO, 0=off)")
    parser.add_argument("--macro-aux-head-coef", type=float, default=0.0,
                        help="Weight for training-only MacroScorer aux_survival_head (0=off)")
    parser.add_argument("--heart-curriculum-phase", type=str, default="off", choices=["off", "build", "anneal"],
                        help="Heart key curriculum mode: off (existing), build (pin keys=3+Heart CF), anneal (anneal keys)")
    parser.add_argument("--target-decisions-per-update", type=int, default=0,
                        help="If >0, collect games until at least this many battle+macro decisions accumulate before updating")
    parser.add_argument("--battle-grad-accum", type=int, default=1,
                        help="Gradient accumulation micro-steps per optimizer step in battle PPO")
    parser.add_argument("--battle-entropy", type=float, default=0.01,
                        help="Battle policy entropy bonus coefficient")
    parser.add_argument("--battle-optimizer", type=str, default="adam", choices=["adam", "muon"],
                        help="Optimizer for battle network (adam or hybrid muon)")
    parser.add_argument("--macro-optimizer", type=str, default="adam", choices=["adam", "muon"],
                        help="Optimizer for macro actor/critic (adam or hybrid muon)")
    parser.add_argument("--battle-muon-lr", type=float, default=0.0,
                        help="Muon matrix LR for battle network (0 = auto 5x battle_lr)")
    parser.add_argument("--macro-muon-lr", type=float, default=0.0,
                        help="Muon matrix LR for macro network (0 = auto 5x macro_lr)")
    parser.add_argument("--hl-detach", action="store_true", default=False,
                        help="Detach backbone features before HL-Gauss categorical value heads")
    parser.add_argument("--no-hl-detach", action="store_false", dest="hl_detach",
                        help="Allow HL-Gauss value gradients into shared backbone (default)")
    parser.add_argument("--ema-decay", type=float, default=0.98,
                        help="Exponential moving average decay for eval/export shadows")
    parser.add_argument("--snapshot-pool-every", type=int, default=0,
                        help="Archive policy snapshot to ckdir/pool every N updates (0 disables)")
    return parser


def _flag_given(argv, key: str) -> bool:
    """True when CLI argv explicitly passed --key or --no-key."""
    slug = key.replace("_", "-")
    return any(
        tok in (f"--{slug}", f"--no-{slug}") or tok.startswith(f"--{slug}=") or tok.startswith(f"--no-{slug}=")
        for tok in argv
    )


def apply_preset(parser, args, argv=None) -> dict:
    """Apply a named bundle of speed settings without overriding explicit CLI flags."""
    if argv is None:
        argv = sys.argv[1:]
    name = str(getattr(args, "preset", "none") or "none")
    preset_map = PRESETS.get(name)
    if not preset_map:
        return {}
    applied: dict = {}
    for key, value in preset_map.items():
        if not _flag_given(argv, key):
            setattr(args, key, value)
            applied[key] = value
    games = int(getattr(args, "games", 0) or 0)
    if games > 0 and int(getattr(args, "workers", 0) or 0) > games:
        capped = max(2, min(int(getattr(args, "workers", 0) or 0), games))
        setattr(args, "workers", capped)
        applied["workers"] = capped
        print(f"[PRESET] workers capped to {capped}: {games} games do not need more, and each "
              f"spawned worker imports torch and builds five nets before it runs anything.",
              flush=True)
    if games > 0 and not _flag_given(argv, "envs_per_worker"):
        cur_w = max(1, int(getattr(args, "workers", 1) or 1))
        cur_epw = max(1, int(getattr(args, "envs_per_worker", 1) or 1))
        if cur_w * cur_epw > games:
            capped_epw = max(1, games // cur_w)
            setattr(args, "envs_per_worker", capped_epw)
            applied["envs_per_worker"] = capped_epw
    if str(applied.get("policy_server") or getattr(args, "policy_server", "off")) == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                f"[PRESET][ABORT] --preset {name} asks for batched inference on CUDA and this "
                "machine reports no CUDA device. Drop --preset and configure by hand."
            )
    if applied:
        shown = ", ".join(f"{k}={v}" for k, v in applied.items())
        print(f"[PRESET] {name}: {shown}", flush=True)
        if "workers" in applied and int(applied["workers"]) >= 32:
            print(f"[PRESET] {applied['workers']} workers is ~3x the physical core count on "
                  f"purpose: they block on the inference socket instead of burning CPU.", flush=True)
    return applied


def non_default_knobs(parser, args) -> dict:
    """Return every CLI knob differing from parser defaults."""
    defaults = {}
    for _a in getattr(parser, "_actions", []):
        _d = getattr(_a, "dest", None)
        if _d in (None, "help"):
            continue
        defaults[_d] = getattr(_a, "default", None)
    out = {}
    for _k, _v in vars(args).items():
        if _k not in defaults:
            continue
        try:
            _same = (_v == defaults[_k])
        except Exception:
            _same = False
        if not _same:
            out[_k] = _v
    return out


def validate_grpo_batch_config(args) -> None:
    """Ensure batch/double-buffer settings preserve paired GRPO seed groups intact per batch."""
    raw_group = getattr(args, "macro_seed_group_size", 1)
    group_size = 1 if raw_group is None else int(raw_group)
    if group_size < 1:
        raise ValueError(f"--macro-seed-group-size must be >= 1 (got {group_size})")
    raw_batch = getattr(args, "batch", 1)
    batch = 1 if raw_batch is None else int(raw_batch)
    if batch <= 0:
        raise ValueError(f"--batch must be >= 1 (got {batch})")
    double_buffer = bool(getattr(args, "double_buffer", False))
    raw_stale = getattr(args, "staleness", 0)
    staleness = 0 if raw_stale is None else int(raw_stale)
    if double_buffer and staleness < 1:
        raise ValueError(f"--double-buffer requires --staleness >= 1 (got {staleness})")
    if group_size > 1:
        if batch % group_size != 0:
            raise ValueError(
                f"--batch ({batch}) must be divisible by --macro-seed-group-size ({group_size}) "
                "so paired GRPO seed groups do not split across batches."
            )
        if double_buffer and staleness > 1:
            raise ValueError(
                f"--double-buffer with --staleness={staleness} > 1 keeps >1 batch in flight and "
                f"can split paired GRPO seed groups (group_size={group_size}); use --staleness 1 or --no-double-buffer."
            )


def build_reward_opts(args, deck_phi_gate_on: bool = False) -> dict:
    """Build worker reward_opts dict from parsed CLI args."""
    return {
        "reward_mode": str(getattr(args, "macro_reward", "telescope")),
        "hp_mode": str(args.macro_hp_mode),
        "hp_coef": float(args.macro_hp_coef),
        "heart_potential": float(args.macro_heart_potential),
        "key_potential": float(getattr(args, "macro_key_potential", 0.0)),
        "deck_potential": None,
        "explore_mode": str(getattr(args, "macro_explore", "legacy")),
        "explore_eps": float(getattr(args, "macro_explore_eps", 0.15)),
        "explore_ucb_beta": float(getattr(args, "macro_explore_ucb_beta", 0.0)),
        "elite_prob": float(getattr(args, "scaffold_elite_prob", 0.0)),
        "battle_boss_oversample": int(getattr(args, "battle_boss_oversample", 1)),
        "battle_search_value": str(getattr(args, "battle_search_value", "rollout")),
        "run_value_path": str(getattr(args, "run_value_path", "") or ""),
        "battle_search_temp": float(getattr(args, "battle_search_temp", 0.0)),
        "battle_search_horizon_turns": int(getattr(args, "battle_search_horizon_turns", 2)),
        "battle_search_horizon_steps": int(getattr(args, "battle_search_horizon_steps", 12)),
        "battle_search_dets": int(getattr(args, "battle_search_dets", 3)),
        "dump_final_obs": bool(getattr(args, "dump_final_obs", False)),
        "act_clear_bonus": float(getattr(args, "macro_act_clear_bonus", 0.0)),
        "battle_explore_temp": float(getattr(args, "battle_explore_temp", 1.0)),
        "battle_explore_top_p": float(getattr(args, "battle_explore_top_p", 1.0)),
        "boss_sims_mult": float(getattr(args, "boss_sims_mult", 1.0)),
        "collect_playout": bool(getattr(args, "playout_coevolve", False)),
        "collect_deck_cf": float(getattr(args, "deck_cf_coef", 0.0)) > 0.0,
        "capture_frontier": float(getattr(args, "frontier_prob", 0.0)) > 0.0,
        "bottleneck_a1_clr": 0.0,
        "bottleneck_a2_clr": 0.0,
        "plateau_sims_mult_add": 0.0,
        "dagger_uncertain_prob": float(getattr(args, "dagger_uncertain_prob", 0.0)),
        "train_search_prior": (str(getattr(args, "train_search_prior", "on")) == "on"),
        "deck_phi_gate_on": bool(deck_phi_gate_on),
    }


def save_run_config(ckdir: Path, cfg: TrainConfig, extra: dict | None = None) -> Path:
    """Persist structured TrainConfig + provenance metadata to `ckdir/run_config.json`."""
    ckdir = Path(ckdir)
    ckdir.mkdir(parents=True, exist_ok=True)
    payload = cfg.to_dict()
    if extra:
        payload["_meta"] = dict(extra)
    out_path = ckdir / "run_config.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return out_path
