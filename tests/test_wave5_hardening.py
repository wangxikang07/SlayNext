"""Wave 5 pre-training hardening regression suite.

Covers Python RL/model bugfixes (Wave 5A), Rust simulation/sync parity fixes (Wave 5B),
and Java/tooling/gate alignment fixes (Wave 5C).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "slay_next"), str(ROOT / "scripts"), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import sts_rust_engine as E  # noqa: E402
from slay_next.engine_version import SIM_VERSION, guard  # noqa: E402
from slay_next.models.entity_transformer import EntityTransformer  # noqa: E402
from slay_next.models.macro_scorer import (  # noqa: E402
    MacroCritic,
    MacroScorer,
    SURFACE_HEAD_NAMES,
    compute_deck_vicreg_loss,
    graft_critic_state_dict,
    graft_scorer_state_dict,
)
from slay_next.training.battle_ppo import compute_battle_gae  # noqa: E402
from slay_next.training.macro_features import (  # noqa: E402
    BATTLE_ACTION_DIM,
    BATTLE_OBS_DIM,
    DESC_DIM,
    DT_CARD,
    DT_REST,
    OBS_DIM,
    OFF_CARD,
    OFF_DTYPE,
    apply_heart_potential,
)
import slay_next.training.macro_ppo as mp  # noqa: E402
import slay_next.training.rollout_worker as rw  # noqa: E402
import slay_next.training.train_coevolution as tc  # noqa: E402
from slay_next.training.watchdog import DriftWatchdog  # noqa: E402
import scripts.real_gate as real_gate  # noqa: E402
import tools.run_report as run_report  # noqa: E402
from tools.sync_parity_real import sync_args  # noqa: E402

guard("tests/test_wave5_hardening.py")


def _goto_run_phase(seed: int, act: int, target_phase: str, event_names: set[str] | None = None, room_filter: int | None = None):
    env = E.RustFullRunEnv(seed=seed)
    if act > 1:
        env.jump_to_act(act)
    for _ in range(45):
        ph = env.phase_str()
        if ph == target_phase and (event_names is None or env.get_current_event_name() in event_names):
            return env
        if ph == "MAP":
            acts = env.valid_actions()
            if not acts:
                break
            pick = next(
                (a for a in acts if room_filter is not None and env.get_map_node_room_type(a) == room_filter),
                acts[0],
            )
            env.step_macro(pick)
        elif ph == "BATTLE":
            env.step_battle(env.valid_actions()[0])
        elif ph == "CARD_REWARD":
            env.step_macro(10)
        elif ph in ("CAMPFIRE", "EVENT", "TREASURE", "SHOP"):
            va = env.valid_actions()
            if not va:
                break
            env.step_macro(va[-1])
        else:
            break
    raise AssertionError(f"Could not reach phase={target_phase} act={act} seed={seed} (last={env.phase_str()})")


# ---------------------------------------------------------------------------
# Wave 5A: Python RL & Model Hardening
# ---------------------------------------------------------------------------

def test_report_reward_mix_runs_without_nameerror(capsys):
    emitted = []
    args = SimpleNamespace(reward_report_every=1, macro_is_ratio=False)
    results = [
        {"reward_terms": {"floor": [0.4, 0.2], "hp": [0.1, -0.05], "win": [0.35, 0.0]}},
        {"reward_terms": {"floor": [0.3], "hp": [0.05], "win": [0.15]}},
    ]
    macro_res = {
        "camp_loss": torch.tensor(0.01),
        "card_gauge_loss": torch.tensor(0.02),
        "is_ratio_mean": 1.0,
        "pot_scale": 0.0,
    }
    mp._report_reward_mix(
        done=16,
        total_games=100,
        results=results,
        macro_res=macro_res,
        args=args,
        emit_event_fn=lambda name, **kw: emitted.append((name, kw)),
    )
    out = capsys.readouterr().out
    assert "[REWARD 16/100]" in out
    assert emitted and emitted[0][0] == "reward"
    assert emitted[0][1]["floor"] == pytest.approx(0.9)
    assert emitted[0][1]["hp"] == pytest.approx(0.1)
    assert emitted[0][1]["win"] == pytest.approx(0.5)


def test_graft_scorer_deployed_macro_parity_and_legacy_singlehead():
    ckpt_path = ROOT / "checkpoints" / "coevolution" / "deployed_macro.pt"
    if ckpt_path.exists():
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ck["net"]
    else:
        torch.manual_seed(77)
        src_m = MacroScorer(input_dim=860, aux_dim=4, embed_dim=32, deck_queries=1, deck_mode="tokens")
        sd = {k: v.clone() for k, v in src_m.state_dict().items() if not k.startswith("surface_res.")}
        sd["net.4.weight"] = torch.full_like(sd["net.4.weight"], 0.25)
    assert "head_card_pick.2.weight" in sd
    assert not any(k.startswith("surface_res.") for k in sd)
    assert float(sd["net.4.weight"].abs().max().item()) > 0.1

    m32 = MacroScorer(input_dim=860, aux_dim=4, embed_dim=32, deck_queries=1, deck_mode="tokens")
    m64 = MacroScorer(input_dim=860, aux_dim=4, embed_dim=64, deck_queries=4, deck_mode="tokens")
    g32 = graft_scorer_state_dict(sd, target_obs_dim=OBS_DIM, embed_dim=32, target_desc_dim=DESC_DIM, deck_mode="tokens", target_deck_queries=1)
    g64 = graft_scorer_state_dict(sd, target_obs_dim=OBS_DIM, embed_dim=64, target_desc_dim=DESC_DIM, deck_mode="tokens", target_deck_queries=4)
    for s_name in SURFACE_HEAD_NAMES:
        assert float(g64[f"surface_res.{s_name}.weight"].abs().max().item()) == 0.0
        assert float(g64[f"surface_res.{s_name}.bias"].abs().max().item()) == 0.0

    m32.load_state_dict(g32, strict=True)
    m64.load_state_dict(g64, strict=True)
    m32.eval()
    m64.eval()

    torch.manual_seed(123)
    x = torch.randn(12, OBS_DIM + DESC_DIM)
    x[:4, OBS_DIM + DT_CARD] = 1.0
    x[:4, OBS_DIM + OFF_CARD] = 1.0
    x[4:8, OBS_DIM + DT_REST] = 1.0
    x[8:, OBS_DIM] = 1.0
    with torch.no_grad():
        assert float((m64(x) - m32(x)).abs().max().item()) < 1e-5

    # True legacy single-head dict (no head_card_pick.2.weight) must preserve net.4 -> surface_res.*
    legacy_single = {k: v.clone() for k, v in g32.items() if not k.startswith("surface_res.") and not k.startswith("head_")}
    legacy_single["net.4.weight"] = torch.full((1, 128), 0.25)
    legacy_single["net.4.bias"] = torch.full((1,), -0.15)
    g_leg = graft_scorer_state_dict(legacy_single, target_obs_dim=OBS_DIM, embed_dim=64, target_desc_dim=DESC_DIM, deck_mode="tokens", target_deck_queries=4)
    assert torch.allclose(g_leg["surface_res.card_pick.weight"], legacy_single["net.4.weight"])
    assert torch.allclose(g_leg["surface_res.map.bias"], legacy_single["net.4.bias"])


def test_graft_critic_atomic_hl_head_reset_on_any_shape_mismatch():
    crit = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    sd = {k: v.clone() for k, v in crit.state_dict().items()}
    # bin_centers matches shape, but proj.0.weight is corrupted/mismatched
    sd["hl_head.bin_centers"] = torch.full_like(sd["hl_head.bin_centers"], 9.9)
    sd["hl_head.proj.2.bias"] = torch.full_like(sd["hl_head.proj.2.bias"], 7.7)
    sd["hl_head.proj.0.weight"] = torch.ones((64, 999))
    sd["hl_res_scale"] = torch.tensor(0.85)

    grafted = graft_critic_state_dict(sd, target_obs_dim=OBS_DIM, target_aux_dim=4)
    assert float(grafted["hl_res_scale"].item()) == 0.0
    assert grafted["hl_head.proj.0.weight"].shape == crit.state_dict()["hl_head.proj.0.weight"].shape
    assert float(grafted["hl_head.proj.2.bias"].abs().max().item()) == 0.0
    assert not torch.allclose(grafted["hl_head.bin_centers"], torch.full_like(crit.state_dict()["hl_head.bin_centers"], 9.9))


def test_cross_epoch_warmstart_unlocks_promotion_while_same_epoch_locks(tmp_path: Path):
    assert mp.caliber_instrument_mismatch(50, 100, explicit_best_score=False) != ""
    assert mp.caliber_instrument_mismatch(50, 100, explicit_best_score=True) == ""

    macro_net = MacroScorer(input_dim=860, aux_dim=4, embed_dim=64, deck_queries=4)
    macro_critic = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    battle_net = EntityTransformer(obs_dim=BATTLE_OBS_DIM, action_dim=BATTLE_ACTION_DIM, d_model=64, n_heads=2, n_layers=1)
    ema_m = mp.EMA(macro_net, decay=0.99)
    ema_b = mp.EMA(battle_net, decay=0.99)

    args = SimpleNamespace(
        resume=False,
        reset_campfire_action_bias="",
        mcts_sims=100,
        eval_caliber_sims=0,
        caliber_seeds="checkpoint",
        battle_search_value="rollout",
        eval_search_prior="off",
        best_score=None,
        best_sealed_floor=0.0,
        eval_every=512,
    )

    cross_m = tmp_path / "cross_macro.pt"
    same_m = tmp_path / "same_macro.pt"
    b_p = tmp_path / "battle.pt"
    torch.save({
        "net": macro_net.state_dict(),
        "critic": macro_critic.state_dict(),
        "ema": ema_m.shadow.state_dict(),
        "done": 4096,
        "best_score": 41.2,
        "best_sealed_floor": 39.5,
        "best_sealed_epoch": "epoch6-clean-arch",
        "eval_caliber_sims": 50,
        "eval_caliber_seeds": "checkpoint",
        "eval_caliber_search_value": "rollout",
        "eval_caliber_instrument": "search:50:off",
        "provenance": {"sim_version": "epoch6-clean-arch"},
    }, str(cross_m))
    torch.save({
        "net": macro_net.state_dict(),
        "critic": macro_critic.state_dict(),
        "ema": ema_m.shadow.state_dict(),
        "done": 4096,
        "best_score": 41.2,
        "best_sealed_floor": 39.5,
        "best_sealed_epoch": SIM_VERSION,
        "eval_caliber_sims": 50,
        "eval_caliber_seeds": "checkpoint",
        "eval_caliber_search_value": "rollout",
        "eval_caliber_instrument": "search:50:off",
        "provenance": {"sim_version": SIM_VERSION},
    }, str(same_m))
    torch.save({"model_state_dict": battle_net.state_dict(), "ema": ema_b.shadow.state_dict(), "provenance": {"sim_version": SIM_VERSION}}, str(b_p))

    st_cross = tc._load_macro_and_battle_checkpoints(
        str(cross_m), str(b_p), macro_net, macro_critic, ema_m, battle_net, ema_b,
        torch.device("cpu"), tmp_path, args,
    )
    assert st_cross["best_score"] == 0.0
    assert st_cross["best_sealed_floor"] == 0.0
    assert st_cross["promotion_disabled_reason"] == ""

    st_same = tc._load_macro_and_battle_checkpoints(
        str(same_m), str(b_p), macro_net, macro_critic, ema_m, battle_net, ema_b,
        torch.device("cpu"), tmp_path, args,
    )
    assert st_same["best_score"] == pytest.approx(41.2)
    assert st_same["promotion_disabled_reason"] != ""


def test_watchdog_observes_after_first_champion_and_triggers_rollback():
    wd = DriftWatchdog(enabled=True, rollback_enabled=True, rollback_margin=2.5, consecutive_drops_trigger=2, min_games_before_rollback=0, cooldown_games=0)
    sd = {"w": torch.tensor([1.0])}
    wd.set_anchor(1024, 40.0, sd, sd, sd, [0.1])
    ev1 = wd.observe_eval(2048, 36.0, sd, sd, sd, [0.2])
    ev2 = wd.observe_eval(3072, 35.5, sd, sd, sd, [0.3])
    assert ev1["action"] == "warn_drop"
    assert ev2["action"] == "rollback"
    # Verify train_coevolution loop observes watchdog on every caliber_ran, even when best_sealed_floor > 0
    src = (ROOT / "slay_next" / "training" / "train_coevolution.py").read_text(encoding="utf-8")
    assert "if eval_done and caliber_ran and watchdog.enabled and best_sealed_floor <= 0.0" not in src
    assert "watchdog.observe_eval(" in src


def test_apply_heart_potential_preserves_extra_win_terms_without_double_count():
    gamma = 0.995
    floors = [0.02, 0.02, 0.02]
    hps = [-0.005, 0.0, 0.01]
    extra = [0.20, 0.30, 0.0]
    phis = [0.05, 0.15, 0.40]
    shaped = apply_heart_potential(floors, hps, phis, phi_terminal=3.0, gamma=gamma, extra_win_terms=extra)

    legacy = [f + h + e for f, h, e in zip(floors, hps, extra)]
    disc_shaped = sum((gamma ** i) * r for i, r in enumerate(shaped))
    disc_legacy = sum((gamma ** i) * r for i, r in enumerate(legacy)) + (gamma ** len(floors)) * 3.0 - phis[0]
    assert disc_shaped == pytest.approx(disc_legacy, abs=1e-9)
    # Act-1 and Act-2 milestones retained right on their step rewards
    assert shaped[0] > 0.20
    assert shaped[1] > 0.30


def test_batch_macro_loss_vicreg_scales_linearly_with_n_dec():
    torch.manual_seed(0)
    net = MacroScorer(input_dim=860, aux_dim=4, embed_dim=64, deck_queries=4)
    crit = MacroCritic(obs_dim=OBS_DIM, aux_dim=4)
    rng = np.random.default_rng(7)
    obs_list = [rng.normal(size=OBS_DIM).astype(np.float32) for _ in range(4)]
    descs = [rng.normal(size=DESC_DIM).astype(np.float32) for _ in range(3)]
    for d in descs:
        d[DT_CARD] = 1.0
    traj4 = [
        (obs_list[i], descs, 0, 0.0, obs_list[-1], 1.0 if i == 3 else 0.0, "card", False, -1.0)
        for i in range(4)
    ]

    loss4, _, s4 = mp.batch_macro_loss(
        net, crit, [{"macro_traj": traj4, "reached_act3": False, "reached_act4": False, "heart_win": False}],
        [[0.0] * 4], [[0.0] * 4], adv_mean=0.0, adv_std=1.0,
        entropy_coef=0.0, aux_loss_coef=0.0, use_is_ratio=False,
    )
    with torch.no_grad():
        obs_t = torch.from_numpy(np.stack(obs_list))
        expected_vicreg = 0.02 * float(s4) * float(compute_deck_vicreg_loss(net.encode_deck(obs_t)).item())
    assert s4 == 4
    assert expected_vicreg > 0.0
    # Scaled by 0.02 * n_dec so dividing by total_macro_steps keeps VICReg invariant to batch size
    assert float(loss4.item()) == pytest.approx(expected_vicreg, rel=1e-4, abs=1e-5)


def test_evaluate_stage2_jury_and_swa_forwards_and_restores_critic_sd(tmp_path: Path):
    snap_m = {"w": torch.tensor([1.0])}
    snap_c = {"c": torch.tensor([10.0])}
    snap_b = {"b": torch.tensor([20.0])}
    soup_c = {"c": torch.tensor([30.0])}

    class _FakeSoupAgg:
        def push(self, *a, **kw):
            pass
        def size(self):
            return 2
        def build_soup(self):
            return {"macro_sd": {"w": torch.tensor([2.0])}, "battle_sd": snap_b, "critic_sd": soup_c, "playout_w": None, "playout_nnue_w": None, "k": 2, "scores": [42.0, 41.0]}

    swap_calls = []
    active_c = [snap_c]

    def _swap(m_sd, b_sd, c_sd=None):
        swap_calls.append((m_sd, b_sd, c_sd))
        active_c[0] = c_sd

    res = mp.evaluate_stage2_jury_and_swa(
        stage1_ok=True,
        confirm_seeds=[101, 102],
        best_confirm_floor=30.0,
        best_confirm_per_seed={},
        snap_macro_sd=snap_m,
        snap_critic_sd=snap_c,
        snap_battle_sd=snap_b,
        avg_sealed=35.0,
        current_done=2048,
        eval_caliber_sims=50,
        soup_agg=_FakeSoupAgg(),
        active_playout_w=None,
        ckdir=tmp_path,
        run_sealed_eval_fn=lambda seeds, sims: (
            {"avg_floor": 46.0, "per_seed": {101: 46, 102: 46}}
            if active_c[0] is soup_c
            else {"avg_floor": 42.0, "per_seed": {101: 42, 102: 42}}
        ),
        swap_eval_weights_fn=_swap,
    )
    assert res["gate2_passed"] is True
    assert res["selected_kind"] == "swa"
    assert res["critic_sd"] is soup_c
    assert len(swap_calls) == 2
    assert swap_calls[0][2] is soup_c
    assert swap_calls[1][2] is snap_c

    # Backward compatibility: 2-arg swap callback without c_sd kwarg still succeeds
    calls_2arg = []
    res_2arg = mp.evaluate_stage2_jury_and_swa(
        stage1_ok=True,
        confirm_seeds=[101, 102],
        best_confirm_floor=30.0,
        best_confirm_per_seed={},
        snap_macro_sd=snap_m,
        snap_critic_sd=snap_c,
        snap_battle_sd=snap_b,
        avg_sealed=35.0,
        current_done=2048,
        eval_caliber_sims=50,
        soup_agg=_FakeSoupAgg(),
        active_playout_w=None,
        ckdir=tmp_path,
        run_sealed_eval_fn=lambda seeds, sims: {"avg_floor": 45.0, "per_seed": {101: 45, 102: 45}},
        swap_eval_weights_fn=lambda m_sd, b_sd: calls_2arg.append((m_sd, b_sd)),
    )
    assert res_2arg["gate2_passed"] is True
    assert len(calls_2arg) == 2


def test_battle_deadlock_computes_baselined_gae(monkeypatch):
    calls = {"n": 0}

    class _StuckBattleEnv:
        def get_current_hp(self): return 60
        def get_current_floor(self): return 5
        def is_boss(self): return False
        def is_elite_or_boss(self): return False
        def phase_str(self): return "BATTLE"
        def get_battle_obs(self): return np.zeros(BATTLE_OBS_DIM, dtype=np.float32)
        def valid_actions(self): return [0, 75]
        def step_battle(self, aid):
            calls["n"] += 1
            return (np.zeros(BATTLE_OBS_DIM, dtype=np.float32), 0.0, False, False)

    logits = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
    probs = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
    probs[0] = 1.0
    monkeypatch.setattr(rw, "_masked_policy_probs", lambda *a, **kw: (logits, logits, probs, None, 10.0, torch.device("cpu")))

    class _ValNet:
        def parameters(self):
            yield torch.zeros(1)
        def __call__(self, obs_t):
            b = obs_t.shape[0]
            return torch.zeros((b, BATTLE_ACTION_DIM)), torch.full((b, 1), 10.0)

    battle_traj = []
    # 20 non-terminal steps triggers _run_battle_phase step-limit deadlock
    res = rw._run_battle_phase(
        _StuckBattleEnv(), _ValNet(), True, "pure", 0, 0.0, 0.0, False, 1.0,
        "rollout", None, None, 0.0, 2, 12, 3, False, battle_traj, [], {}, {},
    )
    assert len(res) == 3 and res[2] is True
    assert len(battle_traj) > 0
    for step in battle_traj:
        assert np.isfinite(step["gae_adv"])
    # Last step: term penalty (-2.0) minus pred_val baseline (10.0) == -12.0
    assert battle_traj[-1]["step_reward"] == pytest.approx(-2.0)
    assert battle_traj[-1]["gae_adv"] == pytest.approx(-12.0, abs=1e-4)

    # Also check compute_battle_gae directly with large HP loss penalty
    seq = [{"is_teacher": False, "step_reward": -max(2.0, 75.0 / 25.0), "pred_val": -1.0}]
    compute_battle_gae(seq, gamma=0.99, lam=0.95)
    assert seq[0]["gae_adv"] == pytest.approx(-2.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Wave 5B: Rust Engine & Sync Live Fidelity
# ---------------------------------------------------------------------------

def test_rust_wave5b_live_fidelity():
    # 1. Shop full 3 potions & Sozu forbid potion purchase and preserve gold
    env_shop = _goto_run_phase(2, 1, "SHOP", room_filter=3)
    _, _, shop_pots, _, _ = env_shop.get_current_shop_items()
    assert len(shop_pots) > 0
    env_shop.set_player_loadout([], 80, 80, 500)
    env_shop.set_potions(["FirePotion", "BlockPotion", "FearPotion"])
    assert 8 not in env_shop.get_valid_shop_choices() and 9 not in env_shop.get_valid_shop_choices()
    env_shop.execute_shop_action(8)
    assert env_shop.get_gold() == 500

    env_shop.set_potions([])
    env_shop.set_player_loadout(["Sozu"], 80, 80, 500)
    assert 8 not in env_shop.get_valid_shop_choices() and 9 not in env_shop.get_valid_shop_choices()
    env_shop.execute_shop_action(8)
    assert env_shop.get_gold() == 500

    # 2. Akabeko + Vigor sync does not double-count +8
    rec_ak = {
        "relics": ["Akabeko"], "floor": 1, "act": 1, "turn": 1, "energy": 3, "energy_max": 3,
        "snap": {
            "hp": 70, "max": 80, "block": 0, "powers": {"Vigor": 8},
            "potions": ["slot"] * 3, "hand": ["Strike_R"], "hand_costs": [1],
            "draw": ["Defend_R"] * 5, "discard": [], "exhaust": [],
            "monsters": [{"name": "Cultist", "hp": 50, "max": 50, "block": 0, "intent": "BUFF", "intent_dmg": 0, "intent_hits": 0, "powers": {}}],
        },
    }
    res_ak = E.sync_battle_step(*sync_args(rec_ak)[:11], 0, *sync_args(rec_ak)[11:])
    assert res_ak["monsters"][0]["hp"] == 36

    # 3. Colosseum choice 0 leaves (MAP), choice 1 enters BATTLE
    col0 = _goto_run_phase(60, 2, "EVENT", {"Colosseum"}, room_filter=4)
    col0.step_macro(0)
    assert col0.phase_str() == "MAP"
    col1 = _goto_run_phase(60, 2, "EVENT", {"Colosseum"}, room_filter=4)
    col1.step_macro(1)
    assert col1.phase_str() == "BATTLE"

    # 4. Omamori negates curses (CallingBell seed 7; 22-relic BOSS_RELIC_POOL in Epoch 9)
    def _run_boss_bell(relics):
        e = E.RustFullRunEnv(seed=7)
        e.set_master_deck(["Bludgeon+"] * 10)
        e.set_player_loadout(relics, 80, 80, 100)
        e.jump_to_boss(1, "SlimeBoss")
        for _ in range(30):
            if e.phase_str() == "BATTLE":
                e.step_battle(e.valid_actions()[0])
            elif e.phase_str() == "CARD_REWARD":
                e.step_macro(10)
            else:
                break
        assert e.phase_str() == "BOSS_RELIC" and e.get_boss_relic_choices()[0] == "CallingBell"
        e.step_macro(0)
        return e.get_master_deck()

    assert "CurseOfTheBell" not in _run_boss_bell(["Omamori"])
    assert "CurseOfTheBell" in _run_boss_bell([])

    # 5. BloodyIdol heals 5 HP on gold gain (World of Goop seed 16: +75g, -11 HP in vanilla A0)
    e_no_bi = _goto_run_phase(16, 1, "EVENT", {"World of Goop"}, room_filter=4)
    e_no_bi.set_player_loadout([], 80, 40, 0)
    e_no_bi.step_macro(0)
    assert e_no_bi.get_current_hp() == 29

    e_bi = _goto_run_phase(16, 1, "EVENT", {"World of Goop"}, room_filter=4)
    e_bi.set_player_loadout(["BloodyIdol"], 80, 40, 0)
    e_bi.step_macro(0)
    assert e_bi.get_current_hp() == 34

    # 6. Colorless costs (Chrysalis=2, Discovery+=1, Jax=0, Madness+=0) & exhausts
    b_chry = E.RustBattleEnv(["Chrysalis"] * 5, ["GiantHead"], 1.0, 42, [])
    b_chry.reset()
    b_chry.step(40)  # costs 2 -> 1 energy left -> second Chrysalis unplayable
    assert b_chry.valid_actions() == [75]

    b_disc = E.RustBattleEnv(["Discovery+"] * 4, ["GiantHead"], 1.0, 42, [])
    b_disc.reset()
    for _ in range(3):
        b_disc.step(40)
    # 3 Discovery+ plays spend 3 energy (leaving 4th Discovery+ at slot 0 unplayable),
    # while Epoch 14's implemented Discovery adds 3 zero-cost discovered cards to hand.
    va_disc = b_disc.valid_actions()
    assert 40 not in va_disc and 75 in va_disc and len(va_disc) == 4

    b_zero = E.RustBattleEnv(["Discovery+", "Discovery+", "Discovery+", "Jax", "Madness+"], ["GiantHead"], 1.0, 42, [])
    b_zero.reset()
    # Play all 1-cost cards until energy hits 0; Jax, Madness+, and 0-cost discovered cards remain playable
    for _ in range(20):
        va = [a for a in b_zero.valid_actions() if a != 75]
        if not va:
            break
        b_zero.step(va[0])
    assert b_zero.valid_actions() == [75]

    b_band = E.RustBattleEnv(["BandageUp"], ["GiantHead"], 1.0, 42, [])
    b_band.reset()
    b_band.step(40)
    b_band.step(75)
    assert 40 not in b_band.valid_actions()  # exhausted

    # Upgraded SecretTechnique+1 and Discovery+1 do not exhaust (whereas base SecretTechnique & JackOfAllTrades exhaust)
    def _sync_exhaust_check(card_name: str):
        rec = {
            "relics": [], "floor": 5, "act": 1, "turn": 1, "energy": 3, "energy_max": 3,
            "snap": {
                "hp": 70, "max": 80, "block": 0, "powers": {}, "potions": ["slot"] * 3,
                "hand": [card_name], "hand_costs": [0 if "+" in card_name or card_name == "JackOfAllTrades" else 1],
                "draw": ["Defend_R", "Strike_R"], "discard": [], "exhaust": [],
                "monsters": [{"name": "Cultist", "hp": 50, "max": 50, "block": 0, "intent": "BUFF", "intent_dmg": 0, "intent_hits": 0, "powers": {}}],
            },
        }
        return E.sync_battle_step(*sync_args(rec)[:11], 40, *sync_args(rec)[11:])

    st_upg = _sync_exhaust_check("SecretTechnique+1")
    assert st_upg["exhaust_len"] == 0 and st_upg["discard_len"] == 1
    st_base = _sync_exhaust_check("SecretTechnique")
    assert st_base["exhaust_len"] == 1 and st_base["discard_len"] == 0
    disc_upg = _sync_exhaust_check("Discovery+1")
    assert disc_upg["exhaust_len"] == 0 and disc_upg["discard_len"] == 1
    joat = _sync_exhaust_check("JackOfAllTrades")
    assert joat["exhaust_len"] == 1 and joat["discard_len"] == 0 and len(joat["hand"]) == 1

    # 7. PowerThrough at 10 cards in hand overflows second Wound to discard
    rec_pt = {
        "relics": [], "floor": 5, "act": 1, "turn": 1, "energy": 3, "energy_max": 3,
        "snap": {
            "hp": 70, "max": 80, "block": 0, "powers": {}, "potions": ["slot"] * 3,
            "hand": ["PowerThrough"] + ["Defend_R"] * 9, "hand_costs": [1] * 10,
            "draw": ["Strike_R"] * 5, "discard": [], "exhaust": [],
            "monsters": [{"name": "Cultist", "hp": 50, "max": 50, "block": 0, "intent": "BUFF", "intent_dmg": 0, "intent_hits": 0, "powers": {}}],
        },
    }
    pt_res = E.sync_battle_step(*sync_args(rec_pt)[:11], 40, *sync_args(rec_pt)[11:])
    assert len(pt_res["hand"]) == 10 and pt_res["discard_len"] == 2

    # 8. AwakenedOne rebirth clears negative Strength from Disarm+
    b_ao = E.RustBattleEnv(
        ["Disarm+", "Flex+", "LimitBreak+", "LimitBreak+", "HeavyBlade+"],
        ["AwakenedOne"], 1.0, 42,
        ["CoffeeDripper", "FusionHammer", "MutagenicStrength", "PaperFrog", "BagOfMarbles", "Necronomicon", "Vajra"],
    )
    b_ao.reset()
    b_ao.step(41)  # Flex+
    b_ao.step(42)  # LimitBreak+
    b_ao.step(42)  # LimitBreak+
    obs_dis, _, _, _ = b_ao.step(4)  # Disarm+ (-3 Strength on Phase 1)
    assert obs_dis[271] == pytest.approx(-0.15, abs=1e-5)
    b_ao.step(0)  # HeavyBlade+ kills Phase 1
    obs_p2, _, done_p2, _ = b_ao.step(75)
    assert not done_p2
    assert obs_p2[298] == pytest.approx(1.0, abs=1e-5)
    assert obs_p2[271] == pytest.approx(0.0, abs=1e-5)
    assert obs_p2[300] == pytest.approx(40.0 / 50.0, abs=1e-5)

    # 9. SpireGrowth monster ID == 46
    b_sg = E.RustBattleEnv(["Strike_R"] * 5, ["SpireGrowth"], 1.0, 42, [])
    o_sg = b_sg.reset()
    assert o_sg[256] == pytest.approx(46.0 / 64.0, abs=1e-5)


# ---------------------------------------------------------------------------
# Wave 5C: Gate CLI & Run Report Tooling
# ---------------------------------------------------------------------------

def test_gate_and_run_report_wave5c(tmp_path: Path):
    assert real_gate.resolve_search_prior({"STSAI_JVM_ARGS": "-Dstsai.search.prior=0 -Dstsai.search.prior=1", "STSAI_SEARCH_PRIOR": "0"}) == "1"
    assert real_gate.resolve_search_prior({"STSAI_JVM_ARGS": "-Xmx1G -Dstsai.search.prior=0", "STSAI_SEARCH_PRIOR": "1"}) == "0"
    assert real_gate.resolve_search_prior({"STSAI_SEARCH_PRIOR": "0"}) == "0"
    assert real_gate.resolve_search_prior({}) == "1"

    log_p = tmp_path / "run.log"
    lines = []
    for i in range(1, 5):
        done = i * 16
        lines.append(
            f"[STEP {done}/64] Standard Floor: 30.0 | Act EMA: [90.0%, 60.0%, 20.0%] | "
            f"1000 g/h | batch 10.0s = rollout 6.0s + learner 4.0s"
        )
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rep = run_report.summarize(str(log_p), prefer_events=False)
    # delta done = 16 games / 10.0s * 3600 = 5760 g/h (NOT hardcoded 64 / 10s * 3600 = 23040)
    assert rep["games_per_h_median"] == pytest.approx(5760.0, rel=1e-3)
