"""Wave 4 verification suite: neural representations, rollout/eval coverage, and gate/eval tooling."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "slay_next"), str(ROOT / "scripts"), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from slay_next.engine_version import guard  # noqa: E402
from slay_next.models.entity_transformer import EntityTransformer  # noqa: E402
from slay_next.models.macro_scorer import MacroScorer, graft_scorer_state_dict  # noqa: E402
from slay_next.training.macro_features import (  # noqa: E402
    DT_SHOP,
    OFF_CARD,
    OFF_DTYPE,
    OFF_SITEM,
    OFF_SPRICE,
    SAPPHIRE_KEY_RELIC_SLOT,
)
from slay_next.training.rollout_worker import macro_explore_eps, play_coevolve_game  # noqa: E402
import scripts.real_gate as real_gate  # noqa: E402
import scripts.golden_gate as golden_gate  # noqa: E402
import scripts.parallel_real_run as parallel_real_run  # noqa: E402
import tools.compare_evals as compare_evals  # noqa: E402
import tools.compare_gate_batches as compare_gate_batches  # noqa: E402
import tools.eval_sim_search as eval_sim_search  # noqa: E402

guard("tests/test_wave4_repr_and_gates.py")


# ---------------------------------------------------------------------------
# 4A. EntityTransformer single-buff stack residual + legacy load + ONNX export
# ---------------------------------------------------------------------------

def test_entity_transformer_buff_mag_residual_zero_init_and_stack_separation(tmp_path: Path):
    torch.manual_seed(42)
    model = EntityTransformer(obs_dim=492, action_dim=76, d_model=64, n_heads=4, n_layers=2, d_ff=128)
    model.eval()

    # Zero-init residual guarantees exact t=0 parity with legacy/Epoch-6 weights lacking buff_mag_mlp
    legacy_sd = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("buff_mag_mlp.")}
    reloaded = EntityTransformer(obs_dim=492, action_dim=76, d_model=64, n_heads=4, n_layers=2, d_ff=128)
    reloaded.load_state_dict(legacy_sd, strict=True)
    reloaded.eval()

    def _obs_with_stack(val: float) -> torch.Tensor:
        x = torch.zeros(1, 492, dtype=torch.float32)
        x[0, 96 + 7] = 1.0          # valid hand card slot 0
        x[0, 256 + 1] = 1.0         # monster 0 alive
        x[0, 256 + 2 + 12] = val    # single active buff at different stack levels
        x[0, 488] = 0.5
        return x

    o_low = _obs_with_stack(1.0 / 12.0)
    o_high = _obs_with_stack(11.0 / 12.0)
    with torch.no_grad():
        # Verify buff_mag_mlp emits exact zeros at t=0 (zero-drift reload of legacy weights)
        assert float(reloaded.buff_mag_mlp(o_low[:, 258:298]).abs().max().item()) == 0.0
        l_base_low, v_base_low = reloaded(o_low)
        l_base_high, v_base_high = reloaded(o_high)
        # Before training buff_mag_mlp, buff_norm collapses single-buff magnitude (up to LayerNorm eps)
        base_diff_l = float((l_base_high - l_base_low).abs().max().item())
        base_diff_v = float((v_base_high - v_base_low).abs().max().item())
        assert base_diff_l < 1e-3 and base_diff_v < 1e-3

        # Once buff_mag_mlp moves off zero (non-constant across channels so monster_norm doesn't zero-mean it),
        # single-buff stack counts strongly separate outputs
        torch.manual_seed(0)
        torch.nn.init.normal_(reloaded.buff_mag_mlp[-1].weight, std=0.5)
        l_low, v_low = reloaded(o_low)
        l_high, v_high = reloaded(o_high)
        assert float((l_high - l_low).abs().max().item()) > max(1e-2, 10.0 * base_diff_l)
        assert float((v_high - v_low).abs().max().item()) > max(5e-4, 5.0 * base_diff_v)

        # Production ONNX export (opset 14 + fastpath=False) numeric parity < 1e-4
        ort = pytest.importorskip("onnxruntime")
        from slay_next.export.export_onnx import export_onnx

        onnx_path = tmp_path / "battle_wave4.onnx"
        export_onnx(reloaded, [str(onnx_path)])
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        test_np = torch.cat([o_low, o_high], dim=0).numpy()
        with torch.no_grad():
            pt_l, pt_v = reloaded(torch.from_numpy(test_np))
        ort_l, ort_v = sess.run(None, {"obs": test_np})
        assert float(np.abs(pt_l.numpy() - ort_l).max()) < 1e-4
        assert float(np.abs(pt_v.numpy() - ort_v).max()) < 1e-4


# ---------------------------------------------------------------------------
# 4A. MacroScorer Sapphire key + Shop potion isolation + Paid shop relic + ONNX
# ---------------------------------------------------------------------------

def test_macro_scorer_sapphire_key_shop_potion_isolation_and_onnx(tmp_path: Path):
    scorer = MacroScorer(obs_dim=491, desc_dim=369, embed_dim=64, deck_mode="tokens", deck_queries=4)
    assert scorer.relic_cand_embed.weight.shape == (64, 179)
    assert scorer.potion_cand_embed.weight.shape == (64, 29)
    assert float(scorer.relic_cand_embed.weight[:, 178].abs().max().item()) == 0.0
    assert float(scorer.potion_cand_embed.weight.abs().max().item()) == 0.0

    # Zero-drift graft from 178-column relic_cand_embed (without potion_cand_embed)
    legacy_sd = {k: v.clone() for k, v in scorer.state_dict().items() if k != "potion_cand_embed.weight"}
    legacy_sd["relic_cand_embed.weight"] = legacy_sd["relic_cand_embed.weight"][:, :178].clone()
    grafted = graft_scorer_state_dict(legacy_sd, target_obs_dim=491, embed_dim=64, target_desc_dim=369, deck_mode="tokens", target_deck_queries=4)
    assert grafted["relic_cand_embed.weight"].shape == (64, 179)
    assert float(grafted["relic_cand_embed.weight"][:, 178].abs().max().item()) == 0.0
    assert grafted["potion_cand_embed.weight"].shape == (64, 29)
    scorer.load_state_dict(grafted, strict=True)

    scorer.train()
    obs = torch.zeros(1, 491, dtype=torch.float32)
    obs[0, 14 + 3] = 0.25

    # 1. Shop potion (slot 5 overlaps relic vocab range 0..28): zero leak to relic_cand_embed / relic_synergy_mlp
    d_pot = torch.zeros(1, 369, dtype=torch.float32)
    d_pot[0, OFF_DTYPE + DT_SHOP] = 1.0
    d_pot[0, OFF_SITEM + 2] = 1.0
    d_pot[0, OFF_CARD + 5] = 1.0
    d_pot[0, OFF_SPRICE] = 0.1
    x_pot = torch.cat([obs, d_pot], dim=-1)
    with torch.no_grad():
        scorer.potion_cand_embed.weight.normal_(std=0.05)
    scorer.zero_grad()
    scorer(x_pot).backward()
    assert scorer.potion_cand_embed.weight.grad is not None
    assert float(scorer.potion_cand_embed.weight.grad.abs().sum().item()) > 1e-6
    assert scorer.relic_cand_embed.weight.grad is None or float(scorer.relic_cand_embed.weight.grad.abs().sum().item()) == 0.0
    assert scorer.relic_synergy_mlp[0].weight.grad is None or float(scorer.relic_synergy_mlp[0].weight.grad.abs().sum().item()) == 0.0

    # 2. Paid shop relic (has_price > 0) activates relic_synergy_mlp & relic_cand_embed
    d_paid_relic = torch.zeros(1, 369, dtype=torch.float32)
    d_paid_relic[0, OFF_DTYPE + DT_SHOP] = 1.0
    d_paid_relic[0, OFF_SITEM + 1] = 1.0
    d_paid_relic[0, OFF_CARD + 10] = 1.0
    d_paid_relic[0, OFF_SPRICE] = 0.25
    x_paid_relic = torch.cat([obs, d_paid_relic], dim=-1)
    scorer.zero_grad()
    scorer(x_paid_relic).backward()
    assert scorer.relic_cand_embed.weight.grad is not None and float(scorer.relic_cand_embed.weight.grad.abs().sum().item()) > 1e-6
    assert scorer.relic_synergy_mlp[0].weight.grad is not None and float(scorer.relic_synergy_mlp[0].weight.grad.abs().sum().item()) > 1e-6

    # 3. Sapphire key column desc[183] produces nonzero gradient on col 178 & alters score when trained
    d_key = torch.zeros(1, 369, dtype=torch.float32)
    d_key[0, OFF_DTYPE + DT_SHOP] = 1.0
    d_key[0, OFF_SITEM + 1] = 1.0
    d_key[0, OFF_CARD + SAPPHIRE_KEY_RELIC_SLOT] = 1.0  # index 5 + 178 = 183
    with torch.no_grad():
        scorer.relic_cand_embed.weight[:, 178].normal_(std=0.1)
    scorer.zero_grad()
    scorer(torch.cat([obs, d_key], dim=-1)).backward()
    assert float(scorer.relic_cand_embed.weight.grad[:, 178].abs().sum().item()) > 1e-6

    # 4. forward() == score_decisions_grouped() and opset-11 ONNX export matches < 1e-4
    scorer.eval()
    descs = torch.cat([d_pot, d_paid_relic, d_key], dim=0)
    x_all = torch.cat([obs.expand(3, -1), descs], dim=-1)
    with torch.no_grad():
        s_fwd = scorer(x_all).squeeze(-1)
        s_grp = scorer.score_decisions_grouped(obs, descs, torch.zeros(3, dtype=torch.long))
        assert float((s_fwd - s_grp).abs().max().item()) < 1e-5

        ort = pytest.importorskip("onnxruntime")
        onnx_path = tmp_path / "macro_wave4.onnx"
        torch.onnx.export(
            scorer, torch.randn(1, 860), str(onnx_path),
            input_names=["input"], output_names=["score"],
            dynamic_axes={"input": {0: "batch_size"}, "score": {0: "batch_size"}},
            opset_version=11,
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(None, {"input": x_all.numpy()})[0].reshape(-1)
        assert float(np.abs(s_fwd.numpy() - ort_out).max()) < 1e-4


# ---------------------------------------------------------------------------
# 4A. Rollout coverage: explore floor 0.02, frontier macro steps, shop purge card_pos
# ---------------------------------------------------------------------------

def test_rollout_explore_floor_frontier_and_shop_purge_forwarding(monkeypatch):
    for ph in ("BOSS_RELIC", "CARD_REWARD", "SHOP", "EVENT"):
        assert macro_explore_eps("legacy", ph, [0, 1, 2], 20, 0.15, rare_floor=0.02) == 0.02
        assert macro_explore_eps("symmetric", ph, [0, 1, 2], 20, 0.15, rare_floor=0.02) == 0.02
        assert macro_explore_eps("legacy", ph, [0], 20, 0.15, rare_floor=0.02) == 0.0
    # Default rare_floor=0.0 preserves legacy contract
    assert macro_explore_eps("legacy", "BOSS_RELIC", [0, 1, 2], 20, 0.15) == 0.0

    # Dummy env to test Frontier Act-2/3 macro_traj recording + shop purge card_pos forwarding
    class DummyEnv:
        def __init__(self, seed=1, shaping_coef=0.02):
            self.step_calls = []
            self._turn = 0
            self._phase = "SHOP"

        def set_master_deck(self, deck): pass
        def set_keys(self, r, e, s): pass
        def set_player_loadout(self, relics, max_hp, hp, gold): pass
        def set_potions(self, pots): pass
        def jump_to_act(self, act): pass
        def jump_to_boss(self, act, bname=None): pass
        def get_player_loadout(self): return ([], 80, 70, 200)
        def phase_str(self): return self._phase
        def get_current_floor(self): return 22
        def get_current_hp(self): return 70
        def get_player_max_hp(self): return 80
        def get_gold(self): return 200
        def get_act(self): return 2
        def get_act_boss_name(self): return "Champ"
        def get_master_deck(self): return ["Strike_R", "Defend_R", "Bash"]
        def get_player_relics(self): return ["BurningBlood"]
        def has_keys(self): return (False, False, False)
        def get_macro_obs(self): return [0.0] * 491
        def valid_actions(self): return [7, 99] if self._phase == "SHOP" else []
        def get_valid_shop_choices(self): return [7, 99]
        def get_current_shop_items(self): return ([], [], [], 75, False)
        def is_heart_win(self): return False

        def step_macro(self, action, card_pos=None):
            self.step_calls.append((action, card_pos))
            self._phase = "VICTORY"

    seen_envs = []
    def fake_rust_env(**kwargs):
        e = DummyEnv(**kwargs)
        seen_envs.append(e)
        return e

    monkeypatch.setattr("slay_next.training.rollout_worker.E.RustFullRunEnv", fake_rust_env)
    monkeypatch.setattr("slay_next.training.rollout_worker.obs_vec", lambda env: [0.0] * 491)
    monkeypatch.setattr(
        "slay_next.training.rollout_worker.build_choices",
        lambda env, bnet=None, critic=None: ("shop", [[0.0] * 369, [0.0] * 369], [7, 99]),
    )
    monkeypatch.setattr(
        "slay_next.training.rollout_worker.best_purge_card_index",
        lambda env, battle_net=None, critic=None: 2,
    )

    class ConstMacroScorer(torch.nn.Module):
        def score(self, obs, descs):
            return torch.tensor([100.0, -100.0], dtype=torch.float32)

    battle_dummy = EntityTransformer(obs_dim=492, action_dim=76, d_model=32, n_heads=4, n_layers=1, d_ff=64)
    res = play_coevolve_game(
        seed=7,
        macro_net=ConstMacroScorer(),
        battle_net=battle_dummy,
        train=True,
        mcts_sims=0,
        loadout={"entry_kind": "frontier_act2", "act": 2, "deck": ["Strike_R", "Defend_R", "Bash"]},
    )
    assert res["is_frontier"] is True
    assert len(res["macro_traj"]) == 1, "Frontier runs with initial_deck must still record macro steps"
    assert seen_envs[0].step_calls == [(7, 2)], "Shop purge must forward critic card_pos=2 to env.step_macro"


# ---------------------------------------------------------------------------
# 4B. Gate & Comparison Tooling Hardening
# ---------------------------------------------------------------------------

def test_real_gate_and_parallel_defaults_and_buildinfo(tmp_path: Path, monkeypatch):
    jar_path = tmp_path / "mod.jar"
    with zipfile.ZipFile(jar_path, "w") as zf:
        zf.writestr(
            "buildinfo.properties",
            "build.tag=ep7-test\n"
            "build.timestamp=2026-11-22 10:00:00\n"
            "onnx.sha256=" + ("1" * 64) + "\n"
            "macro_onnx.sha256=" + ("2" * 64) + "\n"
            "macro_critic.sha256=" + ("3" * 64) + "\n"
            "playout_weights.sha256=" + ("4" * 64) + "\n"
            "sim.version=epoch7-fidelity-clean\n"
            "ckpt.sim_version=epoch6-clean-arch\n",
        )
    monkeypatch.setattr(real_gate, "DEPLOYED_JAR", str(jar_path))
    info = real_gate.read_jar_buildinfo()
    assert info["macro_critic_sha"] == "3" * 16
    assert info["playout_weights_sha"] == "4" * 16
    assert info["ckpt_sim_version"] == "epoch6-clean-arch"

    monkeypatch.delenv("STSAI_SEARCH_MODE", raising=False)
    monkeypatch.delenv("STSAI_SEARCH_PRIOR", raising=False)
    entry = real_gate.make_entry("tag-a", "search", {
        "n": 10, "avg_floor": 40.0, "boss_reach": 1.0, "killers": {},
    })
    assert entry["search_mode"] == "all"
    assert entry["search_prior"] == "1"
    assert entry["search_root"] == "puct"
    assert entry["search_prior_tau"] == "1.6"

    # Invalid mode returns non-zero (2), never None/0
    assert real_gate.main(["5", "1", "bad-tag", "bogus"]) == 2
    assert "all" in Path(parallel_real_run.__file__).read_text(encoding="utf-8")


def test_compare_gate_batches_and_compare_evals_provenance(tmp_path: Path):
    entry = {
        "date": "2026-11-22 10:00",
        "tag": "ep7-run",
        "mode": "search",
        "avg_floor": 56.0,
        "sim_version": "epoch7-fidelity-clean",
        "onnx_sha": "aa",
        "macro_onnx_sha": "bb",
        "macro_critic_sha": "cc",
        "playout_weights_sha": "dd",
        "search_prior": "1",
        "search_root": "gumbel",
        "search_prior_tau": "1.6",
        "seed_runs": {
            "101": {"floor": 56, "victory": True, "act_score": 4, "killed_by": "Victory"},
            "102": {"floor": 51, "victory": True, "act_score": 3, "killed_by": "Victory"},
        },
    }
    dump = compare_gate_batches.entry_to_dump(entry, "hist[0]")
    assert dump["rows"]["101"]["heart_win"] is True
    assert dump["rows"]["102"]["heart_win"] is False
    assert dump["macro_critic_sha"] == "cc"
    assert dump["search_root"] == "gumbel"

    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    base = {
        "rows": [{"seed": 1, "floor": 40, "heart_win": False, "hp": 10}],
        "mean_floor": 40.0, "n": 1, "mode": "search", "battle_search_value": "rollout",
        "sim_version": "epoch7-fidelity-clean", "macro_sha": "m1", "battle_sha": "b1",
        "search_prior": True, "search_root": "puct", "search_prior_tau": 1.6,
        "playout_weights_len": 1601, "playout_nnue_len": 0, "force_map": "none",
    }
    other = dict(base, search_root="gumbel", search_prior_tau=1.0, playout_weights_len=4225, force_map="random")
    a.write_text(json.dumps(base), encoding="utf-8")
    b.write_text(json.dumps(other), encoding="utf-8")
    notes = compare_evals.provenance_warnings(compare_evals.load_dump(str(a)), compare_evals.load_dump(str(b)))
    joined = "\n".join(notes)
    assert "search root differs" in joined
    assert "prior tau differs" in joined
    assert "playout weights len differs" in joined
    assert "force_map differs" in joined


def test_golden_gate_key_calibers_and_sim_version_reject(tmp_path: Path, monkeypatch):
    seeds = [100 + i for i in range(40)]
    seeds_p = tmp_path / "seeds.json"
    seeds_p.write_text(json.dumps({"schema": "gate-seeds/1", "master": 1, "n": 40, "seeds": [str(s) for s in seeds]}), encoding="utf-8")
    ckpt_p = tmp_path / "ckpt.pt"
    ckpt_p.write_bytes(b"weights")
    golden_p = tmp_path / "golden.json"

    k_def = golden_gate.compute_key(seeds_p, ckpt_p)
    k_n20 = golden_gate.compute_key(seeds_p, ckpt_p, n_seeds=20)
    k_gumbel = golden_gate.compute_key(seeds_p, ckpt_p, search_root="gumbel")
    k_tau1 = golden_gate.compute_key(seeds_p, ckpt_p, search_prior_tau=1.0)
    k_sims50 = golden_gate.compute_key(seeds_p, ckpt_p, sims=50)
    assert len({k_def, k_n20, k_gumbel, k_tau1, k_sims50}) == 5

    def _dump(sim_ver):
        return {
            "rows": [{"seed": s, "floor": 40} for s in seeds],
            "mean_floor": 40.0, "se": 0.5, "sim_version": sim_ver,
            "macro_sha": "m", "battle_sha": "b",
        }

    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _dump("epoch6-clean-arch"))
    assert golden_gate.main(["record", "--seeds-file", str(seeds_p), "--checkpoint", str(ckpt_p), "--golden-file", str(golden_p)]) == 0

    monkeypatch.setattr(golden_gate, "run_eval_subprocess", lambda **kw: _dump("epoch7-fidelity-clean"))
    assert golden_gate.main(["check", "--seeds-file", str(seeds_p), "--checkpoint", str(ckpt_p), "--golden-file", str(golden_p)]) == 1


def test_eval_sim_search_tau_default_and_dynamic_macro_inference():
    src = Path(eval_sim_search.__file__).read_text(encoding="utf-8")
    assert 'default=1.6' in src
    assert 'embed_dim=ck_embed_dim' in src
    assert 'deck_queries=ck_deck_queries' in src
