"""Phase 4 regression tests for Epoch 6 492-dim combat observation space."""
import pytest
import torch

from slay_next.engine_version import guard
from slay_next.models.entity_transformer import EntityTransformer, graft_battle_obs_weights

guard()
import sts_rust_engine as E  # noqa: E402


def _sync_base(powers=None, monsters=None, monster_powers=None, hand=None, draw=None, discard=None, exhaust=None, relics=None):
    return (
        (60, 80, 0, 3, 3, list(powers or [])),
        [None, None, None],
        list(relics or []),
        [(c, None) for c in (hand if hand is not None else ["Strike_R"])],
        [(c, None) for c in (draw if draw is not None else ["Defend_R"])],
        [(c, None) for c in (discard if discard is not None else [])],
        [(c, None) for c in (exhaust if exhaust is not None else [])],
        list(monsters or [("Cultist", 48, 48, 0, True, "ATTACK", 6, 1, 0, 0)]),
        list(monster_powers or [[]]),
        1,
        12345,
        0,
        5,
        1,
        False,
        0.5,
    )


def test_exhaust_excluded_from_active_stats_and_piles_separated():
    args_no_ex = _sync_base(
        hand=["Strike_R"],
        draw=["Defend_R", "Bash"],
        discard=["Cleave"],
        exhaust=[],
    )
    args_with_ex = _sync_base(
        hand=["Strike_R"],
        draw=["Defend_R", "Bash"],
        discard=["Cleave"],
        exhaust=["Slimed", "Wound", "Corruption"],
    )
    o0 = E.sync_battle_encode(*args_no_ex)
    o1 = E.sync_battle_encode(*args_with_ex)
    assert len(o1) == 492
    # obs[64..96] active cycle stats must NOT be polluted by exhausted cards!
    assert o0[64:96] == pytest.approx(o1[64:96], abs=1e-6)
    # Separated exhaust pile features at obs[469..472] must reflect 3 exhausted cards cleanly
    assert o1[469] == pytest.approx(3.0 / 20.0, abs=1e-5)
    assert o1[470] == pytest.approx(1.0 / 15.0, abs=1e-5)  # 1 Power exhausted
    assert o1[471] == pytest.approx(2.0 / 10.0, abs=1e-5)  # 2 Status exhausted
    # Separated draw/discard/hand sizes
    assert o1[460] == pytest.approx(2.0 / 40.0, abs=1e-5)
    assert o1[465] == pytest.approx(1.0 / 40.0, abs=1e-5)
    assert o1[472] == pytest.approx(1.0 / 10.0, abs=1e-5)
    assert o1[475] == pytest.approx(4.0 / 40.0, abs=1e-5)


def test_player_combat_counters_populated():
    args = _sync_base(
        powers=[
            ("Artifact", 2),
            ("Buffer", 1),
            ("Thorns", 3),
            ("Metallicize", 4),
            ("Plated Armor", 5),
            ("Entangled", 1),
            ("CardsPlayedThisTurn", 6),
            ("Flame Barrier", 4),
            ("Juggernaut", 5),
            ("Combust", 2),
            ("Brutality", 1),
            ("Evolve", 2),
            ("Fire Breathing", 6),
            ("Double Tap", 1),
            ("Rage", 5),
            ("No Draw", 1),
        ],
        relics=['{"id":"Pen Nib","counter":7}', '{"id":"Incense Burner","counter":4}'],
    )
    o = E.sync_battle_encode(*args)
    assert o[26] == pytest.approx(2.0 / 5.0)
    assert o[27] == pytest.approx(1.0 / 3.0)
    assert o[28] == pytest.approx(3.0 / 10.0)
    assert o[29] == pytest.approx(4.0 / 10.0)
    assert o[30] == pytest.approx(5.0 / 10.0)
    assert o[31] == pytest.approx(1.0)
    assert o[476] == pytest.approx(6.0 / 12.0)
    assert o[477] == pytest.approx(7.0 / 9.0)
    assert o[478] == pytest.approx(4.0 / 5.0)
    assert o[479] == pytest.approx(4.0 / 10.0)
    assert o[480] == pytest.approx(5.0 / 10.0)
    assert o[481] == pytest.approx(2.0 / 5.0)
    assert o[482] == pytest.approx(1.0 / 3.0)
    assert o[483] == pytest.approx(2.0 / 3.0)
    assert o[484] == pytest.approx(6.0 / 10.0)
    assert o[485] == pytest.approx(1.0 / 3.0)
    assert o[486] == pytest.approx(5.0 / 10.0)
    assert o[487] == pytest.approx(1.0)


def test_monster_buffs_continuous_and_no_stale_name_fallbacks():
    import math
    args = _sync_base(
        monsters=[
            ("Byrd", 28, 28, 0, True, "ATTACK", 1, 5, 0, 0),
            ("LouseNormal", 12, 12, 0, True, "ATTACK", 6, 1, 0, 0),
            ("Nemesis", 190, 190, 0, True, "ATTACK", 45, 1, 0, 0),
            ("AwakenedOne", 300, 300, 0, True, "ATTACK", 20, 1, 0, 0),
        ],
        monster_powers=[
            [("Strength", -4)],   # Grounded Byrd: NO Flight power!
            [],                    # Triggered Louse: NO Curl Up power!
            [("Strength", 6)],     # Vulnerable-turn Nemesis: NO Intangible!
            [],                    # Awakened One Phase 2: NO Curiosity!
        ],
    )
    o = E.sync_battle_encode(*args)
    # Monster 0 (Byrd): flight at 256+2+5=263 must be 0.0; strength at 271 must be -4/20=-0.2
    assert o[263] == pytest.approx(0.0)
    assert o[271] == pytest.approx(-4.0 / 20.0)
    # Monster 1 (Louse): curl_up at 306+2+6=314 must be 0.0
    assert o[314] == pytest.approx(0.0)
    # Monster 2 (Nemesis): intangible at 356+2+11=369 must be 0.0; strength 6/20=0.3
    assert o[369] == pytest.approx(0.0)
    assert o[371] == pytest.approx(6.0 / 20.0)
    # Monster 3 (AwakenedOne): curiosity at 406+2+1=409 must be 0.0
    assert o[409] == pytest.approx(0.0)
    # Absolute HP slots at 488..492
    assert o[488] == pytest.approx(math.log1p(28) / 7.0, abs=1e-5)
    assert o[489] == pytest.approx(math.log1p(12) / 7.0, abs=1e-5)
    assert o[490] == pytest.approx(math.log1p(190) / 7.0, abs=1e-5)
    assert o[491] == pytest.approx(math.log1p(300) / 7.0, abs=1e-5)


def test_entity_transformer_492_live_features_and_zero_drift_graft():
    torch.manual_seed(0)
    net460 = EntityTransformer(obs_dim=460, action_dim=76).eval()
    sd492 = graft_battle_obs_weights(net460.state_dict(), target_obs_dim=492)
    net492 = EntityTransformer(obs_dim=492, action_dim=76).eval()
    net492.load_state_dict(sd492, strict=True)

    obs_base = torch.zeros(2, 492)
    obs_base[:, :460] = torch.rand(2, 460)
    with torch.inference_mode():
        l0, v0 = net460(obs_base[:, :460])
        l1, v1 = net492(obs_base)
    assert (l0 - l1).abs().max().item() < 1e-5
    assert (v0 - v1).abs().max().item() < 1e-5

    # Perturbing new Epoch 6 dims (460..492) on a freshly initialized 492-dim net moves outputs
    fresh = EntityTransformer(obs_dim=492, action_dim=76).eval()
    obs_pert = obs_base.clone()
    obs_pert[:, 460:492] += 0.5
    with torch.inference_mode():
        la, va = fresh(obs_base)
        lb, vb = fresh(obs_pert)
    assert (la - lb).abs().max().item() > 1e-5 or (va - vb).abs().max().item() > 1e-5
