"""Targeted regression tests for Epoch 6 Phase 3 Macro Architecture."""
import torch
import pytest

from slay_next.models.deck_stats import ROLE_DIM, compute_deck_role_saturation
from slay_next.models.macro_scorer import MacroScorer, compute_deck_vicreg_loss
from slay_next.training.train_coevolution import (
    DESC_DIM,
    DT_CARD,
    DT_EVENT,
    DT_MAP,
    DT_REST,
    DT_SHOP,
    OBS_DIM,
    OFF_CARD,
    OFF_CARD_UPG,
    OFF_DTYPE,
    OFF_PASS,
    OFF_REST,
    OFF_SITEM,
    _blank,
    card_idx,
)


def _zero_grad_and_step_head(net: MacroScorer, obs: torch.Tensor, desc: list[float]) -> set[str]:
    net.zero_grad()
    sc = net.score(obs, [desc])
    sc.sum().backward()
    heads = [
        "head_card_pick",
        "head_purge",
        "head_upgrade",
        "head_campfire_macro",
        "head_shop_misc",
        "head_map",
        "head_event_relic",
    ]
    active = set()
    for h in heads:
        mod = getattr(net, h)
        if any(p.grad is not None and float(p.grad.abs().sum().item()) > 0.0 for p in mod.parameters()):
            active.add(h)
    return active


def test_epoch6_macro_scorer_dimensions_and_no_boss_head():
    net = MacroScorer()
    assert OBS_DIM == 491
    assert DESC_DIM == 369
    assert net.obs_dim == 491
    assert net.desc_dim == 369
    assert not hasattr(net, "boss_head")
    assert net.deck_embed_mode == "tokens"


def test_epoch6_seven_head_routing_isolation():
    net = MacroScorer()
    net.train()
    obs = torch.randn(OBS_DIM)

    d_card = _blank()
    d_card[OFF_DTYPE + DT_CARD] = 1.0
    d_card[OFF_CARD + card_idx("PommelStrike")] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_card) == {"head_card_pick"}

    d_skip = _blank()
    d_skip[OFF_DTYPE + DT_CARD] = 1.0
    d_skip[OFF_PASS] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_skip) == {"head_card_pick"}

    d_shop_card = _blank()
    d_shop_card[OFF_DTYPE + DT_SHOP] = 1.0
    d_shop_card[OFF_SITEM + 0] = 1.0
    d_shop_card[OFF_CARD + card_idx("Inflame")] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_shop_card) == {"head_card_pick"}

    d_purge = _blank()
    d_purge[OFF_DTYPE + DT_SHOP] = 1.0
    d_purge[OFF_SITEM + 3] = 1.0
    d_purge[OFF_CARD + card_idx("Strike_R")] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_purge) == {"head_purge"}

    d_upg = _blank()
    d_upg[OFF_DTYPE + DT_REST] = 1.0
    d_upg[OFF_REST + 1] = 1.0
    d_upg[OFF_CARD + card_idx("Bash")] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_upg) == {"head_upgrade"}

    d_rest = _blank()
    d_rest[OFF_DTYPE + DT_REST] = 1.0
    d_rest[OFF_REST + 0] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_rest) == {"head_campfire_macro"}

    d_shop_relic = _blank()
    d_shop_relic[OFF_DTYPE + DT_SHOP] = 1.0
    d_shop_relic[OFF_SITEM + 1] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_shop_relic) == {"head_event_relic"}

    d_shop_pot = _blank()
    d_shop_pot[OFF_DTYPE + DT_SHOP] = 1.0
    d_shop_pot[OFF_SITEM + 2] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_shop_pot) == {"head_shop_misc"}

    d_map = _blank()
    d_map[OFF_DTYPE + DT_MAP] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_map) == {"head_map"}

    d_ev = _blank()
    d_ev[OFF_DTYPE + DT_EVENT] = 1.0
    assert _zero_grad_and_step_head(net, obs, d_ev) == {"head_event_relic"}


def test_off_card_upg_changes_card_score():
    torch.manual_seed(0)
    net = MacroScorer()
    net.eval()
    obs = torch.randn(OBS_DIM)
    d_base = _blank()
    d_base[OFF_DTYPE + DT_CARD] = 1.0
    d_base[OFF_CARD + card_idx("TrueGrit")] = 1.0

    d_upg = list(d_base)
    d_upg[OFF_CARD_UPG] = 1.0

    with torch.no_grad():
        s0, s1 = net.score(obs, [d_base, d_upg]).tolist()
    assert abs(s1 - s0) > 1e-6


def test_compute_deck_role_saturation_properties():
    empty = compute_deck_role_saturation([])
    assert len(empty) == ROLE_DIM
    assert all(v == 0.0 for v in empty)

    base = compute_deck_role_saturation(["Bash", "Cleave", "ShrugItOff", "DemonForm", "Offering", "Corruption"])
    upg = compute_deck_role_saturation(["Bash+", "Cleave+", "ShrugItOff+", "DemonForm+", "Offering+", "Corruption+"])
    assert all(0.0 < v < 1.0 for v in base)
    assert all(u > b for u, b in zip(upg, base))


def test_vicreg_penalizes_collapsed_embeddings():
    collapsed = torch.ones((32, 32), dtype=torch.float32) * 0.5
    diverse = torch.eye(32, dtype=torch.float32) * (32.0 ** 0.5)
    loss_collapsed = float(compute_deck_vicreg_loss(collapsed).item())
    loss_diverse = float(compute_deck_vicreg_loss(diverse).item())
    assert loss_collapsed > 0.9
    assert loss_diverse < loss_collapsed * 0.25


def test_java_card_roles_resource_matches_python_deck_stats():
    """Verify mod/src/main/resources/card_roles.json stays 100% aligned with Python deck_stats."""
    import json
    import pathlib
    from slay_next.models.deck_stats import CARD_ROLE_DATA, ROLE_TAUS

    roles_path = pathlib.Path(__file__).resolve().parents[1] / "mod" / "src" / "main" / "resources" / "card_roles.json"
    assert roles_path.is_file()
    data = json.loads(roles_path.read_text(encoding="utf-8"))
    assert list(data["taus"]) == list(ROLE_TAUS)
    assert len(data["taus"]) == ROLE_DIM
    java_cards = data["roles"]
    assert set(java_cards.keys()) == set(CARD_ROLE_DATA.keys())
    for k, vec in CARD_ROLE_DATA.items():
        assert len(java_cards[k]) == ROLE_DIM
        assert list(java_cards[k]) == pytest.approx(list(vec), abs=1e-6)

