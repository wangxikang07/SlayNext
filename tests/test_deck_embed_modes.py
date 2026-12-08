"""Deck encoder variants must be interchangeable in both directions.

The encoder is the variable an experiment changes, so a run must be able to start
from a checkpoint built with a different encoder and still strict-load: everything
except the encoder is kept, the encoder itself starts fresh.
"""
import os
import sys
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "slay_next") not in sys.path:
    sys.path.insert(0, str(ROOT / "slay_next"))

torch = pytest.importorskip("torch")

from models.macro_scorer import (  # noqa: E402
    DECK_EMBED_MODES,
    DeckSetEncoder,
    MacroScorer,
    build_deck_embed,
    deck_embed_mode,
    graft_legacy_weights,
    graft_scorer_state_dict,
)


def test_modes_are_known_and_unknown_values_fall_back(monkeypatch):
    assert "tokens" in DECK_EMBED_MODES
    monkeypatch.delenv("STS_DECK_EMBED", raising=False)
    assert deck_embed_mode() == "linear"
    monkeypatch.setenv("STS_DECK_EMBED", "tokens")
    assert deck_embed_mode() == "tokens"
    monkeypatch.setenv("STS_DECK_EMBED", "nonsense")
    assert deck_embed_mode() == "linear"


def test_the_token_encoder_maps_220_counts_to_32_finite_dims():
    enc = DeckSetEncoder(32)
    x = torch.zeros(3, 220)
    x[0, 0] = 4.0
    x[0, 5] = 1.0
    x[1, 7] = 2.0
    # Row 2 is an empty deck: the mask must not produce NaN.
    out = enc(x)
    assert out.shape == (3, 32)
    assert torch.isfinite(out).all()
    assert not torch.allclose(out[0], out[1])


def test_counts_change_the_embedding():
    enc = DeckSetEncoder(32)
    a = torch.zeros(1, 220)
    b = torch.zeros(1, 220)
    a[0, 3] = 1.0
    b[0, 3] = 4.0
    assert not torch.allclose(enc(a), enc(b))


def test_which_slot_is_occupied_changes_the_embedding():
    enc = DeckSetEncoder(32)
    a = torch.zeros(1, 220)
    b = torch.zeros(1, 220)
    a[0, 0] = 2.0
    b[0, 130] = 2.0
    assert not torch.allclose(enc(a), enc(b))


def test_a_token_run_can_warm_start_from_a_linear_checkpoint():
    linear = build_deck_embed(32, mode="linear").state_dict()
    sd = {"deck_embed." + k: v for k, v in linear.items()}
    sd["backbone.0.weight"] = torch.ones(4, 4)
    grafted = graft_scorer_state_dict(dict(sd), embed_dim=32, deck_mode="tokens")
    # The linear row is gone, the token parts are present, and unrelated weights survive.
    assert "deck_embed.weight" not in grafted
    assert "deck_embed.slot" in grafted
    assert "deck_embed.out.weight" in grafted
    assert torch.equal(grafted["backbone.0.weight"], torch.ones(4, 4))
    net = DeckSetEncoder(32)
    net.load_state_dict({k[len("deck_embed."):]: v for k, v in grafted.items()
                         if k.startswith("deck_embed.")}, strict=True)


def test_a_linear_run_can_warm_start_from_a_token_checkpoint():
    tokens = build_deck_embed(32, mode="tokens").state_dict()
    sd = {"deck_embed." + k: v for k, v in tokens.items()}
    grafted = graft_scorer_state_dict(dict(sd), embed_dim=32, deck_mode="linear")
    assert "deck_embed.weight" in grafted
    assert not [k for k in grafted if k.startswith("deck_embed.") and k != "deck_embed.weight"]


def test_graft_legacy_weights_preserves_epoch6_tokens_encoder():
    model = MacroScorer(input_dim=860, aux_dim=4, deck_mode="tokens")
    ckpt = {"net": model.state_dict(), "ema": model.state_dict()}
    grafted = graft_legacy_weights(ckpt, target_obs_dim=491)
    assert "deck_embed.slot" in grafted["ema"]
    assert torch.equal(grafted["ema"]["deck_embed.slot"], ckpt["ema"]["deck_embed.slot"])
    assert torch.equal(grafted["ema"]["deck_embed.out.weight"], ckpt["ema"]["deck_embed.out.weight"])
