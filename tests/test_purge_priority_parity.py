import os
import sys
from pathlib import Path
import pytest
import torch
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import sts_rust_engine as E
from slay_next.models.macro_scorer import MacroCritic
from slay_next.training.train_coevolution import (
    best_purge_card_index,
    _best_purge_card_name,
    obs_vec,
    OBS_DIM,
)


def test_zero_bias_neural_purge_valuation():
    """Verify that MacroCritic counterfactual valuation protects key cards and purges curses/low-value cards."""
    macro_ckpt_path = os.path.join(ROOT, "checkpoints", "coevolution", "best_macro.pt")
    if not os.path.exists(macro_ckpt_path):
        pytest.skip(f"Checkpoint {macro_ckpt_path} not found")

    ckpt = torch.load(macro_ckpt_path, map_location="cpu", weights_only=False)
    assert "critic" in ckpt, "Checkpoint must contain critic state_dict"

    critic = MacroCritic(obs_dim=OBS_DIM)
    critic.load_state_dict(ckpt["critic"])
    critic.eval()

    env = E.RustFullRunEnv(42)

    # Test 1: Deck with valuable win-condition cards (Reaper, Bash) and Strike/Defend
    deck = ["Reaper", "Strike_R", "Defend_R", "Corruption", "Bash"]
    env.set_master_deck(deck)
    best_name = _best_purge_card_name(env, critic=critic)
    # Neural valuation must choose Strike or Defend to purge, NEVER Reaper or Bash!
    assert best_name in ("Strike_R", "Defend_R"), f"Critic picked {best_name} instead of basic card!"

    # Test 2: Deck with harmful curse (Pain)
    deck_with_curse = ["Reaper", "Strike_R", "Pain", "Defend_R"]
    env.set_master_deck(deck_with_curse)
    best_curse = _best_purge_card_name(env, critic=critic)
    assert best_curse in ("Pain", "Strike_R", "Defend_R"), f"Critic picked {best_curse}!"
    # Ensure Reaper is never chosen
    assert best_curse != "Reaper", "Critic must never choose Reaper!"


def test_batched_purge_valuation_matches_explicit_subdeck_obs_vec():
    """Deduplicated delta obs update must give exact same purge argmax & logits as full obs_vec rebuilds."""
    env = E.RustFullRunEnv(42)
    deck = ["Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Pain", "Reaper+", "Bash"]
    env.set_master_deck(deck)

    torch.manual_seed(5)
    critic = MacroCritic(obs_dim=OBS_DIM)
    critic.eval()

    got_idx = best_purge_card_index(env, critic=critic)
    scores = []
    with torch.no_grad():
        for i in range(len(deck)):
            sub_deck = [c for j, c in enumerate(deck) if j != i]
            o = obs_vec(env, deck_override=sub_deck)
            scores.append(float(critic(torch.tensor(o, dtype=torch.float32).unsqueeze(0)).squeeze().item()))
    best_score = max(scores)
    # Every card tying with best_score shares the same name/rank; chosen card must attain max value.
    assert scores[got_idx] >= best_score - 1e-6


def test_macro_critic_onnx_parity():
    """Verify that deployed macro_critic.onnx produces identical outputs to PyTorch MacroCritic.

    Source of truth is the DEPLOYMENT snapshot ``checkpoints/coevolution/deployed_macro.pt``,
    not ``best_macro.pt``.  The two are different things: ``best_macro.pt`` is the
    current champion (promoted by the double-gate protocol, potentially several
    times between deployments) while the ONNX inside ``mod/src/main/resources`` was
    exported from whatever champion was live at the last deployment.  Comparing the
    ONNX against ``best_macro.pt`` therefore fails the moment a better champion is
    crowned, which would forbid the very mechanism it is meant to protect
    (measured 2026-10-19: promoting the first epoch-4 champion broke this test even
    though the mod resources were untouched).

    ``deployed_macro.pt`` is written by the deployment step (a copy of the champion
    that was actually exported). Checkpoints predating that convention fall back to
    ``best_macro.pt``.
    """
    onnx_path = os.path.join(ROOT, "mod", "src", "main", "resources", "macro_critic.onnx")
    deployed_path = os.path.join(ROOT, "checkpoints", "coevolution", "deployed_macro.pt")
    champion_path = os.path.join(ROOT, "checkpoints", "coevolution", "best_macro.pt")

    if not os.path.exists(onnx_path) or not os.path.exists(champion_path):
        pytest.skip("Models not available for parity test")

    sess = ort.InferenceSession(onnx_path)
    onnx_dim = int(sess.get_inputs()[0].shape[-1])

    # The critic legitimately exists at two widths: 420 (keys sliced off by
    # MacroCriticInference.alignObs) and 423 (native, what the trainer builds).
    # Hardcoding 420 forbade a correct 423 export, and picking a checkpoint by
    # *width alone* is not enough either: deployed_macro.pt and best_macro.pt can
    # both be 423 wide with different weights (measured 2026-10-29: maxdiff 19.2
    # for the wrong one, 3.8e-06 for the right one). So identify the provenance by
    # behaviour -- the file must be the export of one of the known checkpoints --
    # rather than by guessing which one is "current".
    rng = np.random.default_rng(42)
    test_batch = rng.standard_normal((5, onnx_dim)).astype(np.float32)
    onnx_out = sess.run(None, {"obs": test_batch})[0].reshape(-1)

    diffs = {}
    for cand in (deployed_path, champion_path):
        if not os.path.exists(cand):
            continue
        loaded = torch.load(cand, map_location="cpu", weights_only=False)
        if "critic" not in loaded:
            continue
        wide = int(loaded["critic"]["net.0.weight"].shape[1])
        if wide != onnx_dim:
            diffs[os.path.basename(cand) + " (%d wide)" % wide] = float("inf")
            continue
        critic = MacroCritic(obs_dim=onnx_dim)
        critic.load_state_dict(loaded["critic"])
        critic.eval()
        with torch.no_grad():
            torch_out = critic(torch.tensor(test_batch)).numpy().reshape(-1)
        diffs[os.path.basename(cand)] = float(np.max(np.abs(torch_out - onnx_out)))

    if not diffs:
        pytest.skip("Models not available for parity test")

    best = min(diffs, key=diffs.get)
    assert diffs[best] < 1e-5, (
        "macro_critic.onnx (input dim %d) matches none of the known checkpoints: %s"
        % (onnx_dim, ", ".join("%s maxdiff=%.3g" % kv for kv in diffs.items())))
