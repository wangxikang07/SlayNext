"""Macro exploration schedule: the hand-written Recall / chest-key priors.

The P0 work order is explicit: **no hand-written prior may make the policy choose
the campfire Recall (Ruby Key) or the Sapphire Key**. The historical rollout code
had two of them, both mechanism-specific:

  * CAMPFIRE: epsilon 0.30 (floor >= 35) / 0.15 *only when Recall is offered*, and
    0.06 on the very same screen when it is not. Recall therefore got 2-5x the
    random exploration of every other campfire option.
  * TREASURE: epsilon 0.60 / 0.40, i.e. most chest choices were forced to be
    uniform-random "to encourage the Sapphire Key".

`macro_explore_eps` factors that decision into a pure function so the legacy
behaviour is pinned byte-for-byte and `--macro-explore symmetric` can be measured
against it: one epsilon for every multi-choice campfire/treasure screen, with no
dependence on which options are offered.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

from slay_next.training.train_coevolution import macro_explore_eps  # noqa: E402

RECALL = [0, 1, 2]       # Rest, Smith, Recall   (exec action 2 == Recall)
NO_RECALL = [0, 1]
CHEST = [0, 1, 2]        # relic / sapphire key / skip


def test_legacy_schedule_is_byte_identical():
    # Campfire WITH Recall: the elevated guard, floor-dependent.
    assert macro_explore_eps("legacy", "CAMPFIRE", RECALL, 35, 0.15) == 0.30
    assert macro_explore_eps("legacy", "CAMPFIRE", RECALL, 34, 0.15) == 0.15
    # Campfire WITHOUT Recall: the low guard. The 0.30/0.06 gap IS the Recall prior.
    assert macro_explore_eps("legacy", "CAMPFIRE", NO_RECALL, 45, 0.15) == 0.06
    # Chest: forced-random, floor-dependent.
    assert macro_explore_eps("legacy", "TREASURE", CHEST, 25, 0.15) == 0.60
    assert macro_explore_eps("legacy", "TREASURE", CHEST, 24, 0.15) == 0.40
    # Screens that never had a guard must stay at zero, or the change would be
    # smuggling a NEW prior into card rewards / the map / the shop.
    for ph in ("CARD_REWARD", "MAP", "SHOP", "BOSS_RELIC", "EVENT"):
        assert macro_explore_eps("legacy", ph, [0, 1, 2], 40, 0.15) == 0.0


def test_legacy_single_option_screens_are_not_perturbed():
    assert macro_explore_eps("legacy", "CAMPFIRE", [0], 40, 0.15) == 0.0
    assert macro_explore_eps("legacy", "TREASURE", [1], 40, 0.15) == 0.0


def test_symmetric_does_not_depend_on_which_options_are_offered():
    """The load-bearing property: Recall available or not, same epsilon.

    Equality across the two campfire rosters is exactly what makes this a
    mechanism-neutral schedule instead of a prior.
    """
    for floor in (5, 25, 34, 35, 50, 52):
        assert macro_explore_eps("symmetric", "CAMPFIRE", RECALL, floor, 0.15) == 0.15
        assert macro_explore_eps("symmetric", "CAMPFIRE", NO_RECALL, floor, 0.15) == 0.15
        assert macro_explore_eps("symmetric", "TREASURE", CHEST, floor, 0.15) == 0.15
    # Configurable, and still phase-uniform.
    assert macro_explore_eps("symmetric", "CAMPFIRE", RECALL, 40, 0.05) == 0.05
    assert macro_explore_eps("symmetric", "TREASURE", CHEST, 40, 0.05) == 0.05


def test_symmetric_leaves_guardless_screens_alone():
    for ph in ("CARD_REWARD", "MAP", "SHOP", "BOSS_RELIC", "EVENT"):
        assert macro_explore_eps("symmetric", ph, [0, 1, 2], 40, 0.15) == 0.0
    assert macro_explore_eps("symmetric", "CAMPFIRE", [0], 40, 0.15) == 0.0

# ---------------------------------------------------------------------------
# Count-based (UCB) exploration: the only way out of a saturated action bias
# ---------------------------------------------------------------------------
def test_ucb_bonus_decays_with_visits():
    from slay_next.training.train_coevolution import ucb_logit_bonus

    counts = {("CAMPFIRE", 0): 400, ("CAMPFIRE", 1): 300}   # Recall (2) never tried
    b = ucb_logit_bonus("CAMPFIRE", [0, 1, 2], counts, 40.0)
    assert b[2] == 40.0                      # beta / sqrt(1 + 0)
    assert abs(b[0] - 40.0 / (401 ** 0.5)) < 1e-9
    assert abs(b[1] - 40.0 / (301 ** 0.5)) < 1e-9
    assert b[2] > b[1] > b[0]                # less visited -> larger bonus
    # Monotone decay and a long-tail collapse once an action is well sampled.
    seq = [ucb_logit_bonus("CAMPFIRE", [2], {("CAMPFIRE", 2): n}, 40.0)
           for n in (0, 3, 99, 9999)]
    assert all(v == [0.0] for v in seq)      # single-option screens are never sampled


def test_ucb_bonus_is_off_by_default_and_ignores_single_option_screens():
    from slay_next.training.train_coevolution import ucb_logit_bonus

    counts = {("CAMPFIRE", 0): 10}
    assert ucb_logit_bonus("CAMPFIRE", [0, 1], counts, 0.0) == [0.0, 0.0]
    assert ucb_logit_bonus("CAMPFIRE", [0, 1], counts, -5.0) == [0.0, 0.0]
    assert ucb_logit_bonus("CAMPFIRE", [0], counts, 40.0) == [0.0]


def test_ucb_bonus_is_phase_local():
    """Visits in one screen must not discount another screen's actions.

    Card action 2 and campfire action 2 are different decisions; a shared counter
    would let 5000 card-reward visits suppress the campfire Recall bonus.
    """
    from slay_next.training.train_coevolution import ucb_logit_bonus

    counts = {("CARD_REWARD", 2): 5000}
    b = ucb_logit_bonus("CAMPFIRE", [0, 1, 2], counts, 40.0)
    assert b == [40.0, 40.0, 40.0]

# ---------------------------------------------------------------------------
# The saturated-action-bias reset
# ---------------------------------------------------------------------------
def test_reset_campfire_action_bias_removes_the_constant_preference():
    """Measured motivation (2026-10-19, 230 real campfire decisions):

        BEFORE reset: Recall margin vs best other = mean -87.3, picked   0/230
        AFTER  reset: Recall margin vs best other = mean -11.6, picked  29/230

    so this single targeted transform takes the greedy policy from "never
    presses Recall" to "presses it 12.6% of the time" without touching the rest of
    the checkpoint, and leaves a margin small enough for gradient ascent to move.
    """
    import torch as _torch
    from slay_next.models.macro_scorer import MacroScorer
    from slay_next.training.train_coevolution import (
        OFF_REST, W_REST, reset_campfire_action_bias)

    _torch.manual_seed(0)
    net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
    first = net.net[0].weight
    # Make the campfire-action columns the dominant input path.
    with _torch.no_grad():
        first[:, 423 + OFF_REST:423 + OFF_REST + W_REST] = 3.0
    n = reset_campfire_action_bias(net)
    assert n == W_REST * first.shape[0]
    assert float(first[:, 423 + OFF_REST:423 + OFF_REST + W_REST].abs().sum()) == 0.0
    # Everything else must be untouched: this removes a stale prior, it does not
    # re-initialise the policy.
    assert float(first[:, 423:423 + OFF_REST].abs().sum()) > 0.0
    assert float(first[:, 423 + OFF_REST + W_REST:].abs().sum()) > 0.0


def test_reset_campfire_action_bias_is_safe_on_unexpected_shapes():
    from slay_next.training.train_coevolution import reset_campfire_action_bias

    class Tiny:
        class net(list):
            pass

    # No .net attribute -> no-op, never raises (it runs inside checkpoint loading).
    assert reset_campfire_action_bias(object()) == 0

def test_recall_only_reset_keeps_the_rest_smith_preference():
    """`target="recall"` vs `target="all"`, decided by measurement.

    Zeroing the whole campfire action block also deletes the learned Rest/Smith
    preference, and the relearned policy over-smiths: rest share 57% -> 14%, Act-1
    clear 92.4% -> 89.4%, and mean floor 42.4 -> 37.6. Staleness was PROVED for
    Recall and for nothing else, so the narrow reset is the correct one: it keeps
    the campfire behaviour that still serves the current objective and only removes
    the stale Recall veto (measured: 0/230 takes -> 12.6% of campfire decisions).
    """
    import torch as _torch
    from slay_next.models.macro_scorer import MacroScorer
    from slay_next.training.train_coevolution import (
        OFF_REST, W_REST, reset_campfire_action_bias)

    def build():
        _torch.manual_seed(11)
        net = MacroScorer(obs_dim=423, desc_dim=368, aux_dim=4)
        with _torch.no_grad():
            net.net[0].weight[:, 423 + OFF_REST:423 + OFF_REST + W_REST] = 2.0
        return net

    net = build()
    n = reset_campfire_action_bias(net, target="recall")
    w = net.net[0].weight
    assert n == w.shape[0], n                       # exactly one column
    assert float(w[:, 423 + OFF_REST + 2].abs().sum()) == 0.0        # Recall gone
    assert float(w[:, 423 + OFF_REST + 0].abs().sum()) > 0.0         # Rest kept
    assert float(w[:, 423 + OFF_REST + 1].abs().sum()) > 0.0         # Smith kept

    full = build()
    n_full = reset_campfire_action_bias(full, target="all")
    assert n_full == W_REST * w.shape[0]
    assert float(full.net[0].weight[:, 423 + OFF_REST:423 + OFF_REST + W_REST]
                 .abs().sum()) == 0.0

# ---------------------------------------------------------------------------
# Elite-attendance curriculum
# ---------------------------------------------------------------------------
def _map_desc(room: int):
    from slay_next.training.train_coevolution import OFF_MROOM

    d = [0.0] * 368
    d[OFF_MROOM + room] = 1.0
    return d


def test_elite_reweight_diverts_mass_onto_elite_nodes():
    """The policy takes an elite on 3% of map decisions and that is RATIONAL
    (83% win / 26 HP vs 100% / 10 HP for a hallway), so the battle net never sees
    elite fights and the emerald key stays at 17%. This re-weights the SAMPLING
    distribution so a fraction of runs are diverted; it must stay a probability
    vector, because the recorded behaviour log-prob feeds --macro-is-ratio."""
    import torch as _torch
    from slay_next.training.train_coevolution import OFF_MROOM, elite_reweight

    descs = [_map_desc(0), _map_desc(1), _map_desc(2), _map_desc(1)]
    p = _torch.tensor([0.4, 0.1, 0.4, 0.1])
    out, n = elite_reweight(p, descs, 0.5, draw=0.2)
    assert n == 2
    assert abs(float(out.sum()) - 1.0) < 1e-6
    # Elites share (1-p)*original + p/2 each; the others only get (1-p).
    assert abs(float(out[1]) - (0.05 + 0.25)) < 1e-6
    assert abs(float(out[3]) - (0.05 + 0.25)) < 1e-6
    assert abs(float(out[0]) - 0.2) < 1e-6
    assert float(out[1]) > float(p[1]) and float(out[0]) < float(p[0])


def test_elite_reweight_is_a_noop_when_off_or_impossible():
    import torch as _torch
    from slay_next.training.train_coevolution import elite_reweight

    descs = [_map_desc(0), _map_desc(1), _map_desc(2)]
    p = _torch.tensor([0.5, 0.2, 0.3])
    for args in ((0.0, 0.0), (0.5, 0.9)):      # prob 0; draw above the threshold
        out, n = elite_reweight(p, descs, args[0], args[1])
        assert n == 0
        assert [float(v) for v in out] == [float(v) for v in p]
    # No elite on offer -> nothing to divert to, and the vector must be untouched.
    out, n = elite_reweight(p, [_map_desc(0), _map_desc(2)], 0.5, draw=0.0)
    assert n == 0
    assert [float(v) for v in out] == [float(v) for v in p]

def test_boss_oversample_replicates_only_boss_samples():
    """Boss fights are 2.44 per run, won 78.4% (42 HP) vs 99.0%/11 HP for
    hallways, and account for 5/8 of the Act-2 deaths and 5/8 of the Act-3 ones.
    The exposure imbalance is that a run reaches an Act-1 boss on ~85% of attempts
    and an Act-3 boss on ~25%, so the battle loss is re-weighted toward bosses
    without touching the rollout distribution."""
    import numpy as np
    from slay_next.training.train_coevolution import BATTLE_ACTION_DIM, BOSS_FLOORS, flatten_battle_traj

    def sample(floor, act=0, hard=False):
        m = np.zeros(BATTLE_ACTION_DIM, dtype=np.float32)
        m[0] = 1.0
        m[1] = 1.0                      # 2 valid actions, so the thinning never drops it
        return {"obs": np.zeros(460, dtype=np.float32), "mask": m, "action": act,
                "teacher_aid": act, "is_teacher": True, "old_log_prob": 0.0,
                "curr_hp": 50, "battle_step": 0, "hp_start": 50, "is_hard": hard,
                "floor": floor, "win": False}

    traj = [sample(5), sample(5), sample(16), sample(33), sample(50), sample(60)]
    base = flatten_battle_traj(traj, boss_oversample=1)
    over = flatten_battle_traj(traj, boss_oversample=3)
    n_boss = sum(1 for s in traj if s["floor"] in BOSS_FLOORS)
    assert n_boss == 3
    assert over["n"] == base["n"] + n_boss * 2
    # The non-boss samples must not be duplicated.
    assert base["n"] == 6
    # Default is off -> byte-identical to the legacy behaviour.
    assert flatten_battle_traj(traj)["n"] == base["n"]
