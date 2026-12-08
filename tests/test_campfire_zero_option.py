"""A campfire with no usable option must not truncate the run.

Reachable state: Act-4 prep campfire (floor 52) entered at FULL HP (the real game
full-heals on every act transition), holding FusionHammer (Smith disabled), with
no Girya / Peace Pipe / Shovel. Rest is masked at full HP by both ends on purpose
(the mod skips it: `AIBattleController:1967`), so the candidate list is empty.

The real game never stalls there: `RestOption` is constructed usable
unconditionally (`CampfireUI.initializeButtons`: `new RestOption(true)`) and when
nothing is usable the room is auto-completed (`CampfireUI:94-103`), so play
continues on the map. The trainer used to `break` out of the game loop instead,
which silently ended 5/90 Act-4 rollouts at floor 52.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))

import torch  # noqa: E402

from slay_next.models.entity_transformer import EntityTransformer  # noqa: E402
from slay_next.models.macro_scorer import MacroScorer  # noqa: E402
from slay_next.training.train_coevolution import DESC_DIM, OBS_DIM, play_coevolve_game  # noqa: E402


# The loadout that reproduced the stall (loadouts_v2[idx % 5 == 4][15]).
FUSION_HAMMER_LOADOUT = {
    "seed": 20263046,
    "relics": ["BurningBlood", "Vajra", "CentennialPuzzle", "Anchor", "OddlySmoothStone",
               "Ectoplasm", "ThreadAndNeedle", "Necronomicon", "PreservedInsect",
               "FusionHammer", "PenNib", "Akabeko"],
    "max_hp": 80,
    "hp": 80,
    "gold": 200,
    "deck": ["Strike_R", "Strike_R", "Strike_R", "Strike_R", "Strike_R",
             "Defend_R", "Defend_R", "Defend_R", "Defend_R", "Bash",
             "Cleave", "TwinStrike", "TwinStrike", "Anger", "PerfectedStrike",
             "Necronomicurse", "FlameBarrier", "Inflame", "IronWave", "Reaper",
             "Disarm", "FlameBarrier", "IronWave", "Carnage", "Immolate",
             "Metallicize", "SpotWeakness", "LimitBreak"],
}


def _nets():
    macro = MacroScorer(obs_dim=OBS_DIM, desc_dim=DESC_DIM, aux_dim=4)
    macro.eval()
    battle = EntityTransformer(action_dim=76)
    battle.eval()
    return macro, battle


def test_zero_option_campfire_advances_past_floor_52():
    macro, battle = _nets()
    g = play_coevolve_game(
        seed=20263046,
        macro_net=macro,
        battle_net=battle,
        train=False,
        mcts_sims=1,
        eval_mode="pure",
        jump_act4=True,
        loadout=dict(FUSION_HAMMER_LOADOUT),
    )
    # floor 52 is the prep campfire itself: getting to 53+ proves the room was
    # advanced instead of the rollout being truncated there.
    assert g["floor"] >= 53, f"run stopped at the zero-option campfire (floor {g['floor']})"
