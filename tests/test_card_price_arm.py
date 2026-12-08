"""The learned card-price arm: the table, and the choice it makes.

Context (open-work memo section 8.1 T9, docs/STATE.md 2026-11-01): the macro
network's card channel agrees with engine pricing on 48.5% of 400 real decisions
(random 33.3%), and a ridge with ONE scalar per card reaches held-out 56.5%. So the
missing ingredient is direct supervision, not capacity. The table is the distillation
target; the arm asks whether the teacher also wins on FLOORS. These tests pin the
data file and the ranking rule, not the floor claim.
"""
import json
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "data", "card_price_table.json")


def _table():
    with open(TABLE, encoding="utf-8") as fh:
        return json.load(fh)


def test_table_is_complete_and_finite():
    payload = _table()
    price = payload["price"]
    assert len(price) == payload["meta"]["cards"] == 144
    assert all(isinstance(v, (int, float)) for v in price.values())
    assert all(v == v and abs(v) < 100 for v in price.values()), "NaN or runaway price"


def test_unseen_starters_sit_at_the_intercept():
    """Starter cards are never OFFERED, so the fit never saw them.

    They get the intercept, which is the honest prediction for "no evidence". A
    price arm that silently ranked them as good or bad would be inventing data.
    """
    price = _table()["price"]
    assert price["Strike_R"] == price["Defend_R"] == price["Bash"]
    bias = price["Strike_R"]
    assert abs(price["DemonForm"] - bias) > 3.0
    assert abs(price["Immolate"] - bias) > 2.0
    assert price["DemonForm"] > price["Immolate"] > bias


def test_price_arm_takes_the_highest_priced_card():
    from tools.eval_sim_search import cardpick_hook
    hook = cardpick_hook("price", {"DemonForm": 6.6, "Strike_R": 1.8, "Anger": 5.6})
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 2, 10],
           "card_rewards": ["Strike_R", "DemonForm", "Anger"]}
    assert hook(ctx) == 1


def test_price_arm_ignores_cards_it_cannot_price():
    """An unpriced candidate must not win by default: unknown means skip the slot."""
    from tools.eval_sim_search import cardpick_hook
    hook = cardpick_hook("price", {"Anger": 5.6})
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 2, 10],
           "card_rewards": ["Strike_R", "DemonForm", "Anger"]}
    assert hook(ctx) == 2


def test_price_arm_returns_none_when_nothing_is_priced():
    from tools.eval_sim_search import cardpick_hook
    hook = cardpick_hook("price", {"Anger": 5.6})
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 10],
           "card_rewards": ["Strike_R", "Defend_R"]}
    assert hook(ctx) is None, "declining to steer is not the same as picking skip"


def test_price_arm_leaves_other_surfaces_alone():
    from tools.eval_sim_search import cardpick_hook
    hook = cardpick_hook("price", {"Anger": 5.6})
    assert hook({"phase": "MAP", "exec_actions": [0], "card_rewards": ["Anger"]}) is None


def test_price_arm_requires_a_table():
    from tools.eval_sim_search import cardpick_hook
    with pytest.raises(SystemExit):
        cardpick_hook("price", {})


def test_old_modes_are_unchanged():
    from tools.eval_sim_search import CARD_SKIP_ACTION, cardpick_hook
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 2, CARD_SKIP_ACTION],
           "card_rewards": ["Strike_R", "DemonForm", "Anger"]}
    assert cardpick_hook("skip")(ctx) == 3
    assert cardpick_hook("pick")(ctx) == 0


def test_trainer_exposes_the_offered_cards_to_the_hook():
    """The arm is only possible because ctx carries names, not just indices."""
    src = open(os.path.join(ROOT, "slay_next", "training", "rollout_worker.py"),
               encoding="utf-8").read()
    assert '"card_rewards": list(_card_offers_now),' in src
    assert 'if ph == "CARD_REWARD":\n            try:\n                _card_offers_now' in src

def test_reorder_keeps_the_policys_skip():
    """Reorder must not turn a skip into a pick: only WHICH card is on trial."""
    from tools.eval_sim_search import CARD_SKIP_ACTION, cardpick_hook
    hook = cardpick_hook("reorder", {"DemonForm": 6.6, "Strike_R": 1.8})
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, CARD_SKIP_ACTION],
           "chosen_idx": 2, "card_rewards": ["Strike_R", "DemonForm"]}
    assert hook(ctx) is None


def test_reorder_takes_the_best_card_when_the_policy_took_one():
    from tools.eval_sim_search import cardpick_hook
    hook = cardpick_hook("reorder", {"DemonForm": 6.6, "Strike_R": 1.8, "Anger": 5.6})
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 2, 10],
           "chosen_idx": 0, "card_rewards": ["Strike_R", "DemonForm", "Anger"]}
    assert hook(ctx) == 1


def test_reorder_declines_when_it_cannot_price_the_offers():
    from tools.eval_sim_search import cardpick_hook
    hook = cardpick_hook("reorder", {"Anger": 5.6})
    ctx = {"phase": "CARD_REWARD", "exec_actions": [0, 1, 10],
           "chosen_idx": 0, "card_rewards": ["Strike_R", "Defend_R"]}
    assert hook(ctx) is None


def test_reorder_requires_a_table():
    from tools.eval_sim_search import cardpick_hook
    with pytest.raises(SystemExit):
        cardpick_hook("reorder", {})


def test_help_flag_survives_the_percent_signs():
    """argparse %-formats help strings: a bare 56.5% crashes --help entirely.

    That bug shipped once (562bc7e) and made `--help` raise TypeError, so the only
    guard that catches it is actually running the flag.
    """
    import subprocess
    import sys
    proc = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "eval_sim_search.py"),
                           "--help"], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert "reorder" in proc.stdout
