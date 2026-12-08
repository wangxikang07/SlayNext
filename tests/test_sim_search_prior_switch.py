"""STSAI_SEARCH_PRIOR mirrors -Dstsai.search.prior: it must drop the prior, not rename it."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from slay_next.training.train_coevolution import battle_search_decision


class FakeEnv:
    def __init__(self):
        self.prior = "not called"

    def get_battle_mcts(self, n_sims, prior=None):
        self.prior = prior
        return 0, [1.0] + [0.0] * 75


def test_prior_is_forwarded_by_default(monkeypatch):
    monkeypatch.delenv("STSAI_SEARCH_PRIOR", raising=False)
    env = FakeEnv()
    p = [0.5] * 76
    battle_search_decision(env, None, 80, p)
    assert env.prior == p


def test_zero_drops_the_prior_the_way_the_mod_property_does(monkeypatch):
    monkeypatch.setenv("STSAI_SEARCH_PRIOR", "0")
    env = FakeEnv()
    battle_search_decision(env, None, 80, [0.5] * 76)
    assert env.prior is None, "the sim A/B arm still forwards a prior, so it is not an A/B"


def test_eval_tool_defaults_to_the_device_arm():
    """The eval script must default to prior-off, because the device does. Measured
    2026-10-29 on the deployed weights: prior-on 43.87, prior-off 35.73 (same 30 seeds);
    the device reads 35.18 over 50 runs, i.e. prior-off."""
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "tools", "eval_sim_search.py"), encoding="utf-8").read()
    assert 'parser.add_argument("--search-prior", default="off"' in src
    assert 'os.environ["STSAI_SEARCH_PRIOR"] = "1" if args.search_prior == "on" else "0"' in src

def test_any_other_value_keeps_the_prior(monkeypatch):
    monkeypatch.setenv("STSAI_SEARCH_PRIOR", "1")
    env = FakeEnv()
    p = [0.2] * 76
    battle_search_decision(env, None, 40, p)
    assert env.prior == p