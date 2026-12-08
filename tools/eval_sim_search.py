import json
import os
import sys
import time
import argparse

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import numpy as np
import torch
from collections import Counter
import concurrent.futures

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard

# Measurement hook (2026-11-01): an A/B arm built into scratch/engine_*/ is only
# used when its directory wins the import race. The worker processes are
# SPAWNED, so each one re-imports this module and redoes the ROOT inserts above
# -- which silently shadowed the staged engine. Every "staged arm" until now
# therefore measured the ROOT pyd; STS_ENGINE_DIR makes the choice explicit and
# survives the spawn.
_ENGINE_OVERRIDE = os.environ.get("STS_ENGINE_DIR", "")
if _ENGINE_OVERRIDE and os.path.isdir(_ENGINE_OVERRIDE):
    sys.path.insert(0, _ENGINE_OVERRIDE)

import sts_rust_engine as E
if _ENGINE_OVERRIDE:
    print(f"[ENGINE] {E.__file__}", flush=True)
from slay_next.models.macro_scorer import MacroScorer, MacroCritic, graft_legacy_weights
from slay_next.models.entity_transformer import EntityTransformer, graft_battle_obs_weights
from slay_next.training.train_coevolution import play_coevolve_game

def campfire_hook(mode):
    """Counterfactual steering on the campfire surface ONLY.

    Measurement arm, never a deployment choice (docs/plans/2026-10-31-upgrade-economy.md
    section 3 step 1). The upgrade probe prices one smith at +6..13pp of boss-room win
    rate near the current operating point (5.4 upgrades of 24.8 cards, knee at 8-12),
    so the question is whether spending heals on upgrades raises FLOORS. Forcing the
    choice on the same weights and seeds answers that without training anything.

    Returns None on every other surface, so map/card/shop/chest decisions stay exactly
    the policy's own.
    """
    want = {"smith": 1, "rest": 0}.get(mode)
    if want is None:
        return None

    def hook(ctx):
        if ctx.get("phase") != "CAMPFIRE":
            return None
        acts = list(ctx.get("exec_actions") or [])
        try:
            return acts.index(want)
        except ValueError:
            return None

    return hook


# CARD_REWARD candidate ids (train_coevolution.build_choices): 0..n-1 pick that
# card, 10 skips the reward entirely.
CARD_SKIP_ACTION = 10


def load_card_price_table(path=None):
    """data/card_price_table.json -> {card name: learned price}.

    The table is a distillation of engine pricing over 400 real decisions
    (tools/emit_card_price_table.py, in-sample R2 0.51, held-out top-1 56.5%
    against the policy's 48.5%). The arm below asks whether the teacher also wins
    on FLOORS; prices are never a deployment rule on their own.
    """
    path = path or os.path.join(ROOT, "data", "card_price_table.json")
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return {str(k): float(v) for k, v in (payload.get("price") or {}).items()}
    except Exception as exc:
        print(f"[SIM-EVAL][WARN] card price table unreadable ({path}): {exc}")
        return {}


def cardpick_hook(mode, price_table=None):
    """Counterfactual steering on the CARD_REWARD surface ONLY.

    Measurement arm, never a deployment choice. The trainer picks a card 73% of the
    time, so a run leaves Act 1 with 23-26 cards; the upgrade probe says a 22-card
    stock deck wins 0.8% of Act-2 Slavers unupgraded, so deck QUALITY dominates deck
    quantity here. Skipping every reward is the cheap extreme of that hypothesis:
    a thin deck draws its good cards more often, at the cost of never adding any.

    Returns None on every other surface, so campfire/map/shop stay the policy's own.
    """
    if mode not in ("skip", "pick", "price", "reorder"):
        return None
    if mode in ("price", "reorder") and not price_table:
        raise SystemExit("--force-cardpick price needs a readable data/card_price_table.json")
    want = CARD_SKIP_ACTION if mode == "skip" else 0

    def hook(ctx):
        if ctx.get("phase") != "CARD_REWARD":
            return None
        acts = list(ctx.get("exec_actions") or [])
        if mode == "price":
            cards = list(ctx.get("card_rewards") or [])
            best_i, best_v = None, None
            for i, name in enumerate(cards):
                if i not in acts:
                    continue
                v = price_table.get(name)
                if v is None:
                    continue
                if best_v is None or v > best_v:
                    best_i, best_v = i, v
            # Declining to steer (rather than picking skip) keeps the arm honest:
            # it never invents a choice the engine did not price.
            return best_i
        if mode == "reorder":
            # Hold the policy's take/skip DECISION fixed and re-rank only WHICH card
            # it takes. The price arm above confounds the two questions: it takes a
            # card at almost every reward (deck 29.6 vs the policy's 25.5), so it
            # measures ranking AND deck bloat at once. Measured on 600 seeds: price
            # 35.90 vs policy 40.24, while always taking the FIRST card costs 28.88
            # -> bloat is expensive and the price table recovers ~7 floors of it.
            # This arm keeps deck size fixed, so the ranking alone is on trial.
            idx = ctx.get("chosen_idx")
            if idx is None or not (0 <= int(idx) < len(acts)):
                return None
            if acts[int(idx)] == CARD_SKIP_ACTION:
                return None  # the policy declined the reward; keep declining
            best_i, best_v = None, None
            for i, name in enumerate(list(ctx.get("card_rewards") or [])):
                if i not in acts:
                    continue
                v = price_table.get(name)
                if v is None:
                    continue
                if best_v is None or v > best_v:
                    best_i, best_v = i, v
            return best_i
        try:
            return acts.index(want)
        except ValueError:
            return None

    return hook


# Boss relics that charge a permanent fee for the rest of the run. Sozu shuts the
# potion belt (2.7% of decisions use one, so the fee is small but real); Ectoplasm
# stops gold income, which starves every later shop. Training picks one of these in
# ~27% of Act-1 chests, and nothing has ever measured whether that is judgement or
# just a sparse descriptor. This arm answers that by refusing them.
BOSS_RELIC_TAX = ("Sozu", "Ectoplasm")


def bossrelic_hook(mode, stats=None):
    """Counterfactual steering on the BOSS_RELIC surface ONLY.

    `no-tax` takes the first offered relic that is not in BOSS_RELIC_TAX; if every
    offer charges a fee it declines to steer (the policy picks, so the arm never
    invents a choice the game did not offer). Measurement arm, never a deployment
    choice -- and it reports how often it actually changed the pick, because an arm
    that agrees with the policy 95% of the time measures almost nothing.
    """
    if mode != "no-tax":
        return None

    def hook(ctx):
        if ctx.get("phase") != "BOSS_RELIC":
            return None
        offers = [str(x) for x in (ctx.get("boss_relics") or [])]
        acts = list(ctx.get("exec_actions") or [])
        if not offers or len(offers) != len(acts):
            return None
        for i, name in enumerate(offers):
            if name in BOSS_RELIC_TAX:
                continue
            if stats is not None:
                stats["boss_relic_offers"] = stats.get("boss_relic_offers", 0) + 1
                if int(ctx.get("chosen_idx", -1)) != i:
                    stats["boss_relic_overrides"] = stats.get("boss_relic_overrides", 0) + 1
            return i
        if stats is not None:
            stats["boss_relic_all_tax"] = stats.get("boss_relic_all_tax", 0) + 1
        return None

    return hook


# Shop candidate ids (train_coevolution.build_choices, DT_SHOP): 0-4 buy the card at
# that slot, 5-6 buy relic index 0-1, 7 is the purge service, 99 leaves. The engine
# only puts 7 in the list when the purge is unused AND affordable
# (full_run.rs:2108), so a hook that takes it can never overspend.
SHOP_PURGE_ACTION = 7

# Same list the trainer reports in [RUN-CUM] shop buys upg N. An arm that aims at
# these measures the upgrade economy directly instead of inferring it from the
# end-of-run upgrade count.
SHOP_UPGRADE_RELICS = ("WarPaint", "Whetstone", "MoltenEgg2", "ToxicEgg2",
                       "FrozenEgg2", "Apotheosis")


def shop_hook(mode, stats=None):
    """Counterfactual steering on the SHOP surface ONLY.

    purge always takes the purge service when the engine offers it, upg always
    buys an upgrade relic when one is on the shelf. Both are measurement arms: the
    policy bought 21 items across 8 smoke runs and not one purge, so never purges
    is currently a behaviour we cannot price. Returns None on every other surface
    and whenever the wanted action is not on offer, so the policy still decides
    everything the arm does not touch.
    """
    if mode not in ("purge", "upg"):
        return None

    def hook(ctx):
        if ctx.get("phase") != "SHOP":
            return None
        acts = [int(a) for a in (ctx.get("exec_actions") or [])]
        if mode == "purge":
            want = SHOP_PURGE_ACTION
            if want not in acts:
                return None
        else:
            relics = [str(x) for x in (ctx.get("shop_relics") or [])]
            want = None
            for a in acts:
                if a in (5, 6) and (a - 5) < len(relics):
                    if relics[a - 5] in SHOP_UPGRADE_RELICS:
                        want = a
                        break
            if want is None:
                return None
        if stats is not None:
            stats["shop_steers"] = stats.get("shop_steers", 0) + 1
            if int(ctx.get("chosen_idx", -1)) != acts.index(want):
                stats["shop_overrides"] = stats.get("shop_overrides", 0) + 1
        return acts.index(want)

    return hook


# Map decisions are the most frequent macro surface of all (16.1 per run in the
# [PREFLIGHT] telemetry) and no counterfactual arm has ever touched them, so the
# value of the learned map judgement has never been separated from the rest of the
# policy. The 'random' arm walks the map by a fixed odd multiplier: deterministic in
# the decision counter, therefore identical at any --workers, and uncorrelated with
# what the network wants. The floors it loses are the map prior's worth.
MAP_RANDOM_MULT = 2654435761


def map_hook(mode, stats=None):
    """Counterfactual steering on the MAP surface ONLY (measurement arm)."""
    if mode != "random":
        return None
    counter = [0]

    def hook(ctx):
        if ctx.get("phase") != "MAP":
            return None
        acts = [int(a) for a in (ctx.get("exec_actions") or [])]
        if len(acts) < 2:
            return None
        counter[0] += 1
        idx = (counter[0] * MAP_RANDOM_MULT) % len(acts)
        if stats is not None:
            stats["map_steers"] = stats.get("map_steers", 0) + 1
            if int(ctx.get("chosen_idx", -1)) != idx:
                stats["map_overrides"] = stats.get("map_overrides", 0) + 1
        return idx

    return hook

# Loaded once, so the price arm costs nothing per decision. Empty unless the table
# exists; cardpick_hook refuses "price" when it is empty.
_CARD_PRICE = load_card_price_table()


def combined_hook(force_campfire="none", force_cardpick="none",
                  force_boss_relic="none", force_shop="none", stats=None,
                  force_map="none"):
    """Chain the steering hooks; None when nothing is forced (production path)."""
    hooks = [h for h in (campfire_hook(force_campfire),
                         cardpick_hook(force_cardpick, _CARD_PRICE),
                         bossrelic_hook(force_boss_relic, stats),
                         shop_hook(force_shop, stats),
                         map_hook(force_map, stats)) if h is not None]
    if not hooks:
        return None
    if len(hooks) == 1:
        return hooks[0]

    def hook(ctx):
        for h in hooks:
            got = h(ctx)
            if got is not None:
                return got
        return None

    return hook


def run_single_game(task_args):
    (seed, macro_sd, battle_sd, critic_sd, mode, mcts_sims, grant_keys, search_value,
     rv_path, h_turns, h_steps, n_dets, force_campfire, force_cardpick,
     force_boss_relic, force_shop, force_map, playout_weights, playout_nnue_weights,
     search_root, search_prior_tau) = task_args
    if hasattr(E, "set_search_root_mode"):
        E.set_search_root_mode(str(search_root or "puct"))
    if hasattr(E, "set_search_prior_tau"):
        E.set_search_prior_tau(float(search_prior_tau or 1.6))
    if hasattr(E, "set_gumbel_noise"):
        E.set_gumbel_noise(0.0)
    if playout_weights:
        if playout_nnue_weights and hasattr(E, "set_playout_nnue_weights"):
            E.set_playout_nnue_weights(list(playout_weights), list(playout_nnue_weights))
        else:
            E.set_playout_weights(list(playout_weights))
    ck_deck_mode = "tokens" if "deck_embed.slot" in macro_sd else ("mlp" if "deck_embed.0.weight" in macro_sd else "linear")
    ck_embed_dim = int(macro_sd["cand_embed.weight"].shape[0]) if "cand_embed.weight" in macro_sd else None
    ck_deck_queries = None
    if "deck_embed.query" in macro_sd:
        qt = macro_sd["deck_embed.query"]
        ck_deck_queries = 1 if qt.dim() == 1 else max(1, int(qt.shape[0]))
    macro_net = MacroScorer(
        obs_dim=491,
        desc_dim=369,
        embed_dim=ck_embed_dim,
        deck_mode=ck_deck_mode,
        deck_queries=ck_deck_queries,
    )
    macro_net.load_state_dict(macro_sd)
    macro_net.eval()

    battle_net = EntityTransformer(obs_dim=492, action_dim=76)
    battle_net.load_state_dict(graft_battle_obs_weights(battle_sd, target_obs_dim=492))
    battle_net.eval()

    macro_critic = None
    if critic_sd is not None:
        macro_critic = MacroCritic(obs_dim=491)
        macro_critic.load_state_dict(critic_sd)
        macro_critic.eval()

    rv_fn = None
    if search_value == "run_value":
        from slay_next.training.train_coevolution import load_run_value_model
        from slay_next.training.search_value import make_run_value_fn
        rv_net, _blob = load_run_value_model(rv_path)
        rv_fn = make_run_value_fn(rv_net, device="cpu")

    fstats: dict = {}
    g = play_coevolve_game(
        seed=seed,
        macro_net=macro_net,
        battle_net=battle_net,
        macro_critic=macro_critic,
        train=False,
        mcts_sims=mcts_sims,
        eval_mode=mode,
        grant_keys=grant_keys,
        battle_search_value=search_value,
        run_value_fn=rv_fn,
        battle_search_horizon_turns=h_turns,
        battle_search_horizon_steps=h_steps,
        battle_search_dets=n_dets,
        macro_hook=combined_hook(force_campfire, force_cardpick, force_boss_relic,
                                 force_shop, fstats, force_map),
    )
    floor = g["floor"]

    # --- Boss-floor semantics (audit fix: measurement conventions, §3.1-1) ---
    # Reach vs clear are DIFFERENT events: in the real game, dying inside a boss
    # room still records that boss's floor number, so
    #     reach = floor >= boss_floor      (entered the boss room)
    #     clear = floor >= boss_floor + 1  (left the boss room alive)
    #     reach - clear == died_in_boss_room
    # These are the REAL-game floor numbers (16/33/50), and the simulation now
    # generates the same per-act row counts (act 1 = 15 rows, acts 2/3 = 16 rows;
    # pinned by the Rust test full_run_acts_put_the_boss_on_16_33_50), so
    # `reach - clear == died-in-boss-room` holds here exactly as it does for
    # real_gate.py. The printed SIM NOTE below states the same thing at runtime.
    def boss_flags(boss_floor):
        return {
            f"reach_floor_{boss_floor}": floor >= boss_floor,
            f"clear_floor_{boss_floor + 1}": floor >= boss_floor + 1,
            f"died_in_boss_floor_{boss_floor}": floor == boss_floor,
        }

    result = {
        "seed": seed,
        "floor": floor,
        "win": g["win"],
        "deck_len": len(g["deck_cards"]),
        "deck_cards": g["deck_cards"],
        "hp": g["hp"],
        # Final phase string, when the runner exposes it (cheap: no restructuring).
        "phase": g.get("phase", ""),
        # How often a forced arm actually overrode the policy on this run. Without
        # it an arm that agrees with the policy reads as "no effect" when the truth
        # is "no interface".
        "forced": dict(fstats),
    }
    result.update(boss_flags(16))   # Act 1 boss
    result.update(boss_flags(33))   # Act 2 boss
    result.update(boss_flags(50))   # Act 3 boss
    result.update(boss_flags(55))   # Act 4 Corrupt Heart
    result["act4_reach"] = floor >= 52
    result["heart_reach"] = floor >= 55
    result["heart_win"] = bool(g.get("is_heart_win", False) or (floor >= 56 and g.get("phase") == "VICTORY"))
    result["act3_clear"] = floor >= 51
    result["win"] = result["heart_win"]
    return result

def power_stats(floors):
    """How big an effect this panel can actually call.

    The 7.849 is (1.96 + 0.8416)^2, the two-sided 5% / 80% power factor for a paired
    t-test with delta = 1.0 floor. tools/compare_evals.py::required_n owns the same
    constant and tests/test_eval_power.py asserts the two agree, so this number can
    not silently drift from the tool that prints it for a pair of dumps.
    """
    vals = [f for f in floors if f is not None]
    n = len(vals)
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    se = (sd / (n ** 0.5)) if n else 0.0
    return {"n": n, "sd": sd, "se": se, "ci95": 1.96 * se,
            "required_n_1floor": (int(7.849 * sd ** 2) + 1) if sd else 0}


def main():
    guard()
    parser = argparse.ArgumentParser(description="Evaluate model in simulation environment under Search mode")
    parser.add_argument("--games", type=int, default=30, help="Number of games to simulate")
    parser.add_argument("--mode", type=str, default="search", choices=["pure", "search"], help="Eval mode")
    parser.add_argument("--sims", type=int, default=50, help="Base MCTS simulation count")
    parser.add_argument("--macro-path", type=str, default=os.path.join(ROOT, "checkpoints/coevolution/best_macro.pt"), help="Macro model path")
    parser.add_argument("--battle-path", type=str, default=os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt"), help="Battle model path")
    parser.add_argument("--workers", type=int, default=8, help="Number of concurrent worker processes")
    parser.add_argument("--battle-search-value", default="rollout", choices=["rollout", "run_value", "rollout_flat"],
                        help="Battle leaf value for the eval search: 'rollout' = the hand-tuned "
                             "scripted-rollout score in mcts.rs, 'run_value' = the learned "
                             "V(s)=E[remaining floors] model (tools/fit_run_value.py).")
    parser.add_argument("--run-value-path", default=os.path.join(ROOT, "data/run_value_model.pt"),
                        help="Fitted RunValueNet payload")
    parser.add_argument("--horizon-turns", type=int, default=2)
    parser.add_argument("--horizon-steps", type=int, default=12)
    parser.add_argument("--dets", type=int, default=3)
    parser.add_argument("--dump", default="", help="write per-seed rows to this JSON file")
    parser.add_argument("--seeds-file", default="",
                        help="Play THESE seeds (data/gate_seeds_50.json format) instead of 20261001+7i. "
                             "This is the only way to run the sim on the same seeds a real gate plays, "
                             "so that sim and real can be paired seed by seed instead of compared as two "
                             "different random variables.")
    parser.add_argument("--search-prior", default="off", choices=["on", "off"],
                        help="Forward the policy prior into the MCTS root. Default here is off "
                             "(so old dumps stay reproducible), but the DEPLOYED jar has defaulted "
                             "to ON since 2026-10-30: the '-15 floors' verdict that turned it off was "
                             "one interrupted batch of n=3 (history[94]), and the measured effect on "
                             "the ep5b panel is +1.53 +- 1.72 (prior-off 34.68 vs prior-on 36.62 over "
                             "50 seeds). Use 'on' to predict the device; 'off' only reproduces "
                             "pre-2026-10-30 numbers.")
    parser.add_argument("--report-gph", action="store_true", default=False,
                        help="Print and store games per hour for this batch. Any change that claims "
                             "to be a SPEEDUP has to be judged at fixed wall clock (memo section 8.2 "
                             "S6/T3), and that needs a throughput number next to the floor, not a "
                             "feeling that it got faster.")
    parser.add_argument("--force-campfire", default="none", choices=["none", "smith", "rest"],
                        help="Counterfactual steering for MEASUREMENT only: force every campfire "
                             "decision to smith (or rest) and report the floors. Prices the "
                             "smith/rest trade on the same weights and seeds; see "
                             "docs/plans/2026-10-31-upgrade-economy.md section 3 step 1. "
                             "Never a deployment setting.")
    parser.add_argument("--force-cardpick", default="none", choices=["none", "skip", "pick", "price", "reorder"],
                        help="Counterfactual steering for MEASUREMENT only: 'skip' takes the "
                             "skip option on every card reward, 'pick' always takes the first "
                             "card, 'price' takes the card with the highest learned price from "
                             "data/card_price_table.json (held-out top-1 56.5%% vs the "
                             "policy's 48.5%% on 400 engine-priced decisions). Prices deck "
                             "thinning (the trainer picks 73%% of rewards, "
                             "leaving 23-26 cards) on the same weights and seeds. "
                             "reorder keeps the take/skip decision the policy made and "
                             "only re-ranks WHICH card it takes, so deck size stays "
                             "fixed and the ranking alone is on trial. "
                             "Never a deployment setting.")
    parser.add_argument("--force-boss-relic", default="none", choices=["none", "no-tax"],
                        help="Counterfactual steering for MEASUREMENT only: no-tax takes the "
                             "first boss relic that is not Sozu/Ectoplasm, the two that charge "
                             "a permanent fee (potions / gold). Training picks one of them in "
                             "~27%% of Act-1 chests and nothing has measured whether that is "
                             "judgement. Declines to steer when every offer is a fee relic. "
                             "Never a deployment setting.")
    parser.add_argument("--force-shop", default="none", choices=["none", "purge", "upg"],
                        help="Counterfactual steering for MEASUREMENT only: purge takes the "
                             "shop purge service whenever the engine offers it, upg buys an "
                             "upgrade relic (War Paint / Whetstone / an Egg / Apotheosis) when "
                             "one is on the shelf. The policy bought 21 items across 8 smoke "
                             "runs and not one purge; the same 22-card deck wins 0.8%% of Act-2 "
                             "boss fights unupgraded and 80%% fully upgraded, so both are worth "
                             "pricing. Never a deployment setting.")
    parser.add_argument("--force-map", default="none", choices=["none", "random"],
                        help="Counterfactual steering for MEASUREMENT only: random walks the "
                             "map with a deterministic odd multiplier instead of the policy's "
                             "argmax. MAP is the most frequent macro surface (16.1 decisions per "
                             "run) and has never had a counterfactual arm, so this is the "
                             "denominator for what the learned map judgement is worth. "
                             "Never a deployment setting.")
    parser.add_argument("--grant-keys", action="store_true", default=False,
                        help="Grant all three keys before the run, so a cleared Act-3 boss transitions into Act 4 (full heal, the run's own deck). This is the deployment funnel for the --scaffold-keys 3 deck-building curriculum: without it an eval run can never reach Act 4 and heart_win is structurally 0.")
    parser.add_argument("--playout-weights", type=str, default="",
                        help="Optional playout_weights.json path (defaults to sidecar next to --macro-path when present).")
    parser.add_argument("--search-root", type=str, default="puct", choices=["puct", "gumbel"],
                        help="MCTS root search algorithm (puct or gumbel Sequential Halving).")
    parser.add_argument("--search-prior-tau", type=float, default=1.6,
                        help="Prior temperature softening tau (p^(1/tau), >1 flattens sharp priors).")
    args = parser.parse_args()

    # Must be set before the worker pool forks/spawns: the flag is read inside
    # battle_search_decision, in the child processes.
    os.environ["STSAI_SEARCH_PRIOR"] = "1" if args.search_prior == "on" else "0"
    os.environ["STS_MCTS_ROOT"] = str(args.search_root)
    os.environ["STS_MCTS_PRIOR_TAU"] = str(float(args.search_prior_tau))
    os.environ["STS_MCTS_GUMBEL_NOISE"] = "0.0"
    if hasattr(E, "set_search_root_mode"):
        E.set_search_root_mode(str(args.search_root))
    if hasattr(E, "set_search_prior_tau"):
        E.set_search_prior_tau(float(args.search_prior_tau))
    if hasattr(E, "set_gumbel_noise"):
        E.set_gumbel_noise(0.0)
    n_games = args.games
    mode = args.mode
    mcts_sims = args.sims
    print(f"======================================================================")
    print(f"[SIM-EVAL] Simulation Evaluation: {n_games} games | Mode: {mode} | Base Sims: {mcts_sims}")
    if mode == "search":
        # Measured 2026-10-18: the eval+search path replaces the passed budget with the
        # hard-coded Java-parity schedule (80/150/200 on elite/boss, 40-60/80-120/100-140
        # elsewhere), so --sims does nothing here. 20 games at --sims 25 and --sims 100 gave
        # byte-identical floors and identical wall time. Say so instead of implying control.
        print("[SIM-EVAL][WARN] --sims is IGNORED in search mode: eval uses the fixed Java-parity "
              "schedule (80/150/200 elite+boss, 40-60/80-120/100-140 hallway). A --sims sweep "
              "cannot change evaluation strength; only training rollouts honour it.")
    if args.force_campfire != "none":
        print(f"[SIM-EVAL][FORCED] every campfire decision is overridden to "
              f"{args.force_campfire.upper()} on every curve -- this is a counterfactual "
              f"measurement arm, not a policy evaluation")
    if args.force_boss_relic != "none":
        print("[SIM-EVAL][FORCED] every BOSS_RELIC decision declines Sozu/Ectoplasm on every "
              "curve -- counterfactual measurement arm, not a policy evaluation")
    if args.force_shop != "none":
        print("[SIM-EVAL][FORCED] every SHOP decision steers to "
              f"{args.force_shop.upper()} whenever the engine offers it -- counterfactual "
              "measurement arm, not a policy evaluation")
    if args.force_map != "none":
        print("[SIM-EVAL][FORCED] every MAP decision is overridden to a deterministic "
              "pseudo-random node -- counterfactual measurement arm, not a policy evaluation")
    if args.force_cardpick != "none":
        print(f"[SIM-EVAL][FORCED] every CARD_REWARD decision is overridden to "
              f"{args.force_cardpick.upper()} on every curve -- counterfactual measurement "
              f"arm, not a policy evaluation")
    print(f"[SIM-EVAL] policy prior: {args.search_prior.upper()} | root={args.search_root} | prior_tau={args.search_prior_tau:.2f} "
          f"(the deployed jar defaults to ON since 2026-10-30; 'on' predicts the device)")
    # Every engine-side A/B switch, printed once so an arm cannot silently be the
    # control. 2026-11-01: two consecutive "A/B" runs measured the same binary
    # because one arm forgot its env prefix and the other was shadowed by a
    # sys.path insert; both times the numbers were bit-identical and I believed
    # them. This line is the cheap fix.
    print("[SIM-EVAL] switches: engine_dir={} terminal_value={} hidden_info={} leaf_det0={}".format(
        os.environ.get("STS_ENGINE_DIR", "<workspace>") or "<workspace>",
        os.environ.get("STS_TERMINAL_VALUE", "graded") or "graded",
        os.environ.get("STS_HIDDEN_INFO", "grounded") or "grounded",
        os.environ.get("STS_LEAF_DET0", "grounded") or "grounded"))
    print(f"======================================================================")
    
    macro_path = args.macro_path
    battle_path = args.battle_path
    import hashlib
    m_sha = hashlib.sha256(open(macro_path, "rb").read()).hexdigest()[:16]
    b_sha = hashlib.sha256(open(battle_path, "rb").read()).hexdigest()[:16]
    print(f"Loading Macro model from:  {macro_path} (SHA: {m_sha})")
    print(f"Loading Battle model from: {battle_path} (SHA: {b_sha})")

    playout_weights = None
    playout_nnue_weights = None
    playout_weights_src = ""
    pw_cand = args.playout_weights.strip() or os.path.join(os.path.dirname(os.path.abspath(macro_path)), "playout_weights.json")
    if os.path.isfile(pw_cand):
        try:
            _pw_raw = json.loads(open(pw_cand, "r", encoding="utf-8").read())
            _pw_list = _pw_raw.get("weights") if isinstance(_pw_raw, dict) else _pw_raw
            _pnw_list = _pw_raw.get("nnue_weights") if isinstance(_pw_raw, dict) else None
            if isinstance(_pw_list, list) and len(_pw_list) in (1601, 4225):
                playout_weights = [float(x) for x in _pw_list]
                playout_weights_src = pw_cand
                if isinstance(_pnw_list, list) and len(_pnw_list) == 4225 and hasattr(E, "set_playout_nnue_weights"):
                    playout_nnue_weights = [float(x) for x in _pnw_list]
                    E.set_playout_nnue_weights(playout_weights, playout_nnue_weights)
                else:
                    E.set_playout_weights(playout_weights)
                _pw_ver = _pw_raw.get("version", "?") if isinstance(_pw_raw, dict) else "?"
                print(
                    f"[SIM-EVAL] playout weights: {pw_cand} (v={_pw_ver}, len={len(playout_weights)}, "
                    f"nnue={len(playout_nnue_weights) if playout_nnue_weights else 0})",
                    flush=True,
                )
        except Exception as _pw_err:
            print(f"[SIM-EVAL][WARN] failed loading playout weights {pw_cand}: {_pw_err}", flush=True)

    ck_m = torch.load(macro_path, map_location="cpu", weights_only=False)
    ck_m = graft_legacy_weights(ck_m, target_obs_dim=491)
    macro_sd = ck_m["ema"] if "ema" in ck_m else ck_m["net"]
    critic_sd = ck_m.get("critic")

    ck_b = torch.load(battle_path, map_location="cpu", weights_only=False)
    battle_sd = ck_b["ema"] if "ema" in ck_b else ck_b["model_state_dict"]

    panel_meta = {}
    if args.seeds_file:
        with open(args.seeds_file, "r", encoding="utf-8") as f:
            _panel = json.load(f)
        _seeds = [int(s) for s in _panel["seeds"]]
        if n_games > len(_seeds):
            raise SystemExit(f"--games {n_games} but {args.seeds_file} only has {len(_seeds)} seeds")
        play_seeds = _seeds[:n_games]
        panel_meta = {"source": args.seeds_file, "master": _panel.get("master"),
                      "n_available": len(_seeds), "n_used": len(play_seeds),
                      "schema": _panel.get("schema", "")}
        print(f"[SIM-EVAL] playing {len(play_seeds)} seeds from {args.seeds_file} (gate-parity mode, "
              f"master={panel_meta['master']})")
    else:
        play_seeds = [20261001 + i * 7 for i in range(n_games)]
        panel_meta = {"source": "default 20261001+7i", "master": None,
                      "n_available": n_games, "n_used": n_games, "schema": ""}

    tasks = [(play_seeds[i], macro_sd, battle_sd, critic_sd, mode, mcts_sims, args.grant_keys,
              args.battle_search_value, args.run_value_path, args.horizon_turns, args.horizon_steps,
              args.dets, args.force_campfire, args.force_cardpick, args.force_boss_relic,
              args.force_shop, args.force_map, playout_weights, playout_nnue_weights,
              args.search_root, args.search_prior_tau)
             for i in range(n_games)]

    t0 = time.time()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        for idx, res in enumerate(executor.map(run_single_game, tasks)):
            results.append(res)
            print(f"[{idx+1:02d}/{n_games}] Seed {res['seed']} -> Floor {res['floor']:2d} | Win: {str(res['win']):<5} | Deck: {res['deck_len']:2d} | HP: {res['hp']:2d}", flush=True)

    elapsed = time.time() - t0
    gph = (n_games / elapsed * 3600.0) if elapsed > 0 else 0.0
    floors = [r["floor"] for r in results]
    wins = [r["heart_win"] for r in results]
    # Power, not just a mean. 100 seeds is a +-1.1 floor ruler, so every past
    # "no effect" verdict on a 1-2 floor change was underpowered; the half-width
    # is printed so nobody reads a mean difference smaller than it as a result.
    _power = power_stats(floors)
    n_eff = _power["n"]
    se_floor = _power["se"]
    ci95_floor = _power["ci95"]
    required_n_1f = _power["required_n_1floor"]
    act1_reach = [r["floor"] >= 16 for r in results]
    act1_clears = [r["floor"] >= 17 for r in results]
    act2_reach = [r["floor"] >= 33 for r in results]
    act2_clears = [r["floor"] >= 34 for r in results]
    act3_reach = [r["floor"] >= 50 for r in results]
    act3_clears = [r["floor"] >= 51 for r in results]
    act4_reach = [r["act4_reach"] for r in results]
    heart_reach = [r["heart_reach"] for r in results]
    boss_reaches = act1_reach

    print("\n" + "=" * 70)
    print(f"=== SIMULATION {n_games}-GAME EVALUATION REPORT ({elapsed:.1f}s) ===")
    if args.report_gph:
        print(f"[GPH] {n_games} games in {elapsed:.1f}s = {gph:.0f} games/hour "
              f"(wall clock, {args.workers} workers, mode {mode})")
    print("=" * 70)
    print("DEFINITIONS: 'reach' = entered the boss room (floor >= boss floor); 'clear' = left it "
          "alive (floor > boss floor); in the real game dying inside a boss room still records that "
          "boss's floor number, so reach - clear == died-in-boss-room.")
    print("SIM NOTE: every threshold above is a REAL-game boss floor (16 / 33 / 50 / 55). The simulation "
          "generates the same per-act row counts (act 1 = 15 rows, acts 2/3 = 16 rows, act 4 = 4 rows), so a death "
          "inside a boss room is recorded on that boss's floor and `reach - clear == died-in-boss-room` "
          "holds here exactly as it does for real_gate.py. Verified by the Rust test "
          "`full_run_acts_put_the_boss_on_16_33_50` and by this report's own "
          "`died in boss room` lines. Compare these lines directly against real_gate.py.")
    print(f"Total Runs:          {n_games}")
    print(f"Average Floor:       {np.mean(floors):.2f} (std: {np.std(floors):.2f})")
    print(f"[POWER] n={n_eff} se={se_floor:.3f} floors | 95% CI half-width +-{ci95_floor:.2f} "
          f"| a true 1.0-floor effect needs ~{required_n_1f} seeds for 80% power")
    print(f"Median Floor:        {np.median(floors):.1f}")
    print(f"Min / Max Floor:     {min(floors)} / {max(floors)}")
    print(f"Act 1 Boss Reach:    {np.mean(act1_reach)*100:.1f}% ({sum(act1_reach)}/{n_games})")
    print(f"Act 1 Clear:         {np.mean(act1_clears)*100:.1f}% ({sum(act1_clears)}/{n_games})")
    print(f"Act 2 Boss Reach:    {np.mean(act2_reach)*100:.1f}% ({sum(act2_reach)}/{n_games})")
    print(f"Act 2 Clear:         {np.mean(act2_clears)*100:.1f}% ({sum(act2_clears)}/{n_games})")
    print(f"Act 3 Boss Reach:    {np.mean(act3_reach)*100:.1f}% ({sum(act3_reach)}/{n_games})")
    print(f"Act 3 Clear:         {np.mean(act3_clears)*100:.1f}% ({sum(act3_clears)}/{n_games})")
    print(f"Act 4 Reach:         {np.mean(act4_reach)*100:.1f}% ({sum(act4_reach)}/{n_games})")
    print(f"Heart Reach:         {np.mean(heart_reach)*100:.1f}% ({sum(heart_reach)}/{n_games})")
    print(f"Win Rate (碎心率):   {np.mean(wins)*100:.1f}% ({sum(wins)}/{n_games})")
    if n_games >= 25:
        print(f"First 25-game Avg:   {np.mean(floors[:25]):.2f}")

    # --- Explicit, self-describing per-act boss metrics (audit fix 9) --------
    # The historical single lines above are kept byte-for-byte; this block makes
    # the reach/clear/died-in-boss-room split explicit and identical to the
    # real_gate.py conventions. Thresholds are the REAL-game boss floors.
    def pct(xs):
        return f"{np.mean(xs)*100:5.1f}% ({sum(xs)}/{n_games})"

    for act, boss_floor in ((1, 16), (2, 33), (3, 50), (4, 55)):
        reach = [r["floor"] >= boss_floor for r in results]
        clear = [r["floor"] >= boss_floor + 1 for r in results]
        died = [r["floor"] == boss_floor for r in results]
        print(f"A{act} boss reach (floor>={boss_floor}):  {pct(reach)}")
        print(f"A{act} boss clear (floor>={boss_floor + 1}):  {pct(clear)}")
        print(f"A{act} died in boss room (floor=={boss_floor}): {pct(died)}")

    print("-" * 70)

    # Card statistics
    card_counts = Counter()
    for r in results:
        for c in r["deck_cards"]:
            card_counts[c] += 1

    print("Top 15 Most Frequent Cards in Master Decks:")
    for c, cnt in card_counts.most_common(15):
        print(f"  {c:20s}: {cnt:3d} ({cnt/n_games:.2f} per deck)")

    print("-" * 70)
    print(f"[SUMMARY] Mode '{mode}' Simulation Benchmark: Avg Floor = {np.mean(floors):.2f}")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as fh:
            json.dump({"rows": results, "mean_floor": float(np.mean(floors)),
                       "wins": int(sum(wins)), "n": int(n_games),
                       # Power/provenance of the ruler itself: which panel, how many
                       # rows actually returned, and how big an effect this n can call.
                       "n_effective": int(n_eff),
                       "se": round(float(se_floor), 4),
                       "ci95": round(float(ci95_floor), 4),
                       "required_n_1floor": int(required_n_1f),
                       "panel": panel_meta,
                       "mode": mode, "battle_search_value": args.battle_search_value,
                       "sim_version": getattr(E, "SIM_VERSION", ""),
                       # Provenance, because a bare mean is not reproducible: a 2026-10-29
                       # comparison of two prior arms silently used different checkpoints
                       # (the defaults are checkpoints/coevolution/best_*, not the deployed
                       # scratch/ep9_verify/*) and produced a 8-floor "effect" that was
                       # really a weight swap.
                       "macro_path": macro_path, "macro_sha": m_sha,
                       "battle_path": battle_path, "battle_sha": b_sha,
                       "playout_weights": playout_weights_src,
                       "playout_weights_len": len(playout_weights) if playout_weights else 0,
                       "playout_nnue_len": len(playout_nnue_weights) if playout_nnue_weights else 0,
                       "search_prior": os.environ.get("STSAI_SEARCH_PRIOR", "1") != "0",
                       "search_root": args.search_root,
                       "search_prior_tau": float(args.search_prior_tau),
                       "dets": args.dets,
                       # A forced campfire arm measures the SMITH/REST TRADE, so the
                       # dump has to say it was forced or a later reader reads it as
                       # the policy's own behaviour.
                       "force_campfire": args.force_campfire,
                       "force_cardpick": args.force_cardpick,
                       "force_boss_relic": args.force_boss_relic,
                       "force_shop": args.force_shop,
                       "force_map": args.force_map,
                       # Wall clock belongs in the dump for the same reason the shas do:
                       # a speed claim is a claim about THIS run, not about the tool.
                       "wall_s": round(float(elapsed), 3),
                       "games_per_hour": round(float(gph), 1),
                       "workers": int(args.workers)}, fh)
        print(f"[SUMMARY] wrote {args.dump}")

if __name__ == "__main__":
    main()
