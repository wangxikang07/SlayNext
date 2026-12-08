#!/usr/bin/env python3
r"""Can the Act-4 search rank its own root actions, or is every branch a loss?

Why this exists
---------------
A pure native-MCTS pilot with 300 sims won 0/16 heart fights and with 2000 sims
0/8 (tools/probe_heart_search.py). That curve -- 16x the compute, no change --
has two very different explanations:

  (a) the search is *weak*: it ranks actions, just not well enough, or
  (b) the search is *blind*: on a 750 HP / 300-invincible-per-turn boss every
      playout runs out of horizon and is scored as a loss, so all root actions
      come back as the same number and the argmax is noise.

Telling them apart needs no training, only two numbers the search already
computes and throws away. This probe measures both on the same heart fights:

  1. LEAF ARMS -- env.get_battle_leaves() gives the per-action leaf values for
     one identical leaf set, scored three ways:
       rollout   deployed hand value: resolved leaves use the Rust terminal
                 score, unresolved leaves are a loss (-2.0), which is what
                 rollout_to_outcome returns when a playout times out.
       hand      same, but unresolved leaves are neutral (0.0). Equivalent to
                 the --battle-search-value rollout_flat control arm.
       run_value every leaf (resolved or not) scored by the RunValueNet.
     Horizons here are the shallow leaf settings (2 turns / 12 steps).

  2. DEPLOYED SEARCH -- the real get_battle_mcts() path (Pareto-plan seeds then
     PUCT with full rollouts to terminal). Rust prints every root action's
     visits / Q / prior / summed value when MCTS_DEBUG is set
     (mcts.rs:325). --deployed-debug captures that on fd 2 and reassembles it
     per decision, which yields the root Q spread of the estimator that is
     actually choosing actions in training and on the ladder.

If the deployed Q spread is ~0 on most heart decisions, extra simulations have
nothing to separate and the 0/16 -> 0/8 plateau is an estimator defect.

Usage
  .venv\Scripts\python.exe tools/probe_heart_discrimination.py --games 12 --sims 300
  .venv\Scripts\python.exe tools/probe_heart_discrimination.py --games 6 --sims 300 \
      --deployed-debug --run-value-path data/run_value_model.pt --dump scratch/heart_disc.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import torch

from slay_next.training.search_value import (
    leaf_decision,
    make_run_value_fn,
    run_context,
)

# mcts.rs scores a playout that did not finish inside the horizon the way
# rollout_to_outcome does: -2.0 plus a small damage-ratio bonus. get_battle_leaves
# reports such a leaf as terminal=None, so the deployed arm has to put this
# constant back in to be the same estimator.
ROLLOUT_TIMEOUT_VALUE = -2.0
_HEART_FLOOR = 55
_VALUE_CACHE: dict = {}
_CAPTURE_ENABLED = False


def _value_fn(path: str):
    """Per-process cached RunValueNet wrapper (workers are long-lived)."""
    fn = _VALUE_CACHE.get(path)
    if fn is None:
        from slay_next.training.train_coevolution import load_run_value_model
        net, _blob = load_run_value_model(path)
        fn = make_run_value_fn(net, device="cpu")
        _VALUE_CACHE[path] = fn
    return fn


_BATTLE_CACHE: dict = {}


def _battle_net(path: str):
    """Per-process cached battle policy/value net (cpu, eval mode)."""
    net = _BATTLE_CACHE.get(path)
    if net is None:
        from slay_next.models.entity_transformer import EntityTransformer
        ck = torch.load(path, map_location="cpu", weights_only=False)
        net = EntityTransformer(action_dim=76)
        net.load_state_dict(ck["ema"] if "ema" in ck else ck["net"])
        net.eval()
        _BATTLE_CACHE[path] = net
    return net


def battle_prior(env, net):
    """(prior over valid actions or None, greedy policy action) -- same maths as
    train_coevolution's AlphaZero PUCT prior (masked softmax over valid actions)."""
    import numpy as np
    obs = np.asarray(env.get_battle_obs(), dtype=np.float32)
    valid = np.asarray(env.valid_actions(), dtype=np.int64)
    mask = np.zeros(76, dtype=np.float32)
    mask[valid] = 1.0
    with torch.no_grad():
        logits = net(torch.from_numpy(obs).unsqueeze(0))[0].squeeze(0).numpy()
    masked = np.where(mask > 0.5, logits, -1e4)
    m = float(np.max(masked))
    exp_l = np.exp(np.clip(masked - m, -30.0, 0.0)) * mask
    denom = float(exp_l.sum())
    prior = (exp_l / denom).astype(np.float32) if denom > 1e-6 else None
    return prior, int(np.argmax(masked))


def _range(d: dict) -> float:
    vals = list(d.values())
    return (max(vals) - min(vals)) if vals else 0.0


def _argmax(d: dict) -> int:
    return max(d, key=lambda a: d[a]) if d else -1


class _CaptureFd2:
    """Redirect OS-level fd 2 around a Rust call and return what it printed.

    The Rust diagnostics use eprintln!, i.e. a raw write to fd 2, so a Python
    sys.stderr swap would not see them.
    """

    def __enter__(self):
        sys.stdout.flush()
        sys.stderr.flush()
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mctsdbg")
        self._path = self._tmp.name
        self._saved = os.dup(2)
        os.dup2(self._tmp.fileno(), 2)
        return self

    def __exit__(self, *exc):
        os.dup2(self._saved, 2)
        os.close(self._saved)
        self._tmp.close()
        try:
            with open(self._path, "r", encoding="utf-8", errors="replace") as fh:
                self.text = fh.read()
        finally:
            try:
                os.unlink(self._path)
            except OSError:
                pass
        return False


def _parse_mcts_debug(text: str) -> list:
    """Split MCTS_DEBUG output into per-determinization dicts of {action: metrics}."""
    # Actions of one determinization arrive in a contiguous run, so a repeated
    # action id means the next determinization started.
    blocks: list = []
    cur: dict = {}
    seen: set = set()
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("ACTION "):
            continue
        try:
            head, rest = line.split(":", 1)
            a = int(head.split()[1])
            kv = {}
            for part in rest.split(","):
                k, v = part.split("=")
                kv[k.strip()] = float(v)
        except (ValueError, IndexError):
            continue
        if a in seen:
            blocks.append(cur)
            cur, seen = {}, set()
        cur[a] = kv
        seen.add(a)
    if cur:
        blocks.append(cur)
    return blocks


def describe_decision(env, sims: int, value_fn, horizon_turns: int = 2,
                      horizon_steps: int = 12, n_dets: int = 3,
                      early_stop: bool = False) -> dict | None:
    """Per-root-action leaf values for one battle decision, all three arms."""
    acts, terms, leaf_obs = env.get_battle_leaves(
        int(sims), int(horizon_turns), int(horizon_steps), bool(early_stop), int(n_dets))
    if not acts:
        return None
    q_val = None
    if value_fn is not None:
        q_val = np.asarray(
            value_fn(np.asarray(leaf_obs, dtype=np.float32), run_context(env)),
            dtype=np.float32)

    per: dict = {}
    for i, a in enumerate(acts):
        row = per.setdefault(int(a), {"n": 0, "resolved": 0, "terms": [], "vals": []})
        row["n"] += 1
        if terms[i] is not None:
            row["resolved"] += 1
            row["terms"].append(float(terms[i]))
        if q_val is not None:
            row["vals"].append(float(q_val[i]))

    def arm(timeout: float, use_learned: bool) -> dict:
        out = {}
        for a, row in per.items():
            if use_learned:
                out[a] = float(np.mean(row["vals"])) if row["vals"] else 0.0
            else:
                tot = sum(row["terms"]) + timeout * (row["n"] - row["resolved"])
                out[a] = tot / max(1, row["n"])
        return out

    q_roll = arm(ROLLOUT_TIMEOUT_VALUE, False)
    q_hand = arm(0.0, False)
    q_learned = arm(0.0, True) if q_val is not None else None
    n_leaves = len(acts)
    resolved = sum(1 for t in terms if t is not None)
    wins = sum(1 for t in terms if t is not None and t > 0.0)
    return {
        "leaves": n_leaves,
        "actions": sorted(per),
        "terminal_frac": resolved / max(1, n_leaves),
        "terminal_wins": wins,
        "per_action": {str(a): {"n": r["n"], "resolved": r["resolved"]}
                       for a, r in per.items()},
        "q_rollout": {str(a): round(v, 4) for a, v in q_roll.items()},
        "q_hand": {str(a): round(v, 4) for a, v in q_hand.items()},
        "q_value": ({str(a): round(v, 4) for a, v in q_learned.items()}
                    if q_learned is not None else None),
        "range_rollout": _range(q_roll),
        "range_hand": _range(q_hand),
        "range_value": (_range(q_learned) if q_learned is not None else None),
        "argmax_rollout": _argmax(q_roll),
        "argmax_hand": _argmax(q_hand),
        "argmax_value": (_argmax(q_learned) if q_learned is not None else None),
        "actions_without_resolved_leaf": sum(1 for r in per.values() if r["resolved"] == 0),
    }


def deployed_probe(env, sims: int) -> dict | None:
    """Root Q/visits of the real get_battle_mcts() path, via MCTS_DEBUG output."""
    if not _CAPTURE_ENABLED:
        return None
    with _CaptureFd2() as cap:
        env.get_battle_mcts(int(sims), prior=None)
    blocks = _parse_mcts_debug(cap.text)
    if not blocks:
        return None
    qs, ps, vs = {}, {}, {}
    for b in blocks:
        for a, kv in b.items():
            if kv.get("v", 0.0) <= 0.0:
                continue
            qs.setdefault(a, []).append(kv.get("q", 0.0))
            ps.setdefault(a, []).append(kv.get("p", 0.0))
            vs[a] = vs.get(a, 0.0) + kv.get("v", 0.0)
    if not qs:
        return None
    mean_q = {a: float(np.mean(v)) for a, v in qs.items()}
    total_v = sum(vs.values()) or 1.0
    return {
        "dets": len(blocks),
        "actions": sorted(mean_q),
        "q": {str(a): round(v, 4) for a, v in mean_q.items()},
        "visit": {str(a): round(vs[a] / total_v, 3) for a in sorted(mean_q)},
        "prior": {str(a): round(float(np.mean(ps[a])), 3) for a in sorted(mean_q)},
        "q_range": _range(mean_q),
        "q_max": max(mean_q.values()),
        "q_min": min(mean_q.values()),
        "all_tied": (max(mean_q.values()) - min(mean_q.values())) < 0.01,
        "no_separation": (max(mean_q.values()) - min(mean_q.values())) < 0.1,
        "nothing_resolved": max(mean_q.values()) <= ROLLOUT_TIMEOUT_VALUE + 0.5,
        "max_visit_share": vs[max(vs, key=vs.get)] / total_v,
        # If visits barely move away from the PUCT prior, the VALUE contributed
        # nothing and the search was a prior-sampler: this is the number that
        # distinguishes "searched and chose" from "priors chosen for it".
        "prior_visit_l1": sum(
            abs(vs[a] / total_v - float(np.mean(ps[a]))) for a in mean_q),
    }


def play_act4(seed: int, loadout: dict, sims: int, elite_sims: int, pilot: str,
              value_path: str, probe_decisions: int, full_heal: bool,
              battle_path: str = "") -> dict:
    import sts_rust_engine as E

    value_fn = _value_fn(value_path) if value_path else None
    bnet = _battle_net(battle_path) if battle_path else None
    env = E.RustFullRunEnv(seed=seed, shaping_coef=0.0)
    env.set_master_deck(list(loadout["deck"]))
    env.jump_to_act4()
    max_hp = int(loadout.get("max_hp") or 80)
    hp = max_hp if full_heal else int(loadout.get("hp") or max_hp)
    env.set_player_loadout(list(loadout.get("relics") or []), max_hp, hp,
                           int(loadout.get("gold") or 0))

    out = {"seed": seed, "reached": False, "win": False, "decisions": 0,
           "hp_entry": 0, "probes": [], "deployed": [],
           "search_overrode_prior": 0, "search_decisions": 0}
    steps = 0
    fight_sims = elite_sims
    while env.phase_str() not in ("VICTORY", "GAME_OVER") and steps < 600:
        steps += 1
        ph = env.phase_str()
        if ph != "BATTLE":
            va = env.valid_actions()
            if not va:
                break
            if ph == "MAP":
                a = env.get_best_value_guided_map_node()
            elif ph == "CAMPFIRE":
                a = 1 if 1 in va else va[0]
            elif ph == "SHOP":
                a = 99 if 99 in va else va[-1]
            else:
                a = va[0]
            env.step_macro(int(a))
            continue

        floor = env.get_current_floor()
        if floor >= _HEART_FLOOR and not out["reached"]:
            out["reached"] = True
            out["hp_entry"] = env.get_current_hp()
            fight_sims = sims
        if out["reached"]:
            out["decisions"] += 1
            if len(out["probes"]) < probe_decisions:
                probe = describe_decision(env, fight_sims, value_fn)
                if probe is not None:
                    probe["decision"] = out["decisions"]
                    probe["hp"] = env.get_current_hp()
                    dep = deployed_probe(env, fight_sims)
                    if dep is not None:
                        probe["deployed"] = dep
                        out["deployed"].append(dict(dep, decision=out["decisions"],
                                                    hp=probe["hp"]))
                    out["probes"].append(probe)
        prior, greedy = (battle_prior(env, bnet) if bnet is not None else (None, None))
        if out["reached"] and pilot == "value" and value_fn is not None:
            picked = leaf_decision(env, value_fn, fight_sims)
            a = picked[0] if picked is not None else env.get_battle_mcts(int(fight_sims), prior=None)[0]
        elif out["reached"] and pilot == "prior" and greedy is not None:
            a = greedy
        elif pilot == "search":
            a = env.get_battle_mcts(int(fight_sims), prior=prior)[0]
            if out["reached"] and greedy is not None:
                out["search_decisions"] += 1
                if int(a) != int(greedy):
                    out["search_overrode_prior"] += 1
        else:
            a = env.get_battle_mcts(int(fight_sims), prior=None)[0]
        _obs, _r, over, win = env.step_battle(int(a))
        if over and out["reached"]:
            out["win"] = bool(win)
            break
    out["floor"] = env.get_current_floor()
    return out


def _run(task: tuple) -> dict:
    return play_act4(*task)


def _pct(x: float) -> str:
    return f"{100.0 * x:3.0f}%"


def main() -> None:
    guard()
    global _CAPTURE_ENABLED
    ap = argparse.ArgumentParser(
        description="Are Act-4 search leaf values able to rank root actions?")
    ap.add_argument("--games", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sims", type=int, default=300, help="heart-fight sims per determinization")
    ap.add_argument("--elite-sims", type=int, default=150)
    ap.add_argument("--probe-decisions", type=int, default=30,
                    help="heart decisions per game to describe")
    ap.add_argument("--pilot", choices=("mcts", "prior", "search", "value"), default="mcts",
                    help="who plays the heart: mcts=search without a policy prior, "
                         "prior=battle-net argmax, search=prior+search (what training/"
                         "deployment do), value=leaf_decision with the RunValueNet")
    ap.add_argument("--battle-model", default="",
                    help="battle policy ckpt for --pilot prior/search")
    ap.add_argument("--run-value-path", default="")
    ap.add_argument("--deployed-debug", action="store_true",
                    help="also capture MCTS_DEBUG root Q/visits of the deployed search "
                         "(forces --workers 1)")
    ap.add_argument("--loadout-pool",
                    default=os.path.join(ROOT, "data/act3_loadouts.pt"))
    ap.add_argument("--full-heal", action="store_true", default=True)
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    if args.pilot == "value" and not args.run_value_path:
        raise SystemExit("--pilot value requires --run-value-path")
    if args.pilot in ("prior", "search") and not args.battle_model:
        args.battle_model = os.path.join(ROOT, "checkpoints/coevolution/best_battle.pt")
    if args.battle_model and not os.path.exists(args.battle_model):
        raise SystemExit(f"battle model not found: {args.battle_model}")
    if args.deployed_debug:
        _CAPTURE_ENABLED = True
        os.environ["MCTS_DEBUG"] = "1"
        if args.workers != 1:
            print("[HEART-DISC] --deployed-debug forces --workers 1 (fd 2 capture)")
            args.workers = 1

    raw = torch.load(args.loadout_pool, map_location="cpu", weights_only=False)
    pool = list(raw.get("loadouts", raw)) if isinstance(raw, dict) else list(raw)
    pool = [x for x in pool if isinstance(x, dict)]
    print(f"[HEART-DISC] pool={len(pool)} sims={args.sims} elite_sims={args.elite_sims} "
          f"games={args.games} pilot={args.pilot} value={args.run_value_path or '-'} "
          f"deployed_debug={int(args.deployed_debug)}")

    tasks = [(20264001 + i * 3, dict(pool[i % len(pool)]), args.sims, args.elite_sims,
              args.pilot, args.run_value_path, args.probe_decisions, args.full_heal,
              args.battle_model)
             for i in range(args.games)]
    results = []
    if args.workers == 1:
        for i, task in enumerate(tasks):
            r = _run(task)
            results.append(r)
            print(f"[{i + 1:03d}/{args.games}] lo#{i % len(pool):02d} floor={r['floor']:2d} "
                  f"heart={r['reached']} win={r['win']} entry_hp={r['hp_entry']:3d} "
                  f"decisions={r['decisions']} probes={len(r['probes'])}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(_run, tasks)):
                results.append(r)
                print(f"[{i + 1:03d}/{args.games}] lo#{i % len(pool):02d} floor={r['floor']:2d} "
                      f"heart={r['reached']} win={r['win']} entry_hp={r['hp_entry']:3d} "
                      f"decisions={r['decisions']} probes={len(r['probes'])}", flush=True)

    reached = [r for r in results if r["reached"]]
    wins = sum(1 for r in reached if r["win"])
    probes = [p for r in reached for p in r["probes"]]
    deployed = [d for r in reached for d in r.get("deployed", [])]

    print("\n" + "=" * 78)
    print(f"[HEART-DISC] pilot={args.pilot} sims={args.sims}")
    print(f"  heart reached  : {len(reached)}/{len(results)}")
    print(f"  heart WINS     : {wins}/{len(reached)} = "
          f"{100.0 * wins / max(1, len(reached)):.1f}%")

    if deployed:
        n = len(deployed)
        tied = sum(1 for d in deployed if d["all_tied"])
        flat = sum(1 for d in deployed if d["no_separation"])
        dead = sum(1 for d in deployed if d["nothing_resolved"])
        rng = statistics.mean(d["q_range"] for d in deployed)
        print(f"\n  DEPLOYED SEARCH ({n} heart decisions, root Q from MCTS_DEBUG):")
        print(f"    root Q range  : mean {rng:.3f} | range < 0.01: {tied}/{n} = {_pct(tied / n)}"
              f" | range < 0.1: {flat}/{n} = {_pct(flat / n)}")
        print(f"    best Q still at the timeout floor (<= -1.5): {dead}/{n} = {_pct(dead / n)}")
        print(f"    L1(visit pattern, PUCT prior): mean {statistics.mean(d["prior_visit_l1"] for d in deployed):.3f} "
              f"(0 = the search reproduced its prior exactly)")
        print(f"    visit share of the most-visited action: mean "
              f"{statistics.mean(d['max_visit_share'] for d in deployed):.2f} "
              f"(uniform over ~{statistics.mean(len(d['actions']) for d in deployed):.1f} "
              f"actions = {statistics.mean(1.0 / len(d['actions']) for d in deployed):.2f})")
        ex = deployed[0]
        print(f"    example decision #{ex['decision']} (hp {ex['hp']}):")
        print("      action   visit  prior       Q")
        for a in ex["actions"]:
            k = str(a)
            print(f"      {a:5d} {ex['visit'][k]:6.3f} {ex['prior'][k]:6.3f} {ex['q'][k]:8.3f}")
        if flat / n > 0.5:
            print("    VERDICT: the estimator that actually chooses actions cannot separate "
                  "them -> more sims buy nothing until the heart leaf value changes.")
        else:
            print("    VERDICT: the deployed search does separate actions; the loss is "
                  "search strength / policy, not a flat value.")

    if not probes:
        return

    def mean(key):
        vals = [p[key] for p in probes if p.get(key) is not None]
        return statistics.mean(vals) if vals else float("nan")

    n = len(probes)
    acts_mean = statistics.mean(len(p["actions"]) for p in probes)
    print(f"\n  LEAF ARMS ({n} decisions probed, {mean('leaves'):.0f} leaves each, "
          f"{acts_mean:.1f} root actions):")
    print(f"    resolved leaves inside the horizon: {_pct(mean('terminal_frac'))} "
          f"(of which victories {int(sum(p['terminal_wins'] for p in probes))})")
    print(f"    root actions with NO resolved leaf : "
          f"{mean('actions_without_resolved_leaf'):.1f}/{acts_mean:.1f}")
    blind = [p for p in probes if p["range_rollout"] < 0.1]
    print(f"    rollout arm : action-mean range {mean('range_rollout'):.3f} | "
          f"range < 0.1 in {len(blind)}/{n} = {_pct(len(blind) / n)} decisions")
    print(f"    hand arm    : action-mean range {mean('range_hand'):.3f} "
          f"(unresolved leaves = 0.0, i.e. rollout_flat)")
    have_value = [p for p in probes if p["q_value"] is not None]
    if have_value:
        vblind = [p for p in have_value if p["range_value"] < 0.1]
        level = statistics.mean(statistics.mean([p["q_value"][k] for k in p["q_value"]])
                                for p in have_value)
        print(f"    run_value   : action-mean range {mean('range_value'):.3f} | "
              f"range < 0.1 in {len(vblind)}/{len(have_value)} = "
              f"{_pct(len(vblind) / len(have_value))} decisions | mean level {level:+.3f}")
        if abs(level) < 0.05:
            print("      NOTE: V is trained on remaining floors / 55, and floor 55 means zero "
                  "floors left, so at the heart it is structurally ~0 and ties every action.")
        agree = sum(1 for p in have_value if p["argmax_value"] == p["argmax_hand"])
        print(f"    argmax agreement (run_value vs hand): {agree}/{len(have_value)} = "
              f"{_pct(agree / len(have_value))}")

    first = reached[0]["probes"][:1] if reached and reached[0]["probes"] else []
    for p in first:
        print(f"\n  example leaf decision #{p['decision']} (hp {p['hp']}, "
              f"{p['leaves']} leaves, {_pct(p['terminal_frac'])} resolved):")
        print("    action   n  resolved   rollout      hand     value")
        for a in p["actions"]:
            k = str(a)
            print(f"    {a:5d} {p['per_action'][k]['n']:3d} {p['per_action'][k]['resolved']:8d} "
                  f"{p['q_rollout'][k]:11.3f} {p['q_hand'][k]:9.3f} "
                  f"{(p['q_value'][k] if p['q_value'] else float('nan')):9.3f}")

    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as fh:
            json.dump({"args": vars(args),
                       "summary": {"reached": len(reached), "wins": wins,
                                   "probes": len(probes), "deployed": len(deployed)},
                       "results": results}, fh, indent=1)
        print(f"\n  [dump] {args.dump}")


if __name__ == "__main__":
    main()
