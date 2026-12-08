#!/usr/bin/env python3
"""On-Device Rust MCTS Search Server for Slay the Spire Combat.

Listens on TCP localhost:18080. Accepts JSON live combat snapshots from Java Mod,
runs pure Rust MCTS (sts_rust_engine.sync_battle_mcts), and returns the optimal
action (mapped directly to SlayNext's 0..65 action space).
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import os
import socketserver
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slay_next.engine_version import guard
import sts_rust_engine as E  # noqa: E402

_ONNX_SESSION = None


def get_onnx_session():
    global _ONNX_SESSION
    if _ONNX_SESSION is None:
        try:
            import onnxruntime as ort
            model_path = ROOT / "mod" / "src" / "main" / "resources" / "ai_model.onnx"
            if not model_path.exists():
                model_path = ROOT / "mod" / "ai_model.onnx"
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            _ONNX_SESSION = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
        except Exception as e:
            print(f"[SEARCH SERVER][WARN] Failed to load ONNX session: {e}", flush=True)
            _ONNX_SESSION = False
    return _ONNX_SESSION if _ONNX_SESSION is not False else None


ACTION_DIM = 76
ACTION_END_TURN = 75
POTION_BASE = 50


def _aggregate_leaf_qs(acts, qs, temp: float = 0.5, avoid_premature_endturn: bool = False):
    if not acts:
        return ACTION_END_TURN, [0.0] * ACTION_DIM
    uniq = sorted(set(acts))
    sums = {a: [0.0, 0] for a in uniq}
    for a, q in zip(acts, qs):
        sums[a][0] += q
        sums[a][1] += 1
    mean_qs = {a: sums[a][0] / max(1, sums[a][1]) for a in uniq}

    non_endturn = [a for a in uniq if a != ACTION_END_TURN]
    if avoid_premature_endturn and non_endturn and ACTION_END_TURN in mean_qs:
        best_play = max(non_endturn, key=lambda a: mean_qs[a])
        if mean_qs[ACTION_END_TURN] - mean_qs[best_play] < 0.05:
            mean_qs[ACTION_END_TURN] = mean_qs[best_play] - 0.01

    arr = np.array([mean_qs[a] for a in uniq], dtype=np.float32)
    w = np.exp((arr - arr.max()) / max(1e-3, temp))
    w /= w.sum()
    dist = [0.0] * ACTION_DIM
    for a, ww in zip(uniq, w):
        dist[a] = float(ww)
    return uniq[int(np.argmax(w))], dist

MONSTER_NAME_MAP = {
    "Jaw Worm": "JawWorm",
    "Gremlin Nob": "GremlinNob",
    "Slime Boss": "SlimeBoss",
    "The Guardian": "TheGuardian",
    "Book of Stabbing": "BookOfStabbing",
    "Gremlin Leader": "GremlinLeader",
    "Bronze Automaton": "BronzeAutomaton",
    "The Collector": "TheCollector",
    "Torch Head": "TorchHead",
    "Orb Walker": "OrbWalker",
    "Writhing Mass": "WrithingMass",
    "Spire Growth": "SpireGrowth",
    "Giant Head": "GiantHead",
    "Time Eater": "TimeEater",
    "Awakened One": "AwakenedOne",
    "ShelledParasite": "Shelled Parasite",
    "Snake Plant": "SnakePlant",
    "Spheric Guardian": "SphericGuardian",
    "Fungi Beast": "FungiBeast",
}


def parse_card_item(item, cost_override=None):
    if isinstance(item, dict):
        cid = str(item.get("id") or item.get("name") or "")
        upg = int(item.get("upgrades") or 0)
        token = f"{cid}+{upg}" if upg > 0 else cid
        cost = int(item["cost"]) if ("cost" in item and item["cost"] is not None) else cost_override
        return (token, cost)
    elif isinstance(item, str):
        return (item, cost_override)
    return (str(item), cost_override)


def parse_card_list(raw_list, costs_list=None):
    if not raw_list:
        return []
    res = []
    for i, it in enumerate(raw_list):
        c_cost = None
        if costs_list and i < len(costs_list) and costs_list[i] is not None:
            try:
                c_cost = int(costs_list[i])
            except Exception:
                pass
        res.append(parse_card_item(it, c_cost))
    return res


def parse_snapshot_to_sync_args(game_state: dict):
    combat = game_state.get("combat_state") or {}
    snap = game_state.get("snap") or {}

    # Player HP, block, energy
    player_dict = combat.get("player") or {}
    hp = int(player_dict.get("current_hp") or snap.get("hp") or game_state.get("hp") or 80)
    max_hp = int(player_dict.get("max_hp") or snap.get("max") or game_state.get("max_hp") or 80)
    p_block = player_dict.get("block") if "block" in player_dict else (snap.get("block") if "block" in snap else game_state.get("block"))
    block = int(p_block) if p_block is not None else 0
    p_energy = player_dict.get("energy") if "energy" in player_dict else (snap.get("energy") if "energy" in snap else game_state.get("energy"))
    energy = int(p_energy) if p_energy is not None else 3
    max_energy = int(combat.get("energy_per_turn") or game_state.get("energy_max") or 3)

    # Player Powers
    p_powers_raw = player_dict.get("powers") or snap.get("powers") or []
    powers = []
    if isinstance(p_powers_raw, dict):
        for k, v in p_powers_raw.items():
            powers.append((str(k), int(v)))
    elif isinstance(p_powers_raw, list):
        for p in p_powers_raw:
            if isinstance(p, dict):
                pid = p.get("id") or p.get("name") or ""
                amt = p.get("amount", 1)
                powers.append((str(pid), int(amt)))
            elif isinstance(p, (list, tuple)) and len(p) >= 2:
                powers.append((str(p[0]), int(p[1])))
    player = (hp, max_hp, block, energy, max_energy, powers)

    # Potions
    raw_potions = game_state.get("potions") or snap.get("potions") or []
    potions = []
    for pot in raw_potions:
        if isinstance(pot, dict):
            pid = pot.get("id", "")
            if pid in ("Potion Slot", "PotionSlot", "EMPTY_POTION_SLOT", "slot", ""):
                potions.append(None)
            else:
                potions.append(str(pid))
        elif isinstance(pot, str):
            if pot in ("Potion Slot", "PotionSlot", "EMPTY_POTION_SLOT", "slot", ""):
                potions.append(None)
            else:
                potions.append(pot)
        elif pot is None:
            potions.append(None)
        else:
            potions.append(str(pot))
    while len(potions) < 3:
        potions.append(None)
    potions = potions[:3]

    # Relics
    raw_relics = game_state.get("relics") or snap.get("relics") or []
    relics = []
    for r in raw_relics:
        if isinstance(r, dict):
            rid = r.get("id") or r.get("name") or ""
            cnt = r.get("counter", -1)
            if cnt is not None and int(cnt) >= 0:
                relics.append(f'{{"id":"{rid}","counter":{cnt}}}')
            else:
                relics.append(str(rid))
        elif isinstance(r, str):
            relics.append(r)
        else:
            relics.append(str(r))

    # Piles
    hand_raw = combat.get("hand") or snap.get("hand") or []
    hand_costs = snap.get("hand_costs")
    hand = parse_card_list(hand_raw, hand_costs)

    draw_raw = combat.get("draw_pile") or snap.get("draw") or []
    draw_costs = snap.get("draw_costs")
    draw_pool = parse_card_list(draw_raw, draw_costs)

    discard_raw = combat.get("discard_pile") or snap.get("discard") or []
    discard_costs = snap.get("discard_costs")
    discard = parse_card_list(discard_raw, discard_costs)

    exhaust_raw = combat.get("exhaust_pile") or snap.get("exhaust") or []
    exhaust_costs = snap.get("exhaust_costs")
    exhaust = parse_card_list(exhaust_raw, exhaust_costs)

    # Monsters
    raw_monsters = combat.get("monsters") or snap.get("monsters") or []
    monsters = []
    monster_powers = []
    for m in raw_monsters[:4]:
        if not isinstance(m, dict):
            continue
        cur_hp = int(m.get("current_hp") or m.get("hp") or 0)
        max_hp_m = int(m.get("max_hp") or m.get("max") or max(cur_hp, 1))
        blk = int(m.get("block") or 0)
        is_gone = bool(m.get("is_gone", False))
        half_dead = bool(m.get("half_dead", False))
        alive = (cur_hp > 0) and not is_gone and not half_dead

        name = str(m.get("id") or m.get("name") or "")
        name = MONSTER_NAME_MAP.get(name, name)
        intent = str(m.get("intent") or "UNKNOWN")
        intent_dmg = int(m.get("intent_dmg") or m.get("intent_damage") or 0)
        intent_hits = int(m.get("intent_hits") or (1 if intent_dmg > 0 else 0))
        intent_block = int(m.get("intent_block") or 0)
        intent_slimed = int(m.get("intent_slimed") or 0)

        monsters.append((
            name, cur_hp, max_hp_m, blk, alive,
            intent, intent_dmg, intent_hits, intent_block, intent_slimed
        ))

        m_pow_list = []
        raw_mp = m.get("powers") or []
        if isinstance(raw_mp, dict):
            for k, v in raw_mp.items():
                m_pow_list.append((str(k), int(v)))
        elif isinstance(raw_mp, list):
            for p in raw_mp:
                if isinstance(p, dict):
                    pid = p.get("id") or p.get("name") or ""
                    amt = p.get("amount", 1)
                    m_pow_list.append((str(pid), int(amt)))
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    m_pow_list.append((str(p[0]), int(p[1])))
        monster_powers.append(m_pow_list)

    turn = int(combat.get("turn") or snap.get("turn") or game_state.get("turn") or 1)
    rng_seed = int(game_state.get("seed") or 42) & 0xFFFFFFFFFFFFFFFF

    floor = int(game_state.get("floor") or snap.get("floor") or 0)
    act = int(game_state.get("act") or snap.get("act") or (1 if floor <= 16 else (2 if floor <= 33 else (3 if floor <= 50 else 4))))
    is_hard_or_boss = game_state.get("is_hard_or_boss", snap.get("is_hard_or_boss"))
    if isinstance(is_hard_or_boss, str):
        is_hard_or_boss = is_hard_or_boss.lower() == "true"
    elif is_hard_or_boss is not None:
        is_hard_or_boss = bool(is_hard_or_boss)

    floors_to_boss = game_state.get("floors_to_boss", snap.get("floors_to_boss"))
    if floors_to_boss is not None:
        try:
            floors_to_boss = float(floors_to_boss)
        except Exception:
            floors_to_boss = None
    if floors_to_boss is None and floor > 0:
        act_boss_floor = 16 if act == 1 else (33 if act == 2 else (50 if act == 3 else 56))
        floors_to_boss = max(0.0, min(1.0, (act_boss_floor - floor) / 16.0))

    return (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss)


def process_query(req: dict) -> dict:
    cmd = req.get("cmd", "recommend")
    if cmd == "ping":
        return {"status": "ok", "msg": "pong"}

    game_state = req.get("game_state")
    if not game_state:
        return {"status": "error", "message": "missing game_state"}

    simulations = int(req.get("simulations", 50))
    t0 = time.perf_counter()
    try:
        args = parse_snapshot_to_sync_args(game_state)
        player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss = args
        sync_kwargs = {
            "floor": floor,
            "act": act,
            "is_hard_or_boss": is_hard_or_boss,
            "floors_to_boss": floors_to_boss,
        }
        sess = get_onnx_session()

        # Multi-Determinization ISMCTS (Idea 3): reduce draw-pool variance
        use_ismcts = req.get("ismcts", True)
        if use_ismcts and len(draw_pool) >= 2:
            num_dets = min(5, max(3, min(len(draw_pool), 4)))
        else:
            num_dets = 1

        sims_per_det = max(50, simulations // num_dets)

        use_neural_leaves = bool(req.get("neural_leaves", os.getenv("STSAI_NEURAL_LEAVES", "1") == "1"))
        if use_neural_leaves and sess is not None and hasattr(E, "sync_battle_leaves"):
            all_leaves = []
            all_root_obs = None

            for d in range(num_dets):
                if d == 0:
                    d_draw = draw_pool
                    d_seed = rng_seed
                else:
                    d_draw = list(draw_pool)
                    import random
                    random.Random(rng_seed + d * 10007).shuffle(d_draw)
                    d_seed = (rng_seed ^ (d * 0x9e3779b97f4a7c15)) & 0xFFFFFFFFFFFFFFFF

                d_args = (player, potions, relics, hand, d_draw, discard, exhaust, monsters, monster_powers, turn, d_seed)
                root_obs, leaves = E.sync_battle_leaves(*d_args, **sync_kwargs, n_sims=sims_per_det, horizon_turns=2, horizon_steps=12)
                if all_root_obs is None:
                    all_root_obs = root_obs
                all_leaves.extend(leaves)

            if not all_leaves:
                best_act, policy = ACTION_END_TURN, [0.0] * ACTION_DIM
            else:
                input_name = sess.get_inputs()[0].name
                val_out_name = sess.get_outputs()[1].name
                pend_indices = []
                pend_obs = [all_root_obs]
                for idx, (act, term, leaf_obs) in enumerate(all_leaves):
                    if term is None and leaf_obs:
                        pend_indices.append(idx)
                        pend_obs.append(leaf_obs)

                batch_arr = np.array(pend_obs, dtype=np.float32)
                outs = sess.run([val_out_name], {input_name: batch_arr})
                vals = outs[0].reshape(-1)
                v_root = float(vals[0])
                leaf_vals = vals[1:]
                val_map = {leaf_idx: float(leaf_vals[pos]) for pos, leaf_idx in enumerate(pend_indices)}

                qs = []
                acts = []
                for idx, (act, term, _) in enumerate(all_leaves):
                    acts.append(act)
                    if term is not None:
                        qs.append(float(term))
                    else:
                        v_leaf = val_map.get(idx, v_root)
                        qs.append(float(np.clip(v_leaf, -2.0, 3.0)))

                best_act, policy = _aggregate_leaf_qs(acts, qs, temp=0.5)
            mode_desc = f"Neural-Guided ISMCTS (D={num_dets})" if num_dets > 1 else "Neural-Guided MCTS"
        else:
            # AlphaZero PUCT: compute root policy prior from trained neural model
            policy_prior = None
            if sess is not None and hasattr(E, "sync_battle_encode") and hasattr(E, "sync_battle_valid_actions"):
                try:
                    root_args = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed)
                    root_obs = E.sync_battle_encode(*root_args, **sync_kwargs)
                    input_name = sess.get_inputs()[0].name
                    logits_out_name = sess.get_outputs()[0].name
                    logits = sess.run([logits_out_name], {input_name: np.array([root_obs], dtype=np.float32)})[0][0]
                    valid_acts = E.sync_battle_valid_actions(*root_args, **sync_kwargs)
                    if valid_acts:
                        masked = np.full(ACTION_DIM, -1e9, dtype=np.float32)
                        for a in valid_acts:
                            masked[a] = logits[a]
                        exp_l = np.exp(masked - np.max(masked[valid_acts]))
                        denom = float(np.sum(exp_l[valid_acts]))
                        if denom > 1e-6:
                            policy_prior = (exp_l / denom).tolist()
                except Exception as ex:
                    if os.getenv("STSAI_DEBUG"):
                        print(f"[SEARCH SERVER][WARN] Prior extraction failed: {ex}", flush=True)

            all_pols = []
            all_acts = []
            for d in range(num_dets):
                if d == 0:
                    d_draw = draw_pool
                    d_seed = rng_seed
                else:
                    d_draw = list(draw_pool)
                    import random
                    random.Random(rng_seed + d * 10007).shuffle(d_draw)
                    d_seed = (rng_seed ^ (d * 0x9e3779b97f4a7c15)) & 0xFFFFFFFFFFFFFFFF

                d_args = (player, potions, relics, hand, d_draw, discard, exhaust, monsters, monster_powers, turn, d_seed)
                d_act, d_pol = E.sync_battle_mcts(*d_args, **sync_kwargs, n_sims=sims_per_det, prior=policy_prior)
                all_acts.append(d_act)
                all_pols.append(d_pol)

            avg_pol = [sum(p[i] for p in all_pols) / len(all_pols) for i in range(ACTION_DIM)]
            counts = collections.Counter(all_acts)
            maj_act, maj_count = counts.most_common(1)[0]
            if maj_count > num_dets // 2:
                best_act = int(maj_act)
            else:
                best_act = int(np.argmax(avg_pol))
            policy = avg_pol
            mode_desc = f"PUCT Rust ISMCTS (D={num_dets})" if num_dets > 1 else "PUCT Rust MCTS"

        latency = round((time.perf_counter() - t0) * 1000, 2)

        return {
            "status": "ok",
            "action_id": int(best_act),
            "command": f"ACTION {best_act}",
            "desc": f"{mode_desc} action {best_act}",
            "latency_ms": latency,
            "simulations": simulations,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "message": f"{type(e).__name__}: {e}",
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


class SearchTCPHandler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            for line in self.rfile:
                line_str = line.decode("utf-8").strip()
                if not line_str:
                    continue
                try:
                    req = json.loads(line_str)
                    resp = process_query(req)
                except Exception as e:
                    resp = {"status": "error", "message": f"Malformed request: {e}"}

                out = json.dumps(resp, ensure_ascii=False) + "\n"
                self.wfile.write(out.encode("utf-8"))
                self.wfile.flush()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, OSError):
            pass


def run_server(host: str = "127.0.0.1", port: int = 18080):
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    server = socketserver.ThreadingTCPServer((host, port), SearchTCPHandler)
    mode = "Neural-Guided ISMCTS (Value Head)" if os.getenv("STSAI_NEURAL_LEAVES", "1") == "1" else "PUCT Full-Depth Rust ISMCTS"
    print(f"[SEARCH SERVER] {mode} Listening on {host}:{port} (PID: {os.getpid()})...", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[SEARCH SERVER] Shutting down...")
    finally:
        server.server_close()


def self_test():
    card = lambda name, cost: {"id": name, "name": name, "cost": cost, "upgrades": 0}
    test_req = {
        "cmd": "recommend",
        "simulations": 100,
        "game_state": {
            "seed": 42, "floor": 16, "ascension_level": 0,
            "relics": [{"id": "Burning Blood", "counter": -1}],
            "combat_state": {
                "turn": 1,
                "energy_per_turn": 3,
                "player": {"current_hp": 80, "max_hp": 80, "block": 0, "energy": 3, "powers": []},
                "hand": [card("Strike_R", 1), card("Defend_R", 1), card("Bash", 2)],
                "draw_pile": [card("Defend_R", 1)], "discard_pile": [], "exhaust_pile": [],
                "monsters": [{"id": "TheGuardian", "current_hp": 240, "max_hp": 240, "block": 0,
                              "intent": "ATTACK", "intent_dmg": 32, "intent_hits": 1, "powers": []}],
            },
        }
    }
    resp = process_query(test_req)
    print(f"[SELF-TEST 1] Response: {resp}")
    assert resp["status"] == "ok", resp
    assert 0 <= resp["action_id"] <= ACTION_END_TURN, resp
    print(f"[SELF-TEST 1] OK! Mapped action_id: {resp['action_id']} ({resp['command']}) in {resp['latency_ms']} ms")

    # Multi-card draw pile test (triggers Multi-Determinization ISMCTS)
    test_req_ismcts = copy.deepcopy(test_req)
    test_req_ismcts["game_state"]["combat_state"]["draw_pile"] = [
        card("Defend_R", 1), card("Strike_R", 1), card("Carnage", 2), card("Iron Wave", 1)
    ]
    resp_ismcts = process_query(test_req_ismcts)
    print(f"[SELF-TEST 2 (ISMCTS)] Response: {resp_ismcts}")
    assert resp_ismcts["status"] == "ok", resp_ismcts
    assert 0 <= resp_ismcts["action_id"] <= ACTION_END_TURN, resp_ismcts
    assert "ISMCTS" in resp_ismcts.get("desc", ""), resp_ismcts
    print(f"[SELF-TEST 2 (ISMCTS)] OK! Mapped action_id: {resp_ismcts['action_id']} ({resp_ismcts['command']}) in {resp_ismcts['latency_ms']} ms")


def main():
    guard()
    parser = argparse.ArgumentParser(description="STS Rust MCTS Search Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        run_server(args.host, args.port)


if __name__ == "__main__":
    main()
