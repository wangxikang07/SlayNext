"""Phase 3 counterfactual MacroScorer pretraining over card pick, purge, and upgrade.

Generates paired Rust combat counterfactuals across diverse Ironclad decks
(Starter -> Act 1 -> Act 2 -> Act 3 -> Heart) using Rayon-parallel
``sts_rust_engine.batch_rollout_scores`` (exact Phase 2 ``mcts::rollout_trace``
semantics), caches the corpus cleanly, and trains Epoch 6 MacroScorer
(491-dim obs / 369-dim desc) with SNR-weighted pairwise + listwise ranking
losses and VICReg spectral collapse prevention.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import random
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import guard  # noqa: E402

# Calibrated fight ladder spanning Starter -> Act 1 -> Act 2 -> Act 3 -> Bosses
FIGHT_LADDER = [
    ["Cultist"],
    ["JawWorm"],
    ["LouseRed", "LouseGreen"],
    ["GremlinNob"],
    ["Lagavulin"],
    ["Sentry", "Sentry", "Sentry"],
    ["SlimeBoss"],
    ["Hexaghost"],
    ["TheGuardian"],
    ["SlaverBlue", "Taskmaster", "SlaverRed"],
    ["BookOfStabbing"],
    ["GremlinLeader"],
    ["TheChamp"],
    ["Automaton"],
    ["Collector"],
    ["GiantHead"],
    ["Nemesis"],
    ["TimeEater"],
    ["AwakenedOne"],
    ["Donu", "Deca"],
]

CURSES_POOL = [
    "Pain", "Regret", "Injury", "Clumsy", "Decay", "Doubt", "Normality", "AscendersBane",
]
STATUS_POOL = ["Slimed", "Wound", "Burn"]
CORE_RELIC_IDS = [
    "Burning Blood", "Vajra", "Oddly Smooth Stone", "Akabeko", "Bag of Marbles",
    "Pen Nib", "HornCleat", "Lantern", "Orichalcum", "Paper Phrog",
    "Red Skull", "Mummified Hand", "Dead Branch", "Shuriken", "Kunai",
    "Snecko Eye", "Coffee Dripper", "Cursed Key", "Brimstone", "Mark of Pain",
]

IRONCLAD_CARDS = [
    "Anger", "Armaments", "Barricade", "Bash", "Battle Trance", "Berserk",
    "Blood for Blood", "Bloodletting", "Bludgeon", "Body Slam", "Brutality",
    "Burning Pact", "Carnage", "Clash", "Cleave", "Clothesline", "Combust",
    "Corruption", "Dark Embrace", "Demon Form", "Disarm", "Double Tap",
    "Dropkick", "Dual Wield", "Entrench", "Evolve", "Exhume", "Feed",
    "Feel No Pain", "Fiend Fire", "Fire Breathing", "Flame Barrier",
    "Flex", "Ghostly Armor", "Havoc", "Headbutt", "Heavy Blade",
    "Hemokinesis", "Immolate", "Impervious", "Infernal Blade", "Inflame",
    "Intimidate", "Iron Wave", "Juggernaut", "Limit Break", "Metallicize",
    "Offering", "Perfected Strike", "Pommel Strike", "Power Through",
    "Pummel", "Rage", "Rampage", "Reaper", "Reckless Charge",
    "Rupture", "Searing Blow", "Second Wind", "Seeing Red", "Sentinel",
    "Sever Soul", "Shockwave", "Shrug It Off", "Spot Weakness", "Sword Boomerang",
    "Thunderclap", "True Grit", "Twin Strike", "Uppercut", "Warcry",
    "Whirlwind", "Wild Strike",
]
COLORLESS_CARDS = [
    "Apotheosis", "Bandage Up", "Blind", "Dark Shackles", "Deep Breath",
    "Flash of Steel", "Good Instincts", "Hand of Greed", "Master of Strategy",
    "Panacea", "Purity", "Trip",
]
DRAFT_POOL = IRONCLAD_CARDS + COLORLESS_CARDS


def _clean_card_for_rust(name: str) -> str:
    s = str(name).strip()
    if s.endswith("+1"):
        s = s[:-2] + "+"
    return s


def _paired_delta(cand_scores: list[float], base_scores: list[float]) -> tuple[float, float]:
    diffs = [a - b for a, b in zip(cand_scores, base_scores)]
    n = max(1, len(diffs))
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var / n)
    return mean, se


def _generate_tasks(n_decks: int, eval_games: int, calib_games: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    archetypes = [
        ["Bash", "Pommel Strike", "Shrug It Off", "Inflame", "Flame Barrier"],
        ["Bash", "Demon Form", "Heavy Blade", "Spot Weakness", "Shrug It Off", "Twin Strike"],
        ["Bash", "Corruption", "Feel No Pain", "Dark Embrace", "True Grit", "Shrug It Off", "Power Through"],
        ["Bash", "Barricade", "Body Slam", "Entrench", "Flame Barrier", "Shrug It Off", "Impervious"],
        ["Bash", "Offering", "Battle Trance", "Anger", "Pommel Strike", "Whirlwind", "Shockwave"],
        ["Bash", "Cleave", "Immolate", "Uppercut", "Dropkick", "Headbutt", "Armaments"],
    ]
    tasks = []
    card_cycle = list(DRAFT_POOL)
    rng.shuffle(card_cycle)
    cycle_pos = 0

    def next_cards(k: int, upg_prob: float) -> list[str]:
        nonlocal cycle_pos
        chosen = []
        seen = set()
        while len(chosen) < k:
            # 88% Ironclad pool (matches CARD_REWARD distribution), 12% Colorless (Shop/Events)
            if rng.random() < 0.88:
                c = card_cycle[cycle_pos % len(card_cycle)]
                cycle_pos += 1
                if cycle_pos % len(card_cycle) == 0:
                    rng.shuffle(card_cycle)
                if c in COLORLESS_CARDS and rng.random() < 0.70:
                    c = rng.choice(IRONCLAD_CARDS)
            else:
                c = rng.choice(COLORLESS_CARDS)
            if c in seen:
                continue
            seen.add(c)
            if rng.random() < upg_prob:
                c = c + "+"
            chosen.append(c)
        return chosen

    # Split decks evenly: 50% pure deck DEFAULT_FIGHTS calibration (matching card_value_probe),
    # 50% multi-act fights with realistic relics & 2-fight averaging (halves single-fight bias).
    for i in range(n_decks):
        pure_mode = (i % 2 == 0)
        act = 1 if i < n_decks * 0.25 else (2 if i < n_decks * 0.65 else 3)
        floor = rng.randint(1, 16) if act == 1 else (rng.randint(18, 33) if act == 2 else rng.randint(35, 51))
        n_strikes = rng.randint(2, 5)
        n_defends = rng.randint(2, 4)
        deck = ["Strike_R"] * n_strikes + ["Defend_R"] * n_defends + ["Bash"]
        if act == 1:
            n_extra = rng.randint(2, 8)
            n_relics = rng.randint(0, 2)
            upg_prob = 0.12
        elif act == 2:
            n_extra = rng.randint(7, 16)
            n_relics = rng.randint(1, 4)
            upg_prob = 0.16
        else:
            n_extra = rng.randint(11, 22)
            n_relics = rng.randint(2, 6)
            upg_prob = 0.22

        if rng.random() < 0.65:
            arch = rng.choice(archetypes)
            for _ in range(n_extra):
                c = rng.choice(arch) if rng.random() < 0.45 else rng.choice(IRONCLAD_CARDS)
                if rng.random() < upg_prob and "+" not in c:
                    c = c + "+"
                deck.append(c)
        else:
            for _ in range(n_extra):
                c = rng.choice(IRONCLAD_CARDS)
                if rng.random() < upg_prob:
                    c = c + "+"
                deck.append(c)

        if rng.random() < 0.30:
            for _ in range(rng.randint(1, 2)):
                deck.append(rng.choice(CURSES_POOL + STATUS_POOL))

        if pure_mode:
            relics = []
        else:
            relics = ["Burning Blood"] + rng.sample(CORE_RELIC_IDS[1:], k=max(0, min(5, n_relics - 1)))
        pick_cands = next_cards(6, upg_prob)

        uniq_in_deck = list(dict.fromkeys(deck))
        curses_in = [c for c in uniq_in_deck if c in CURSES_POOL or c in STATUS_POOL]
        starters_in = [c for c in uniq_in_deck if c.startswith("Strike_R") or c.startswith("Defend_R")]
        others_in = [c for c in uniq_in_deck if c not in curses_in and c not in starters_in]
        rng.shuffle(others_in)
        purge_cands = (curses_in[:2] + starters_in[:2] + others_in)[:4]

        unupg_in = [c for c in uniq_in_deck if "+" not in c and c not in CURSES_POOL and c not in STATUS_POOL]
        rng.shuffle(unupg_in)
        upg_cands = unupg_in[:4]

        keys = [1 if rng.random() < 0.35 else 0 for _ in range(3)]
        tasks.append({
            "deck_id": f"cf_{i:04d}",
            "pure_mode": pure_mode,
            "act": act,
            "floor": floor,
            "hp_ratio": 0.75 if pure_mode else round(rng.uniform(0.45, 0.98), 3),
            "gold": 144 if pure_mode else rng.randint(40, 450),
            "keys": [0, 0, 0] if pure_mode else keys,
            "deck": deck,
            "relics": relics,
            "pick_cands": pick_cands,
            "purge_cands": purge_cands,
            "upg_cands": upg_cands,
            "seed_base": seed * 1000 + i * 131,
            "calib_games": calib_games,
            "eval_games": eval_games,
        })
    return tasks


DEFAULT_PROBE_FIGHTS = [
    ["Cultist"],
    ["JawWorm"],
    ["GremlinNob"],
    ["Hexaghost"],
    ["SlimeBoss"],
    ["SlaverBlue", "Taskmaster", "SlaverRed"],
]


def generate_dataset(out_path: pathlib.Path, n_decks: int, eval_games: int,
                     calib_games: int, seed: int) -> list[dict]:
    import sts_rust_engine  # guarded in main()

    tasks = _generate_tasks(n_decks, eval_games, calib_games, seed)
    t0 = time.time()

    # Step 1: Calibrate informative fight(s) per deck in one Rayon batch
    calib_specs = []
    calib_meta = []
    for ti, t in enumerate(tasks):
        if t.get("pure_mode"):
            f_cands = DEFAULT_PROBE_FIGHTS
        else:
            act = t["act"]
            f_cands = FIGHT_LADDER[:9] if act == 1 else (FIGHT_LADDER[4:14] if act == 2 else [
                ["SlaverBlue", "Taskmaster", "SlaverRed"],
                ["BookOfStabbing"],
                ["GremlinLeader"],
                ["TheChamp"],
                ["Automaton"],
                ["GiantHead"],
                ["TimeEater"],
                ["Donu", "Deca"],
            ])
        r_deck = [_clean_card_for_rust(c) for c in t["deck"]]
        for f in f_cands:
            calib_specs.append((r_deck, f, t["relics"], t["seed_base"], calib_games))
            calib_meta.append((ti, f))

    print(f"[PRETRAIN-DATA] Calibrating {len(tasks)} decks ({len(calib_specs)} fight specs x {calib_games} games) via Rust Rayon...")
    calib_res = sts_rust_engine.batch_rollout_scores(calib_specs)
    best_fight_of = {}
    for (ti, f), scores in zip(calib_meta, calib_res):
        win = sum(1 for x in scores if x > 0.0) / max(1, len(scores))
        gap = abs(win - 0.50)
        if ti not in best_fight_of or gap < best_fight_of[ti][0]:
            best_fight_of[ti] = (gap, win, f)
    print(f"[PRETRAIN-DATA] Calibration done in {time.time() - t0:.1f}s")

    # Step 2: Evaluate base + card picks + purges + upgrades in Rayon batches
    eval_specs = []
    eval_tags = []  # (ti, kind, card_name)
    for ti, t in enumerate(tasks):
        fight = best_fight_of[ti][2]
        r_deck = [_clean_card_for_rust(c) for c in t["deck"]]
        sb = t["seed_base"] + 10007
        eval_specs.append((r_deck, fight, t["relics"], sb, eval_games))
        eval_tags.append((ti, "BASE", ""))
        for c in t["pick_cands"]:
            eval_specs.append((r_deck + [_clean_card_for_rust(c)], fight, t["relics"], sb, eval_games))
            eval_tags.append((ti, "PICK", c))
        for c in t["purge_cands"]:
            idx = next((j for j, x in enumerate(t["deck"]) if x == c), -1)
            if idx >= 0:
                rm_deck = [_clean_card_for_rust(x) for j, x in enumerate(t["deck"]) if j != idx]
                eval_specs.append((rm_deck, fight, t["relics"], sb, eval_games))
                eval_tags.append((ti, "PURGE", c))
        for c in t["upg_cands"]:
            idx = next((j for j, x in enumerate(t["deck"]) if x == c), -1)
            if idx >= 0 and "+" not in c:
                up_deck = list(r_deck)
                up_deck[idx] = _clean_card_for_rust(c + "+")
                eval_specs.append((up_deck, fight, t["relics"], sb, eval_games))
                eval_tags.append((ti, "UPG", c))

    t1 = time.time()
    print(f"[PRETRAIN-DATA] Simulating {len(eval_specs)} counterfactual specs x {eval_games} paired games...")
    eval_res = sts_rust_engine.batch_rollout_scores(eval_specs)
    print(f"[PRETRAIN-DATA] Counterfactual rollouts done in {time.time() - t1:.1f}s")

    base_scores = {}
    grouped = collections.defaultdict(list)
    for (ti, kind, cname), sc in zip(eval_tags, eval_res):
        if kind == "BASE":
            base_scores[ti] = sc
        else:
            grouped[(ti, kind)].append((cname, sc))

    records = []
    for ti, t in enumerate(tasks):
        b_sc = base_scores[ti]
        base_win = sum(1 for x in b_sc if x > 0.0) / max(1, len(b_sc))
        pick_items, purge_items, upg_items = [], [], []
        for cname, sc in grouped.get((ti, "PICK"), []):
            d, se = _paired_delta(sc, b_sc)
            pick_items.append({"card": cname, "delta": round(d, 3), "se": round(se, 3)})
        for cname, sc in grouped.get((ti, "PURGE"), []):
            d, se = _paired_delta(sc, b_sc)
            purge_items.append({"card": cname, "delta": round(d, 3), "se": round(se, 3)})
        for cname, sc in grouped.get((ti, "UPG"), []):
            d, se = _paired_delta(sc, b_sc)
            upg_items.append({"card": cname, "delta": round(d, 3), "se": round(se, 3)})
        records.append({
            "deck_id": t["deck_id"],
            "pure_mode": bool(t.get("pure_mode", False)),
            "act": t["act"],
            "floor": t["floor"],
            "hp_ratio": t["hp_ratio"],
            "gold": t["gold"],
            "keys": t["keys"],
            "deck": t["deck"],
            "relics": t["relics"],
            "fight": best_fight_of[ti][2],
            "base_win": round(base_win, 4),
            "pick_items": pick_items,
            "purge_items": purge_items,
            "upg_items": upg_items,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    print(f"[PRETRAIN-DATA] Saved {len(records)} counterfactual decks to {out_path} in {time.time() - t0:.1f}s")
    return records


def _build_obs_from_rec(rec: dict) -> list[float]:
    from slay_next.models.deck_stats import compute_deck_macro_stats, compute_deck_role_saturation
    from slay_next.training.train_coevolution import (
        BASE_OBS_DIM,
        OBS_CARD_CAP,
        OBS_DIM,
        RELIC_BASE,
        ROLE_DIM,
        STATS_DIM,
        _relic_slot,
        card_idx,
    )

    o = [0.0] * OBS_DIM
    hp_ratio = float(rec.get("hp_ratio", 0.75))
    max_hp = 80.0
    cur_hp = max_hp * hp_ratio
    o[0] = min(1.0, cur_hp / 200.0)
    o[1] = min(1.0, max_hp / 200.0)
    o[2] = min(1.0, float(rec.get("gold", 150)) / 1800.0)
    o[3] = min(1.0, float(rec.get("floor", 15)) / 60.0)
    if rec.get("pure_mode"):
        act = int(rec.get("act", 1))
        o[3] = min(1.0, (4.0 + len(rec.get("deck", []))) / 50.0)
        o[4 + (0 if act == 1 else (3 if act == 2 else 6))] = 1.0
    else:
        act = int(rec.get("act", 1))
        boss_slot = (0 if act == 1 else (3 if act == 2 else 6)) + (abs(hash(rec.get("deck_id", ""))) % 3)
        o[4 + min(9, boss_slot)] = 1.0

    deck = [str(c) for c in rec.get("deck", [])]
    for cname in deck:
        upg = cname.endswith("+") or cname.endswith("+1")
        ci = card_idx(cname)
        if 0 <= ci < OBS_CARD_CAP:
            slot = ci * 2 + (1 if upg else 0)
            o[14 + slot] = min(1.0, o[14 + slot] + 1.0 / 7.0)

    for rname in rec.get("relics", []):
        ri = _relic_slot(str(rname))
        if ri >= 0 and RELIC_BASE + ri < BASE_OBS_DIM:
            o[RELIC_BASE + ri] = 1.0

    o[BASE_OBS_DIM - 4] = min(1.0, act / 4.0)
    o[BASE_OBS_DIM:BASE_OBS_DIM + STATS_DIM] = compute_deck_macro_stats(deck)[:STATS_DIM]
    keys = rec.get("keys", [0, 0, 0])
    for ki in range(3):
        o[480 + ki] = float(keys[ki]) if ki < len(keys) else 0.0
    o[483:483 + ROLE_DIM] = compute_deck_role_saturation(deck)[:ROLE_DIM]
    return o


def _build_training_groups(records: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    from slay_next.training.train_coevolution import (
        DT_CARD,
        DT_REST,
        DT_SHOP,
        OFF_CARD,
        OFF_CARD_UPG,
        OFF_DTYPE,
        OFF_PASS,
        OFF_REST,
        OFF_SITEM,
        OFF_SPRICE,
        _blank,
        card_idx,
    )

    rng = random.Random(seed)
    rec_indices = list(range(len(records)))
    rng.shuffle(rec_indices)
    val_cut = max(20, int(0.10 * len(rec_indices)))
    val_ids = set(rec_indices[:val_cut])

    train_groups, val_groups = [], []
    for ri, rec in enumerate(records):
        obs = _build_obs_from_rec(rec)
        dest = val_groups if ri in val_ids else train_groups

        def make_card_desc(cname: str, as_shop: bool = False) -> list[float]:
            d = _blank()
            if as_shop:
                d[OFF_DTYPE + DT_SHOP] = 1.0
                d[OFF_SITEM + 0] = 1.0
                d[OFF_SPRICE] = 0.25
            else:
                d[OFF_DTYPE + DT_CARD] = 1.0
            ci = card_idx(cname)
            d[OFF_CARD + ci] = 1.0
            if "+" in cname:
                d[OFF_CARD_UPG] = 1.0
            return d

        def make_skip_desc(as_shop: bool = False) -> list[float]:
            d = _blank()
            d[OFF_DTYPE + (DT_SHOP if as_shop else DT_CARD)] = 1.0
            if as_shop:
                d[OFF_SITEM + 4] = 1.0
            else:
                d[OFF_PASS] = 1.0
            return d

        picks = rec.get("pick_items", [])
        if len(picks) >= 2:
            descs = [make_card_desc(it["card"], as_shop=False) for it in picks] + [make_skip_desc(as_shop=False)]
            vals = [float(it["delta"]) for it in picks] + [0.0]
            ses = [float(it.get("se", 5.0)) for it in picks] + [0.0]
            dest.append({"surface": "card_pick", "obs": obs, "descs": descs, "vals": vals, "ses": ses, "skip_idx": len(picks)})

            if ri % 3 == 0:
                sub = picks[:3]
                shop_descs = [make_card_desc(it["card"], as_shop=True) for it in sub]
                shop_vals = [float(it["delta"]) - 2.0 for it in sub]
                shop_ses = [float(it.get("se", 5.0)) for it in sub]
                dest.append({"surface": "shop_card", "obs": obs, "descs": shop_descs, "vals": shop_vals, "ses": shop_ses, "skip_idx": -1})

        purges = rec.get("purge_items", [])
        if len(purges) >= 2:
            p_descs, p_vals, p_ses = [], [], []
            for it in purges:
                d = _blank()
                d[OFF_DTYPE + DT_SHOP] = 1.0
                d[OFF_SITEM + 3] = 1.0
                d[OFF_SPRICE] = 0.25
                d[OFF_CARD + card_idx(it["card"])] = 1.0
                if "+" in it["card"]:
                    d[OFF_CARD_UPG] = 1.0
                p_descs.append(d)
                p_vals.append(float(it["delta"]))
                p_ses.append(float(it.get("se", 5.0)))
            dest.append({"surface": "purge", "obs": obs, "descs": p_descs, "vals": p_vals, "ses": p_ses, "skip_idx": -1})

        upgs = rec.get("upg_items", [])
        if len(upgs) >= 2:
            u_descs, u_vals, u_ses = [], [], []
            for it in upgs:
                d = _blank()
                d[OFF_DTYPE + DT_REST] = 1.0
                d[OFF_REST + 1] = 1.0
                d[OFF_CARD + card_idx(it["card"])] = 1.0
                u_descs.append(d)
                u_vals.append(float(it["delta"]))
                u_ses.append(float(it.get("se", 5.0)))
            dest.append({"surface": "upgrade", "obs": obs, "descs": u_descs, "vals": u_vals, "ses": u_ses, "skip_idx": -1})

    return train_groups, val_groups


def _group_ranking_metrics(net, groups: list[dict], device) -> dict[str, float]:
    import torch
    net.eval()
    by_surf = collections.defaultdict(lambda: {"taus": [], "top1": 0, "n": 0, "c_taus": [], "c_top1": 0, "c_n": 0})
    with torch.no_grad():
        for g in groups:
            if g["surface"] == "shop_card":
                continue
            obs_t = torch.tensor(g["obs"], dtype=torch.float32, device=device)
            sc = net.score(obs_t, g["descs"]).detach().cpu().tolist()
            vals = g["vals"]
            conc = disc = 0
            for i in range(len(vals)):
                for j in range(i + 1, len(vals)):
                    if abs(vals[i] - vals[j]) < 1e-6:
                        continue
                    p = (sc[i] - sc[j]) * (vals[i] - vals[j])
                    if p > 0:
                        conc += 1
                    elif p < 0:
                        disc += 1
            if conc + disc > 0:
                by_surf[g["surface"]]["taus"].append((conc - disc) / (conc + disc))
            best = max(range(len(vals)), key=lambda k: vals[k])
            by_surf[g["surface"]]["n"] += 1
            if sc[best] == max(sc):
                by_surf[g["surface"]]["top1"] += 1
            # Cards-only subset (matching probe_card_value.py without SKIP)
            if g["skip_idx"] >= 0 and g["skip_idx"] >= 2:
                cv = vals[:g["skip_idx"]]
                cs = sc[:g["skip_idx"]]
                cc = cd = 0
                for i in range(len(cv)):
                    for j in range(i + 1, len(cv)):
                        if abs(cv[i] - cv[j]) < 1e-6:
                            continue
                        p = (cs[i] - cs[j]) * (cv[i] - cv[j])
                        if p > 0:
                            cc += 1
                        elif p < 0:
                            cd += 1
                if cc + cd > 0:
                    by_surf[g["surface"]]["c_taus"].append((cc - cd) / (cc + cd))
                cbest = max(range(len(cv)), key=lambda k: cv[k])
                by_surf[g["surface"]]["c_n"] += 1
                if cs[cbest] == max(cs):
                    by_surf[g["surface"]]["c_top1"] += 1
    out = {}
    for s, st in sorted(by_surf.items()):
        taus = st["taus"]
        out[f"{s}_tau"] = sum(taus) / len(taus) if taus else 0.0
        out[f"{s}_top1"] = st["top1"] / max(1, st["n"])
        if st["c_n"] > 0:
            out[f"{s}_cards_tau"] = sum(st["c_taus"]) / len(st["c_taus"]) if st["c_taus"] else 0.0
            out[f"{s}_cards_top1"] = st["c_top1"] / max(1, st["c_n"])
    return out


def train_macro_scorer(records: list[dict], out_ckpt: pathlib.Path, epochs: int,
                       lr: float, batch_size: int, seed: int) -> None:
    import torch
    import torch.nn.functional as F
    from slay_next.models.macro_scorer import MacroScorer, compute_deck_vicreg_loss
    from slay_next.training.train_coevolution import DESC_DIM, OBS_DIM

    torch.manual_seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_groups, val_groups = _build_training_groups(records, seed)
    print(f"[PRETRAIN] Train groups: {len(train_groups)}, Val groups: {len(val_groups)}, Device: {device}")

    net = MacroScorer(obs_dim=OBS_DIM, desc_dim=DESC_DIM).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=8e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_score = -999.0
    best_sd = None

    for ep in range(1, epochs + 1):
        net.train()
        rng_groups = list(train_groups)
        random.shuffle(rng_groups)
        ep_loss = 0.0
        steps = 0

        for start in range(0, len(rng_groups), batch_size):
            batch = rng_groups[start:start + batch_size]
            if len(batch) < 2:
                continue

            obs_list, desc_list, slices = [], [], []
            cur = 0
            unique_obs = []
            for g in batch:
                k = len(g["descs"])
                ot = g["obs"]
                unique_obs.append(ot)
                for d in g["descs"]:
                    obs_list.append(ot)
                    desc_list.append(d)
                slices.append((cur, cur + k, g["vals"], g["ses"], g["skip_idx"]))
                cur += k

            obs_t = torch.tensor(obs_list, dtype=torch.float32, device=device)
            # Mild context/deck slot dropout augmentation to prevent memorizing individual training decks
            if obs_t.shape[0] > 0:
                slot_mask = (torch.rand((obs_t.shape[0], 280), device=device) > 0.06).float()
                obs_t[:, 14:294] = obs_t[:, 14:294] * slot_mask
                ctx_drop = (torch.rand((obs_t.shape[0], 1), device=device) > 0.15).float()
                obs_t[:, 294:472] = obs_t[:, 294:472] * ctx_drop
            desc_t = torch.tensor(desc_list, dtype=torch.float32, device=device)
            logits = net(torch.cat([obs_t, desc_t], dim=-1)).squeeze(-1)

            pair_losses = []
            list_losses = []
            scale_losses = []
            for lo, hi, vals, ses, skip_idx in slices:
                sc = logits[lo:hi]
                vt = torch.tensor(vals, dtype=torch.float32, device=device)
                st = torch.tensor(ses, dtype=torch.float32, device=device)
                k = hi - lo
                if k >= 2:
                    diff_v = vt.unsqueeze(1) - vt.unsqueeze(0)
                    pair_se = torch.sqrt(st.unsqueeze(1) ** 2 + st.unsqueeze(0) ** 2 + 4.0)
                    snr = diff_v / pair_se
                    diff_s = sc.unsqueeze(1) - sc.unsqueeze(0)
                    mask = diff_v > 0.5
                    if mask.any():
                        w = torch.clamp(diff_v[mask] / 4.5, 0.15, 3.0) * torch.clamp(snr[mask], 0.25, 2.5)
                        pl = (w * F.softplus(-diff_s[mask])).mean()
                        pair_losses.append(pl)

                    target_p = F.softmax(torch.clamp(vt, -25.0, 25.0) / 3.5, dim=0)
                    list_losses.append(-(target_p * F.log_softmax(sc, dim=0)).sum())

                    if skip_idx >= 0:
                        rel_s = sc - sc[skip_idx]
                        rel_t = torch.clamp(vt / 8.0, -3.0, 3.0)
                    else:
                        rel_s = sc - sc.mean()
                        rel_t = torch.clamp((vt - vt.mean()) / 8.0, -3.0, 3.0)
                    scale_losses.append(F.smooth_l1_loss(rel_s, rel_t))

            u_obs_t = torch.tensor(unique_obs, dtype=torch.float32, device=device)
            e_deck = net.encode_deck(u_obs_t)
            vicreg = compute_deck_vicreg_loss(e_deck, var_target=0.25)

            l_pair = torch.stack(pair_losses).mean() if pair_losses else logits.sum() * 0.0
            l_list = torch.stack(list_losses).mean() if list_losses else logits.sum() * 0.0
            l_scale = torch.stack(scale_losses).mean() if scale_losses else logits.sum() * 0.0
            loss = 0.45 * l_pair + 0.45 * l_list + 0.10 * l_scale + 0.15 * vicreg

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()

            ep_loss += float(loss.item())
            steps += 1

        sched.step()
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            vm = _group_ranking_metrics(net, val_groups, device)
            c_tau = vm.get("card_pick_cards_tau", vm.get("card_pick_tau", 0.0))
            p_tau = vm.get("purge_tau", 0.0)
            u_tau = vm.get("upgrade_tau", 0.0)
            combo = c_tau + 0.35 * p_tau + 0.25 * u_tau
            print(
                f"[PRETRAIN] ep {ep:2d}/{epochs} loss={ep_loss / max(1, steps):.4f} | "
                f"val cards_tau={c_tau:+.3f} (top1={100*vm.get('card_pick_cards_top1', 0):.1f}%) | "
                f"with_skip={vm.get('card_pick_tau', 0):+.3f} | "
                f"purge={p_tau:+.3f} ({100*vm.get('purge_top1', 0):.1f}%) | "
                f"upg={u_tau:+.3f} ({100*vm.get('upgrade_top1', 0):.1f}%)"
            )
            if combo >= best_score:
                best_score = combo
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    if best_sd is not None:
        net.load_state_dict(best_sd)
    net.cpu()
    net.eval()

    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    sd_cpu = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save({
        "net": sd_cpu,
        "ema": sd_cpu,
        "obs_dim": OBS_DIM,
        "desc_dim": DESC_DIM,
        "epoch": "epoch6-phase3-pretrain",
        "val_score": best_score,
    }, out_ckpt)
    print(f"[PRETRAIN] Saved pretrained MacroScorer to {out_ckpt} (best combo={best_score:+.3f})")


def main():
    guard()
    ap = argparse.ArgumentParser(description="Pretrain Epoch 6 MacroScorer on Rust combat counterfactuals")
    ap.add_argument("--data", default=str(ROOT / "data" / "pretrain_macro_cf.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "checkpoints" / "epoch6_pretrain" / "pretrained_macro.pt"))
    ap.add_argument("--decks", type=int, default=4200)
    ap.add_argument("--eval-games", type=int, default=64)
    ap.add_argument("--calib-games", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--train-only", action="store_true", help="Skip rollout generation and load --data")
    args = ap.parse_args()

    data_path = pathlib.Path(args.data)
    if args.train_only and data_path.is_file():
        records = [json.loads(ln) for ln in data_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"[PRETRAIN] Loaded {len(records)} cached counterfactual decks from {data_path}")
    else:
        records = generate_dataset(
            data_path,
            n_decks=args.decks,
            eval_games=args.eval_games,
            calib_games=args.calib_games,
            seed=args.seed,
        )
    train_macro_scorer(
        records,
        out_ckpt=pathlib.Path(args.out),
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
