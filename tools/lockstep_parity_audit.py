"""Lockstep Parity Audit between Java UnifiedEncoder and Rust Epoch 8 preview + route DP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slay_next.engine_version import assert_engine_matches
from slay_next.models.content_table import _parse_rust_card_enum


_POTIONS = [
    None, "FirePotion", "BlockPotion", "StrengthPotion", "SpeedPotion",
    "EnergyPotion", "ExplosivePotion", "WeakPotion", "FearPotion", "BloodPotion",
    "FruitJuice", "SmokeBomb", "DistilledChaos", "GamblersBrew",
    "DexterityPotion", "SwiftPotion", "FlexPotion",
    "BlessingOfTheForge", "LiquidMemories", "SneckoOil",
]
_RELICS = [
    "Burning Blood", "Vajra", "Anchor", "Bag of Marbles", "Oddly Smooth Stone",
    "Akabeko", "Pen Nib", "Ornamental Fan", "Necronomicon", "Orichalcum", "Paper Phrog",
    "Torii", "Tungsten Rod", "Runic Dome", "Velvet Choker", "Blue Candle",
    "Medical Kit", "Potion Belt", "Sacred Bark",
    "StrikeDummy", "TheBoot", "ChemicalX", "LizardTail",
    "MealTicket", "Cauldron", "DollysMirror",
]
_MONSTERS = [
    "Cultist", "JawWorm", "LouseNormal", "AcidSlime_M", "FungiBeast",
    "GremlinNob", "Lagavulin", "Sentries", "TheGuardian", "Hexaghost",
    "SlimeBoss", "BookOfStabbing", "BronzeAutomaton", "TimeEater",
    "GiantHead", "Reptomancer", "SpireShield", "SpireSpear", "CorruptHeart",
    "Darkling", "Looter", "Mugger", "WrithingMass", "AwakenedOne", "BronzeOrb",
]
_INTENTS = ["ATTACK", "ATTACK_DEBUFF", "ATTACK_BUFF", "BUFF", "DEBUFF", "DEFEND", "SLEEP", "UNKNOWN"]
_PLAYER_POWERS = [
    ("Strength", (-3, 8)), ("Dexterity", (-2, 6)), ("Vulnerable", (0, 4)),
    ("Weakened", (0, 4)), ("Frail", (0, 4)), ("Barricade", (0, 1)),
    ("Corruption", (0, 1)), ("Metallicize", (0, 6)), ("Plated Armor", (0, 6)),
    ("Feel No Pain", (0, 5)), ("Dark Embrace", (0, 2)), ("Double Tap", (0, 2)),
    ("No Draw", (0, 1)), ("Entangled", (0, 1)), ("Combust", (0, 5)),
    ("Demon Form", (0, 3)), ("Artifact", (0, 3)), ("Buffer", (0, 2)),
    ("Thorns", (0, 5)), ("Juggernaut", (0, 5)), ("Rage", (0, 5)),
    ("Mayhem", (0, 2)), ("Magnetism", (0, 2)), ("Pen Nib", (0, 1)),
    ("Surrounded", (0, 1)), ("TheBomb", (0, 3)),
]


def _ensure_java_compiled() -> None:
    mod_dir = ROOT / "mod"
    main_out = mod_dir / "build" / "_javac_check"
    test_out = mod_dir / "build" / "_test_check"
    main_out.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)
    cp = "lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar"
    srcs = sorted(str(p.relative_to(mod_dir)) for p in (mod_dir / "src/main/java/com/stsai").glob("*.java"))
    subprocess.run(
        ["javac", "--release", "8", "-encoding", "UTF-8", "-proc:none", "-cp", cp, "-d", "build/_javac_check"] + srcs,
        cwd=str(mod_dir),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    subprocess.run(
        [
            "javac", "--release", "8", "-encoding", "UTF-8", "-proc:none",
            "-cp", f"build/_javac_check;{cp}", "-d", "build/_test_check",
            "src/test/java/com/stsai/GoldenParityRunner.java",
        ],
        cwd=str(mod_dir),
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _generate_combat_cases(n: int, rng: random.Random) -> list[dict]:
    # Include both Ironclad core staples and full Rust CardId coverage
    all_cards = [c for c in _parse_rust_card_enum() if c != "Unknown"]
    ic_cards = all_cards[:72] + ["Pain", "Regret", "Decay", "Burn", "Wound", "Dazed", "Slimed", "Normality", "Bite"]
    cases: list[dict] = []
    for idx in range(n):
        use_dome = (idx % 5 == 0)
        asc = 20 if (idx % 4 == 1) else (11 if (idx % 4 == 2) else 0)
        hp = rng.randint(10, 85)
        max_hp = rng.randint(max(hp, 50), 100)
        energy = rng.randint(0, 5)
        max_energy = rng.randint(3, 4)
        turn = rng.randint(1, 7)
        floor = rng.randint(1, 55)
        act = 1 if floor <= 16 else (2 if floor <= 33 else (3 if floor <= 50 else 4))

        p_pows: list[list] = []
        for pname, (lo, hi) in _PLAYER_POWERS:
            if rng.random() < 0.16:
                val = rng.randint(lo, hi)
                if val != 0:
                    p_pows.append([pname, val])

        n_pot = 5 if rng.random() < 0.3 else 3
        potions = [rng.choice(_POTIONS) if rng.random() < 0.5 else None for _ in range(n_pot)]

        relics = ["Burning Blood"]
        if use_dome:
            relics.append("Runic Dome")
        if idx % 3 == 0:
            relics.append("Sacred Bark")
            if potions:
                potions[0] = rng.choice(["FirePotion", "BlockPotion", "ExplosivePotion", "BloodPotion", "EnergyPotion", "FruitJuice"])
        for r in _RELICS:
            if r not in relics and rng.random() < 0.2:
                relics.append(r)

        def make_pile(sz: int, allow_override: bool = True) -> list[list]:
            out = []
            for _ in range(sz):
                c = rng.choice(ic_cards if rng.random() < 0.85 else all_cards)
                tok = f"{c}+1" if rng.random() < 0.35 else c
                ov = rng.randint(0, 3) if (allow_override and rng.random() < 0.15) else None
                out.append([tok, ov])
            return out

        hand = make_pile(rng.randint(1, 7))
        draw_pool = make_pile(rng.randint(0, 12), allow_override=False)
        discard = make_pile(rng.randint(0, 10), allow_override=False)
        exhaust = make_pile(rng.randint(0, 6), allow_override=False)

        n_mon = rng.randint(1, 4)
        monsters = []
        for _ in range(n_mon):
            mname = rng.choice(_MONSTERS)
            intent = rng.choice(_INTENTS)
            mhp = rng.randint(8, 220)
            mmax = max(mhp, rng.randint(mhp, 260))
            idmg = rng.randint(4, 32) if "ATTACK" in intent else 0
            ihits = rng.randint(1, 3) if idmg > 0 else 0
            iblk = rng.randint(0, 15) if "DEFEND" in intent else 0
            mpows = []
            for mpn, (mlo, mhi) in [("Strength", (-2, 5)), ("Vulnerable", (0, 3)), ("Weakened", (0, 3)),
                                    ("Artifact", (0, 2)), ("Thorns", (0, 4)), ("Flight", (0, 3))]:
                if rng.random() < 0.25:
                    mv = rng.randint(mlo, mhi)
                    if mv != 0:
                        mpows.append([mpn, mv])
            if mname == "CorruptHeart":
                mpows.append(["Invincible", 200 if asc >= 19 else 300])
                mpows.append(["Beat of Death", 2 if asc >= 19 else 1])
            elif mname == "TheGuardian" and not any(pn == "Thorns" for pn, _ in mpows):
                mpows.append(["Mode Shift", 40 if asc >= 19 else (35 if asc >= 9 else 30)])
            elif mname == "GiantHead" and rng.random() < 0.5:
                mpows.append(["Slow", rng.randint(0, 4)])
            elif mname == "Darkling":
                mpows.append(["Life Link", 1])
            elif mname in ("Looter", "Mugger"):
                mpows.append(["Thievery", 20 if asc >= 17 else 15])
            elif mname in ("SlimeBoss", "AcidSlime_L", "SpikeSlime_L"):
                mpows.append(["Split", 1])
            elif mname == "AwakenedOne" and rng.random() < 0.7:
                mpows.append(["Unawakened", 1])
            elif mname == "WrithingMass":
                mpows.append(["Compulsive", 1])
            elif mname == "BronzeOrb" and rng.random() < 0.5:
                mpows.append(["Stasis", 1])
            elif mname in ("SpireShield", "SpireSpear") and rng.random() < 0.5:
                mpows.append(["BackAttack", 1])
            lm = rng.choice([-1, 1, 2, 3, 4, 5, 6, 7])
            slm = rng.choice([-1, 1, 2, 3, 4])
            monsters.append({
                "name": mname, "hp": mhp, "max_hp": mmax, "block": rng.randint(0, 15),
                "alive": True, "intent": intent, "intent_dmg": idmg, "intent_hits": ihits,
                "intent_block": iblk, "intent_slimed": 0, "powers": mpows,
                "last_move": lm, "second_last_move": slm,
            })

        cases.append({
            "mode": 1, "hp": hp, "max_hp": max_hp, "block": rng.randint(0, 25),
            "energy": energy, "max_energy": max_energy, "turn": turn, "floor": floor, "act": act,
            "ascension_level": asc,
            "player_powers": p_pows, "potions": potions, "relics": relics,
            "hand": hand, "draw_pool": draw_pool, "discard": discard, "exhaust": exhaust,
            "monsters": monsters,
        })
    return cases


def _generate_map_cases(n: int, rng: random.Random) -> list[dict]:
    cases: list[dict] = []
    for _ in range(n):
        width, height = 7, 15
        total_grid = width * height
        boss_idx = total_grid
        room_types = [0] * (total_grid + 1)
        room_types[boss_idx] = 6  # Boss
        for y in range(height):
            for x in range(width):
                idx = y * width + x
                if y == 0:
                    room_types[idx] = 0
                elif y == height - 1:
                    room_types[idx] = 2  # Rest before Boss
                elif y == 8:
                    room_types[idx] = 5  # Treasure
                else:
                    room_types[idx] = rng.choices([0, 1, 2, 3, 4], weights=[4, 2, 2, 1, 3])[0]
        edges: list[list[int]] = []
        active_top = set(rng.sample(range(width), 3))
        cur_layer = set(active_top)
        for y in range(height - 1):
            nxt_layer = set()
            for x in sorted(cur_layer):
                u = y * width + x
                for dx in (-1, 0, 1):
                    nx = x + dx
                    if 0 <= nx < width and rng.random() < 0.55:
                        v = (y + 1) * width + nx
                        edges.append([u, v])
                        nxt_layer.add(nx)
                if not any(e[0] == u for e in edges):
                    nx = x
                    edges.append([u, (y + 1) * width + nx])
                    nxt_layer.add(nx)
            cur_layer = nxt_layer
        for x in sorted(cur_layer):
            edges.append([(height - 1) * width + x, boss_idx])
        query_nodes = sorted(active_top) + [rng.choice(range(width * 3, width * 6))]
        cases.append({
            "width": width,
            "height": height,
            "room_types": room_types,
            "edges": edges,
            "query_nodes": query_nodes,
            "fire_since_elite": rng.random() < 0.5,
        })
    return cases


def run_audit(n_combat: int = 100, n_maps: int = 30, seed: int = 2026) -> tuple[int, float]:
    import sts_rust_engine as sts

    _ensure_java_compiled()
    rng = random.Random(seed)
    combats = _generate_combat_cases(n_combat, rng)
    maps = _generate_map_cases(n_maps, rng)

    mod_dir = ROOT / "mod"
    cp = "build/_test_check;build/_javac_check;lib/desktop-1.0.jar;lib/BaseMod.jar;lib/ModTheSpire.jar;lib/onnxruntime.jar"
    with tempfile.TemporaryDirectory() as tmp:
        in_p = Path(tmp) / "audit_in.json"
        out_p = Path(tmp) / "audit_out.json"
        in_p.write_text(json.dumps({"combats": combats, "maps": maps}), encoding="utf-8")
        subprocess.run(
            ["java", "-cp", cp, "com.stsai.GoldenParityRunner", "--unified-audit", str(in_p), str(out_p)],
            cwd=str(mod_dir),
            check=True,
        )
        java_out = json.loads(out_p.read_text(encoding="utf-8"))

    int_mismatches = 0
    max_abs_diff = 0.0
    worst_info = ""

    for idx, (c, jf) in enumerate(zip(combats, java_out["combats"])):
        p_tup = (c["hp"], c["max_hp"], c["block"], c["energy"], c["max_energy"], [tuple(x) for x in c["player_powers"]])
        mon_tup = [
            (m["name"], m["hp"], m["max_hp"], m["block"], m["alive"], m["intent"],
             m["intent_dmg"], m["intent_hits"], m["intent_block"], m["intent_slimed"])
            for m in c["monsters"]
        ]
        m_pows = [[tuple(p) for p in m["powers"]] for m in c["monsters"]]
        m_hist = [(m.get("last_move", -1), m.get("second_last_move", -1)) for m in c["monsters"]]
        rf = sts.sync_battle_encode_unified(
            player=p_tup,
            potions=c["potions"],
            relics=c["relics"],
            hand=[(x[0], x[1]) for x in c["hand"]],
            draw_pool=[(x[0], x[1]) for x in c["draw_pool"]],
            discard=[(x[0], x[1]) for x in c["discard"]],
            exhaust=[(x[0], x[1]) for x in c["exhaust"]],
            monsters=mon_tup,
            monster_powers=m_pows,
            turn=c["turn"],
            rng_seed=12345,
            sim_idx=0,
            floor=c["floor"],
            act=c["act"],
            monster_move_history=m_hist,
            ascension_level=c["ascension_level"],
        )
        exp_asc = float(c["ascension_level"]) / 20.0
        if abs(float(jf["tok_feats"][1][16]) - exp_asc) > 1e-6 or abs(float(rf["tok_feats"][1][16]) - exp_asc) > 1e-6:
            raise AssertionError(
                f"Combat #{idx} ascension feature mismatch: exp={exp_asc} Java={jf['tok_feats'][1][16]} Rust={rf['tok_feats'][1][16]}"
            )

        for key in ("tok_ints", "pool_ids", "cand_refs", "pw_ints", "mv_ints"):
            ja = np.asarray(jf[key], dtype=np.int64)
            ra = np.asarray(rf[key], dtype=np.int64)
            if not np.array_equal(ja, ra):
                int_mismatches += int((ja != ra).sum())
                diff_pos = np.argwhere(ja != ra)[0].tolist()
                raise AssertionError(
                    f"Combat #{idx} integer mismatch in {key} at {diff_pos}: Java={ja[tuple(diff_pos)]} Rust={ra[tuple(diff_pos)]}"
                )

        j_mask = np.asarray(jf["cand_mask"], dtype=np.float32)
        r_mask = np.asarray(rf["cand_mask"], dtype=np.float32)
        if not np.array_equal(j_mask, r_mask):
            diff_pos = np.argwhere(j_mask != r_mask).flatten().tolist()
            int_mismatches += len(diff_pos)
            raise AssertionError(f"Combat #{idx} cand_mask mismatch at {diff_pos}: Java={j_mask[diff_pos]} Rust={r_mask[diff_pos]}")

        for key in ("tok_feats", "pool_feats", "pool_counts", "cand_feats", "pw_feats", "mv_feats"):
            ra = np.asarray(rf[key], dtype=np.float32)
            ja = np.asarray(jf[key], dtype=np.float32).reshape(ra.shape)
            d = float(np.abs(ja - ra).max())
            if d > max_abs_diff:
                max_abs_diff = d
                pos = np.unravel_index(int(np.argmax(np.abs(ja - ra))), ja.shape)
                worst_info = f"combat[{idx}].{key}{list(pos)} Java={ja[pos]:.6f} Rust={ra[pos]:.6f}"

    for idx, (mp, jm) in enumerate(zip(maps, java_out["maps"])):
        rm = sts.route_dp_from_edges(
            mp["width"], mp["height"], mp["room_types"], [tuple(e) for e in mp["edges"]], mp["query_nodes"], mp["fire_since_elite"]
        )
        ja = np.asarray(jm, dtype=np.float32)
        ra = np.asarray(rm, dtype=np.float32)
        d = float(np.abs(ja - ra).max())
        if d > max_abs_diff:
            max_abs_diff = d
            pos = np.unravel_index(int(np.argmax(np.abs(ja - ra))), ja.shape)
            worst_info = f"map[{idx}].route_dp{list(pos)} Java={ja[pos]:.6f} Rust={ra[pos]:.6f}"

    if max_abs_diff >= 1e-4 or int_mismatches != 0:
        raise AssertionError(
            f"Parity audit FAILED: int_mismatches={int_mismatches}, max_abs_diff={max_abs_diff:.6e} ({worst_info})"
        )
    print(f"[PARITY-AUDIT] PASS {n_combat} combats + {n_maps} maps | int_mismatches=0 | max_abs_diff={max_abs_diff:.3e} ({worst_info})")
    return int_mismatches, max_abs_diff


def main() -> None:
    assert_engine_matches("lockstep_parity_audit")
    ap = argparse.ArgumentParser(description="Java vs Rust Epoch 8 UnifiedEncoder lockstep parity audit")
    ap.add_argument("--n-combat", type=int, default=100)
    ap.add_argument("--n-maps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    run_audit(n_combat=args.n_combat, n_maps=args.n_maps, seed=args.seed)


if __name__ == "__main__":
    main()
