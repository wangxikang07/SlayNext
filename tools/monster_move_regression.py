"""Monster move-sequence regression: mined real sequences vs engine rollouts.

Permanent fixture of the fidelity12 monster audit. Every monster.rs change
must pass this: the engine's sampled intent distribution (per monster, per
turn position and as chains) must resemble the sequences mined from real
games. This is the low-cost forerunner of the search-pilot charter's
prediction-vs-actual telemetry.

Real side:   obsdump.jsonl files (ObsDumper snapshots carry live intents).
             Battles are recovered as contiguous same-floor record streams.
Engine side: RustBattleEnv battles driven by random actions; per-turn intent
             class recovered from the monster-window obs (dims 44..49).

Usage:  python tools/monster_move_regression.py [min_records]
Exit 0 with a per-monster report; eyeball the distributions before/after any
monster.rs edit (and keep the printed baselines next to the change).
"""
import collections
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INST = os.path.join(ROOT, "_sts_instances")
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard
import sts_rust_engine as E  # noqa: E402


def real_sequences(min_battles=3):
    """Group dump records into battles; emit per-monster intent sequences.

    METHODOLOGY FIX (fidelity12): the five clients run IN PARALLEL and their
    records interleave in time — merging all files before battle splitting
    shredded single battles into fake fragments (the 'Guardian first-turn
    ATTACK x15' artifact). Each obsdump.jsonl belongs to ONE instance, so we
    split per file and only cut on floor change / long time gap.
    """
    seqs = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(INST, "p*", "obsdump*.jsonl"))):
        recs = []
        with open(path, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                try:
                    recs.append(json.loads(line))
                except Exception:
                    continue
        recs.sort(key=lambda r: r["t"])
        battles = []
        cur = []
        for r in recs:
            if cur and (r["t"] - cur[-1]["t"] > 8000 or r["floor"] != cur[-1]["floor"]):
                battles.append(cur)
                cur = []
            cur.append(r)
        if cur:
            battles.append(cur)

        for b in battles:
            if len(b) < min_battles:
                continue
            nmon = max(len(r["snap"]["monsters"]) for r in b)
            for mi in range(nmon):
                s = []
                name = None
                for r in b:
                    mons = r["snap"]["monsters"]
                    if mi < len(mons):
                        s.append(str(mons[mi].get("intent", "?")))
                        if name is None:
                            name = mons[mi]["name"]
                if s and name:
                    seqs[name].append(s)
    return seqs


def intent_class_from_obs(obs, mi):
    """Classify using ONLY the verified intent-flag dims (47/48/49, validated
    by first_battle_parity and the intent census). Dims 44/45 (damage/hits)
    are intentionally NOT used: unverified at encoding time, and they were the
    source of the bogus '?' class (400x on Guardian openers).

    fidelity24 audit: the real side classifies with StS's full Intent enum
    (ATTACK / ATTACK_BUFF / ATTACK_DEBUFF / DEFEND / DEFEND_BUFF / BUFF /
    DEBUFF / STRONG_DEBUFF / SLEEP / UNKNOWN / STUN), so a sim-side vocabulary
    of only {ATTACK, BUFF, DEBUFF, PASSIVE} hides exactly the boss mechanics
    this regression is supposed to catch — e.g. the Champ's Defensive Stance
    (a BUFF that also gains block, Intent.DEFEND_BUFF) and the Automaton's
    opening UNKNOWN startup turn both collapse into PASSIVE/BUFF.

    DEFEND_BUFF is therefore resolved from the buff flag (dim 48) together
    with the monster's current block (dim 43). Residual ambiguity is
    documented on purpose: the obs carries no intent-block channel and no
    sleep/stun/unknown bit, so DEFEND, STRONG_DEBUFF, SLEEP, STUN and UNKNOWN
    all still collapse into PASSIVE. Do not use those classes to judge
    fidelity — use DEFEND_BUFF, BUFF, and the attack/debuff variants.
    """
    off = 256 + mi * 50
    if obs[off + 1] < 0.5:
        return "DEAD"
    atk, buff, debuff = obs[off + 47], obs[off + 48], obs[off + 49]
    block = obs[off + 43]
    if atk > 0.5 and buff > 0.5:
        return "ATTACK_BUFF"
    if atk > 0.5 and debuff > 0.5:
        return "ATTACK_DEBUFF"
    if atk > 0.5:
        return "ATTACK"
    if buff > 0.5:
        # Intent.DEFEND_BUFF (Champ Defensive Stance, Guardian Close Up, Automaton
        # Boost) is a buff that also gains block this turn. The block appears in the
        # obs when the monster's turn resolves and stays until it is consumed, so
        # ANY block is the discriminator. A past version of this used a
        # block/50 > 0.5 threshold (i.e. > 25 block), which could never fire: Champ
        # Defensive Stance gains 15, Automaton Boost 9, Guardian Close Up 10.
        return "DEFEND_BUFF" if block > 1e-4 else "BUFF"
    if debuff > 0.5:
        return "DEBUFF"
    return "PASSIVE"  # Defend / StrongDebuff / Sleep / Stun / Unknown


def sim_sequences(monsters, deck, n_battles=400, max_turns=20):
    """Sample engine intent sequences by playing random-action battles."""
    seqs = collections.defaultdict(list)
    rng = np.random.default_rng(7)
    for b in range(n_battles):
        try:
            env = E.RustBattleEnv(deck, monsters, 1.0, b * 97 + 13, ["BurningBlood"])
        except Exception:
            continue
        obs = np.asarray(env.reset(), dtype=np.float32)
        seq = [intent_class_from_obs(obs, 0)]
        for _ in range(max_turns):
            valid = env.valid_actions()
            if not valid:
                break
            res = env.step(int(rng.choice(valid)))
            obs = np.asarray(res[0] if isinstance(res, tuple) else res, dtype=np.float32)
            if getattr(env, "is_defeat", lambda: False)() or getattr(env, "is_victory", lambda: False)():
                break
            seq.append(intent_class_from_obs(obs, 0))
        seqs[monsters[0]].append(seq)
    return seqs


def summarize(seqs, max_len=8):
    dist = collections.Counter()
    first_turn = collections.Counter()
    chains = collections.Counter()
    for s in seqs:
        for t, x in enumerate(s[:max_len]):
            dist[(t, x)] += 1
        if s:
            first_turn[s[0]] += 1
        for a, b2 in zip(s, s[1:]):
            chains[(a, b2)] += 1
    return dist, first_turn, chains


def main():
    guard()
    real = real_sequences()
    print(f"[REAL] battles mined: {sum(len(v) for v in real.values())} across {len(real)} monsters", flush=True)

    deck = ["Strike"] * 5 + ["Defend"] * 4 + ["Bash"]
    # fidelity24 audit: the boss monsters are where the sim-vs-real gap lives
    # (real deaths cluster: Automaton 12 / Collector 10 / Champ 8 at floor 33,
    # Guardian 7 / Hexaghost 6 / SlimeBoss 4 at floor 16), so the regression
    # focus must cover them, not only the Act-1 trash.
    focus = {
        "TheGuardian": ["TheGuardian"],
        "Hexaghost": ["Hexaghost"],
        "SlimeBoss": ["SlimeBoss"],
        "Champ": ["Champ"],
        "TheCollector": ["TheCollector"],
        "BronzeAutomaton": ["BronzeAutomaton", "BronzeOrb", "BronzeOrb"],
        "GremlinNob": ["GremlinNob"],
        "Lagavulin": ["Lagavulin"],
        "Cultist": ["Cultist"],
    }
    for name, mons in focus.items():
        print(f"\n===== {name} =====", flush=True)
        r_seqs = real.get(name, [])
        if r_seqs:
            rd, rf, rc = summarize(r_seqs)
            print(f"[REAL] battles={len(r_seqs)} first-turn={dict(rf)}", flush=True)
            print(f"[REAL] top chains={rc.most_common(5)}", flush=True)
        else:
            print("[REAL] no mined battles in current dumps (recollect with STSAI_OBSDUMP=1)", flush=True)
        s_seqs = sim_sequences(mons, deck)
        sd, sf, sc = summarize(s_seqs[name])
        print(f"[SIM ] battles={len(s_seqs)} first-turn={dict(sf)}", flush=True)
        print(f"[SIM ] top chains={sc.most_common(5)}", flush=True)


if __name__ == "__main__":
    main()
