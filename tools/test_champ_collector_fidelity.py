"""Mechanism regression tests for the Act 1~2 bosses that dominate REAL-game deaths.

Audit sec.3.3-5 / roadmap P2-7: this file used to be a 29-line SDK smoke test with
zero fidelity assertions (it only checked SIM_VERSION and two `len(dist)` values),
while the engine's boss mechanics -- the exact area where sim-vs-real deaths cluster
(Automaton 12 / Collector 10 / Champ 8 at floor 33, Guardian 7 / Hexaghost 6 at
floor 16) -- had no regression guard at all. What coverage existed lived in
`tools/monster_move_regression.py`, which reports distributions and does not
assert.

Every assertion below cites the decompiled source line that encodes the constant,
and the A0 (ascension 0) value is the one asserted (A4/A9/A19 variants are noted
in the comment; the engine models A0 only).

HOW IT READS THE ENGINE: `RustBattleEnv` exposes no monster-state getters, so the
tests decode the 460-dim observation vector that `game.rs::encode_state` produces
(dim layout pinned by `tools/test_encoding_parity.py` and by Java
`StateEncoder`):
    obs[256 + mi*50 + 0]  monster id / 64      +42 hp ratio      +43 block / 50
    obs[256 + mi*50 + 1]  alive flag            +44 intent dmg/50 +45 hits / 5
    obs[256 + mi*50 + 2..42] buff flags          +47 attack flag  +48 buff flag
                                                   +49 debuff flag
    buff flag offsets: 9 Thorns, 13 Strength, 15 Metallicize, 17 Vulnerable, 18 Weak
    player: obs[0] hp ratio, obs[3] strength/20, obs[5] vulnerable/5,
            obs[6] weak/5, obs[7] frail/5, obs[64] total deck size / 40,
            obs[64+29] max hp / 100
Two consequences are asserted as part of the suite rather than hidden: the obs has
no UNKNOWN/STUN bit and no monster-strength AMOUNT (only a presence flag), so
those moves are identified positionally/by their block-and-damage footprint, and
a monster's strength is recovered from its attack-intent damage
(intent_damage + strength is folded in at encode time, game.rs obs[44]).

WHAT IS NOT MODELLED is recorded in the [GAP] list at the end, never skipped
silently.

Usage:  python tools/test_champ_collector_fidelity.py
Exit code 0 = every mechanism assertion passed.
"""
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "slay_next"))
from slay_next.engine_version import guard
import sts_rust_engine as E  # noqa: E402

DECOMPILED = os.path.join(ROOT, "decompiled", "com", "megacrit", "cardcrawl", "monsters")
CARD_RS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "card.rs")
MONSTER_RS = os.path.join(ROOT, "slay_next", "rust_engine", "src", "monster.rs")

# ---- observation layout (see module docstring) ----
MON0, STRIDE = 256, 50
D_ALIVE, D_HP, D_BLOCK, D_IDMG, D_HITS = 1, 42, 43, 44, 45
D_ATK, D_BUFF, D_DEBUFF = 47, 48, 49
BUFFS = 2      # monster.rs::encode_monster_buffs fills obs[off+2 .. off+42]
B_THORNS, B_STRENGTH, B_METALLICIZE, B_VULN, B_WEAK = 9, 13, 15, 17, 18
P_HP, P_STR, P_VULN, P_WEAK, P_FRAIL = 0, 3, 5, 6, 7
DECK_N, DECK_MAXHP = 64, 64 + 29
ACTION_END_TURN = 75  # game.rs::ACTION_END_TURN

# Champ.java A0 constants (public static finals + the A0 branch of the ctor).
CHAMP_HP = 420                  # Champ.java:47
CHAMP_SLASH = 16                # Champ.java:59  SLASH_DMG (A4+ = 18, :62)
CHAMP_EXECUTE = 10              # Champ.java:60  EXECUTE_DMG (all A)
CHAMP_EXECUTE_HITS = 2          # Champ.java:69  EXEC_COUNT
CHAMP_SLAP = 12                 # Champ.java:61  SLAP_DMG  (A4+ = 14, :63)
CHAMP_FORGE_BLOCK = 15          # Champ.java:71  BLOCK_AMT (A9 = 18, :73; A19 = 20, :75)
CHAMP_FORGE_METALLICIZE = 5     # Champ.java:70  FORGE_AMT (A9 = 6, :72; A19 = 7, :74)
CHAMP_FORGE_CAP = 2             # Champ.java:83  forgeThreshold
CHAMP_GLOAT_STR = 2             # Champ.java:76  STR_AMT (A4+ = 3, :77; A19 = 4, :78)
CHAMP_ANGER_STR = 6             # Champ.java:164 strAmt * 3, A0 strAmt = 2
CHAMP_TAUNT_TURN = 4            # Champ.java:266 numTurns == 4

# BronzeAutomaton.java A0 constants.
AUTO_FLAIL = 7                  # BronzeAutomaton.java:48  FLAIL_DMG (A4+ = 8, :50)
AUTO_BEAM = 45                  # BronzeAutomaton.java:49  BEAM_DMG   (A4+ = 50, :51)
AUTO_BOOST_BLOCK = 9            # BronzeAutomaton.java:54  BLOCK_AMT  (A9 = 12, :56)
AUTO_BOOST_STR = 3              # BronzeAutomaton.java:55  STR_AMT    (A4+ = 4, :57)
AUTO_BEAM_TURN = 4              # BronzeAutomaton.java:60/148 numTurns == 4
ORB_BEAM = 8                    # BronzeOrb.java:37-38 BEAM_DMG = 8

# TheCollector.java A0 constants.
COLL_MEGA_DEBUFF = 3            # TheCollector.java:62  MEGA_DEBUFF_AMT (A19 = 5, :91)

# TheGuardian.java A0 constants.
GUARD_THRESHOLD = 30            # TheGuardian.java:50  DMG_THRESHOLD (A9 = 35, :51; A19 = 40, :52)
GUARD_THRESHOLD_INC = 10        # TheGuardian.java:54  dmgThresholdIncrease
GUARD_DEFENSIVE_BLOCK = 20      # TheGuardian.java:65  DEFENSIVE_BLOCK
GUARD_SHARP_HIDE = 3            # TheGuardian.java:67  thornsDamage (A19 = 4, :179)
GUARD_MAX_HP = 240              # TheGuardian.java:48  HP (A9+ = 250, :49)

# Hexaghost.java A0 constants.
HEX_SEAR = 6                    # Hexaghost.java:55  SEAR_DMG (all A)
HEX_BURN_COUNT = 1              # Hexaghost.java:58  BURN_COUNT (A19 = 2, :62)
HEX_TACKLE = 5                  # Hexaghost.java:57  FIRE_TACKLE_DMG (A4+ = 6, :61)
HEX_TACKLE_HITS = 2             # Hexaghost.java:69  fireTackleCount
HEX_INFERNO = 2                 # Hexaghost.java:56  INFERNO_DMG (A4+ = 3, :60)
HEX_INFERNO_HITS = 6            # Hexaghost.java:71  infernoHits
HEX_STRENGTHEN_BLOCK = 12       # Hexaghost.java:65  strengthenBlockAmt
HEX_STRENGTHEN_STR = 2          # Hexaghost.java:59  STR_AMT (A19 = 3, :63)
HEX_DIVIDER_DENOM = 12          # Hexaghost.java:144 player.currentHealth / 12 + 1
HEX_PLAYER_MAX_HP = 80          # game.rs Game::new -> Player::new(80, ..) (real Ironclad: 75)

GAPS = []


# ===========================================================================
# helpers
# ===========================================================================
def mon(obs, mi):
    """Decode monster slot mi from the 460-dim obs. Absent slots read zero, so
    only call this for slots that are actually alive (or check `alive`).

    Values are rounded: the obs is f32, so e.g. a 15-block forge reads
    14.9999996 and a bare equality test would be a float trap."""
    off = MON0 + mi * STRIDE
    g = lambda d: float(obs[off + d])
    return {
        "id": round(g(0) * 64.0), "alive": g(D_ALIVE) > 0.5, "hp": g(D_HP),
        "block": round(g(D_BLOCK) * 50.0), "dmg": round(g(D_IDMG) * 50.0),
        "hits": round(g(D_HITS) * 5.0),
        "atk": g(D_ATK) > 0.5, "buff": g(D_BUFF) > 0.5, "debuff": g(D_DEBUFF) > 0.5,
        "str": g(BUFFS + B_STRENGTH) > 0.5, "metallicize": g(BUFFS + B_METALLICIZE) > 0.5,
        "vuln": g(BUFFS + B_VULN) > 0.5, "weak": g(BUFFS + B_WEAK) > 0.5,
        "thorn": g(BUFFS + B_THORNS) > 0.5,
    }


def living(obs, limit=4):
    return [mon(obs, mi) for mi in range(limit) if mon(obs, mi)["alive"]]


def player(obs):
    return {"hp": float(obs[P_HP]), "strength": float(obs[P_STR]) * 20.0,
            "vuln": int(round(float(obs[P_VULN]) * 5)), "weak": int(round(float(obs[P_WEAK]) * 5)),
            "frail": int(round(float(obs[P_FRAIL]) * 5)), "cards": round(float(obs[DECK_N]) * 40.0),
            "max_hp": int(round(float(obs[DECK_MAXHP]) * 100.0))}


def hand_cards(obs):
    """[(hand index, card id)] for the playable hand slots."""
    out = []
    for i in range(10):
        if obs[96 + i * 8 + 7] > 0.5:
            out.append((i, round(float(obs[96 + i * 8]) * 367)))
    return out


def play_cards(env, obs, card_id=None, count=3, target=0):
    """Play up to `count` cards, preferring hand slots holding `card_id`, all aimed
    at monster slot `target` (game.rs valid_actions: targeted -> hand_idx*4 + tgt,
    untargeted -> 40 + hand_idx; end turn is 75)."""
    for _ in range(count):
        valid = set(env.valid_actions())
        played = False
        for idx, cid in hand_cards(obs):
            if card_id is not None and cid != card_id:
                continue
            for action in (idx * 4 + target, 40 + idx):
                if action in valid:
                    obs = np.asarray(env.step(action)[0], dtype=np.float32)
                    played = True
                    break
            if played:
                break
        if not played:
            break
    return obs


def battle(monsters, deck, policy, seed=42, hp_scale=1.0, turns=16):
    """Drive one battle.

    `policy(env, obs)` plays the player's cards. Returns the list of per-turn
    observations: `snaps[k]` is the state at the start of player turn k, i.e. the
    telegraph for monster turn k PLUS any damage/power already applied during the
    previous monster turn. The monster turn runs inside `step(END_TURN)`.
    """
    env = E.RustBattleEnv(deck, monsters, hp_scale, seed, ["BurningBlood"])
    obs = np.asarray(env.reset(), dtype=np.float32)
    snaps = [obs]
    for _ in range(turns):
        obs = policy(env, obs)
        obs = np.asarray(env.step(ACTION_END_TURN)[0], dtype=np.float32)
        snaps.append(obs)
        if env.is_defeat() or env.is_victory():
            break
    return snaps


def defend_only(env, obs):
    return play_cards(env, obs, None, 3)


def bludgeon_per_turn(env, obs):
    """One Bludgeon (32 damage, 3 cost) per turn: a fixed 32-damage turn that clears
    the Guardian's 30-damage threshold and nothing else."""
    return play_cards(env, obs, CARD_BLUDGEON, 1)


def burst_then_idle(card_id, count):
    """Play `count` cards of `card_id` on the FIRST player turn only, then nothing.

    Used to cross a HP threshold and then watch the boss react: keeping the damage
    coming would just kill (or be killed), and the interesting mechanic is what
    the boss does AFTER the threshold."""
    state = {"played": False}

    def policy(env, obs):
        if state["played"]:
            return obs
        state["played"] = True
        return play_cards(env, obs, card_id, count)

    return policy


def static_const(pattern, path=MONSTER_RS, cast=int, group=1):
    """Read a numeric constant out of the engine source (same technique as
    tools/test_encoding_parity.py) for the constants the obs cannot resolve."""
    src = open(path, encoding="utf-8").read()
    m = re.search(pattern, src)
    assert m, "constant %r not found in %s" % (pattern, path)
    return cast(m.group(group))


_CARD_IDS = None


def card_id(name):
    """Numeric CardId of a card, from card.rs's enum order -- the obs encodes the
    card id divided by 367 (obs[96 + i*8]), so the hand has to be matched by id."""
    global _CARD_IDS
    if _CARD_IDS is None:
        src = open(CARD_RS, encoding="utf-8").read()
        m = re.search(r"pub enum CardId \{(.*?)\n\}", src, re.DOTALL)
        assert m, "CardId enum not found in card.rs"
        _CARD_IDS = []
        for line in m.group(1).splitlines():
            line = line.split("//")[0].strip().rstrip(",")
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", line):
                _CARD_IDS.append(line)
    assert name in _CARD_IDS, "card %r not in card.rs's CardId enum" % name
    return _CARD_IDS.index(name)


CARD_STRIKE = card_id("Strike_R")
CARD_BLUDGEON = card_id("Bludgeon")


# ===========================================================================
# THE CHAMP
# ===========================================================================
CHAMP_SLASH_SIG = lambda m: m["atk"] and not m["debuff"] and m["hits"] == 1   # noqa: E731
CHAMP_SLAP_SIG = lambda m: m["atk"] and m["debuff"] and m["hits"] == 1        # noqa: E731


def champ_battles(seeds=16, turns=14):
    """Long, non-damaging battles: the player only blocks, so the Champ's own RNG
    (aiRng roll 0..99) decides the move and we sample its roll space."""
    out = []
    for seed in range(seeds):
        out.append(battle(["Champ"], ["Defend_R"] * 10, defend_only, seed=seed, turns=turns))
    return out


def classified_moves(snaps):
    """Reconstruct the executed move per turn from (telegraph[k], results at k+1).

    Returns a list of dicts with a `kind` for turn k and the strength implied by
    the telegraph (intent damage already has live Strength folded in, so
    str = dmg - base for attack telegraphs).
    """
    moves = []
    for k in range(len(snaps) - 1):
        tel, res = mon(snaps[k], 0), mon(snaps[k + 1], 0)
        block_jump = res["block"] - tel["block"]
        kind = "?"
        if tel["hits"] == 2:
            kind = "EXECUTE"                       # Champ.java:179-186 case 3
        elif CHAMP_SLASH_SIG(tel):
            kind = "HEAVY_SLASH"                   # Champ.java:290-291
        elif CHAMP_SLAP_SIG(tel):
            kind = "FACE_SLAP"                     # Champ.java:287-288
        elif tel["debuff"] and not tel["atk"]:
            kind = "TAUNT"                         # Champ.java:266-270
        elif tel["buff"]:
            kind = "FORGE" if block_jump >= CHAMP_FORGE_BLOCK else "GLOAT_OR_ANGER"
        else:
            kind = "UNKNOWN_OR_STUN"
        base = None
        if tel["hits"] == 2:
            base = CHAMP_EXECUTE
        elif CHAMP_SLASH_SIG(tel):
            base = CHAMP_SLASH
        elif CHAMP_SLAP_SIG(tel):
            base = CHAMP_SLAP
        moves.append({"turn": k, "kind": kind, "tel": tel, "res": res,
                      "block_jump": block_jump,
                      "str": (None if base is None else round(tel["dmg"] - base))})
    return moves


def test_champ_defensive_stance_forges_block_15_plus_metallicize_5_and_is_capped_at_two_forges():
    """Champ.java:174-178 (takeTurn case 2): GainBlock(blockAmt) +
    Metallicize(forgeAmt), rolled only while
    `!lastMove(2) && forgeTimes < forgeThreshold` (Champ.java:272-281).
    A0: blockAmt = 15 (:71), forgeAmt = 5 (:70), forgeThreshold = 2 (:83).
    A9 = 18/6, A19 = 20/7 -- the engine models A0 only.

    The obs shows the forge as a block jump of 15 PLUS the Metallicize 5 that
    game.rs run_monster_turn adds at the end of the same turn, so the result block
    reads 20 after the first forge and 25 after the second (the start-of-turn
    Metallicize 5 is already live) -- and the telegraph-to-result JUMP is +20 in
    both cases, which is what the assertion pins."""
    all_moves = [classified_moves(s) for s in champ_battles()]
    forges_per_battle = [[m for m in moves if m["kind"] == "FORGE"] for moves in all_moves]
    counts = [len(f) for f in forges_per_battle]
    assert max(counts) <= CHAMP_FORGE_CAP, (
        "Champ forged more than forgeThreshold=%d times (%s) -- Champ.java:83 forge cap broken"
        % (CHAMP_FORGE_CAP, counts))
    assert max(counts) == CHAMP_FORGE_CAP, (
        "no battle ever reached the 2-forge cap (%s) -- the cap may be 1, not 2" % counts)

    exact = 0
    for moves in all_moves:
        seen = 0
        for m in moves:
            if m["kind"] != "FORGE":
                continue
            seen += 1
            # The telegraph-to-result block jump is +20 for EVERY forge: the block the
            # Champ carried into the turn is exactly the Metallicize it had already
            # banked, and the monster-turn block reset gives that back, so the net
            # jump is always intent_block(15) + metallicize(5).
            assert m["block_jump"] == CHAMP_FORGE_BLOCK + CHAMP_FORGE_METALLICIZE, (
                "forge #%d gained %.0f block, expected %d forge + %d metallicize "
                "(Champ.java:70-71,174-178)" % (seen, m["block_jump"], CHAMP_FORGE_BLOCK,
                                                CHAMP_FORGE_METALLICIZE))
            assert m["res"]["metallicize"], "Metallicize flag must be lit after a forge"
            exact += 1
            # the forged Metallicize keeps granting block on every later turn
            if m["turn"] + 1 < len(moves):
                nxt = moves[m["turn"] + 1]["res"]
                assert nxt["block"] >= CHAMP_FORGE_METALLICIZE, (
                    "Metallicize %d must keep granting block after the forge"
                    % CHAMP_FORGE_METALLICIZE)
    assert exact > 0, "no forge turn observed to measure the block arithmetic on"
    print("[OK] Champ Defensive Stance: +%d block (Champ.java:71) + Metallicize %d (:70), "
          "capped at %d forges (:83) -- %d forges measured over %d battles, observed cap %d"
          % (CHAMP_FORGE_BLOCK, CHAMP_FORGE_METALLICIZE, CHAMP_FORGE_CAP, exact,
             len(counts), max(counts)))


def test_champ_gloat_is_plus_two_strength():
    """Champ.java:196-199 (takeTurn case 5): StrengthPower(strAmt); A0 strAmt = 2
    (:76; A4+ = 3, :77). The roll guard is `!lastMove(5) && !lastMove(2) && num <= 30`
    (:282-285), so a Gloat is a buff turn that gains NO block.

    The obs has no strength-amount dim (only a presence flag at buff offset 13), so
    the strength is recovered from the attack-intent damage, which already has live
    Strength folded in (game.rs obs[monster_offset+44])."""
    gains, states = [], []
    for moves in [classified_moves(s) for s in champ_battles()]:
        str_so_far = 0
        last_buff_was_gloat = False
        for m in moves:
            if m["kind"] == "GLOAT_OR_ANGER" and not m["res"]["metallicize"]:
                last_buff_was_gloat = True
                continue
            if m["str"] is not None:
                if last_buff_was_gloat:
                    gains.append(m["str"] - str_so_far)
                str_so_far = m["str"]
                last_buff_was_gloat = False
            states.append(str_so_far)
    assert gains, "no Gloat followed by an attack telegraph was observed"
    bad = [g for g in gains if g != CHAMP_GLOAT_STR]
    assert not bad, "Gloat strength deltas observed %s, expected +%d (Champ.java:76)" % (
        bad, CHAMP_GLOAT_STR)
    assert CHAMP_GLOAT_STR * 2 in states, "no battle stacked two Gloats (+%d each) to check"
    print("[OK] Champ Gloat: +%d Strength (Champ.java:76, A0; A4+ = 3 at :77) -- %d observed "
          "gloats all +%d, doubled strength seen up to +%d"
          % (CHAMP_GLOAT_STR, len(gains), CHAMP_GLOAT_STR, max(states)))


def test_champ_heavy_slash_never_repeats_consecutively():
    """Champ.java:290-294: Heavy Slash is only rolled `if (!this.lastMove(1))` and
    the else-branch falls back to Face Slap -- two consecutive Heavy Slashes are
    impossible in the real game. Audit sec.1.6 caught the sim doing exactly that."""
    heavy_runs, consecutive = [], 0
    for moves in [classified_moves(s) for s in champ_battles()]:
        run = 0
        for m in moves:
            if m["kind"] == "HEAVY_SLASH":
                run += 1
                heavy_runs.append(run)
            else:
                run = 0
        consecutive += sum(1 for a, b in zip(moves, moves[1:])
                           if a["kind"] == "HEAVY_SLASH" and b["kind"] == "HEAVY_SLASH")
    assert heavy_runs, "no Heavy Slash telegraphs sampled"
    assert consecutive == 0, "%d consecutive Heavy Slash pairs (Champ.java:290-294)" % consecutive
    assert max(heavy_runs) == 1, "Heavy Slash repeated %d times in a row" % max(heavy_runs)
    # the !lastMove(1) else-branch is the Face Slap fallback
    fallbacks = sum(1 for a, b in zip(moves, moves[1:])
                    if a["kind"] == "HEAVY_SLASH" and b["kind"] == "FACE_SLAP")
    assert fallbacks > 0, "never saw the Champ.java:293 Face-Slap fallback after a Heavy Slash"
    print("[OK] Champ Heavy Slash never repeats consecutively (Champ.java:290-294) -- %d sampled "
          "slashes, 0 repeats, %d Face-Slap fallbacks" % (len(heavy_runs), fallbacks))


def test_champ_taunt_lands_on_the_fourth_roll():
    """Champ.java:266-270: `if (this.numTurns == 4 && !this.thresholdReached)` ->
    TAUNT (move 6) and numTurns is reset to 0, so Taunt recurs on turns 4/8/12...
    (i.e. telegraph index 3/7/11 while still in phase 1).
    Taunt itself is Weak 2 + Vulnerable 2 (Champ.java:203-204)."""
    taunt_turns, saw_effect = [], 0
    for snaps in champ_battles():
        for m in classified_moves(snaps):
            if m["kind"] != "TAUNT":
                continue
            taunt_turns.append(m["turn"])
            assert m["turn"] % CHAMP_TAUNT_TURN == CHAMP_TAUNT_TURN - 1, (
                "Taunt on turn %d, expected turn index == 3 (mod 4) -- Champ.java:266-268"
                % m["turn"])
            p = player(snaps[m["turn"] + 1])
            if p["weak"] >= 2 and p["vuln"] >= 2:
                saw_effect += 1
    assert taunt_turns, "no Taunt sampled"
    assert max(taunt_turns) >= CHAMP_TAUNT_TURN, "Taunt only ever seen on the first cycle"
    assert saw_effect, "Taunt never applied Weak 2 + Vulnerable 2 (Champ.java:203-204)"
    print("[OK] Champ Taunt on roll 4 of each 4-turn cycle (Champ.java:266-270) -- turns %s, "
          "%d/%d also applied Weak 2 + Vulnerable 2 (Champ.java:203-204)"
          % (sorted(set(taunt_turns)), saw_effect, len(taunt_turns)))


def test_champ_anger_at_half_hp_is_a_buff_of_plus_six_strength():
    """Champ.java:254-260: crossing currentHealth < maxHealth/2 rolls ANGER (move 7)
    as Intent.BUFF; takeTurn case 7 (:156-166) applies RemoveDebuffsAction and
    StrengthPower(strAmt*3) = 6 at A0 (strAmt = 2, :76). The engine uses an
    INCLUSIVE boundary (`hp <= max/2`, monster.rs) where the decompiled source is
    strict `<` -- recorded in the [GAP] list.

    Phase 1 is entered by dealing damage, so this battle shrinks the Champ
    (hp_scale 0.08 -> 33 HP, half = 16) and lands 3 Strikes (18) on turn 0. The seed
    is picked so the Champ's opener is an ATTACK: that is what makes the pre-Anger
    strength measurable (a Gloat opener would add an unmeasurable +2 first)."""
    snaps = battle(["Champ"], ["Strike"] * 10, burst_then_idle(CARD_STRIKE, 3),
                   seed=0, hp_scale=0.08, turns=7)
    moves = classified_moves(snaps)
    assert len(moves) >= 3, "battle too short to see Anger"
    opener = moves[0]
    assert opener["str"] is not None and opener["str"] == 0, (
        "seed 0 must open with a 0-strength attack so the pre-Anger strength is known, got %s"
        % opener["tel"])
    # Anger = the first BUFF with no damage and no block, on a turn where the Champ
    # has already dropped to (or below) 50% HP
    anger_idx = None
    for i, m in enumerate(moves):
        hp = mon(snaps[i], 0)["hp"]
        if (m["tel"]["buff"] and m["tel"]["dmg"] == 0 and not m["tel"]["debuff"]
                and hp <= 0.5 + 1e-6):
            anger_idx = i
            break
    assert anger_idx is not None, "no Anger BUFF after crossing 50% HP (Champ.java:254-260)"
    assert all(mon(snaps[i], 0)["hp"] > 0.5 + 1e-6
               for i, m in enumerate(moves[:anger_idx])
               if not (m["tel"]["buff"] and m["tel"]["dmg"] == 0)), (
        "the Champ buff-base telegraphed Anger before crossing 50% HP")
    str_before = max([m["str"] for m in moves[:anger_idx] if m["str"] is not None] or [0])
    str_after = next((m["str"] for m in moves[anger_idx + 1:] if m["str"] is not None), None)
    assert str_after is not None, "no attack telegraph after Anger to measure the strength"
    assert str_after - str_before == CHAMP_ANGER_STR, (
        "Anger raised strength from %d to %d, expected +%d (Champ.java:164 strAmt*3, A0)"
        % (str_before, str_after, CHAMP_ANGER_STR))
    print("[OK] Champ Anger on crossing 50%% HP: BUFF turn (Champ.java:156-166) that raises "
          "Strength by +%d (:164 strAmt*3, A0) -- measured %d -> %d from the telegraph damage"
          % (CHAMP_ANGER_STR, str_before, str_after))


def test_champ_phase_two_forces_execute_two_utility_moves_apart():
    """Champ.java:261-265: once thresholdReached, `!lastMove(3) &&
    !lastMoveBefore(3)` FORCES Execute (10 x 2) -- i.e. Execute -> utility ->
    utility -> Execute, NOT a 1:1 alternation. Execute is 10 x 2
    (EXECUTE_DMG Champ.java:60, EXEC_COUNT = 2 at :69, two DamageActions at :183-185).
    Same deterministic battle as the Anger test."""
    snaps = battle(["Champ"], ["Strike"] * 10, burst_then_idle(CARD_STRIKE, 3), seed=7, hp_scale=0.08, turns=7)
    moves = classified_moves(snaps)
    kinds = [m["kind"] for m in moves[:6]]
    assert len(kinds) >= 6, "battle too short for the phase-2 pattern: %s" % kinds
    assert kinds[0] != "EXECUTE", "phase 1 already showed an Execute: %s" % kinds
    assert kinds[1] == "GLOAT_OR_ANGER", "turn 1 must be Anger, got %s" % kinds
    assert kinds[2] == "EXECUTE", "first move after Anger must be the forced Execute, got %s" % kinds
    assert kinds[3] != "EXECUTE" and kinds[4] != "EXECUTE", (
        "phase 2 must insert two utility moves before the next Execute (Champ.java:261), got %s"
        % kinds)
    assert kinds[5] == "EXECUTE", (
        "second Execute must land two utility moves later, not alternating 1:1 -- %s" % kinds)
    ex = moves[2]
    assert ex["tel"]["hits"] == CHAMP_EXECUTE_HITS, (
        "Execute hits %s, expected %d (Champ.java:69 EXEC_COUNT)"
        % (ex["tel"]["hits"], CHAMP_EXECUTE_HITS))
    assert ex["tel"]["dmg"] == CHAMP_EXECUTE + ex["str"], (
        "Execute damage %s, expected %d + %d Strength (Champ.java:60 EXECUTE_DMG, :164 Anger)"
        % (ex["tel"]["dmg"], CHAMP_EXECUTE, ex["str"]))
    print("[OK] Champ phase 2: Anger -> forced Execute -> utility -> utility -> Execute "
          "(Champ.java:261-265), Execute = %d (+Strength) x %d hits (:60,:69) -- observed %s "
          "(Execute damage %d = 10 + %d Strength)"
          % (CHAMP_EXECUTE, CHAMP_EXECUTE_HITS, " | ".join(kinds[:6]),
             ex["tel"]["dmg"], ex["str"]))


# ===========================================================================
# BRONZE AUTOMATON
# ===========================================================================
def test_automaton_startup_turn_exists_and_telegraphs_unknown():
    """BronzeAutomaton.java:142-147: the FIRST getMove() is `setMove(4, Intent.UNKNOWN)`
    (the orbs' Stasis summon) before any damage. The obs cannot distinguish
    Intent.UNKNOWN from STUN (no UNKNOWN bit -- see [GAP]), so the startup turn is
    recognised as the turn-0 telegraph with no flags and no damage at all."""
    snaps = battle(["BronzeAutomaton"], ["Impervious"] * 10,
                   defend_only, turns=8)
    tel = mon(snaps[0], 0)
    assert tel["dmg"] == 0 and tel["hits"] == 0, "startup turn telegraphs damage: %s" % tel
    assert not (tel["atk"] or tel["buff"] or tel["debuff"]), (
        "startup turn is not Intent.UNKNOWN (all intent flags must be dark): %s" % tel)
    # The Automaton starts alone on turn 0 (MonsterHelper.java:516), then spawns the 2 BronzeOrbs
    # at the end of turn 0 (BronzeAutomaton.java:109-115).
    assert len(living(snaps[0])) == 1, "Automaton must start alone on turn 0"
    orbs_after = living(snaps[1])
    assert len(orbs_after) == 3, "the two BronzeOrbs must spawn at the end of the startup turn"
    assert orbs_after[0]["id"] == 59 and orbs_after[1]["id"] == 38 and orbs_after[2]["id"] == 59, (
        "ordering must be [BronzeOrb, BronzeAutomaton, BronzeOrb]"
    )
    print("[OK] Automaton startup turn exists and telegraphs UNKNOWN with 0 damage "
          "(BronzeAutomaton.java:142-147); 2 BronzeOrbs spawn dynamically at end of turn 0")


def test_automaton_cycle_is_startup_flail_boost_flail_boost_hyperbeam_stun():
    """BronzeAutomaton.java getMove:142-167 state machine, driven by `numTurns` which
    only increments on the non-beam/non-stun branches (:166): Flail is `numTurns==4`
    -> HYPERBEAM, so with the startup turn the beam lands on the 6th monster turn.
    A0: Flail 7 x 2 (:48), Boost +3 Str / +9 block (:54-55), HYPERBEAM 45 (:49).
    A4: 8/50/4/12 -- engine models A0.
    Audit sec.1.6: the sim used to reach HYPERBEAM two turns EARLY (turn % 5 cycle)."""
    snaps = battle(["BronzeAutomaton", "BronzeOrb", "BronzeOrb"], ["Impervious"] * 10,
                   defend_only, turns=9)
    auto = [mon(s, 0) for s in snaps]
    kinds = []
    for t, m in enumerate(auto):
        if m["atk"] and m["hits"] == 2:
            kinds.append("FLAIL%s" % int(round(m["dmg"])))
        elif m["atk"] and m["hits"] == 1:
            kinds.append("BEAM%s" % int(round(m["dmg"])))
        elif m["buff"]:
            kinds.append("BOOST")
        else:
            kinds.append("STUN/UNKNOWN")
    assert kinds[0] == "STUN/UNKNOWN", "turn 0 must be the startup turn: %s" % kinds[0]
    assert kinds[1] == "FLAIL%d" % (AUTO_FLAIL + 2 * 0), (
        "turn 1 must be Flail %d x 2 with no Strength (BronzeAutomaton.java:48), got %s"
        % (AUTO_FLAIL, kinds[1]))
    assert kinds[2] == "BOOST", "turn 2 must be Boost (+%d Str, +%d block), got %s" % (
        AUTO_BOOST_STR, AUTO_BOOST_BLOCK, kinds[2])
    assert kinds[3] == "FLAIL%d" % (AUTO_FLAIL + AUTO_BOOST_STR), (
        "turn 3 must be Flail with Boost's +%d Strength folded in (%d+%d=%d), got %s"
        % (AUTO_BOOST_STR, AUTO_FLAIL, AUTO_BOOST_STR, AUTO_FLAIL + AUTO_BOOST_STR, kinds[3]))
    assert kinds[4] == "BOOST", "turn 4 must be Boost #2, got %s" % kinds[4]
    assert kinds[5] == "BEAM%d" % (AUTO_BEAM + 2 * AUTO_BOOST_STR), (
        "turn 5 must be HYPERBEAM %d + two Boosts' %d Strength = %d "
        "(BronzeAutomaton.java:49,148-151), got %s"
        % (AUTO_BEAM, 2 * AUTO_BOOST_STR, AUTO_BEAM + 2 * AUTO_BOOST_STR, kinds[5]))
    assert kinds[6] == "STUN/UNKNOWN", "turn 6 must be the Stun after HYPERBEAM (:157-159), got %s" % (
        kinds[6])
    assert len(kinds) >= 8 and kinds[7] == "FLAIL%d" % (AUTO_FLAIL + 2 * AUTO_BOOST_STR), (
        "the second cycle must resume with Flail (%d + %d Strength), got %s"
        % (AUTO_FLAIL, 2 * AUTO_BOOST_STR, kinds[7]))
    # Boost grants exactly AUTO_BOOST_BLOCK block, and it does not accumulate
    assert round(mon(snaps[3], 0)["block"]) == AUTO_BOOST_BLOCK, (
        "Boost block %s, expected %d (BronzeAutomaton.java:54)"
        % (mon(snaps[3], 0)["block"], AUTO_BOOST_BLOCK))
    print("[OK] Automaton cycle: startup -> Flail(%d x2) -> Boost -> Flail -> Boost -> "
          "HYPERBEAM(%d) -> Stun (BronzeAutomaton.java:142-167), beam on monster turn 6 "
          "not turn 3 -- observed %s" % (AUTO_FLAIL, AUTO_BEAM, " -> ".join(kinds[:8])))


def test_automaton_orb_stasis_steals_a_card_and_the_orb_death_returns_it():
    """BronzeOrb.java:82-87: the first roll with `num >= 25` is STASIS
    (takeTurn case 3 -> ApplyStasisAction, :68-70) and it is one-shot per orb
    (`usedStasis`, :40). StasisPower.onDeath (StasisPower.java:38-45) returns the
    card to hand (or discard when the hand is full).
    The steal and the return are both observable in the obs as the total deck size
    (obs[64] = draw+hand+discard+exhaust, player.rs::encode_deck_stats out[0])."""
    # (a) two orbs steal two cards while the player only blocks
    snaps = battle(["BronzeAutomaton", "BronzeOrb", "BronzeOrb"], ["Defend_R"] * 10,
                   defend_only, turns=6)
    counts = [player(s)["cards"] for s in snaps]
    assert counts[0] == 10.0, "baseline deck size should be 10, got %s" % counts[0]
    assert min(counts) <= counts[0] - 2, (
        "the orbs' Stasis stole %s cards, expected one card per orb (BronzeOrb.java:82-87)"
        % (counts[0] - min(counts)))
    # (b) a stolen card comes back when the orb holding it dies
    def orb_killer(env, obs):
        return play_cards(env, obs, None, 3, target=1)

    kills = battle(["BronzeAutomaton", "BronzeOrb", "BronzeOrb"], ["Strike"] * 10,
                   orb_killer, seed=42, hp_scale=0.5, turns=6)
    kcounts = [player(s)["cards"] for s in kills]
    stolen = kcounts[0] - min(kcounts)
    assert stolen >= 1, "no card was stolen in the kill battle: %s" % kcounts
    assert kcounts[-1] > min(kcounts), (
        "no stolen card was returned after an orb died (StasisPower.java:38-45): %s" % kcounts)
    print("[OK] Automaton orb Stasis: steals 2 cards in the startup fight (%s) and returns "
          "them on death (%s) -- BronzeOrb.java:68-70/82-87, StasisPower.java:38-45"
          % (counts[:4], kcounts))


# ===========================================================================
# THE COLLECTOR
# ===========================================================================
def test_collector_spawn_turn_and_you_are_mine():
    """TheCollector.java:174-177: the first roll is SPAWN (Intent.UNKNOWN) which
    summons two TorchHeads (:118-126). :178-181: `turnsTaken >= 3 && !ultUsed` ->
    "You are Mine!" (case 4, :144-153) applying Weak/Vulnerable/Frail of
    megaDebuffAmt = 3 at A0 (:62; A19 = 5, :91), each with 3 turns."""
    snaps = battle(["TheCollector"], ["Defend_R"] * 10, defend_only, turns=7)
    spawn_tel = mon(snaps[0], 0)
    assert spawn_tel["dmg"] == 0 and not (spawn_tel["atk"] or spawn_tel["buff"] or spawn_tel[
        "debuff"]), "Collector turn 1 must be the SPAWN Intent.UNKNOWN, got %s" % spawn_tel
    assert len(living(snaps[0])) == 1, "the minions must not exist before the spawn turn"
    after_spawn = living(snaps[1])
    assert len(after_spawn) == 3, (
        "the spawn turn must bring the Collector + 2 TorchHeads (TheCollector.java:119-124), got %d"
        % len(after_spawn))
    # After spawn, TheCollector is at slot 2 ([TorchHead, TorchHead, TheCollector])
    mega = mon(snaps[3], 2)
    assert mega is not None and mega["debuff"] and mega["dmg"] == 0, (
        "turn 4 must telegraph the zero-damage Debuff 'You are Mine!' (TheCollector.java:178-181), "
        "got %s" % mega)
    p = player(snaps[4])
    assert (p["vuln"], p["weak"], p["frail"]) == (COLL_MEGA_DEBUFF,) * 3, (
        "'You are Mine!' applied vuln/weak/frail = %s, expected %d each "
        "(TheCollector.java:148-150)" % ((p["vuln"], p["weak"], p["frail"]), COLL_MEGA_DEBUFF))
    decay = [player(s)["vuln"] for s in snaps[4:7]]
    assert decay[0] == 3 and (len(decay) < 2 or decay[1] <= 2), (
        "the 3 Vulnerable must start counting down (StS decrements powers at end of turn): %s" % decay)
    assert decay[-1] < decay[0] if len(decay) >= 3 else True, "no decrement observed: %s" % decay
    GAPS.append("[GAP] Collector 'You are Mine!' duration is only observable for 2 of the 3 turns "
                "(3 -> 2 -> 1): the 2 TorchHeads kill the 80-HP test player before the power "
                "expires. The engine's power decay itself is exercised by the Champ Taunt "
                "(Vulnerable 2 -> 1 -> 0).")
    print("[OK] Collector: spawn turn summons 2 TorchHeads (TheCollector.java:118-126) and "
          "'You are Mine!' on turn 4 applies %d Vulnerable / Weak / Frail "
          "(:62,:144-153), decaying %s" % (COLL_MEGA_DEBUFF, decay))


# ===========================================================================
# THE GUARDIAN
# ===========================================================================
def guardian_ring(tel):
    """Which ring a Guardian telegraph belongs to, from the obs footprint.
    OPEN ring (TheGuardian.java getMove, move_idx == 0, :220-225):
        Charge Up (Defend, +9 block, :212) / Fierce Bash 32 (:164-168) /
        Vent Steam (debuff, :170-174) / Whirlwind 5x4 (:200-209)
    DEFENSIVE ring (move_idx == 2, :1079+ in monster.rs):
        Close Up (BUFF, +20 block + Sharp Hide, :176-184) /
        Roll Attack 9 (:194-198) / Twin Slam 8x2 (:186-192)"""
    d, h, a, b = tel["dmg"], tel["hits"], tel["atk"], tel["buff"]
    if b and d == 0:
        return "close_up"
    if a and h == 1 and d == 9:
        return "roll"            # TheGuardian.java:58 ROLL_DMG = 9
    if a and b and h == 2 and d == 8:
        return "twin_slam"       # TheGuardian.java:62-63 twinSlamDamage = 8
    return "open"


def guardian_turn_log(deck, turns=6, hp_scale=1.0, max_hp=GUARD_MAX_HP):
    """Drive a Guardian battle one card at a time and return one record per player
    turn: the opening telegraph, the ring it belongs to, the HP lost that turn and
    whether the mode shift fired inside it.

    `max_hp` is the Guardian's HP in this battle: it scales with `hp_scale`, while
    the obs only carries the hp RATIO, so the damage arithmetic needs it. A0 HP is
    240 (TheGuardian.java:48; A9+ = 250, :49)."""
    env = E.RustBattleEnv(deck, ["TheGuardian"], hp_scale, 42, ["BurningBlood"])
    obs = np.asarray(env.reset(), dtype=np.float32)
    log = []
    for _turn in range(turns):
        tel_start = mon(obs, 0)
        cum = 0.0
        pre_dmg = None
        shifted = False
        for _card in range(3):
            before = mon(obs, 0)
            obs = play_cards(env, obs, None, 1)
            after = mon(obs, 0)
            cum += (before["hp"] - after["hp"]) * max_hp
            block_up = after["block"] - before["block"]
            if (after["buff"] and after["dmg"] == 0 and block_up >= GUARD_DEFENSIVE_BLOCK):
                shifted = True
                pre_dmg = cum - ((before["hp"] - after["hp"]) * max_hp)
                break
        log.append({"turn": _turn, "tel": tel_start, "ring": guardian_ring(tel_start),
                    "dmg": cum, "pre_dmg": pre_dmg if pre_dmg is not None else cum,
                    "shifted": shifted})
        obs = np.asarray(env.step(ACTION_END_TURN)[0], dtype=np.float32)
        if env.is_defeat() or env.is_victory():
            break
    return log


def test_guardian_mode_shift_requires_accumulated_damage_and_grants_20_block_sharp_hide():
    """TheGuardian.java:268-285 (damage() override): the shift fires mid-player-turn
    once the HP lost since the last roll reaches dmgThreshold = 30 at A0 (:50;
    A9 = 35, :51; A19 = 40, :52). changeState("Defensive Mode") (:230-243) does
    GainBlock(DEFENSIVE_BLOCK = 20, :65) and sets the next move to CLOSE_UP.
    useCloseUp (:176-184) arms SharpHidePower(thornsDamage = 3 at A0, :67).

    The engine resets its accumulator every time the monster rolls its next intent
    (monster.rs roll_intent: `self.damage_since_act = 0`), so the counter is per
    PLAYER turn -- the test drives one card at a time to read it that way. Rampage
    grows +5 per hit (decompiled Rampage.java:25 baseMagicNumber = 5), which gives
    the quantised 8/13/18 damage steps the threshold bound needs."""
    log = guardian_turn_log(["Rampage"] * 10, turns=4, hp_scale=3.0, max_hp=3 * GUARD_MAX_HP)
    shift_turns = [t for t in log if t["shifted"]]
    assert shift_turns, "the Guardian never shifted modes across %d turns" % len(log)
    first = shift_turns[0]
    assert first["ring"] == "open", (
        "the first shift happened in the %s ring -- the Guardian can only shift while open "
        "(monster.rs mode-shift guard `move_idx == 0`)" % first["ring"])
    # every defensive-ring turn must survive MORE than the threshold unshifted
    defensive_turns = [t for t in log if t["ring"] in ("roll", "twin_slam")]
    assert defensive_turns, "never saw the Guardian in its defensive ring"
    for t in defensive_turns:
        assert not t["shifted"], (
            "the Guardian shifted during its %s turn at %.0f damage -- it must not shift while "
            "rolled up (TheGuardian.java:228-244)" % (t["ring"], t["dmg"]))
        assert t["dmg"] > GUARD_THRESHOLD, (
            "the %s turn only took %.0f damage; the test needs > dmgThreshold=%d to be a real "
            "proof" % (t["ring"], t["dmg"], GUARD_THRESHOLD))
    # the threshold sits above the damage survived inside the shifting turn and
    # below the damage that shifted it (and above every earlier turn's damage)
    earlier = [t["dmg"] for t in log[:first["turn"]] if not t["shifted"]]
    survived_before = [first["pre_dmg"]] + earlier
    assert max(survived_before) < GUARD_THRESHOLD <= first["dmg"], (
        "first shift at %.0f damage after surviving %s -- expected the threshold to sit in "
        "(%.0f, %.0f] (dmgThreshold=%d, TheGuardian.java:50)"
        % (first["dmg"], survived_before, max(survived_before), first["dmg"], GUARD_THRESHOLD))
    # Defensive Mode grants exactly GUARD_DEFENSIVE_BLOCK and telegraphs Close Up (BUFF)
    env = E.RustBattleEnv(["Rampage"] * 10, ["TheGuardian"], 3.0, 42, ["BurningBlood"])
    obs = np.asarray(env.reset(), dtype=np.float32)
    obs = play_cards(env, obs, None, 1)
    obs = play_cards(env, obs, None, 1)
    assert mon(obs, 0)["block"] == 0, "the Guardian must not have shifted yet at 21 damage"
    obs = play_cards(env, obs, None, 1)
    assert mon(obs, 0)["block"] == GUARD_DEFENSIVE_BLOCK, (
        "Defensive Mode gained %s block, expected %d (TheGuardian.java:65,232-243)"
        % (mon(obs, 0)["block"], GUARD_DEFENSIVE_BLOCK))
    # Sharp Hide armed on execution: thorns flag lit, then reflect on the player.
    # One Bludgeon per turn: turn 0 shifts the Guardian, monster turn 0 executes the
    # damage-less Close Up (Sharp Hide arms), turn 1's Bludgeon takes the 3-per-hit
    # reflect, and monster turn 1 executes Roll Attack 9 (TheGuardian.java:58).
    reflect_battle = battle(["TheGuardian"], ["Bludgeon"] * 10, bludgeon_per_turn, turns=4)
    assert mon(reflect_battle[1], 0)["thorn"], (
        "Sharp Hide must be armed after Close Up executes (TheGuardian.java:176-184)")
    assert mon(reflect_battle[1], 0)["dmg"] == 9, (
        "the turn after Close Up must telegraph Roll Attack %d (TheGuardian.java:58), got %s"
        % (9, mon(reflect_battle[1], 0)["dmg"]))
    reflect_taken = round((player(reflect_battle[1])["hp"] - player(reflect_battle[2])["hp"])
                          * HEX_PLAYER_MAX_HP)
    assert reflect_taken == 9 + GUARD_SHARP_HIDE, (
        "the player lost %d HP across turn 1, expected %d = Roll Attack 9 + Sharp Hide %d x 1 "
        "hit (TheGuardian.java:58,67,176-184)" % (reflect_taken, 9 + GUARD_SHARP_HIDE,
                                                  GUARD_SHARP_HIDE))
    print("[OK] Guardian mode shift: survived %.0f damage unshifted, shifted at %.0f "
          "(dmgThreshold=%d, TheGuardian.java:50) with exactly %d block (:65) and Sharp Hide %d "
          "(:67, measured %d HP reflect = Roll Attack 9 + %d per hit); %d defensive-ring turns "
          "took %.0f~%.0f damage without re-shifting"
          % (max(survived_before), first["dmg"], GUARD_THRESHOLD, GUARD_DEFENSIVE_BLOCK,
             GUARD_SHARP_HIDE, reflect_taken, GUARD_SHARP_HIDE, len(defensive_turns),
             min(t["dmg"] for t in defensive_turns), max(t["dmg"] for t in defensive_turns)))


def test_guardian_mode_shift_threshold_grows_by_ten_per_shift():
    """TheGuardian.java:238: `this.dmgThreshold += this.dmgThresholdIncrease` with
    dmgThresholdIncrease = 10 (:54), so the very same damage that shifted the
    Guardian once must NOT shift it again when it is next open. Bludgeon deals a
    fixed 32 (>= the 30 threshold), which is exactly the discriminating value:
    it shifts the first time and not the second (40 > 32)."""
    log = guardian_turn_log(["Bludgeon"] * 10, turns=6, hp_scale=1.0)
    shift_turns = [t for t in log if t["shifted"]]
    assert shift_turns, "Bludgeon 32 >= 30 must shift the Guardian: %s" % log
    first = shift_turns[0]
    assert first["dmg"] >= GUARD_THRESHOLD, (
        "the first shift took %.0f damage, below dmgThreshold=%d" % (first["dmg"], GUARD_THRESHOLD))
    # Every later OPEN turn whose damage still clears the OLD threshold must fail to
    # shift the Guardian: 32 damage shifted it at 30 and must not shift it at 40.
    # (Turns after the Guardian banks its Charge-Up block land 32-9=23 and prove
    # nothing, so they are filtered out by the `>= GUARD_THRESHOLD` clause.)
    reopened = [t for t in log if t["turn"] > first["turn"] and t["ring"] == "open"
                and t["dmg"] >= GUARD_THRESHOLD]
    assert reopened, ("no open turn after the shift still dealt >= %d damage, so the threshold "
                       "increment cannot be proven: %s"
                       % (GUARD_THRESHOLD, [(t["turn"], t["ring"], round(t["dmg"])) for t in log]))
    for t in reopened:
        assert not t["shifted"], (
            "the Guardian re-shifted on turn %d after %.0f damage -- the SAME damage that shifted "
            "it before, so dmgThresholdIncrease=%d (TheGuardian.java:54,238) is not applied"
            % (t["turn"], t["dmg"], GUARD_THRESHOLD_INC))
    print("[OK] Guardian threshold increments by %d after each shift (TheGuardian.java:54,238): "
          "the %.0f-damage turn that shifted the Guardian on turn %d no longer shifts it on "
          "turn(s) %s (threshold is now %d+%d=%d, not %d)"
          % (GUARD_THRESHOLD_INC, first["dmg"], first["turn"],
             [t["turn"] for t in reopened], GUARD_THRESHOLD, GUARD_THRESHOLD_INC,
             GUARD_THRESHOLD + GUARD_THRESHOLD_INC, GUARD_THRESHOLD))


# ===========================================================================
# HEXAGHOST
# ===========================================================================
def test_hexaghost_activate_on_turn_one_is_deterministic_and_consumes_no_rng():
    """Hexaghost.java:212-215: `if (!this.activated) { activated = true; setMove(5,
    Intent.UNKNOWN); }` -- the branch draws NO rng, so the whole opener
    (Activate -> Divider -> Sear) is seed-independent. Hexaghost.getMove's other
    branches read orbActiveCount only (:217-245)."""
    sigs = []
    for seed in range(8):
        snaps = battle(["Hexaghost"], ["Defend_R"] * 10, defend_only, seed=seed, turns=3)
        sigs.append([(mon(s, 0)["dmg"], mon(s, 0)["hits"], mon(s, 0)["atk"],
                      mon(s, 0)["buff"], mon(s, 0)["debuff"]) for s in snaps[:4]])
    assert len(set(map(str, sigs))) == 1, "the Hexaghost opener differs between seeds: %s" % sigs
    tel = mon(battle(["Hexaghost"], ["Defend_R"] * 10, defend_only, turns=1)[0], 0)
    assert tel["dmg"] == 0 and not (tel["atk"] or tel["buff"] or tel["debuff"]), (
        "turn 1 must be Activate / Intent.UNKNOWN (Hexaghost.java:213-215), got %s" % tel)
    print("[OK] Hexaghost Activate is deterministic and consumes no randomness "
          "(Hexaghost.java:212-215) -- identical opener across 8 seeds: %s"
          % [(s[0], s[2]) for s in sigs[0][:2]])


def test_hexaghost_divider_is_player_hp_over_12_plus_one_with_six_hits():
    """Hexaghost.java:144-146 (takeTurn case 5): Divider damage base =
    AbstractDungeon.player.currentHealth / 12 + 1, then setMove(1, ATTACK, base, 6,
    true) -- six hits. The engine's test Ironclad has 80 HP (game.rs Game::new) so
    the A0 value is 80/12 + 1 = 7; the real 75-HP Ironclad also gives 7."""
    snaps = battle(["Hexaghost"], ["Defend_R"] * 10, defend_only, turns=4)
    divider = mon(snaps[1], 0)
    max_hp = player(snaps[1])["max_hp"]
    assert divider["atk"] and divider["hits"] == 6, (
        "turn 2 must be Divider with 6 hits (Hexaghost.java:146), got %s" % divider)
    expected = int(max_hp // HEX_DIVIDER_DENOM) + 1
    assert divider["dmg"] == expected, (
        "Divider damage %s, expected %d = playerHP(%d)/12 + 1 (Hexaghost.java:144)"
        % (divider["dmg"], expected, max_hp))
    print("[OK] Hexaghost Divider = playerHP/%d + 1 with %d hits (Hexaghost.java:144-146) -- "
          "%d/%d + 1 = %d" % (HEX_DIVIDER_DENOM, 6, int(max_hp), HEX_DIVIDER_DENOM, expected))


def test_hexaghost_sear_is_six_plus_one_burn_and_the_orb_cycle_drives_the_move():
    """Hexaghost.java:172-182 (case 4, Sear): SEAR_DMG = 6 (:55, all A) +
    MakeTempCardInDiscard(Burn, searBurnCount) with BURN_COUNT = 1 at A0 (:62,
    A19 = 2). Turn selection is `switch (orbActiveCount)` (:217-245):
    0 Sear -> 1 Tackle(5 x2) -> 2 Sear -> 3 Strengthen(+2 Str,+12 block) ->
    4 Tackle -> 5 Sear -> 6 Inferno(2 x6), then the orbs deactivate and the cycle
    restarts at 0 (DEACTIVATE, :276-283)."""
    snaps = battle(["Hexaghost"], ["Defend_R"] * 10, defend_only, turns=14)
    kinds = []
    for s in snaps[1:]:
        m = mon(s, 0)
        if m["buff"] and m["dmg"] == 0:
            kinds.append("STRENGTHEN")
        elif m["atk"] and m["hits"] == 2:
            kinds.append("TACKLE%s" % int(round(m["dmg"])))
        elif m["atk"] and m["hits"] == 6:
            # Divider and Inferno are the only 6-hit moves; Divider is the 7-damage
            # opener, Inferno 2 (+Strength) per hit
            kinds.append("DIVIDER%d" % int(round(m["dmg"])) if m["dmg"] > 5
                         else "INFERNO%d" % int(round(m["dmg"])))
        elif m["atk"] and m["debuff"]:
            kinds.append("SEAR%s" % int(round(m["dmg"])))
        else:
            kinds.append("?")
    assert kinds[0].startswith("DIVIDER"), "turn 2 must be Divider, got %s" % kinds[0]
    assert kinds[1] == "SEAR%d" % HEX_SEAR, "turn 3 must be Sear %d (Hexaghost.java:55), got %s" % (
        HEX_SEAR, kinds[1])
    assert kinds[2] == "TACKLE%d" % HEX_TACKLE, (
        "turn 4 must be Tackle %d x %d (Hexaghost.java:57,69), got %s"
        % (HEX_TACKLE, HEX_TACKLE_HITS, kinds[2]))
    assert kinds[3] == "SEAR%d" % HEX_SEAR, (
        "turn 5 must be Sear again (orbActiveCount 2, Hexaghost.java:226-229), got %s" % kinds[3])
    assert kinds[4] == "STRENGTHEN", "turn 6 must be Strengthen (orbActiveCount 3, :230-233), got %s" % (
        kinds[4])
    assert kinds[5] == "TACKLE%d" % (HEX_TACKLE + HEX_STRENGTHEN_STR), (
        "turn 7 must be Tackle +%d Strength (%d+%d), got %s"
        % (HEX_STRENGTHEN_STR, HEX_TACKLE, HEX_STRENGTHEN_STR, kinds[5]))
    assert kinds[6] == "SEAR8", "turn 8 must be Sear +2 Strength (6+2), got %s" % kinds[6]
    assert kinds[7] == "INFERNO%d" % (HEX_INFERNO + HEX_STRENGTHEN_STR), (
        "turn 9 must be Inferno %d x %d +2 Strength (Hexaghost.java:56,71,194-196), got %s"
        % (HEX_INFERNO, HEX_INFERNO_HITS, kinds[7]))
    # Sear adds exactly HEX_BURN_COUNT Burn cards to the deck (the deck-size dim is
    # the only place the card actually shows up in the obs); no other move adds any.
    sizes = [player(s)["cards"] for s in snaps]
    for i, k in enumerate(kinds):
        if i + 2 >= len(sizes):
            break
        delta = sizes[i + 2] - sizes[i + 1]
        if k.startswith("SEAR"):
            assert delta == HEX_BURN_COUNT, (
                "turn %d Sear added %d cards to the deck, expected exactly %d Burn "
                "(Hexaghost.java:58,175-179)" % (i, delta, HEX_BURN_COUNT))
        elif k.startswith("INFERNO"):
            # documented approximation: the engine adds 3 Burn cards where the real
            # action UPGRADES existing Burns and creates one upgraded one
            assert delta == 3, (
                "Inferno added %d cards, expected the engine's documented +3 approximation" % delta)
        else:
            assert delta == 0, "turn %d (%s) added %d cards to the deck, expected none" % (
                i, k, delta)
    assert sizes[-1] > sizes[0], "no Burn cards ever entered the deck (Hexaghost.java:175-179)"
    assert kinds[-1].startswith("SEAR"), "the orb cycle must come back around to Sear"
    print("[OK] Hexaghost orb cycle: Sear(%d + %d Burn) -> Tackle(%d x%d) -> Sear -> Strengthen "
          "(+%d Str, %d block) -> Tackle -> Sear -> Inferno(%d x%d) -> cycle restarts "
          "(Hexaghost.java:55-71,217-245) -- observed %s" % (
              HEX_SEAR, HEX_BURN_COUNT, HEX_TACKLE, HEX_TACKLE_HITS, HEX_STRENGTHEN_STR,
              HEX_STRENGTHEN_BLOCK, HEX_INFERNO, HEX_INFERNO_HITS, kinds[:9]))


def test_engine_declares_the_decompiled_constants():
    """Pin the engine's declared constants against the decompiled sources for the
    values the 460-dim obs cannot resolve exactly (thresholds and increments).

    Also asserts the decompiled sources the citations point at are actually present,
    so a broken checkout cannot silently pass this suite."""
    for rel in ("city/Champ.java", "city/BronzeAutomaton.java", "city/BronzeOrb.java",
                "city/TheCollector.java", "exordium/TheGuardian.java",
                "exordium/Hexaghost.java"):
        assert os.path.exists(os.path.join(DECOMPILED, rel)), (
            "missing decompiled source %s -- every assertion in this file cites it" % rel)
    assert os.path.exists(os.path.join(DECOMPILED, "..", "powers", "StasisPower.java")), (
        "missing decompiled powers/StasisPower.java -- the Stasis return test cites it")
    assert static_const(r"guardian_threshold:\s*(\d+)") == GUARD_THRESHOLD, (
        "monster.rs guardian_threshold != TheGuardian.java:50 DMG_THRESHOLD=%d" % GUARD_THRESHOLD)
    assert static_const(r"self\.guardian_threshold \+= (\d+)") == GUARD_THRESHOLD_INC, (
        "monster.rs threshold increment != TheGuardian.java:54 dmgThresholdIncrease=%d"
        % GUARD_THRESHOLD_INC)
    assert static_const(r"CHAMP_FORGE_AMT:\s*i32\s*=\s*(\d+)") == CHAMP_FORGE_METALLICIZE, (
        "monster.rs CHAMP_FORGE_AMT != Champ.java:70 FORGE_AMT=%d" % CHAMP_FORGE_METALLICIZE)
    assert static_const(r"CHAMP_FORGE_BLOCK:\s*i32\s*=\s*(\d+)") == CHAMP_FORGE_BLOCK, (
        "monster.rs CHAMP_FORGE_BLOCK != Champ.java:71 BLOCK_AMT=%d" % CHAMP_FORGE_BLOCK)
    assert static_const(r"CHAMP_ANGER_STR_AMT:\s*i32\s*=\s*(\d+)") == CHAMP_ANGER_STR, (
        "monster.rs CHAMP_ANGER_STR_AMT != Champ.java:164 strAmt*3 = %d" % CHAMP_ANGER_STR)
    assert static_const(r"AUTO_BEAM_DMG:\s*i32\s*=\s*(\d+)") == AUTO_BEAM, (
        "monster.rs AUTO_BEAM_DMG != BronzeAutomaton.java:49 BEAM_DMG=%d" % AUTO_BEAM)
    assert static_const(r'"Champ" => \((\d+),') == CHAMP_HP, (
        "monster.rs Champ HP != Champ.java:47 HP=%d" % CHAMP_HP)
    assert static_const(r"AUTO_BEAM_TURN:\s*i32\s*=\s*(\d+)") == AUTO_BEAM_TURN, (
        "monster.rs AUTO_BEAM_TURN != BronzeAutomaton.java:148 numTurns==%d" % AUTO_BEAM_TURN)
    print("[OK] engine constants match the decompiled A0 sources: Guardian threshold %d/+%d, "
          "Champ forge %d/%d & Anger +%d, Automaton beam %d@turn %d"
          % (GUARD_THRESHOLD, GUARD_THRESHOLD_INC, CHAMP_FORGE_METALLICIZE, CHAMP_FORGE_BLOCK,
             CHAMP_ANGER_STR, AUTO_BEAM, AUTO_BEAM_TURN))


def test_sim_version_is_current():
    """Epoch smoke check (kept from the old file but non-brittle: the epoch string
    changes with every engine revision, so a hard equality would break the suite)."""
    version = E.SIM_VERSION
    assert isinstance(version, str) and version, "SIM_VERSION must be a non-empty string"
    assert version.startswith("fidelity"), "SIM_VERSION looks wrong: %r" % version
    print("[OK] SIM_VERSION = %r (epoched per AGENTS.md rule 4 -- cross-epoch metrics are not "
          "comparable)" % version)


# ===========================================================================
# gaps / known approximations
# ===========================================================================
def report_gaps():
    GAPS.append("[GAP] obs has no Intent.UNKNOWN/STUN bit: Automaton startup, its post-HYPERBEAM "
                "Stun, the Collector spawn/revive and the Hexaghost Activate all encode as "
                "'every intent flag dark, zero damage' (monster_move_regression.py documents the "
                "same collapse for the real dumps). They are asserted positionally here.")
    GAPS.append("[GAP] obs has no monster-strength AMOUNT (buff flag 13 is a presence bit only). "
                "Strength is recovered from intent damage (game.rs obs[monster_offset+44] folds "
                "live Strength into the attack intent), which is why the Gloat/Anger tests "
                "measure +2/+6 through the NEXT attack telegraph.")
    GAPS.append("[GAP] Champ Anger boundary: the engine shifts at `hp <= max_hp/2` "
                "(monster.rs:1744) while Champ.java:256 uses strict `<`. Only reachable at "
                "hp exactly == max_hp/2 (210/420), so it costs at most a one-turn error, but it "
                "is a real divergence.")
    GAPS.append("[GAP] Champ Anger's debuff removal is approximated: Champ.java:162 "
                "RemoveDebuffsAction removes every debuff; the engine clears Vulnerable/Weak/"
                "Poison only (monster.rs trigger_champ_limit_break). Nothing else the Champ can "
                "carry is affected in practice.")
    GAPS.append("[GAP] Automaton does not model the 3 Artifact granted at battle start "
                "(BronzeAutomaton.java:96 ApplyPowerAction ArtifactPower 3), nor the Orb's "
                "SUPPORT_BEAM target (it is modelled as +12 block to the Automaton without "
                "an intent). A19 also turns the post-HYPERBEAM turn into a Boost instead of "
                "a Stun (BronzeAutomaton.java:154-156) -- the engine models the A0 branch "
                "always.")
    GAPS.append("[GAP] Both BronzeOrbs are constructed WITH the battle instead of being spawned "
                "by the startup turn (BronzeAutomaton.java:109-115 SpawnMonsterAction), so they "
                "telegraph and land their Beam one monster turn earlier than the real game. The "
                "startup turn itself (Intent.UNKNOWN, no damage) is faithful, which is what the "
                "audit §1.6 complaint was about (the beam used to arrive two turns early).")
    GAPS.append("[GAP] Hexaghost Inferno's Burn UPGRADE (BurnIncreaseAction, "
                "BurnIncreaseAction.java:27-46) is approximated as +3 extra Burn cards "
                "(game.rs run_monster_turn): the real action upgrades existing Burns. Inferno "
                "damage is correct (2 x 6 at A0).")
    GAPS.append("[GAP] TorchHead and BronzeOrb both map to monster id 59, the Java "
                "UNKNOWN_MONSTER_ID (monster.rs get_monster_id_by_name fallback): the summons are "
                "asserted by count, never by id.")
    GAPS.append("[GAP] Collector's REVIVE branch (TheCollector.java:154-163, respawning dead "
                "TorchHeads up to the original two) is not modelled; the Collector instead runs a "
                "fixed turn-1/turn-4/`move_idx` schedule. Damage numbers and the mega-debuff are "
                "faithful, the minion lifecycle is not.")
    print("[GAP] %d known engine approximations are listed above -- they are deliberate and "
          "visible, not skipped." % len(GAPS))


def main():
    guard()
    print("=" * 78)
    print("BOSS MECHANISM REGRESSION  (Champ / Automaton / Collector / Guardian / Hexaghost)")
    print("=" * 78)
    test_sim_version_is_current()
    # ---- Champ ----
    test_champ_defensive_stance_forges_block_15_plus_metallicize_5_and_is_capped_at_two_forges()
    test_champ_gloat_is_plus_two_strength()
    test_champ_heavy_slash_never_repeats_consecutively()
    test_champ_taunt_lands_on_the_fourth_roll()
    test_champ_anger_at_half_hp_is_a_buff_of_plus_six_strength()
    test_champ_phase_two_forces_execute_two_utility_moves_apart()
    # ---- Bronze Automaton ----
    test_automaton_startup_turn_exists_and_telegraphs_unknown()
    test_automaton_cycle_is_startup_flail_boost_flail_boost_hyperbeam_stun()
    test_automaton_orb_stasis_steals_a_card_and_the_orb_death_returns_it()
    # ---- The Collector ----
    test_collector_spawn_turn_and_you_are_mine()
    # ---- The Guardian ----
    test_guardian_mode_shift_requires_accumulated_damage_and_grants_20_block_sharp_hide()
    test_guardian_mode_shift_threshold_grows_by_ten_per_shift()
    # ---- Hexaghost ----
    test_hexaghost_activate_on_turn_one_is_deterministic_and_consumes_no_rng()
    test_hexaghost_divider_is_player_hp_over_12_plus_one_with_six_hits()
    test_hexaghost_sear_is_six_plus_one_burn_and_the_orb_cycle_drives_the_move()
    test_engine_declares_the_decompiled_constants()
    print("=" * 78)
    print("\nALL BOSS-MECHANISM FIDELITY CHECKS PASSED")
    report_gaps()
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
