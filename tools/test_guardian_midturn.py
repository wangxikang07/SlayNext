"""fidelity14 V2 behavioral test: Guardian mode shift must fire MID-PLAYER-TURN.

Sequence under test (decompiled TheGuardian.damage() override):
  1. Player deals >= 30 cumulative HP damage within ONE turn (Bludgeon 32).
  2. IMMEDIATELY (same turn, before end-turn): intent flips to BUFF (Close Up
     telegraph) and monster block gains +20.
  3. The scheduled open attack is CANCELLED: ending the turn executes Close Up
     (zero damage to the player) and arms Sharp Hide.
  4. On the NEXT player turn attacks reflect 3 damage, and the telegraph shows
     Roll Attack (ATTACK flag).

PASS criteria over >=5 flipped battles: flip observed mid-turn in 100%,
end-turn player damage 0 in 100%, reflect observed on the next turn >= once.
"""
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from slay_next.engine_version import guard
guard()
import numpy as np
import sts_rust_engine as E

OFF = 256
END_TURN = 75


def flags(o):
    return (o[OFF + 47] > 0.5, o[OFF + 48] > 0.5, o[OFF + 49] > 0.5)  # atk, buff, debuff


def player_hp(o):
    return o[0]  # obs[0] = hp/maxHp (verify empirically below)


def run_battle(seed):
    deck = ["Bludgeon"] * 4 + ["Strike"] * 4
    env = E.RustBattleEnv(deck, ["TheGuardian"], 1.0, seed, [])
    obs = np.asarray(env.reset(), dtype=np.float32)
    log = {"flip_midturn": False, "flip_block_gain": 0.0, "closeup_no_dmg": None,
           "reflect_seen": False, "roll_telegraph": False}
    hp_before = obs[0]
    block_before = obs[OFF + 2]
    flipped = False
    for step in range(40):
        valid = env.valid_actions()
        if not valid:
            break
        if not flipped:
            plays = [a for a in valid if a != END_TURN]
            if not plays:
                break
            obs, r, done, info = env.step(plays[0])
            obs = np.asarray(obs, dtype=np.float32)
            if done:
                break
            atk, buff, debuff = flags(obs)
            if buff and not atk:
                flipped = True
                log["flip_midturn"] = True
                log["flip_block_gain"] = float(obs[OFF + 2] - block_before)
        else:
            # End the turn: Close Up must execute with ZERO player damage.
            hp_at_end = obs[0]
            obs, r, done, info = env.step(END_TURN)
            obs = np.asarray(obs, dtype=np.float32)
            if done:
                break
            # obs is now the next player turn (Close Up executed)
            log["closeup_no_dmg"] = float(obs[0] - hp_at_end)
            atk, buff, debuff = flags(obs)
            log["roll_telegraph"] = bool(atk and not buff)
            # Attack once: Sharp Hide must reflect 3.
            hp_now = obs[0]
            plays = [a for a in env.valid_actions() if a != END_TURN]
            if plays:
                obs2, r2, d2, i2 = env.step(plays[0])
                obs2 = np.asarray(obs2, dtype=np.float32)
                if not d2 and obs2[0] < hp_now:
                    log["reflect_seen"] = True
            break
    return log


flips = 0
results = []
for seed in range(24):
    r = run_battle(seed)
    if r["flip_midturn"]:
        flips += 1
        results.append(r)
        print(f"seed {seed}: {r}")

print(f"\nflipped battles: {flips}/24")
if results:
    midturn = sum(1 for r in results if r["flip_midturn"])
    nodmg = sum(1 for r in results if r["closeup_no_dmg"] == 0.0)
    refl = sum(1 for r in results if r["reflect_seen"])
    roll = sum(1 for r in results if r["roll_telegraph"])
    blocks = [r["flip_block_gain"] for r in results]
    print(f"mid-turn flip: {midturn}/{len(results)}")
    print(f"close-up zero damage: {nodmg}/{len(results)}")
    print(f"sharp-hide reflect seen: {refl}/{len(results)}")
    print(f"roll telegraph after close-up: {roll}/{len(results)}")
    print(f"block gain at flip (normalized): min {min(blocks):.3f} max {max(blocks):.3f}")
    ok = (midturn == len(results) and nodmg == len(results)
          and refl >= 1 and roll >= 1 and flips >= 5)
    print("VERDICT:", "PASS" if ok else "FAIL")
else:
    print("VERDICT: FAIL (no flips observed — is Bludgeon in the deck names?)")
