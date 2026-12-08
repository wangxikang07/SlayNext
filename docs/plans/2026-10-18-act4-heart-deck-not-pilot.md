# Act-4 heart: the wall is the DECK, not the pilot (negative results + the measurement that flips it)

**Date**: 2026-10-18 night
**Epoch**: `fidelity36-act4-heart-epoch2`
**Companion**: `2026-10-18-act4-entry-state-fidelity.md` (the full-HP entry fix)

---

## 1. What was tried

| # | Experiment | Result |
|---|---|---|
| 1 | Dense Act-4 reverse curriculum: 3000 games, `--scaffold-act4-prob 0.6`, `--act4-entry-hp full`, 12 workers, batch 64, `--mcts-sims 25` | **1773 Act-4 branch episodes, 77 heart wins = 4.34%**, flat from batch 1 (3.0%) to batch 47 (4.3%). Act-1/2/3 training EMAs *improved* (95.1/82.9/68.3) but the search-caliber floor did not (39.87 vs 39.83 at start). |
| 2 | Strong end-game decks (3 hand-built fixtures: Demon Form scaling, Barricade+Entrench+Body Slam, Strength+Reaper; 12 good relics, full HP) | **0/36 heart wins.** Shield & Spear 36/36. |
| 3 | Pure prior-free MCTS pilot, 300 sims (`tools/probe_heart_search.py`) | **0/16** |
| 4 | Pure prior-free MCTS pilot, 2000 sims | **0/8** |
| 5 | Decision-level trace (`tools/trace_heart_fight.py`) | Pilot plays Demon Form, then spends a turn dumping 5 statuses (it had bought Medical Kit at the floor-53 shop), takes an unblocked 37 (Echo 45 − 8 block), dies around turn 5 with the heart at ~89%. |
| 6 | **Replay of the 4 loadouts that produced all 6 heart wins in the original 24-loadout pool** | **6/12 = 50% heart wins**, same weights, same harness. |

## 2. The finding

`P(heart | Act 4)` is **deck-dominated**, not pilot-dominated:

* decks with a draw engine + scaling: `SneckoEye` (3 of the 4 winners) or `Apotheosis`, plus `DemonForm+` (4/4 winners) and `Reaper+`/`Impervious+` → **~50%** heart wins;
* the median Act-3-clear deck (5 cards/turn, no scaling power, 24-35 cards) → **0%** (0/74 on 20 other loadouts, 0/90 on a disjoint 18-loadout held-out pool).

Why this explains every other observation:

* more Act-4 episodes cannot help, because you cannot pilot a 5-card-hand, no-scaling deck through 750 HP under a 300/turn damage cap and 40-45 damage swings — the fight is a *deck check*;
* a bigger search cannot help for the same reason (0/8 at 2000 sims);
* my "strong" fixtures lost because they had **no card draw** (25 cards, 5 cards/turn); the winning decks draw 7 (Snecko) and have `DemonForm+`;
* the four winning loadouts were all in the *training* split of the v2 pool by accident of the split rule (`index % 5 == 4` sent all of them to train), which is why the held-out 18 gave 0/90: they simply contain no heart-capable deck.

So the binding capability is **Act-1..3 deck construction** (macro card rewards / shop priority), which is exactly the part the +3.0 heart bounty is supposed to train — and it *cannot* train it through the `jump_to_act4` branch, because that branch starts in Act 4 with a fixed deck and offers no card rewards.

## 3. Consequence for the curriculum

Stop buying Act-4 episodes; buy **full runs that actually reach Act 4 with their own deck**. The engine already does the right thing when all three keys are held: clearing the Act-3 boss transitions to Act 4 with a full heal (`full_run.rs:1496-1511`). That is the real distribution, and the terminal +3.0 then flows through every macro decision of the run — including the card rewards that build the deck.

Requires a new scaffolding value: `--scaffold-keys 3` (grant all three keys). Today `choices=[0,1,2]` and `get_scaffold_keys_tuple` only rotates 1-key-missing / 2-keys-missing states.

Plan:
1. `--scaffold-keys 3`, `--scaffold-act4-prob 0` → every Act-3 clear enters Act 4 with the run's own deck (≈40% of full runs in deployment mode), heart bonus paid on the natural terminal.
2. Watch `heart wins / Act-3 clears` and the search-caliber floor. The deck-building gradient now has a live payoff.
3. Once P(heart | Act 4) clears ~15-20% with the model's own decks, anneal keys 3 → 2 → 1 → 0 so Recall (Ruby Key) is learned last, when it is finally worth it.

## 4. Fidelity bug found on the way (NOT fixed — needs its own epoch)

The sim's Corrupt Heart fights with **Ascension-4 values on a nominal A0 run**:

```java
// decompiled .../monsters/ending/CorruptHeart.java:66-96
if (ascensionLevel >= 9) setHp(800) else setHp(750);
if (ascensionLevel >= 4) { damage = {45, 2}; bloodHitCount = 15; }
else                     { damage = {40, 2}; bloodHitCount = 12; }
int invincibleAmt = 300;  if (ascensionLevel >= 19) invincibleAmt -= 100;
int beatAmount = 1;       if (ascensionLevel >= 19) ++beatAmount;
```

so at A0 the heart's Echo is **40** (sim: 45) and Blood Shots is **12x2 = 24** (sim: 2x15 = 30), i.e. the sim is ~20% harder per attack. The move order is also fixed in the sim (Blood Shots → Echo → Buff) while the real heart randomizes which of the two attacks comes first (`moveCount % 3` with `aiRng.randomBoolean()`). Also missing: Debilitate's 5 status cards are modelled, but the `+10 Strength` (3rd buff) / `+50 Strength` (below 50% HP) escalation and Painful Stabs are not.

Changing monster damage is a simulation-rule change: new epoch, both-arm gate, six-copy pyd sync, real-machine parity. Logged as a work order, deliberately not done in this pass.
