# Epoch 3 (`fidelity37-act4-heart-epoch3`): the A0 Corrupt Heart, as the game has it

**Date**: 2026-10-18 (late)
**Previous epoch**: `fidelity36-act4-heart-epoch2`
**User directive**: "大胆进入新纪元，仿真度是很重要的" — fidelity first, take the epoch bump.

---

## 1. What was wrong (all decompiled evidence)

`decompiled/com/megacrit/cardcrawl/monsters/ending/CorruptHeart.java`:

| aspect | real game (A0) | old sim |
|---|---|---|
| HP | 750 (`:66-70`) | 750 ✓ |
| Invincible | 300 (`:87-95`) | 300 ✓ |
| Beat of Death | 1 (`:91-96`) | 1 ✓ |
| starting Artifact | **none** (`:87-96` only applies Invincible + Beat of Death) | **2** ✗ |
| Echo damage | **40** (`:76`, A4+ is 45) | 45 ✗ |
| Blood Shots | **2 x 12** (`:77-78`; A4+ is 2 x 15) | 2 x 15 ✗ |
| attack order | random first attack, then "the other" (`:172-188`) | fixed Blood -> Echo ✗ |
| buff schedule | +2 Str always, then Artifact 2 / BoD +1 / **Painful Stabs** / **+10 Str** / **+50 Str** per buff index (`:114-145`) | Artifact 2 **and** BoD +1 **every** buff, no Painful Stabs, no Strength escalation ✗ |

So `jump_to_act4` and the keyed Act-3 -> Act-4 funnel were fighting a heart that hit
~20% harder, kept an Artifact it had not earned, and never turned into the
strength-escalation race the real fight is. Everything measured about
`P(heart | Act 4)` before this epoch used that harder heart.

## 2. What changed

`slay_next/rust_engine/src/monster.rs`
* `CorruptHeart` spawn: `beat_of_death = 1`, `invincible = invincible_max = 300`, **no Artifact**.
* `roll_intent` for the heart: Debilitate on turn 0 (move byte 3), then a 3-cycle of
  `[random of {Blood Shots 2x12, Echo 40}] -> [the other] -> Buff` chosen exactly like
  `lastMove((byte)2)` (move bytes 1 / 2 / 4).

`slay_next/rust_engine/src/game.rs`
* Buff execution: `strength = max(0, strength) + 2`, then by buff index
  (`turn / 3 - 1`): 0 -> Artifact 2, 1 -> Beat of Death +1, 2 -> Painful Stabs,
  3 -> Strength +10, 4+ -> Strength +50. Painful Stabs was already executed
  (`game.rs:2519`, Wound to discard on unblocked attack damage) - it just had no
  way to be granted to the heart until now.

`SIM_VERSION` bumped in both ends: `lib.rs` and `train_coevolution.py`
-> `fidelity37-act4-heart-epoch3`. All six pyd copies + `sts_native_search.dll`
synced (`tools/sync_pyd.py`, SHA256 `09709b68...`).

## 3. Measured effect (same weights `scratch/deck4/latest_*`, same seeds, search mode)

| pool | old heart (epoch 2) | faithful A0 heart (epoch 3) |
|---|---|---|
| the 4 loadouts that ever won | 6/12 = **50%** | **10/12 = 83.3%** |
| 18 held-out real Act-3 decks | 0/90 = **0%** | **1/36 = 2.8%** |
| heart room reached | 89/90 | 34/36 |

Interpretation: a good Act-3 deck kills the A0 heart most of the time (which is
how the real game plays), and a median deck almost never does. The old sim
flattened that difference -- both ends were pushed toward zero. This directly
raises the *rate at which the +3.0 bounty is paid for capable decks*, i.e. the
signal the deck-building curriculum lives on.

**Cross-epoch comparability**: every pre-epoch-3 number in
`2026-10-18-deck-building-curriculum.md` (heart rate 4.1-7.7%, own-deck 2/36) is
on the old, harder heart and is **not** comparable with anything measured from
now on. The 4.1-7.7% sequence stays in the record as a *within-epoch* comparison
(arms A/B/deck4 differ only in objective/curriculum), but its absolute level is
superseded.

## 4. Correction to an earlier claim

`2026-10-18-deck-building-curriculum.md` §6 stated that the sim models SneckoEye's
+2 draw but **not** Confused. That was wrong: Confused *is* implemented
(`player.rs:825-831`, cost override 0..=3 on draw, base cost >= 0). The Snecko
experiment (0/90 -> 2/36) was therefore already faithful on that axis; only the
"no Confused" caveat was mistaken.

## 5. Tests

* new `slay_next/rust_engine/tests/test_heart_a0_fidelity.rs` (3 tests): spawn
  powers, A0 damage table + randomized order (24 seeds, both orders observed),
  full buff schedule through the 5th buff.
* updated the three older tests that had encoded the old behaviour
  (`test_act1_to_act4_fidelity::test_tier2_feat11_turn4_buff_increments_beat_of_death`,
  `test_adversarial_m2_act4::test_adversarial_corrupt_heart_turn1_debilitate_and_turn4_buff`,
  `test_adversarial_m2_invariants::test_invariant_corrupt_heart_turn_rotation_and_scaling`):
  they now assert the real schedule (first buff = Artifact 2, second = BoD +1,
  third = Painful Stabs) and the A0 damage table with order-agnostic checks.
* Rust suite: all green (126 + 225 + 23 + 5 + 19 + 16 + 6 + ... = 590+ assertions
  across 17 test binaries). Python suite: 216 passed, 1 skipped.

## 6. Still open (next fidelity work orders)

1. **Act-3 -> Act-4 boss chest**: the real game awards a card reward and a boss
   relic after the Act-3 boss before the door (`ProceedButton.goToNextDungeon` ->
   `TheEnding`); the sim transitions directly. Needs two extra decision states on
   both ends (sim + Java mod), so it is its own work package.
2. **Boss relic selectable**: currently a hardcoded score table in `full_run.rs`
   (`evaluate_boss_relic_choice`), i.e. up to two high-leverage decisions per run
   sit outside the policy.
