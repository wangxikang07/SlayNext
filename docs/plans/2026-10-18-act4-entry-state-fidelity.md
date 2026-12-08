# Act-4 entry state was wrong: the real game full-heals on every act transition

**Date**: 2026-10-18 (evening)
**Epoch**: `fidelity36-act4-heart-epoch2` (unchanged — no simulation rule changed)
**Status**: fixed in training + eval, baseline re-measured, curriculum restarting from the corrected state.

---

## 1. The finding

The Act-4 reverse curriculum (`jump_to_act4` + `--act3-loadout-pool`) starts the
Act-4 branch from a harvested end-of-Act-3 loadout:

```
loadout = {relics, max_hp, hp, gold, deck}      # hp = HP *before* the Act-3 boss
env.jump_to_act4()                               # full-heals to the *starter* max HP
env.set_player_loadout(relics, max_hp, hp, gold) # ...then overwrites HP with `hp`
```

The last step is wrong. The real game heals the player to full on **every** act
transition at ascension < 5:

```java
// decompiled/com/megacrit/cardcrawl/dungeons/AbstractDungeon.java:2542-2566
public static void dungeonTransitionSetup() {
    ++actNum;
    ...
    if (ascensionLevel >= 5) {
        player.heal(round((maxHealth - currentHealth) * 0.75f), false);
    } else {
        player.heal(AbstractDungeon.player.maxHealth, false);   // <-- full heal
    }
```

`dungeonTransitionSetup()` is called from the `AbstractDungeon` constructor
(`AbstractDungeon.java:267`), and the Act-3 -> Act-4 door constructs
`TheEnding` through the normal dungeon-transition path
(`ui/buttons/ProceedButton.java:97` -> `goToVictoryRoomOrTheDoor()` ->
`AbstractDungeon.nextRoomTransitionStart()`). So **Act 4 always starts at full
HP**, then the floor-52 campfire follows.

The Rust engine already models this correctly for natural runs
(`slay_next/rust_engine/src/full_run.rs:1508-1509`, and `jump_to_act4` at
`:1665-1666`). Only the *curriculum loadout injection* undid it.

Consequence: every Act-4 training/eval rollout until now entered the branch at
the harvested pre-boss HP — median **43.5/83.5 = 52%** HP over the 24 harvested
loadouts (range 8..102) — i.e. a strictly harder game than the one that ships.
It also made the floor-52 campfire a Rest-vs-Smith decision (at 52% HP, resting
is right) instead of the forced Smith it really is (Rest is masked at full HP,
and Recall is masked because `jump_to_act4` grants all three keys).

## 2. The measurement (paired: same 90 games, same seeds, same loadouts)

`tools/eval_act4_heart.py --games 90 --workers 12 --deck champion
--loadout-pool data/act3_loadouts.pt`, policy = `checkpoints/coevolution/best_{macro,battle}.pt`,
`mode=search` (deployment battle mode):

| Act-4 entry HP | heart WINS | P(heart \| heart room) | Shield&Spear clear | heart room reached |
|---|---|---|---|---|
| harvested (`hp` from the loadout) | **3/90 = 3.3%** | 3/78 = 3.8% | 78/90 | 78/90 |
| **full (`hp = max_hp`, faithful)** | **6/90 = 6.7%** | 6/89 = 6.7% | 90/90 | 89/90 |

Wilson 95% CI for 6/90: **3.1% .. 13.9%** (vs 1.1% .. 9.3% for 3/90).

Per-loadout wins at full HP: `lo#03 1/4, lo#08 3/4, lo#12 1/4, lo#16 1/4`, all
other 20 loadouts 0/3-4. The capability is real but concentrated: the heart
fight — not Shield&Spear — is the entire remaining Act-4 problem.

Raw dump: `scratch/act4fh/fullheal_90.json` (gitignored).

## 3. Why this matters for campfire Recall

The documented flip threshold for Recall was `benefit 0.0727 + 3.0*p` vs
`cost ~0.25`, i.e. **p >= 5.9%**. The old, pessimistically-measured p = 3.3%
sat *below* it, which is exactly why the counterfactual study kept finding
Recall's median advantage at -0.08. The faithful p = **6.7%** is above the
threshold on point estimate, and will be pushed further by the dense Act-4
curriculum now starting from the *correct* state.

This does **not** license any hand-written Recall prior: the number moved
because the modelled game was corrected to match the shipped one, and the
action values still have to be learned by the macro update.

## 4. Changes made

1. `slay_next/training/train_coevolution.py`
   - new `--act4-entry-hp {full,harvested}` (default **full**): the Act-4 branch
     sets `loadout["hp"] = loadout["max_hp"]`. `harvested` reproduces the old
     behaviour bit-for-bit (needed to re-run any pre-fix experiment).
   - `[A4]` telemetry no longer pools champion-annealing rollouts with Act-4
     branch rollouts (new `is_act4_branch` / `is_anneal` fields on the rollout
     record); it now prints `HEART WIN n/N (rate)` on the branch denominator plus
     the prep-campfire action counts.
2. `tools/eval_act4_heart.py`
   - new `--full-heal` (same correction), `--dump PATH` (per-game JSON),
     per-loadout breakdown, and the loadout index in every per-game line.
3. No simulation rule, observation, action or reward changed. No new epoch
   (three-end bit-identity untouched).

Known, deliberately deferred fidelity gap found while checking this: the sim's
Act-3 -> Act-4 path (`full_run.rs:1496-1511`) transitions *directly*, while the
real game inserts the boss chest (card reward + boss-relic choice) after the
Act-3 boss (`ProceedButton.goToNextDungeon` -> `TheEnding`). So the sim's Act-4
entry is missing one boss relic and one card reward, i.e. it is again slightly
*harder* than reality. Fixing it changes run structure on both ends, so it needs
its own epoch + dual-arm gate; it is logged in the backlog, not done here.

## 5. Next

- Restart the reverse curriculum from `--act4-entry-hp full` with a larger, held
  out-realistic loadout pool (`data/act3_loadouts_v2.pt`, harvested with
  `tools/harvest_act3_loadouts.py` from the deployment-mode policy).
- Acceptance signal: `[A4]` `HEART WIN n/N` rate on the branch, plus a final
  `eval_act4_heart.py --full-heal` on held-out loadouts.
- After p clears ~10% with margin, anneal the key scaffolding and re-run
  `tools/gen_counterfactual_campfire.py` to decide whether the counterfactual
  hinge distillation is still needed at all.
