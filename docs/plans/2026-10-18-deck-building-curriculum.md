# Deck-building curriculum (scaffold-keys 3): the phase that must move the heart

**Date**: 2026-10-18 night (phase 2)
**Epoch**: `fidelity36-act4-heart-epoch2`
**Predecessors**: `2026-10-18-act4-entry-state-fidelity.md` (full-HP entry),
`2026-10-18-act4-heart-deck-not-pilot.md` (why the jump branch cannot work)

---

## 1. Why the curriculum changed

Measured (see the deck-not-pilot note):

* `jump_to_act4` branch: 1773 episodes, heart wins flat at **4.34%** — exposure
  does not buy the heart;
* bigger search: pure MCTS 300 sims **0/16**, 2000 sims **0/8**;
* hand-built "strong" decks without card draw: **0/36**;
* the four loadouts behind all six wins of the original pool: **6/12 = 50%**.

⇒ `P(heart | Act 4)` is a **deck check**. The jump branch starts in Act 4 with a
fixed deck and has no card rewards, so it can never train the thing that decides
the fight. The +3.0 heart bounty has to be paid on a run that *built its own
deck*, which means the run must enter Act 4 through the real transition.

## 2. What was changed

`--scaffold-keys 3` (new):

* `get_scaffold_keys_tuple(3) -> (True, True, True)`;
* the engine already turns a keyed Act-3 clear into the Act-4 transition
  (`full_run.rs:1496-1511`: act = 4, floor 51, new map, `current_act_boss =
  CorruptHeart`, **full heal**), so the run keeps its own deck / relics / max HP;
* `compute_scaffold_keys_target` generalized to N milestones so the same knob can
  later anneal `3 -> 2 -> 1 -> 0` (Recall is learned last, when it is worth
  something); the legacy 2-key schedule is unchanged and pinned by tests.

New telemetry `[RUN done/games]`: full-run mean floor, Act-3 clear %, Act-4
reach, `HEART WIN n/N`. This is the only place the deck-building payoff is
visible — `[A4]` measures the injected branch, `eval_act4_heart.py` measures a
fixed loadout pool, neither sees card rewards.

`tools/eval_sim_search.py --grant-keys`: the honest funnel eval. Eval runs never
pre-grant keys, so without the flag a run can clear the Act-3 boss but can never
enter Act 4 and `heart_win` is structurally 0. With the flag the eval exercises
the real transition on fixed seeds in `search` mode.

## 3. The run

```
python slay_next/training/train_coevolution.py ^
  --games 4000 --batch 64 --workers 12 --mcts-sims 25 ^
  --scaffold-keys 3 --scaffold-keys-decay-steps 100000 --scaffold-act4-prob 0 ^
  --load-macro scratch/a4cap1/latest_macro.pt ^
  --load-battle scratch/a4cap1/latest_battle.pt ^
  --ckpt-dir scratch/deck1 --eval-every 2000 --no-export
```

No loadout pool and no jump branch: every non-annealing run is a real Act 1->4
attempt with the policy's own deck.

## 4. What to look at (and what would count as progress)

1. **`HEART WIN / Act-3 clear`** — the deck-building payoff. Act-3 clear in
   training rollouts is ~20-30% (temperature + 45% teacher noise), so ~1000-1200
   Act-4 entries over 4000 games, and every heart win pays the full +3.0 into
   that run's macro trajectory (card rewards included).
2. **mean floor** of full runs (should not fall; a drop means the +3.0 terminal is
   pulling the policy into risky lines).
3. **`eval_sim_search.py --grant-keys`** on fixed seeds, `search` mode — the
   before/after funnel: Act-1/2/3 clear, Act-4 reach, heart win.
4. Deck composition drift: the number of heart-capable engines (SneckoEye,
   DemonForm, Reaper, Barricade+Entrench, card draw) picked per run. If heart wins
   rise but the deck mix does not change, the gain came from piloting, not
   building, and the next lever is the card-reward objective.

## 5. Known risks

* **The +3.0 terminal is one big positive sample per win** and wins are rare
  (~4% of Act-4 entries at the start), so the first phase may mostly raise the
  value head's heart estimate rather than the policy's deck choices. That is still
  the prerequisite for Recall to become +EV.
* **Keyed runs never exercise Recall** (the Ruby Key is granted), so campfire
  Recall stays at its current (negative) value. That is deliberate: Recall is only
  worth learning once the heart is winnable; then anneal 3 -> 2 -> 1 -> 0.
* Two fidelity debts are open and are **not** fixed here: the sim fights the heart
  with A4+ damage on A0 (Echo 45 vs 40, Blood Shots 15x2 vs 12x2) and a fixed
  attack order; and the Act-3->Act-4 transition skips the boss chest (one card
  reward + one boss relic) that the real game awards. Both need a new epoch.

## 6. Mid-phase measurement: card draw is decisive, and the boss relic is not learnable

Two measurements made while the phase-1 run was in flight.

**1. Granting `SneckoEye` (+2 cards/turn) converts a 0% deck pool into a winning one.**
The same 18 held-out real Act-3 loadouts that scored **0/90** heart wins now score
**2/36 = 5.6%** when every loadout is given `SneckoEye`
(`scratch/heldout_snecko.pt`, `tools/eval_act4_heart.py --full-heal`, same weights
`scratch/a4cap1/latest_*`, same seeds 20263001+3i). One relic that adds two cards
per turn is worth as much as everything else measured so far. Engine caveat: the
sim models SneckoEye's +2 draw but **not** Confused (randomised costs,
`game.rs:152`), so in-sim Snecko is stronger than the real relic — the 5.6% is an
upper bound for this lever, not a real-game prediction.

**2. The boss-relic choice is a hardcoded engine heuristic, not a policy action.**
`full_run.rs:1470-1492` builds three candidates and calls
`evaluate_boss_relic_choice` (`full_run.rs:2435-2560`), a hand-written score table,
then grants the argmax. The macro net never sees the decision. Consequences:

* up to two boss relics per run (acts 1 and 2) are outside the learned policy;
* the score table does prefer `SneckoEye` on heavy decks (unit test
  `full_run.rs:3057`) — for a typical deck: energy relic ≈ 102, Snecko ≈ 61; for a
  heavy deck (avg cost 1.5, 10 cards ≥2, no 0-cost) Snecko ≈ 227 vs energy ≈ 198 —
  so it is not systematically biased against draw, but it is unlearnable;
* this is a hand-written action rule inside the *simulation*, which the project's
  own red line targets. Fixing it properly = new decision type in the 368-dim
  descriptor (the decision-type one-hot is 5-way today), Java parity, new epoch.

Work order (P1, needs epoch): promote boss-relic selection to a macro decision.

## 7. Phase-1 run status (deck3)

`--games 6000 --scaffold-keys 3 --macro-hp-mode delta --battle-batch-size 256 --battle-amp`
at ~3-4k games/h. First batches: Act-3 clear 13-34% of full runs, heart wins
5/41 Act-4 entries in the first 192 games (12.2%, 3 batches — too small to read).

## 8. Phase-1 results as they land (deck4, resumed from deck3@512)

`--scaffold-keys 3 --macro-hp-mode delta --battle-batch-size 256 --battle-amp
--ckpt-every 8`, 12 workers, ~2.8-3.5k games/h (learner 50 s + rollout 40 s per
64-game batch; `[BATTLE]` line reports the split).

| arm | games | full runs | Act-3 clear | Act-4 entries | heart wins / Act-4 |
|---|---|---|---|---|---|
| A `hp-mode level` | 1536 | 1231 | 20.9% | 257 | 4.3% |
| B `hp-mode delta` | 960 | 754 | 22.7% | 171 | 4.1% |
| **deck4** (delta + 512-game head start + faster learner) | 704 | 558 | 20.1% | 112 | **8.9%** |

Per-batch heart wins in deck4: `1,0,2,0,0,2,0,3,1,1,0` (0.91/batch vs 0.46/batch in
arms A/B). At n=112 Act-4 entries the 95% CI on 8.9% is roughly 4.9-15.6%, so this
is encouraging but **not yet a verdict**; the rate has to hold as the run grows.

Own-deck baseline (new): `tools/own_deck_heart_pool.py` + `eval_act4_heart.py
--full-heal` over 36 of the policy's own champion decks gives
**P(heart | own deck) = 2/36 = 5.6%** (heart room 34/36, elite 36/36). That is the
number the phase has to move, and it matches the training funnel.

## 9. Next phase: anneal the keys (3 -> 2 -> 1 -> 0) once the rate holds

The deck-building phase deliberately never exercises campfire Recall (the Ruby Key
is granted), so Recall stays at its negative value. That has to change: the final
objective is to reach Act 4 *autonomously*, which requires all three keys in the
same run, and today all-three is **0/200** in real-run evals (emerald 165/200,
sapphire 54/200, ruby 4/200).

With the measured `P(heart | Act 4) = 7.7%` (n=207) the Recall EV is
`0.073 + 3.0 * 0.077 = 0.30` against a measured median cost of ~0.25, i.e. the
first time the sign is positive on the honest measurement. (Arms A/B at 4.1-4.3%
were `0.073 + 0.12 = 0.19 < 0.25`, still negative — that is why nothing was
learned there.)

So the next long run keeps `--scaffold-keys 3` for its first third and then
anneals with `--scaffold-keys-decay-steps 3000 6000 9000` (3 -> 2 -> 1 -> 0), so
that:

* Act-4 entries keep paying the bounty (the deck-building gradient continues);
* the model has to collect emerald/sapphire itself in stage 2, and ruby (Recall)
  in stage 3, when Recall is no longer worth ~0;
* the last third is fully autonomous -- the only setting that matches the real
  machine's key chain.

Expected cost: Act-4 entries per game fall once keys are not pre-granted (a run
must now collect them), so wins/hour drop; that is the price of the actual
objective. (Alternative -- keep keys=3 forever and bolt Recall on afterwards --
was rejected: a policy trained only with keys granted has no reason to ever press
Recall, which is the current documented failure.)

### 9.1 Cost of animating the keys (measured key-collection rates)

A run can only enter Act 4 when every key it was not granted has been collected.
Real-run eval rates (200 runs, no scaffolding): emerald **165/200 (82%)**,
sapphire **54/200 (27%)**, ruby **4/200 (2%)**.

So, relative to `--scaffold-keys 3`:

| scaffolding | keys a run must still collect | expected Act-4 entries (relative) |
|---|---|---|
| 3 | none | 1.00 |
| 2 | the one missing key, rotated over {emerald, sapphire, ruby} | (0.82 + 0.27 + 0.02)/3 = **0.37** |
| 1 | two of them | ~0.15 |
| 0 | all three | ~0.004 (this is the 0/200 reality) |

Two consequences:

1. the anneal must be **slow and gated**: `3 -> 2` is affordable (0.37x), `2 -> 1`
   costs another 2.5x, `0` is only reachable once the collection rates themselves
   have been trained up;
2. the second bottleneck is **sapphire (27%)**, not just Recall -- the chest
   choice trades a relic for the blue key. Any plan that only teaches Recall
   cannot reach Act 4.

Planned schedule for the next long run:
`--scaffold-keys 3 --scaffold-keys-decay-steps 3000 20000` (3 keys for 3000
games, then 2 keys for a long stretch so that all three collection mechanisms --
Recall, chest, burning elite -- get 1/3 of the runs each and can be learned).
Also switch to `--batch 128` for that run: same samples/second, but each PPO
update sees twice as many runs, and with a ~7.7% heart rate the per-update number
of *winning* trajectories is the thing the card-pick gradient is starved of.

## 10. Sparse-credit fix: potential-based shaping of the bounty (`--macro-heart-potential`)

Measured problem: with 6.9-7.7% of Act-4 entries winning, a 64-game batch contains
~0.8 winning runs. The +3.0 bounty is paid once, on the last macro record, so PPO
hands all ~70 decisions of that one run the same (max-normalised) credit --
including the picks that had nothing to do with the win. Every other run
contributes ~0. That is the textbook sparse-reward variance wall, and it explains
why 1773 Act-4 episodes changed nothing while the *deck* deterministically decides
the fight.

Fix (`6535fc4`): replace the terminal spike with the telescoping difference of
`phi(s) = C * P_aux(heart win | s)`, where `P_aux` is the **critic's** obs-only
auxiliary head (the actor's `predict_boss_survival` takes the 791-dim
obs+candidate vector and cannot score a bare state):

    r_t = floor_t + hp_t + gamma * phi(s_{t+1}) - phi(s_t),  phi(s_T) = bounty

Properties that make this safe:

* for a fixed phi the discounted episode return changes only by the constant
  `-phi(s_0)`, so the optimal policy is unchanged (Ng et al. 1999);
* the episode total does not depend on the path *through* phi, only on phi at the
  start and the terminal, so a declining phi cannot reward short runs;
* an uninformative head degenerates to the legacy sparse terminal, so the change
  cannot silently bias the objective;
* it is a reward transform, not a simulation rule: no epoch, and `0` (default)
  reproduces the legacy objective bit-for-bit.

Probe (`scratch/probe_heart_phi.py`, deck4 ema weights, 4 real rollouts): phi
spans **0.24-0.50** per run -- `P_aux` reads 8-17% early and 0.3-8% at death, so
the head carries real signal rather than a constant.

Arm `deck5` = deck4 + `--macro-heart-potential 3.0`, 8000 games, resuming from
deck4@1728. Everything else identical, so the comparison is single-variable.

Current baseline for that comparison (deck4, 1728 games): 1362 full runs,
Act-3 clear 20.3%, **276 Act-4 entries, 19 heart wins = 6.9%** (arm A `level`
4.3%, arm B `delta` 4.1%).

## 11. EPOCH 3 (2026-10-18 late): all heart-rate numbers above are on the OLD, harder heart

`fidelity37-act4-heart-epoch3` fixes the A0 Corrupt Heart (see
`docs/plans/2026-10-18-epoch3-heart-a0-fidelity.md`): Echo 40 (was 45), Blood Shots
2x12 (was 2x15), no starting Artifact (was 2), randomized attack order, and the real
buff schedule (Artifact 2 -> BoD +1 -> Painful Stabs -> +10 Str -> +50 Str) instead
of "Artifact 2 + BoD +1 on every buff".

Measured on the new epoch with the same weights and seeds:
the four heart-capable loadouts go **6/12 -> 10/12 (83.3%)**, and the 18 held-out
real Act-3 decks go **0/90 -> 1/36**.

Consequence: the 4.1% / 4.3% / 6.9% / 7.7% sequence in this document stays valid
only as a *within-epoch-2 comparison between arms*; its absolute level is
superseded and the bounty now pays far more often for capable decks, which is
exactly the gradient the deck-building curriculum needs.

Also corrected: §6 claimed SneckoEye's Confused is not implemented. It IS
(`player.rs:825-831`); only the caveat was wrong.
