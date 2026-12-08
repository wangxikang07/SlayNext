# Act-4 heart: the search is BLIND, and the wins were the prior's all along

**Date**: 2026-10-29
**Epoch**: `fidelity39-boss-relic-epoch5`
**Tool**: `tools/probe_heart_discrimination.py`
**Companions**: `2026-10-18-act4-heart-deck-not-pilot.md` (the deck-vs-pilot result),
`2026-10-18-deck-building-curriculum.md` (the keys ladder)

---

## 0. The question this closes

`AGENTS.md` carried three numbers that did not fit together:

* prior-free MCTS on the heart: **0/16** at 300 sims, **0/8** at 2000 sims
  (`tools/probe_heart_search.py`, `prior=None`);
* replaying the 4 loadouts that produced every heart win in the 24-pool:
  **6/12 = 50%**, with the *same weights and the same harness*;
* and yet more Act-4 episodes did not move the win rate at all (1773 branch
  episodes, 4.34%, flat for 47 batches).

Two explanations fit: the search is **weak** (compute-bound: 2000 sims still not
enough) or the search is **blind** (the estimator it optimises cannot tell a
winning heart line from a losing one, so more sims buy nothing). They predict
different fixes, so they had to be separated before spending another GPU-week.

## 1. Measurement 1 -- the leaf arms

One fixed leaf set per decision (`env.get_battle_leaves`, `n_sims=300`,
`n_dets=3`, horizon 2 turns / 12 steps), scored three ways, 12 games from
`data/act3_loadouts.pt`:

| arm | what an unresolved leaf is worth | mean spread across root actions | decisions with spread < 0.1 |
|---|---|---|---|
| `rollout` | `-2.0` (the real timeout floor in `mcts.rs`) | **0.014** | **236/249 = 95%** |
| `hand` | `0.0` (the `rollout_flat` control arm) | 0.239 | -- |
| `run_value` | `RunValueNet(leaf obs)` | **0.006** | **249/249 = 100%** |

Context for those numbers: hearts reached **12/12**, wins **0/12**; 886 leaves
per decision; only **40.7%** of leaves resolved inside the horizon, and **0**
of those resolutions was a victory; the average decision had **2.7 of 4.7 root
actions with no resolved leaf at all**.

So the deployed rollout estimator gives every legal action the same value to
within 0.014, and 0.014 is noise. That is a **blind** estimator, not a
compute-starved one -- 2000 sims would just estimate the same constant tighter.

### Why `run_value` is worse, not better

`RunValueNet` regresses *remaining floors / 55*. At the heart the floor is 55,
i.e. the target is **0 by construction**, for every state of the fight. The value
arm is therefore not merely flat, it is flat *at zero* (mean -0.006): the model
has nothing to say about the heart that it did not already say before the fight
started. This is a labelling artefact, and it means `--battle-search-value
run_value` cannot rescue the heart at any horizon or determinisation count.
Do not spend a third experiment on it.

## 2. Measurement 2 -- the Q the deployed search actually produces

The same decision, read from inside the real search: `MCTS_DEBUG` (already in
`mcts.rs:325`) prints per-action `v/q/p/tot_val`; the probe captures fd 2 and
parses it (no engine change, no epoch bump).

3 games, 16 heart decisions:

* root Q range within a decision: **mean 0.027**; **31%** of decisions have
  range < 0.01; **100%** have their best action still sitting on the timeout
  floor (`Q <= -1.5`);
* at the hottest action, visit share is **0.26** vs **0.22** for uniform -- i.e.
  the tree spends its simulation budget confirming the prior, not searching;
* example (entry hp 79): actions 0/41/42/43/44/50/54/75 span `Q ∈ [-1.951, -1.929]`
  (range 0.022) while visits are **bit-for-bit the prior** (0.147 vs prior 0.146).

**Mechanism**, from `rollout_to_outcome`: a rollout that does not terminate
scores `-2.0 + 1.5 * damage_ratio`. The heart caps damage at 300 per turn on
750 HP, so `damage_ratio ≈ 0` for every action and every simulation -- the fight
is *designed* to be undecidable by a 25-turn damage-race heuristic.

## 3. Measurement 3 -- same seeds, prior vs prior+MCTS

| arm | heart wins | winning loadouts |
|---|---|---|
| prior + 300-sim MCTS (`--pilot search`) | **3/24 = 12.5%** | lo#08, lo#15, lo#16 |
| policy argmax, no search (`--pilot prior`) | **2/23 = 8.7%** | lo#08, lo#16 |
| prior-free 300-sim MCTS (earlier, `probe_heart_search`) | **0/16** | -- |

Two of the three search wins are also prior wins (lo#08, lo#16); the third
(lo#15) is one game, i.e. a single discordant pair -- McNemar p = 1.0 at this
n. The informative comparison is the third row: without the prior, the search
wins **zero**. **The prior is the whole capability**; searching on top of it
neither finds nor loses hearts.

## 4. Verdict

1. **Heart search is blind, not weak.** The rollout estimator is constant to
   within ~0.02 on this fight, by construction. More sims, more
   determinisations, or the `run_value` leaf scorer all estimate the same
   constant. Stop buying compute here.
2. **The 6/12 replay result was the prior's.** Same weights, same decks,
   `mcts_sims=5` -- the wins came from the policy, and the search that
   accompanied them was decoration. That is why "more Act-4 episodes did not
   help": the 4.34% was a policy number, and every experiment since has been
   measuring the policy's deck, not the pilot.
3. **This does not weaken the deck-not-pilot conclusion** -- it strengthens it:
   if the deck can win 50% and the pilot cannot be improved by search, then the
   only lever left is what the deck is, which is trained by card rewards in
   full runs, i.e. the keys ladder.

## 5. What to do instead (in order)

1. **Do not** re-enable `--macro-heart-potential` on the aux head, and do not
   ship `run_value` for the heart: both are flat for structural reasons. The
   deck-potential gate (`--macro-deck-phi-gate auto`) exists so a drifting
   `phi(deck)` cannot do the same thing quietly.
2. **A heart-fight value function has to be trained on heart outcomes**
   (`V = P(win | heart state)`), not on floors. That needs a dataset of heart
   states with labels, which the full-run curriculum now produces
   (`is_heart_win` per run, and per-state snapshots exist in the Act-4
   trace). That is a real project, not a flag.
3. Until then the heart remains a **deck check** and the lever is Act-1..3
   construction -- the keys ladder, which is what the current plan runs.

## 6. Reproduce

```powershell
# leaf arms + deployed Q on the same decisions
.venv/Scripts/python.exe tools/probe_heart_discrimination.py --games 12 --probe-decisions 4 --sims 300
# same seeds, prior vs prior+MCTS
.venv/Scripts/python.exe tools/probe_heart_discrimination.py --games 24 --workers 8 --sims 300 --probe-decisions 0 --pilot search
.venv/Scripts/python.exe tools/probe_heart_discrimination.py --games 24 --workers 8 --sims 300 --probe-decisions 0 --pilot prior
# the deployed root-Q table (parsed from the engine's own MCTS_DEBUG output)
.venv/Scripts/python.exe tools/probe_heart_discrimination.py --games 3 --workers 1 --sims 300 --deployed-debug
```
