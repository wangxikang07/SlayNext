# The device MCTS was voting for the policy it was handed (2026-10-29)

## 0. The result in one line

Same weights, same 25 fixed seeds, same jar: forwarding the policy prior into the search
gave 18.67 floors; suppressing it gave 34.08 (+15.4 floors; batch sd 13.4, SE 2.7).
The prior is now off by default (-Dstsai.search.prior=1 restores the old behaviour), and
34.08 is the first on-device search number clearly above the pure-policy arm (20.64 /
20.76) instead of tied with it.

> **Correction (2026-10-30, section 7): the 18.67 arm was three runs, not 25 seeds.** Re-run on
> the same jar the 34.68 baseline was set with, prior-on scores 36.62 against 34.68 (+1.53 +- 1.72
> paired, boss reach 100% vs 94%), so the default is back **on** and this verdict is retired.
> Read sections 0-5 as the history of how a three-run batch acquired a 15-floor story.

| arm | floors (25 fixed seeds) | boss reach | act1 clear |
|---|---|---|---|
| pure policy (ep9-41) | 20.64 | 64% | 44.0% |
| pure policy, batch 2 (ep9-41) | 20.76 | 76% | 44.0% |
| search, prior forwarded (ep9-41) | 18.67 | 100% | 33.3% |
| **search, prior suppressed (ep9-42)** | **34.08** | 96% | 80.0% |

Simulation, same weights, 100 seeds: pure 20.86-21.74, search 41.05. The sim search was
always worth about +20 floors and the device search was worth zero; the device arm was
the broken one.

## 1. What was ruled out before touching the switch

* **The prior is exact.** For 214 real on-device decisions
  (_sts_instances/p2/snapdump.jsonl) the engine re-parsed the snapshot, encoded the
  460-dim observation, and the Python battle net was re-run: cosine with the mods own
  prior array 1.0000 (min 1.0000), max abs diff 0.0000. Not an encoding, softmax or
  index bug: the array handed to the search is precisely the policy distribution.
* **The prior is not uniformly peaked.** Top-1 mass on those decisions: mean 0.45,
  range 0.33-0.48. The engines margin gate (mcts.rs:223-226, which cuts the budget to
  35% when the top-2 margin exceeds 0.5) therefore mostly does not fire; the poisoning
  is in PUCT itself, not in the budget cut.
* **The budget is spent.** E.jni_search(json, sims) on 40 act-1 boss snapshots: 80 sims
  -> 6.5 ms median, 200 -> 16.0 ms, 1600 -> 166.3 ms. Linear in sims, so the 2-5 ms
  seen in the job logs is a 0.1 ms rollout, not an aggressive early stop.
* **No timeout fallbacks.** grep -c fallback to policy over all five stdout_search.log = 0.
  The 1500 ms deadline was never hit.
* **Same algorithm on both ends.** Sim get_battle_mcts
  (slay_next/rust_engine/src/py_binding.rs:596-675) and the JNI entry point
  (slay_next/rust_engine/src/jni_bridge.rs:393-475) are the same 3-determinization
  ISMCTS with the same robust_score = mean - lambda*std vote, and the eval path
  (slay_next/training/train_coevolution.py:3032) falls through to env.get_battle_mcts
  for --battle-search-value rollout. Budgets are equal or larger on device
  (mod/src/main/java/com/stsai/AIBattleController.java:705-714: 80/150/200) than in the
  sim (40-60/80-120/100-140 hallway table).
* **Deck size is not the story.** Real decks at floor 16 / 22 / 33 are 12-16 / 22 / 16-22,
  versus the sims 15.9 / 20.6 / 23.5 for the same floor bands: thinner, not halved, and
  the pure arms agree to 0.4 floors anyway.

## 2. Mechanism

PUCT scores Q(a) + c_puct * P(a) * sqrt(N+1)/(1+n), and the final action is the **visit
count** argmax (mcts.rs:315-339), not the value argmax. A peaked prior therefore buys the
policys own top action most of the early visits, and 80 rollouts are not enough for Q to
reverse that. The search ends up reporting what the policy would have played anyway
(measured earlier: mod action == policy argmax on 52.5% of real decisions), which is
exactly search does nothing: 18.67 floors against 20.64 pure.

With a uniform prior the visits are driven by Q, i.e. by the rollouts, and the same 80
sims become worth +13 floors.
**The budget cannot buy the prior back (measured).** On the 67 of 214 real decisions where
prior-on and prior-off disagree at 80 sims, re-running the prior-on search at 1600 sims
recovered the prior-off action only **19/67 = 28%** of the time, at 143 ms p50 / 462 ms p95
per decision. So the prior is a *bias*, not a budget starvation: throwing 20x the sims at it
both costs latency the 1500 ms deadline could not absorb in boss fights and still leaves
three quarters of the divergences. For contrast, budget alone (prior off, 80 -> 1200 sims)
changes 32/214 = 15% of decisions, i.e. the search does respond to budget -- it is the prior
that refuses to be averaged away.

**Open question (honest):** the simulation forwards the same prior and still scores 41, so
the device is more sensitive to it than the sim is. Two candidates remain, neither
tested: (a) the device reconstruction still diverges from the real fight somewhere the
460-dim observation cannot see (relic counters, power stacks), so a confident prior
anchors a wrong model; (b) the sims 41 is itself optimistic for a reason we have not
isolated. What is established is the ordering on device, which is what ships.

## 3. What ships

* mod/src/main/java/com/stsai/AIBattleController.java: forwardPrior now defaults to the
  suppressed state; -Dstsai.search.prior=1 restores prior forwarding (kept for the
  sim-parity experiments and for a future tempered-prior study).
* scripts/parallel_real_run.py: the STSAI_JVM_ARGS escape hatch comment now shows the
  re-enable form and the two batch means.
* Jar ep9-43-noprior: identical weights to ep9-41/ep9-42, only the default flips.

## 4. Where this leaves the 42.98 baseline

34.08 is still 8.9 floors under the legacy 42.98, but that baseline was measured on
fidelity30-scaling-powers with a533a4ab9306e109 weights and random seeds; the gate prints
NOT COMPARABLE for exactly that reason. Re-measuring a baseline on this jar and these
seeds is the next measurement, not a rollback.

## 5. The sim/device asymmetry, measured (2026-10-29 evening)

The open question in section 0 -- "the sim still scores 41.05 with the prior on, so maybe
the device is the broken one" -- is now quantified, on the deployed weights
(`scratch/ep9_verify/latest_*.pt`) and 100 fixed seeds (`20261001+7i`):

| arm | sim, `--mode search` | device, `real_gate.py` |
|---|---|---|
| prior on | **41.05** | **18.67** (`ep9-41dbg`, actually **n=3** -- section 7) |
| prior off | **36.27** | **35.18** (50 seeds, pooled over two batches) |

Read it as two facts.

1. **The reconstruction is good enough to predict the device.** Prior off, the sim is
   1.1 floors from the device. That is the first time the two ends have agreed, and it
   means `eval_sim_search.py` can be used as a screening harness again -- but only in the
   prior-off arm, which is why its default changed (`--search-prior off`, and `--dump` now
   records `macro_sha`/`battle_sha`/`search_prior` so a weight swap cannot hide inside a
   pairing -- `tools/compare_evals.py` warns about it).
2. **The prior is where the two ends diverge**, not the model: +4.8 floors in sim, -15 on
   device, same weights, same search code, same (verified) prior array. Still open. The
   leading explanation is anchoring: a 0.45-peaked prior commits the search to its own
   line, and on device that line is played out by rollouts whose leaf model is the
   *reconstruction*, which is faithful to ~1e-4 in the observation but not exact in the
   hidden draws -- so a confident prior converts small model error into a committed wrong
   plan, while an unanchored search at least hedges (the 3-det robust vote already prefers
   low-variance actions). Next probe, in order: dump prior sharpness on both ends for the
   same decisions; then re-test the device arm with a tempered prior (P**0.5) at 80 sims.

Either way the shipping decision does not change: the device arm is the one that plays the
real game, and there prior off is +16.5 floors. What changes is that sim evals taken with
the prior on (`41.05`, `43.87`, the pre-2026-10-29 numbers in `docs/STATE.md` section 3) were
optimistic by ~5 floors and cannot be compared with today's prior-off runs.

## 6. Reproduce

    # the two arms, same seeds, same jar
    STSAI_JVM_ARGS=-Dstsai.search.prior=0 .venv/Scripts/python.exe scripts/real_gate.py \
        --seeds scratch/seeds1_25.json 25 5 ep9-42-noprior search
    STSAI_JVM_ARGS=-Dstsai.search.prior=1 .venv/Scripts/python.exe scripts/real_gate.py \
        --seeds scratch/seeds1_25.json 25 5 ep9-42-noprior search

    # prior fidelity on real decisions
    .venv/Scripts/python.exe scratch/_prior_check.py      # cosine 1.0000, max|dp| 0
    .venv/Scripts/python.exe scratch/_search_timing.py    # 80/200/1600 sims -> 6.5/16.0/166.3 ms
## 7. 2026-10-30: the 18.67 was three runs, and the prior is on again

Section 0 and section 5 rest on one comparison, and half of it does not exist. The prior-on arm
is history entry **[94] (tag ep9-41dbg) with n = 3**: floors 16, 24, 16, best 24, two deaths to
the Act-1 boss on floor 16, logged at 16:04 against a build stamped 15:55:15 -- nine minutes,
which is an interrupted batch, not 25 seeds. real_gate.py recorded that honestly (n: 3,
floor_se 2.6667); the write-up then cited it as "25 seeds, seeds 1-25" and the 15.4-floor gap
went into three documents, the mod comment and the sim/device "asymmetry" story. A three-run
sample cannot support a 15-floor claim, and it never measured the arm it claimed to measure.

The comparison that should have been run: the **same jar the 34.68 baseline was set with**
(onnx_sha 69749b010a81, ep12 weights, epoch5 rules), the **two ep5b halves**, changing nothing
but -Dstsai.search.prior. Both halves, 25 fixed seeds each:

| half | prior off | prior on | paired (on minus off) |
|---|---|---|---|
| ep5b h1 | 35.12 floors, boss 92%, act1 88%, act2 40%, 2 wins/25 | **37.16**, boss 100%, act1 92%, act2 44%, 3 wins/25 | +1.79 +- 2.35 (n=24) |
| ep5b h2 | 34.24 floors, boss 96%, act1 80%, act2 40%, 1 win/25 | **36.08**, boss 100%, act1 80%, act2 48%, 0 wins/25 | +1.26 +- 2.56 (n=23) |
| pooled | **34.68** (n=50) | **36.62** (n=50) | **+1.53 +- 1.72** (n=47, t=+0.89) |

Every funnel metric moves the same way (boss reach 94% -> 100%, act2 clear 40% -> 46%, floor-51
finishes 3/50 -> 4/50), the per-seed tally is 18 better / 11 worse / 18 tied, and the paired CI
still includes zero -- so this is a non-inferiority result with a positive point estimate, not a
proven gain. Two independent signals agree on the sign: the simulation with the same weights and
100 fixed seeds scores 40.65 with the prior and 34.61 without (+6.04). The asymmetry that
section 5 could not explain was not a device/sim difference at all; the device number was noise.

**The mechanism is real and now measured offline.** scratch/_prior_replay.py replays 40 real
_sts_instances/p1/snapdump.jsonl decisions (floor 16, E.jni_search(json, 80)) with and without
the prior: the action changes in **15/40 = 37.5%** of decisions, the prior-on action equals the
prior argmax in **24/40 = 60.0%** (61.5% where the top-2 margin exceeds 0.05), and the prior-on
call costs 19.7 ms median / 40.7 ms p95 at 80 sims. So the search still votes for the policy it
was handed about three times in five; the ep12 policy is simply not worse than the rollouts often
enough for that to be a loss, which is how the ep9-era three-run number got read.

What ships as of this section:

* AIBattleController.java: forwardPrior defaults to **on**; -Dstsai.search.prior=0 suppresses it,
  so the old arm is one JVM flag away.
* tests/test_search_prior_default.py pins the new default and asserts the switch comment carries
  all four numbers (34.68 / 36.62 / 18.67 / 0.452) and the n=3 correction.
* Jar coevolve-ep12-epoch5-prior: same weights, same onnx_sha, only the default flipped. Its
  calibration runs on a **new** panel, data/gate_seeds_50_ep5c.json (master 20261031), because
  the ep5b panels are spent (docs/gate-panel.md).

Lesson for the gate, independent of the prior: an arm is what real_gate.py recorded, not what the
launch command intended. `--allow-unpaired` plus a small n is how a one-character default flip
acquired a 15-floor story; the history file had the n all along.

## 8. 一块面板上的 2x2：仿真 vs 实机 x 先验 on/off（2026-10-31 补测）

之前的「仿真 +6 层、实机 +1.5 层」是**跨面板**比较（仿真用 confirm_100，实机用 ep5c），
两个面板本身差好几层，所以那个不对称不能当证据。今天在**同一块 50 种子面板**
（`data/gate_seeds_50_ep5b.json`，master 20261030）上补齐四格，权重都是 `scratch/ep12`：

| | 仿真 `--mode search` | 实机 jar（5 实例） | 差（仿真 − 实机） |
| --- | --- | --- | --- |
| prior **off** | 35.90 | 34.68 | +1.22 |
| prior **on** | 38.50 | 36.62 | +1.88 |
| 先验的效应 | **+2.60** | **+1.94** | — |

⇒ 结论一：先验在两端的效应**同号同量级**（+2.6 vs +1.9，配对 SE 约 1.7），先验没有
「只在仿真里灵」的问题；之前那个 1:4 的不对称是面板伪影。
⇒ 结论二：仿真整体乐观 **1.2–1.9 层**，且这个乐观量在开先验后变大一点（先验让搜索
更执着于自己的 top-1，仿真里能兑现、实机里会被真实抽牌/意图打折）。
⇒ 用法：仿真数字可以用来给旋钮**排序**，但把它当实机楼层的预测值时要减约 1.5 层。

复现：
```bash
.venv/Scripts/python.exe tools/eval_sim_search.py --games 50 --mode search --search-prior off \
  --workers 8 --seeds-file data/gate_seeds_50_ep5b.json \
  --macro-path scratch/ep12/latest_macro.pt --battle-path scratch/ep12/latest_battle.pt \
  --dump scratch/sim_ep5b_prior_off.json    # 35.90
# 同一命令 --search-prior on -> 38.50
```
