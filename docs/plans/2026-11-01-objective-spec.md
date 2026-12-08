# SlayNext Epoch 5 Objective Specification & Cost of Deviations

> **Document Path**: `docs/plans/2026-11-01-objective-spec.md`  
> **Date**: 2026-11-01  
> **Epoch**: `fidelity39-boss-relic-epoch5`  
> **Live Run Context**: `scratch/vol4`（现况一律现查：`python tools/gen_state.py` 或
> `python scripts/jobrun.py status`；本文件不记 pid 与 step，那些数字必然过期）

---

## 1. Executive Summary: What This Epoch Optimizes

This epoch optimizes an expected discounted return over autonomous Ironclad runs where the primary learning signal is normalized floor progress ($\Delta \text{floor} / 55$), shaped by a conservative health-differential penalty ($0.08 \cdot \Delta \text{hp\_ratio}$ via `--macro-hp-mode delta`) and a sparse terminal heart-defeat bounty ($+3.0$ reward plus $+0.5 \cdot \text{final\_hp\_ratio}$), evaluated without pre-granted keys (`--scaffold-keys 0`) or artificial campfire biases (`--reset-campfire-action-bias ""`), while updating the macro decision policy through a 4-epoch clipped importance-sampling surrogate (`--macro-is-ratio --macro-epochs 4 --macro-clip-ratio 0.2`) and zeroing all hand-written gauge regularizers (`--macro-campfire-gauge-coef 0.0 --macro-card-gauge-coef 0.0`). In combat, it minimizes PPO clipped surrogate and value losses against an MCTS distillation teacher operating with scripted rollouts, while macro actions are sampled with cyclic temperature and bounded exploration guards whose off-policy discrepancy is strictly corrected by importance weights. Every deviation from textbook reinforcement learning in this configuration is an empirical accommodation for the extreme sparsity of the 55-floor horizon, the non-stationary macro state distribution, or the ~500:1 ratio between combat and macro decision frequencies.

---

## 2. Objective Configuration & Deviation Ledger

The table below catalogs every flag in `slay_next/training/train_coevolution.py` that modifies the objective function, policy optimization loss, or state-distribution curriculum (excluding pure throughput knobs like `--workers` or `--policy-server`).

| Flag | Default in Code | Objective Term / Target Affected | Engineering & Algorithmic Reason | Measured Empirical Evidence | Risk / Cost if Left On Default |
|---|---|---|---|---|---|
| `--macro-hp-mode` | `"level"` (`train_coevolution.py:5460`) | Macro step reward $r_{hp,t}$ (`train_coevolution.py:2439-2445`) | Switch from duration-biased HP level to potential-based HP delta | `level` contributed 83.0% of return vs floor 17.0% (`2026-10-18-optimization-pass.md:100`). `delta` is -12.0% penalty, floor is 112.0% (`2026-10-20-critic-and-objective-audit.md:12`). `none` vs `delta` gives 22.26 vs 22.36 ($-0.10 \pm 0.37$, `2026-11-01-macro-objective-arm.md:13`). | High risk: Default `level` pays for duration twice, outvoting floor signal by 5:1 and valuing 1 HP-step at 0.0648 floors (Act-4 door is 0.0727). |
| `--macro-heart-potential` | `0.0` (`train_coevolution.py:5466`) | Potential-based shaping $\gamma \phi(s') - \phi(s)$ (`train_coevolution.py:3011-3041`) | Densify terminal +3.0 heart bounty across ~70 macro steps | Auxiliary critic head was anti-informative: offline AUC 0.393, online AUC 0.338–0.345, Spearman $-0.269$ (`2026-10-18-learned-deck-potential.md:21-46`, `2026-11-01-stage5-subtraction.md:15`). Winning decks scored 0.0023 vs losers 0.0104. | Extreme risk: Positive coefficient with aux head actively penalizes winning decks along the deck-building axis. Must remain 0.0 unless gated by true outcome regression. |
| `--macro-is-ratio` | `False` (`train_coevolution.py:5583`) | Macro actor policy loss (`train_coevolution.py:1696-1709`, `:1937-1951`) | Correct off-policy discrepancy between sampling policy $\mu$ ($\epsilon$-mix) and target $\pi$ | $\cos(\text{naive}, \text{IS}) = +0.1950$ (near orthogonal). Without IS, $\min \log(\pi/\mu) = -57.66$, gradient norm 5.43 vs 1.92 (`2026-10-18-optimization-pass.md:148-158`). Live ratio mean 0.999, clip 4.5% (`scratch/vol4/c2.log:39`). | Critical risk: When `False`, policy gradient optimizes behaviour distribution $\mu$, heavily reinforcing random exploratory mistakes under $\epsilon$-exploration. |
| `--macro-clip-ratio` | `0.2` (`train_coevolution.py:5587`) | Clamping bounds $[1-c, 1+c]$ in macro PPO surrogate | Standard trust-region bound on importance ratio $r_t(\theta)$ | Live telemetry: clip fraction 4.5% in `c2.log:39`, 6.9% in ep12 (`docs/STATE.md:115`), confirming controlled step size without saturation. | Low risk if kept at 0.2. Overly small clips freeze learning; overly large clips allow off-policy divergence during multi-epoch replay. |
| `--macro-epochs` | `1` (`train_coevolution.py:5588`) | Number of PPO passes over macro batch (`train_coevolution.py:7656-7714`) | Compensate for 500:1 disparity between combat and macro gradient steps | Combat net previously got ~500 optimizer steps/batch ($3 \times 170$) while macro net got 1 (`train_coevolution.py:5590-5596`). Macro network was starved of updates. | Low risk when paired with `--macro-is-ratio`. Multi-epoch replay without IS ratio is strictly blocked by assertion (`train_coevolution.py:5721-5724`). |
| `--macro-campfire-gauge-coef` | `0.005` (`train_coevolution.py:5611`) | Synthetic campfire gauge loss (`train_coevolution.py:2045-2110`) | Hand-written regularizer enforcing zero-mean action bias and HP curves | Accounted for only $0.006\times$ of actor gradient; zeroing it yielded pure floor 22.26 vs 22.36 ($-0.10 \pm 0.37$, `2026-11-01-macro-objective-arm.md:17`, `2026-11-01-stage5-subtraction.md:10`). | Moderate risk: Penalizes branch deviation on a synthetic state, suppressing learned Recall preferences and injecting hand-crafted HP thresholds. |
| `--macro-card-gauge-coef` | `0.005` (`train_coevolution.py:5615`) | Synthetic card draft regularizer (`train_coevolution.py:2113-2167`) | Hand-written penalty forcing 9 defensive cards above SKIP | Contributed exactly 0 gradient in real batches; zeroing it produced 0 degradation (`2026-11-01-stage5-subtraction.md:11`). | Moderate risk: Hardcodes human card rankings, preventing the policy from autonomously discovering non-defensive scaling or optimal skipping. |
| `--scaffold-keys` | `2` (`train_coevolution.py:5626`) | Initial pre-granted keys in rollout (`train_coevolution.py:2236-2310`) | Historical curriculum to expose Act 4; now set to 0 for deployment alignment | E0 arm with keys=0 scored 39.94 vs champion 39.56 ($+0.37 \pm 0.53$, CI $[-0.66, +1.40]$, `2026-11-01-goal-alignment-arms.md:12`). | High risk if left at >0: Grants free keys, distorting chest/elite/campfire trade-offs and optimizing an unfaithful game where Act 4 is artificially cheap. |
| `--scaffold-key-mode` | `"rotate"` (`train_coevolution.py:5631`) | Missing key rotation assignment (`train_coevolution.py:2282-2290`) | Pins specific missing key (e.g. `no-ruby`) to force mechanism learning | Pinned `no-ruby` in ep11/ep14 produced 6.5%–7.0% Recall (mostly $\epsilon$-floor) because Recall EV ($0.093$) $\ll$ cost ($0.25$) (`docs/STATE.md:111, 121`). | High risk if pinned without rotation doping: Starves the other two key mechanisms of exposure, causing catastrophic forgetting. |
| `--reset-campfire-action-bias` | `""` (`train_coevolution.py:5567`) | First-layer campfire action one-hot weights (`train_coevolution.py:2956-3008`) | Deletes stale constant negative bias against campfire Recall | Recall carried $-35.94$ constant bias from old dead-end epochs (`2026-10-19-recall-saturated-bias.md:48`). Target `"all"` collapsed Rest rate 57% $\to$ 14% (`train_coevolution.py:2984`). | High risk if set to `"all"`: Erases correct Rest/Smith preferences. Safe as `""` once the initial historical reset in ep12 has purged the legacy $-35$ column. |
| `--champion-loadout` | `"relics"` (`train_coevolution.py:5619`) | Relic injection in champion deck annealing (`train_coevolution.py:6753-6764`) | Fix unrealistic state where late-game decks fight without relics | `relics - none` = $+11.583$ floors (SE 2.291, `2026-10-18-optimization-pass.md:124-134`). Legacy `"none"` forced champion decks to die in Act 2-3 at 6.7 HP. | Critical risk if `"none"`: 20% of batch rollouts train combat net on pathological states (high-curve deck, zero relics) that never occur in real runs. |
| `--act4-entry-hp` | `"full"` (`train_coevolution.py:5443`) | HP initialization on Act-4 entry (`train_coevolution.py:3044-3067`) | Align reverse curriculum with real game transition heal at A<5 | Real game calls `player.heal(maxHealth)` on transition (`AbstractDungeon:2562`). Full heal gave 6/90 (6.7%) wins vs harvested 3/90 (3.3%) (`2026-10-18-act4-entry-state-fidelity.md:59-65`). | High risk if set to `"harvested"`: Median entering HP was 52%, creating an unfaithful, artificially lethal Act 4 and corrupting campfire floor-52 choices into Rests. |
| `--macro-reward` | `"telescope"` (`train_coevolution.py:5450`) | Macro objective temporal structure (`train_coevolution.py:2412-2420`) | Counterfactual arm testing dense floor shaping vs sparse terminal floor | Counterfactual baseline arm (`stage E3`): `floor50` pays $\text{final\_floor}/50$ at terminal only (`train_coevolution.py:2419`). | Low risk as `"telescope"`. `"floor50"` exists only to prove whether dense intermediate floor rewards are necessary. |
| `--macro-key-potential` | `0.0` (`train_coevolution.py:5474`) | Additive key possession PBRS $W \cdot \text{keys}/3$ (`train_coevolution.py:4223`) | Telescopes key acquisition credit back to decision point | Tested in sealed evaluation: produced $-0.51$ floors (null effect, `2026-10-20-critic-and-objective-audit.md:42`). Kept at 0.0. | Low risk if 0.0. If positive, theoretically invariant under $\gamma=1.0$, but introduces slight discount distortion without proven floor gain. |

---

## 3. Mathematical Formalization of the Live Objective

In the current live run (`scratch/vol4/c2.log`), the actual objective functions and optimization losses are structured as follows:

### 3.1 Macro Step Reward Formulation
For each macro decision $t \in \{0, \dots, T-1\}$ in an episode of length $T$, the step reward $r_t$ is computed by `macro_reward_terms` ([train_coevolution.py:2375-2453](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L2375-L2453)):
$$r_t = r_{\text{floor}, t} + r_{\text{hp}, t} + r_{\text{win}, t}$$
where:
1. **Floor Term**:
   $$r_{\text{floor}, t} = \frac{\max(0, \text{floor}_{t+1} - \text{floor}_t)}{55.0}$$
   A full 55-floor run generates exactly $\sum_{t=0}^{T-1} r_{\text{floor}, t} = \frac{55}{55} = 1.0$.
2. **HP Differential Term** (`--macro-hp-mode delta`, coef $= 0.08$):
   $$r_{\text{hp}, t} = 0.08 \cdot \left( \frac{\text{HP}_{t+1}}{\text{MaxHP}_{t+1}} - \frac{\text{HP}_t}{\text{MaxHP}_t} \right) + \mathbb{I}(t = T-1 \land \text{heart\_win}) \cdot 0.5 \cdot \left( \frac{\text{HP}_T}{\text{MaxHP}_T} \right)$$
   Under undiscounted rollout summation, intermediate ratios telescope: $\sum_{t=0}^{T-1} r_{\text{hp}, t} = 0.08 \cdot (\text{ratio}_T - \text{ratio}_0)$. Under discount $\gamma = 0.995$, this operates as a slight damage-penalty shaper rather than a duration reward.
3. **Heart Bounty Term**:
   $$r_{\text{win}, t} = \begin{cases} 3.0 & \text{if } t = T-1 \land \text{heart\_win} \\ 0.0 & \text{otherwise} \end{cases}$$

### 3.2 Macro Policy Optimization (Clipped PPO Surrogate with Importance Sampling)
Actions are sampled during rollouts from behaviour policy $\mu(a|s) = (1-\epsilon)\text{softmax}(Q(s,a)/T) + \epsilon \cdot \text{uniform}(a)$. The learner minimizes `batch_macro_loss` ([train_coevolution.py:1856-1960](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L1856-L1960)) over 4 epochs:
$$L_{\text{macro}}(\theta, \phi) = L_{\text{actor}}(\theta) + 0.5 \cdot L_{\text{critic}}(\phi) + L_{\text{aux}}(\phi)$$
where:
1. **Actor Loss**:
   $$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\mu(a_t|s_t)} = \exp\left( \log \pi_\theta(a_t|s_t) - \text{beh\_logp}_t \right)$$
   $$L_{\text{actor}}(\theta) = - \sum_{t} \min\left( r_t(\theta) A_t, \text{clip}(r_t(\theta), 1 - c, 1 + c) A_t \right) - c_{\text{ent}} \mathcal{H}(\pi_\theta(\cdot|s_t))$$
   with $c = 0.2$ (`--macro-clip-ratio`), $c_{\text{ent}} = 0.01$.
2. **Critic Value Loss**:
   $$L_{\text{critic}}(\phi) = \frac{1}{2} \sum_{t} \left( V_\phi(s_t) - R_t \right)^2, \quad R_t = \sum_{k=0}^{T-1-t} \gamma^k r_{t+k}$$
3. **Multi-Scale Survival Auxiliary Loss**:
   Supervises critic representation on 4 binary survival targets: $[\text{surv}_{\text{Act1}}, \text{surv}_{\text{Act2}}, \text{surv}_{\text{Act3}}, \text{heart\_win}]$ with positive class weights $[1.0, 3.0, 4.0, 6.0]$ and outer scaling $0.05$ ([train_coevolution.py:1649-1652](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L1649-L1652)).

---

## 4. Terms We Removed or Zeroed and Why

Through rigorous paired-seed ablation experiments documented across `docs/plans/`, several components of earlier objectives were proven unhelpful or harmful and have been deliberately zeroed out:

1. **`compute_campfire_gauge_loss` ($\to 0.0$)**:
   - **Mechanism**: Penalized variance among 6 campfire action scores on a synthetic keys=0 state and enforced hardcoded margins (e.g. Smith $\ge$ Rest $+2.0$ at 100% HP; Rest $\ge$ Smith $+3.0$ at 30% HP) ([train_coevolution.py:2045-2110](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L2045-L2110)).
   - **Why Zeroed**: It penalized any learned preference for Recall or specialized smithing, while contributing only $0.006\times$ of actor gradient norm. In the `t4_nohp` ablation, zeroing both gauges produced $22.26$ vs $22.36$ ($-0.10 \pm 0.37$ floors over 600 seeds, [2026-11-01-macro-objective-arm.md:17](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-macro-objective-arm.md#L17)).
2. **`compute_card_draft_gauge_loss` ($\to 0.0$)**:
   - **Mechanism**: Forced 9 hand-picked defensive cards (Shrug It Off, Feel No Pain, Impervious, etc.) to score above SKIP on 3 synthetic states ([train_coevolution.py:2113-2167](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L2113-L2167)).
   - **Why Zeroed**: Contributed exactly 0 gradient in real training batches and represented an unverified designer prior rather than a learned value ([2026-11-01-stage5-subtraction.md:11](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-stage5-subtraction.md#L11)).
3. **`--macro-heart-potential` ($\to 0.0$)**:
   - **Mechanism**: PBRS intended to distribute the terminal $+3.0$ bounty across intermediate steps via $\gamma \phi(s_{t+1}) - \phi(s_t)$.
   - **Why Zeroed**: The auxiliary critic head was anti-informative (AUC $0.338–0.393$, Spearman $-0.269$, [2026-10-18-learned-deck-potential.md:21-46](file:///c:/made_in_AI/slay/docs/plans/2026-10-18-learned-deck-potential.md#L21-L46)). Applying this potential redistributed credit in direct opposition to actual run survival.
4. **Key Scaffolding (`--scaffold-keys 2` $\to 0$)**:
   - **Mechanism**: Pre-granted 2 keys to force training rollouts into Act 4.
   - **Why Zeroed**: In ep11/ep14, Recall rate remained pinned at $6.5\%–7.0\%$ (the $\epsilon$-exploration floor) because Recall expected value ($0.093$) was far below the campfire opportunity cost ($0.25$) ([docs/STATE.md:112](file:///c:/made_in_AI/slay/docs/STATE.md#L112)). When the user aligned the project goal to average floor rather than Heart win rate, the scaffolding was removed; an empirical 5000-game test proved zero loss ($+0.37 \pm 0.53$ floors, [2026-11-01-goal-alignment-arms.md:12](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-goal-alignment-arms.md#L12)).
5. **Campfire Bias Reset (`--reset-campfire-action-bias recall` $\to$ `""`)**:
   - **Mechanism**: Overwrote column weights for campfire actions to $0.0$ to purge historical vetoes.
   - **Why Set to Empty**: The historical $-35.9$ bias was permanently purged in ep12 ([docs/STATE.md:114](file:///c:/made_in_AI/slay/docs/STATE.md#L114)). Repeatedly running the reset on resumed checkpoints would erase newly learned campfire preferences ([2026-11-01-vol4-volume-plan.md:28](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-vol4-volume-plan.md#L28)).

---

## 5. What is NOT in the Objective

It is equally vital to document what the objective function explicitly refuses to score:

1. **No Explicit Deck-Quality or Synergy Term**:
   There is no reward for deck size, card rarity, offensive/defensive ratios, or archetype completion. The network observes the deck through a 220-slot card counter vector mapped via `nn.Linear(220, 32)` ([macro_scorer.py:348](file:///c:/made_in_AI/slay/slay_next/models/macro_scorer.py#L348)). All card drafting preferences emerge solely from downstream survival and floor progress.
2. **No Hand-Written Card Price or Tier-List Reward**:
   An offline ridge regression card price table was constructed and tested as a heuristic steering policy ([2026-11-01-card-price-arms.md](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-card-price-arms.md)). Forcing card picks by price degraded performance by $-4.19 \pm 0.48$ floors on 600 seeds
   ($t = -8.72$, CI $[-5.13, -3.25]$); always-pick-first degraded by $-11.36 \pm 0.54$.
   (The $p = 1.6 \times 10^{-10}$ in the source doc belongs to the Act-3 clear funnel
   $49/600$, not to the floor difference.) Card price shaping is entirely absent from the training objective.
3. **No Explicit Act-4 Weight Multiplier**:
   Floors 52–55 are scored with the exact same $\Delta \text{floor} / 55$ weight as Floors 1–51. Reaching Act 4 confers no bonus beyond the natural floor increments and the terminal $+3.0$ bounty on heart defeat.
4. **No Shop Purge or Card-Removal Bonus**:
   Forcing shop card purges was empirically tested across 600 seeds and resulted in $-1.55 \pm 0.51$ floors ($t = -3.07$, [2026-11-01-shop-purge-arm.md](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-shop-purge-arm.md)). Thinning the deck costs 660 gold over a run that could otherwise purchase high-value relics or potions. The training reward offers zero incentive for card removal.
5. **No Map Pathing Heuristics**:
   The Rust simulation engine contains zero heuristic pathing code ([2026-11-01-stage5-subtraction.md:14](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-stage5-subtraction.md#L14)). Node choices are 100% policy-driven. An empirical test forcing random map pathing dropped floor performance by $-7.38 \pm 0.68$ floors ($t = -10.89$, [2026-11-01-goal-alignment-arms.md:13](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-goal-alignment-arms.md#L13)), proving that map pathing is the single most valuable macro capability learned purely from floor returns.

---

## 6. Recommended Order of Exploration

If future work seeks to modify or extend the training objective, empirical discipline dictates trying interventions in the following order:

1. **Ablate Estimator Hyperparameters Before Modifying Rewards**:
   Before modifying reward terms, sweep PPO estimator parameters: test `--macro-clip-ratio` in $[0.15, 0.25]$ and evaluate batch-level vs running-mean advantage normalization. Estimator stability in off-policy macro replay has consistently out-leveraged reward crafting ([2026-11-01-macro-objective-arm.md:48](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-macro-objective-arm.md#L48)).
2. **Evaluate `--macro-hp-mode none` as a Simplifying Regularizer**:
   Since `delta` was measured statistically indistinguishable from `none` ($-0.10 \pm 0.37$ floors over 600 seeds, [2026-11-01-macro-objective-arm.md:13](file:///c:/made_in_AI/slay/docs/plans/2026-11-01-macro-objective-arm.md#L13)), setting `hp_mode=none` completely eliminates the slight discount-induced non-invariance under $\gamma=0.995$ and reduces the macro objective to purely floor progress and terminal win.
3. **Run Counterfactual Sparse Baseline (`--macro-reward floor50`)**:
   Execute the Stage E3 counterfactual arm ([train_coevolution.py:5450-5459](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L5450-L5459)) on 600 seeds. Comparing terminal-only $\text{final\_floor}/50$ against step-wise $\Delta \text{floor}/55$ determines whether intermediate step-level floor attribution provides real signal or merely decorates the terminal outcome.
4. **Outcome-Regressed Deck Potential with Strict Hysteresis Gating**:
   If densifying heart credit is re-attempted, use `tools/fit_deck_potential.py` on real run outcomes and gate application strictly with `--macro-deck-phi-gate auto` (requiring trailing AUC $\ge 0.60$, [train_coevolution.py:5500-5507](file:///c:/made_in_AI/slay/slay_next/training/train_coevolution.py#L5500-L5507)). Never re-enable the uncalibrated auxiliary critic head.
5. **Gold Opportunity-Cost Feature in Observations (Never Heuristic Shop Rewards)**:
   Because heuristic shop purges proved negative ($-1.55$ floors), do not add manual rewards for card purchases or removals. If shop policy requires enhancement, expose gold shadow price and shop inventory directly to the observation space, allowing the policy to learn the trade-off end-to-end.

---

## 7. 交接备注（验收方补，2026-11-01）

- **本文件的 14 处 `add_argument` 行号与默认值已逐条机器核对**（`--macro-hp-mode` 5460 /
  `--macro-heart-potential` 5466 / `--macro-is-ratio` 5583 / `--macro-clip-ratio` 5587 /
  `--macro-epochs` 5588 / `--macro-campfire-gauge-coef` 5611 / `--macro-card-gauge-coef` 5615 /
  `--scaffold-keys` 5626 / `--scaffold-key-mode` 5631 / `--reset-campfire-action-bias` 5567 /
  `--champion-loadout` 5619 / `--act4-entry-hp` 5443 / `--macro-reward` 5450 /
  `--macro-key-potential` 5474），**14/14 命中**；9 处下游数字（83.0% / 112.0% / −12.0% /
  +11.583 / cos 0.195 / min log −57.66 / 6.7% vs 3.3% / −35.94 / AUC 0.393）也回原文核对无误。
- 一处已修正的引用歧义：§5.2 的 `p = 1.6e-10` 属于 Act-3 通关漏斗（49/600），不是楼层差的 p；
  楼层差的正确统计量是 t=−8.72、CI [−5.13,−3.25]。
- 文件头的「Live Run Context」不再记 pid / step：改指向 `tools/gen_state.py` 与
  `scripts/jobrun.py status`，否则必然过期（首版写的是 16:52 那次已死的进程）。
- 复现脚本：`scratch/_verify_spec.py`（行号核对）、`scratch/_verify_cites.py`（文档数字核对）。
