// Pure Rust Information-Set MCTS (ISMCTS) for Slay the Spire.
//
// fidelity10 (Plan A+): the teacher's value estimate is the REAL battle
// OUTCOME — every simulation rolls out to the terminal state (victory/defeat)
// under a lexicographic greedy policy, and the backed-up value is exactly
// { win: +2 + hp-retained, loss: -2 }. The previous hand-weighted heuristic
// (hp_ratio*1.2 - threat*W + progress*0.9 + kills*0.25 + pot) was removed
// entirely: no human-tuned weights remain in the teacher's evaluation.
// The greedy rollout policy only ORDERS playout moves (kills > damage >
// block > hp preservation); it cannot bias the value estimate, which comes
// solely from the simulated game's true ending.

use crate::card::{CardId, CardType};
use crate::game::{Game, ACTION_END_TURN, ACTION_SPACE_SIZE};
use crate::player::PotionId;
use rand::seq::SliceRandom;
use rand::RngCore;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU8, Ordering};

/// Root search strategy: classic PUCT (0) or Gumbel AlphaZero Sequential Halving (1).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RootSearchMode {
    Puct = 0,
    Gumbel = 1,
}

static SEARCH_ROOT_MODE_INIT: std::sync::Once = std::sync::Once::new();
static SEARCH_ROOT_MODE: AtomicU8 = AtomicU8::new(0);
static SEARCH_PRIOR_TAU_BITS: AtomicU32 = AtomicU32::new(0);
static SEARCH_GUMBEL_NOISE_BITS: AtomicU32 = AtomicU32::new(0);
static LEAF_VALUE_BLEND_BITS: AtomicU32 = AtomicU32::new(0);
static LEAF_TRUNCATE_TURNS: AtomicI32 = AtomicI32::new(6);

fn ensure_search_config_init() {
    SEARCH_ROOT_MODE_INIT.call_once(|| {
        let mode = std::env::var("STS_MCTS_ROOT")
            .ok()
            .map(|v| v.trim().eq_ignore_ascii_case("gumbel"))
            .unwrap_or(false);
        SEARCH_ROOT_MODE.store(if mode { 1 } else { 0 }, Ordering::Relaxed);
        let tau = std::env::var("STS_MCTS_PRIOR_TAU")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|t| t.is_finite() && *t > 0.05)
            .unwrap_or(1.0);
        SEARCH_PRIOR_TAU_BITS.store(tau.to_bits(), Ordering::Relaxed);
        let noise = std::env::var("STS_MCTS_GUMBEL_NOISE")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|x| x.is_finite() && *x >= 0.0)
            .unwrap_or(0.0);
        SEARCH_GUMBEL_NOISE_BITS.store(noise.to_bits(), Ordering::Relaxed);
        let blend = std::env::var("STS_LEAF_VALUE_BLEND")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|x| x.is_finite() && *x >= 0.0 && *x <= 1.0)
            .unwrap_or(0.0);
        LEAF_VALUE_BLEND_BITS.store(blend.to_bits(), Ordering::Relaxed);
        let trunc_t = std::env::var("STS_LEAF_TRUNCATE_TURNS")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|t| *t >= 1 && *t <= 25)
            .unwrap_or(6);
        LEAF_TRUNCATE_TURNS.store(trunc_t, Ordering::Relaxed);
    });
}

pub fn get_search_root_mode() -> RootSearchMode {
    ensure_search_config_init();
    if SEARCH_ROOT_MODE.load(Ordering::Relaxed) == 1 {
        RootSearchMode::Gumbel
    } else {
        RootSearchMode::Puct
    }
}

pub fn set_search_root_mode(mode: &str) -> Result<(), String> {
    ensure_search_config_init();
    let m = mode.trim().to_ascii_lowercase();
    match m.as_str() {
        "puct" => {
            SEARCH_ROOT_MODE.store(0, Ordering::Relaxed);
            Ok(())
        }
        "gumbel" => {
            SEARCH_ROOT_MODE.store(1, Ordering::Relaxed);
            Ok(())
        }
        _ => Err(format!("unknown root search mode '{}', expected puct|gumbel", mode)),
    }
}

pub fn get_search_prior_tau() -> f32 {
    ensure_search_config_init();
    let v = f32::from_bits(SEARCH_PRIOR_TAU_BITS.load(Ordering::Relaxed));
    if v.is_finite() && v > 0.05 { v } else { 1.0 }
}

pub fn set_search_prior_tau(tau: f32) -> Result<(), String> {
    ensure_search_config_init();
    if !tau.is_finite() || tau <= 0.05 || tau > 10.0 {
        return Err(format!("invalid search prior tau {}", tau));
    }
    SEARCH_PRIOR_TAU_BITS.store(tau.to_bits(), Ordering::Relaxed);
    Ok(())
}

pub fn get_gumbel_noise() -> f32 {
    ensure_search_config_init();
    let v = f32::from_bits(SEARCH_GUMBEL_NOISE_BITS.load(Ordering::Relaxed));
    if v.is_finite() && v >= 0.0 { v } else { 0.0 }
}

pub fn set_gumbel_noise(scale: f32) -> Result<(), String> {
    ensure_search_config_init();
    if !scale.is_finite() || scale < 0.0 || scale > 5.0 {
        return Err(format!("invalid gumbel noise scale {}", scale));
    }
    SEARCH_GUMBEL_NOISE_BITS.store(scale.to_bits(), Ordering::Relaxed);
    Ok(())
}

pub fn get_leaf_value_blend() -> f32 {
    ensure_search_config_init();
    let v = f32::from_bits(LEAF_VALUE_BLEND_BITS.load(Ordering::Relaxed));
    if v.is_finite() && (0.0..=1.0).contains(&v) { v } else { 0.0 }
}

pub fn set_leaf_value_blend(blend: f32) -> Result<(), String> {
    ensure_search_config_init();
    if !blend.is_finite() || !(0.0..=1.0).contains(&blend) {
        return Err(format!("invalid leaf value blend {}", blend));
    }
    LEAF_VALUE_BLEND_BITS.store(blend.to_bits(), Ordering::Relaxed);
    Ok(())
}

pub fn get_leaf_truncate_turns() -> i32 {
    ensure_search_config_init();
    LEAF_TRUNCATE_TURNS.load(Ordering::Relaxed).clamp(1, MAX_ROLLOUT_TURNS)
}

pub fn set_leaf_truncate_turns(turns: i32) -> Result<(), String> {
    ensure_search_config_init();
    if !(1..=MAX_ROLLOUT_TURNS).contains(&turns) {
        return Err(format!("invalid leaf truncate turns {}", turns));
    }
    LEAF_TRUNCATE_TURNS.store(turns, Ordering::Relaxed);
    Ok(())
}

/// Safe duplicate-card canonicalization inside internal MCTS nodes:
/// collapses strictly identical cards in hand (same CardId, upgraded, effective cost, ethereal)
/// targeting the same monster slot, eliminating redundant commutative subtrees.
pub fn canonicalize_internal_actions(game: &Game, valid: &[usize]) -> Vec<usize> {
    if valid.len() <= 2 {
        return valid.to_vec();
    }
    let mut out = Vec::with_capacity(valid.len());
    let mut seen: smallvec::SmallVec<[(u16, bool, i32, usize); 16]> = smallvec::SmallVec::new();
    for &a in valid {
        if a < 50 {
            let (hand_idx, rel_t) = if a < 40 { (a / 4, a % 4) } else { (a - 40, 99) };
            if let Some(c) = game.player.hand.get(hand_idx) {
                let eff_cost = game.player.card_effective_cost(c);
                let key = (c.id as u16, c.upgraded, eff_cost, rel_t);
                if seen.contains(&key) {
                    continue;
                }
                seen.push(key);
            }
        }
        out.push(a);
    }
    if out.is_empty() { valid.to_vec() } else { out }
}

/// Canonicalize duplicate hand card actions at the search root while merging their prior mass.
pub fn canonicalize_root_hand_priors(
    game: &Game,
    valid: &[usize],
    p_priors: &[f32; ACTION_SPACE_SIZE],
) -> (Vec<usize>, [f32; ACTION_SPACE_SIZE]) {
    let mut dedup_priors = *p_priors;
    if valid.len() <= 2 {
        return (valid.to_vec(), dedup_priors);
    }
    let mut out = Vec::with_capacity(valid.len());
    let mut seen: smallvec::SmallVec<[((u16, bool, i32, usize), usize); 16]> = smallvec::SmallVec::new();
    for &a in valid {
        if a < 50 {
            let (hand_idx, rel_t) = if a < 40 { (a / 4, a % 4) } else { (a - 40, 99) };
            if let Some(c) = game.player.hand.get(hand_idx) {
                let eff_cost = game.player.card_effective_cost(c);
                let key = (c.id as u16, c.upgraded, eff_cost, rel_t);
                if let Some(&(_, rep_a)) = seen.iter().find(|(k, _)| *k == key) {
                    dedup_priors[rep_a] += p_priors[a].max(0.0);
                    dedup_priors[a] = 0.0;
                    continue;
                }
                seen.push((key, a));
            }
        }
        out.push(a);
    }
    if out.is_empty() {
        return (valid.to_vec(), *p_priors);
    }
    let sum_p: f32 = out.iter().map(|&a| dedup_priors[a].max(0.0)).sum();
    if sum_p > 1e-6 {
        for &a in &out {
            dedup_priors[a] = dedup_priors[a].max(0.0) / sum_p;
        }
    }
    (out, dedup_priors)
}

/// Rollout caps: a fight that cannot be finished within these bounds is
/// treated as a loss (-2). Caps are set far above any realistic fight length
/// so tank bosses (Hexaghost 250 HP, ~12-15 greedy turns ≈ 100 steps) always
/// reach a TRUE terminal outcome — a 90-step cap wrongly labeled slow-but-won
/// tank fights as defeats and biased the teacher against attrition play.
const MAX_ROLLOUT_TURNS: i32 = 25;
const MAX_ROLLOUT_STEPS: usize = 200;

pub struct RustMCTS {
    pub n_sims: usize,
    pub c_puct: f32,
}

impl RustMCTS {
    pub fn new(n_sims: usize) -> Self {
        Self {
            n_sims,
            c_puct: 1.25,
        }
    }

    pub fn search(&self, root_game: &Game, seed: u64) -> (usize, [f32; ACTION_SPACE_SIZE]) {
        self.search_with_prior(root_game, seed, None)
    }

    /// Evaluates multi-action turn sequences via TurnSequencePlanner (BoD + Strategic Immunity Pareto search).
    pub fn plan_turn_sequences(&self, root_game: &Game) -> Vec<crate::turn_planner::CandidatePlan> {
        crate::turn_planner::TurnSequencePlanner::plan_pareto(root_game, 16, 8)
    }

    pub fn search_with_prior(
        &self,
        root_game: &Game,
        seed: u64,
        prior: Option<&[f32]>,
    ) -> (usize, [f32; ACTION_SPACE_SIZE]) {
        let (act, dist, _q, _survived) = self.search_with_outcome(root_game, seed, prior);
        (act, dist)
    }

    pub fn search_with_outcome(
        &self,
        root_game: &Game,
        seed: u64,
        prior: Option<&[f32]>,
    ) -> (usize, [f32; ACTION_SPACE_SIZE], f32, bool) {
        self.search_with_mode(root_game, seed, prior, get_search_root_mode())
    }

    pub fn search_with_mode(
        &self,
        root_game: &Game,
        seed: u64,
        prior: Option<&[f32]>,
        root_mode: RootSearchMode,
    ) -> (usize, [f32; ACTION_SPACE_SIZE], f32, bool) {
        let valid_acts = root_game.valid_actions();

        // Durable potion assets are regulated purely by rollout_to_outcome physical asset economics
        // (pot_retention * pot_weight) and PUCT neural policy prior, eliminating artificial hard rules.

        let mut visits = [0u32; ACTION_SPACE_SIZE];
        let mut total_values = [0.0f32; ACTION_SPACE_SIZE];

        if valid_acts.is_empty() {
            return (ACTION_END_TURN, [0.0; ACTION_SPACE_SIZE], -1.0, false);
        }
        if valid_acts.len() == 1 {
            let mut dist = [0.0; ACTION_SPACE_SIZE];
            dist[valid_acts[0]] = 1.0;
            let a = valid_acts[0];
            if a != ACTION_END_TURN {
                let mut sim = root_game.clone();
                sim.apply_action(a);
                let won = (sim.victory && !sim.smoked)
                    || (sim.monsters.iter().all(|m| !m.alive && !m.half_dead)
                        && sim.player.current_hp > 0
                        && !sim.smoked);
                if won {
                    return (a, dist, 1.5, true);
                }
            }
            return (valid_acts[0], dist, 0.0, false);
        }

        let hide_intents = root_game.hides_enemy_intents();
        let mut sanitized_root_buf: Option<Game> = None;
        if hide_intents && hidden_info_reseed_enabled() {
            let mut sg = root_game.clone();
            reseed_hidden_rng(&mut sg, seed ^ 0x5245_5345_5444_4F4D);
            sanitized_root_buf = Some(sg);
        }
        let obs_root = sanitized_root_buf.as_ref().unwrap_or(root_game);

        // Fast-path: Exact Combinatorial Lethal Solver (TurnLethalSolver, depth <= 4, < 25us).
        // If an active card, potion, or multi-step combination immediately achieves combat victory,
        // return the optimal opening action immediately without expanding MCTS.
        if let Some(lethal_act) = TurnLethalSolver::solve(obs_root) {
            let mut dist = [0.0f32; ACTION_SPACE_SIZE];
            dist[lethal_act] = 1.0;
            return (lethal_act, dist, 1.5, true);
        }

        // Skip Pareto turn planner on trivial 0-energy turns or low-budget normal fights (TurnLethalSolver already checked).
        let candidate_plans = if (obs_root.player.energy <= 0 && valid_acts.len() <= 2)
            || (self.n_sims <= 24 && !obs_root.is_hard_or_boss)
        {
            Vec::new()
        } else {
            crate::turn_planner::TurnSequencePlanner::plan_pareto(obs_root, 12, 6)
        };

        // Fast-path 2: If any planned sequence yields victory, return the optimal opening action.
        // Conservation of Resources: prefer winning without burning potions (potions_used == 0),
        // and maximize remaining player HP at victory.
        let has_spot_weakness_in_hand =
            hide_intents && obs_root.player.hand.iter().any(|c| c.id == CardId::SpotWeakness);
        let has_perm_card_in_hand = obs_root.player.hand.iter().any(|c| {
            matches!(c.id, CardId::Feed | CardId::HandOfGreed | CardId::RitualDagger)
                || (c.id == CardId::Reaper && obs_root.player.current_hp < obs_root.player.max_hp)
        }) && obs_root.monsters.iter().any(|m| m.alive && !m.is_minion_name());
        let mut best_win_plan: Option<&crate::turn_planner::CandidatePlan> = None;
        for plan in &candidate_plans {
            if hide_intents && (has_spot_weakness_in_hand || plan.actions.contains(&ACTION_END_TURN)) {
                continue;
            }
            if has_perm_card_in_hand && !plan.actions.iter().any(|&a| {
                a < 50 && obs_root.player.hand.get(if a < 40 { a / 4 } else { a - 40 })
                    .map_or(false, |c| matches!(c.id, CardId::Feed | CardId::HandOfGreed | CardId::RitualDagger | CardId::Reaper))
            }) {
                continue;
            }
            if plan.terminal
                && ((plan.leaf_game.victory && !plan.leaf_game.smoked)
                    || (plan.leaf_game.monsters.iter().all(|m| !m.alive && !m.half_dead)
                        && plan.leaf_game.player.current_hp > 0
                        && !plan.leaf_game.smoked))
                && valid_acts.contains(&plan.first_action)
            {
                let is_better = match best_win_plan {
                    None => true,
                    Some(curr) => {
                        if plan.outcome.potions_used != curr.outcome.potions_used {
                            plan.outcome.potions_used < curr.outcome.potions_used
                        } else {
                            plan.leaf_game.player.current_hp > curr.leaf_game.player.current_hp
                        }
                    }
                };
                if is_better {
                    best_win_plan = Some(plan);
                }
            }
        }
        if let Some(win_plan) = best_win_plan {
            let mut dist = [0.0f32; ACTION_SPACE_SIZE];
            dist[win_plan.first_action] = 1.0;
            return (win_plan.first_action, dist, 1.5, true);
        }

        // Initialize priors over valid actions.
        // When `prior` is None (default deployment & honest search), use the fast
        // factorized playout prior softly mixed with uniform instead of blind 1/N;
        // when neural `prior` is supplied, blend 0.85 * norm_p + 0.15 * playout.
        let playout_mlp = crate::playout_policy::active_mlp();
        let playout_root_priors =
            crate::playout_policy::action_priors_with(&playout_mlp, obs_root, &valid_acts, 1.35);
        let prior_tau = get_search_prior_tau();
        let mut p_priors = [0.0f32; ACTION_SPACE_SIZE];
        if let Some(p) = prior {
            let inv_tau = 1.0f32 / prior_tau.max(0.05);
            let mut sum_p = 0.0f32;
            let mut temp_p: smallvec::SmallVec<[f32; 16]> = smallvec::SmallVec::with_capacity(valid_acts.len());
            for &a in &valid_acts {
                let raw = if a < p.len() { p[a].max(0.0) } else { 0.0 };
                let adj = if (prior_tau - 1.0).abs() > 1e-3 && raw > 0.0 {
                    raw.powf(inv_tau)
                } else {
                    raw
                };
                temp_p.push(adj);
                sum_p += adj;
            }
            if sum_p > 1e-6 {
                for (i, &a) in valid_acts.iter().enumerate() {
                    let np = temp_p[i] / sum_p;
                    p_priors[a] = 0.85 * np + 0.15 * playout_root_priors[i];
                }
            } else {
                for (i, &a) in valid_acts.iter().enumerate() {
                    p_priors[a] = playout_root_priors[i];
                }
            }
        } else {
            for (i, &a) in valid_acts.iter().enumerate() {
                p_priors[a] = playout_root_priors[i];
            }
        }

        // Group Pareto plans by unique opening action to eliminate combinatorial permutation bias
        // (ensures cheap multi-combo attacks do not artificially starve high-cost / Power cards).
        let mut unique_opening_acts: smallvec::SmallVec<[(usize, bool, &crate::turn_planner::CandidatePlan); 8]> = smallvec::SmallVec::new();
        for plan in &candidate_plans {
            if !valid_acts.contains(&plan.first_action) {
                continue;
            }
            if let Some(existing) = unique_opening_acts.iter_mut().find(|(a, _, _)| *a == plan.first_action) {
                if plan.has_power {
                    existing.1 = true;
                }
                let curr_o = &existing.2.outcome;
                let new_o = &plan.outcome;
                let new_key = (new_o.kills, new_o.effective_block, new_o.delta_damage, -new_o.potions_used);
                let curr_key = (curr_o.kills, curr_o.effective_block, curr_o.delta_damage, -curr_o.potions_used);
                if new_key > curr_key {
                    existing.2 = plan;
                }
            } else {
                unique_opening_acts.push((plan.first_action, plan.has_power, plan));
            }
        }

        // Prior enhancement: boost each unique Pareto candidate opening action once,
        // granting Strategic Immunity power plans an extra boost.
        if !unique_opening_acts.is_empty() {
            for &(act, has_power, _) in &unique_opening_acts {
                let boost = if has_power { 0.12 } else { 0.08 };
                p_priors[act] += boost;
            }
            let sum_p: f32 = valid_acts.iter().map(|&a| p_priors[a]).sum();
            if sum_p > 1e-6 {
                for &a in &valid_acts {
                    p_priors[a] /= sum_p;
                }
            }
        }

        // Adaptive compute scaling based on Policy Margin Gating & Action Space Degradation.
        let mut p1 = 0.0f32;
        let mut p2 = 0.0f32;
        for &a in &valid_acts {
            let p = p_priors[a];
            if p > p1 {
                p2 = p1;
                p1 = p;
            } else if p > p2 {
                p2 = p;
            }
        }
        let policy_margin = (p1 - p2).max(0.0);
        let incoming_threat = compute_observable_incoming_threat(root_game);
        let unblocked_threat = (incoming_threat - root_game.player.block).max(0);

        static ROOT_BUDGET_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_playout_budget = *ROOT_BUDGET_ENABLED.get_or_init(|| {
            std::env::var("STS_MCTS_ROOT_BUDGET").map(|v| v == "1").unwrap_or(false)
        });

        let mut target_sims = self.n_sims;
        if prior.is_some() && policy_margin > 0.50 && unblocked_threat == 0 {
            let scale = 1.0 - 0.65 * ((policy_margin - 0.50) / 0.50);
            target_sims = ((self.n_sims as f32) * scale).max(20.0).round() as usize;
        } else if allow_playout_budget
            && !root_game.is_hard_or_boss
            && policy_margin > 0.55
            && unblocked_threat == 0
        {
            let scale = 1.0 - 0.50 * ((policy_margin - 0.55) / 0.45);
            target_sims = ((self.n_sims as f32) * scale).max(24.0).round() as usize;
        }

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let reseed = hidden_info_reseed_enabled();

        // Multi-Step PUCT Tree Arena with ISMCTS availability counts.
        struct PuctNode {
            valid_acts: smallvec::SmallVec<[usize; 16]>,
            priors: smallvec::SmallVec<[f32; 16]>,
            visits: smallvec::SmallVec<[u32; 16]>,
            avail_visits: smallvec::SmallVec<[u32; 16]>,
            total_val: smallvec::SmallVec<[f32; 16]>,
            children: smallvec::SmallVec<[i32; 16]>,
        }
        impl PuctNode {
            fn new(acts: &[usize], priors: smallvec::SmallVec<[f32; 16]>) -> Self {
                let k = acts.len();
                let mut v = smallvec::SmallVec::new();
                v.extend_from_slice(acts);
                Self {
                    valid_acts: v,
                    priors,
                    visits: smallvec::smallvec![0; k],
                    avail_visits: smallvec::smallvec![0; k],
                    total_val: smallvec::smallvec![0.0; k],
                    children: smallvec::smallvec![-1; k],
                }
            }
            #[inline]
            fn select_legal_edge(&mut self, legal: &[usize], c_puct: f32) -> Option<usize> {
                let mut legal_v = 0u32;
                let mut legal_q = 0.0f32;
                let mut any_legal = false;
                for i in 0..self.valid_acts.len() {
                    if legal.contains(&self.valid_acts[i]) {
                        self.avail_visits[i] += 1;
                        legal_v += self.visits[i];
                        legal_q += self.total_val[i];
                        any_legal = true;
                    }
                }
                if !any_legal {
                    return None;
                }
                let fpu = if legal_v > 0 {
                    legal_q / (legal_v as f32)
                } else {
                    0.0
                };
                let mut best_score = -f32::INFINITY;
                let mut best_e = None;
                for i in 0..self.valid_acts.len() {
                    if !legal.contains(&self.valid_acts[i]) {
                        continue;
                    }
                    let n = self.visits[i] as f32;
                    let avail_n = self.avail_visits[i].max(1) as f32;
                    let q = if n > 0.0 { self.total_val[i] / n } else { fpu };
                    let u = c_puct * self.priors[i] * avail_n.sqrt() / (1.0 + n);
                    let score = q + u;
                    if score > best_score {
                        best_score = score;
                        best_e = Some(i);
                    }
                }
                best_e
            }
        }

        const MAX_TREE_NODES: usize = 512;
        const MAX_TREE_DEPTH: usize = 12;

        let mut root_priors_vec: smallvec::SmallVec<[f32; 16]> = smallvec::SmallVec::with_capacity(valid_acts.len());
        for &a in &valid_acts {
            root_priors_vec.push(p_priors[a]);
        }
        let mut nodes: Vec<PuctNode> = Vec::with_capacity(64);
        nodes.push(PuctNode::new(&valid_acts, root_priors_vec));

        let mut cur_legal: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
        let mut child_legal: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();

        if root_mode == RootSearchMode::Gumbel && nodes[0].valid_acts.len() >= 2 {
            let (g_acts, g_priors_arr) = canonicalize_root_hand_priors(obs_root, &valid_acts, &p_priors);
            if g_acts.len() >= 2 {
                let mut g_priors_vec: smallvec::SmallVec<[f32; 16]> = smallvec::SmallVec::with_capacity(g_acts.len());
                for &a in &g_acts {
                    g_priors_vec.push(g_priors_arr[a]);
                }
                nodes[0] = PuctNode::new(&g_acts, g_priors_vec);
                let k = nodes[0].valid_acts.len();
                let noise_scale = get_gumbel_noise();
                let mut log_pi: smallvec::SmallVec<[f32; 16]> = smallvec::SmallVec::with_capacity(k);
                let mut gumbel: smallvec::SmallVec<[f32; 16]> = smallvec::SmallVec::with_capacity(k);
                for i in 0..k {
                    log_pi.push(nodes[0].priors[i].max(1e-6).ln());
                    if noise_scale > 0.0 {
                        let u = (((rng.next_u32() as f64) + 0.5) / ((u32::MAX as f64) + 1.0)).clamp(1e-7, 1.0 - 1e-7);
                        gumbel.push((-(-u.ln()).ln()) as f32 * noise_scale);
                    } else {
                        gumbel.push(0.0);
                    }
                }
                let m = k.min(8);
                let mut active: smallvec::SmallVec<[usize; 16]> = (0..k).collect();
                active.sort_by(|&a, &b| {
                    (gumbel[b] + log_pi[b])
                        .partial_cmp(&(gumbel[a] + log_pi[a]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                active.truncate(m);

                // Only seed Pareto candidates that belong to Gumbel's active survivor subset.
                let mut seeded_count = 0usize;
                for &(act, _, best_plan) in &unique_opening_acts {
                    if let Some(e_idx) = nodes[0].valid_acts.iter().position(|&x| x == act) {
                        if !active.contains(&e_idx) {
                            continue;
                        }
                        let mut leaf_sim = if reseed {
                            let mut det_root = root_game.clone();
                            reseed_hidden_rng(&mut det_root, seed ^ (act as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                            for &pa in &best_plan.actions {
                                if det_root.is_terminal() {
                                    break;
                                }
                                det_root.apply_action(pa);
                            }
                            det_root
                        } else {
                            best_plan.leaf_game.clone()
                        };
                        let val = if leaf_sim.is_terminal() {
                            terminal_value(&leaf_sim, root_game, 0).0
                        } else {
                            let mut seed_rng = Xoshiro256PlusPlus::seed_from_u64(
                                seed ^ (act as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                            );
                            rollout_to_outcome_with_mlp(&mut leaf_sim, &mut seed_rng, root_game, &playout_mlp)
                        };
                        nodes[0].visits[e_idx] += 1;
                        nodes[0].avail_visits[e_idx] += 1;
                        nodes[0].total_val[e_idx] += val;
                        seeded_count += 1;
                    }
                }
                if seeded_count >= target_sims {
                    target_sims = target_sims.max(seeded_count + 5);
                }

                let n_phases = ((m as f32).log2().ceil() as usize).max(1);
                let mut remaining_sims = target_sims.saturating_sub(seeded_count).max(active.len());
                let c_visit = 20.0f32;
                let c_scale = 0.35f32;

                for phase in 0..n_phases {
                    if active.len() <= 1 || remaining_sims < active.len() {
                        break;
                    }
                    let phases_left = (n_phases - phase).max(1);
                    let phase_budget = (remaining_sims / phases_left).max(active.len());
                    let per_cand = (phase_budget / active.len())
                        .max(1)
                        .min((remaining_sims / active.len()).max(1));
                    let mut phase_seeds: smallvec::SmallVec<[u64; 32]> = smallvec::SmallVec::with_capacity(per_cand);
                    for s_j in 0..per_cand {
                        let mix = (((phase as u64) << 32) | ((s_j as u64) + 1)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        phase_seeds.push(seed ^ mix);
                    }
                    for &root_e in &active {
                        for &det_seed in &phase_seeds {
                            if remaining_sims == 0 {
                                break;
                            }
                            remaining_sims = remaining_sims.saturating_sub(1);

                            let mut sim_game = root_game.clone();
                            if reseed {
                                reseed_hidden_rng(&mut sim_game, det_seed);
                            }
                            let mut rollout_rng = Xoshiro256PlusPlus::seed_from_u64(det_seed ^ 0xA076_1D64_78BD_642F);
                            let mut path: smallvec::SmallVec<[(usize, usize); 16]> = smallvec::SmallVec::new();
                            let mut cur_node = 0usize;
                            let mut first_step = true;

                            loop {
                                let e_idx = if first_step {
                                    first_step = false;
                                    nodes[0].avail_visits[root_e] += 1;
                                    root_e
                                } else {
                                    sim_game.valid_actions_into(&mut cur_legal);
                                    match nodes[cur_node].select_legal_edge(&cur_legal, self.c_puct) {
                                        Some(e) => e,
                                        None => break,
                                    }
                                };
                                path.push((cur_node, e_idx));
                                let chosen_act = nodes[cur_node].valid_acts[e_idx];
                                let prev_edge_visits = nodes[cur_node].visits[e_idx];
                                let child_ptr = nodes[cur_node].children[e_idx];

                                let step_trans = sim_game.step_with_bod(chosen_act);
                                if chosen_act == ACTION_END_TURN || step_trans.is_boundary || sim_game.is_terminal() {
                                    break;
                                }
                                if child_ptr >= 0 {
                                    cur_node = child_ptr as usize;
                                    if path.len() >= MAX_TREE_DEPTH {
                                        break;
                                    }
                                    continue;
                                }
                                if prev_edge_visits >= 1 && nodes.len() < MAX_TREE_NODES && path.len() < MAX_TREE_DEPTH {
                                    sim_game.valid_actions_into(&mut child_legal);
                                    let child_valid = canonicalize_internal_actions(&sim_game, &child_legal);
                                    if child_valid.len() >= 2 {
                                        let c_priors = crate::playout_policy::action_priors_with(&playout_mlp, &sim_game, &child_valid, 1.35);
                                        let new_idx = nodes.len();
                                        nodes.push(PuctNode::new(&child_valid, c_priors));
                                        nodes[cur_node].children[e_idx] = new_idx as i32;
                                    }
                                }
                                break;
                            }

                            let val = if sim_game.is_terminal() {
                                terminal_value(&sim_game, root_game, 0).0
                            } else {
                                rollout_to_outcome_with_mlp(&mut sim_game, &mut rollout_rng, root_game, &playout_mlp)
                            };
                            for &(n_idx, e_idx) in &path {
                                nodes[n_idx].visits[e_idx] += 1;
                                nodes[n_idx].total_val[e_idx] += val;
                            }
                        }
                    }
                    let max_n = nodes[0].visits.iter().copied().max().unwrap_or(1) as f32;
                    let sigma = |q: f32| -> f32 { (c_visit + max_n) * c_scale * (q / 2.5) };
                    active.sort_by(|&a, &b| {
                        let qa = nodes[0].total_val[a] / (nodes[0].visits[a].max(1) as f32);
                        let qb = nodes[0].total_val[b] / (nodes[0].visits[b].max(1) as f32);
                        let sa = gumbel[a] + log_pi[a] + sigma(qa);
                        let sb = gumbel[b] + log_pi[b] + sigma(qb);
                        sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let next_len = (active.len() + 1) / 2;
                    active.truncate(next_len.max(1));
                }

                let max_n = nodes[0].visits.iter().copied().max().unwrap_or(1) as f32;
                let sigma = |q: f32| -> f32 { (c_visit + max_n) * c_scale * (q / 2.5) };
                let mut sum_v = 0.0f32;
                let mut sum_q_w = 0.0f32;
                for i in 0..k {
                    let n = nodes[0].visits[i] as f32;
                    if n > 0.0 {
                        sum_v += n;
                        sum_q_w += nodes[0].total_val[i];
                    }
                }
                let v_mix = if sum_v > 0.0 { sum_q_w / sum_v } else { 0.0 };

                let mut imp_logits: smallvec::SmallVec<[f32; 16]> = smallvec::SmallVec::with_capacity(k);
                let mut max_l = -f32::INFINITY;
                for i in 0..k {
                    let n = nodes[0].visits[i];
                    let q = if n > 0 { nodes[0].total_val[i] / (n as f32) } else { v_mix };
                    let l = log_pi[i] + sigma(q);
                    if l > max_l { max_l = l; }
                    imp_logits.push(l);
                }
                let mut dist = [0.0f32; ACTION_SPACE_SIZE];
                let mut exp_sum = 0.0f32;
                let mut visits_arr = [0u32; ACTION_SPACE_SIZE];
                let mut q_arr = [0.0f32; ACTION_SPACE_SIZE];
                for i in 0..k {
                    let act = nodes[0].valid_acts[i];
                    let e = (imp_logits[i] - max_l).clamp(-30.0, 0.0).exp();
                    dist[act] = e;
                    exp_sum += e;
                    let n = nodes[0].visits[i];
                    visits_arr[act] = n;
                    q_arr[act] = if n > 0 { nodes[0].total_val[i] / (n as f32) } else { v_mix };
                }
                if exp_sum > 1e-6 {
                    for &a in &nodes[0].valid_acts {
                        dist[a] /= exp_sum;
                    }
                }
                let pick_rule = pick_rule_from_env();
                let (best_action, best_q) = if pick_rule == "kl" {
                    pick_root_action_with_priors(
                        &nodes[0].valid_acts,
                        &visits_arr,
                        &q_arr,
                        &g_priors_arr,
                        "kl",
                        tie_eps_from_env(),
                        kl_beta_from_env(),
                    )
                } else {
                    let best_e = active[0];
                    let ba = nodes[0].valid_acts[best_e];
                    let bq = if nodes[0].visits[best_e] > 0 {
                        nodes[0].total_val[best_e] / (nodes[0].visits[best_e] as f32)
                    } else {
                        v_mix
                    };
                    (ba, bq)
                };
                return (best_action, dist, best_q, best_q >= 1.0);
            }
        }

        // PUCT root seeding from Pareto turn plans.
        let mut seeded_count = 0usize;
        for &(act, _, best_plan) in &unique_opening_acts {
            if let Some(e_idx) = nodes[0].valid_acts.iter().position(|&x| x == act) {
                let mut leaf_sim = if reseed {
                    let mut det_root = root_game.clone();
                    reseed_hidden_rng(&mut det_root, seed ^ (act as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    for &pa in &best_plan.actions {
                        if det_root.is_terminal() {
                            break;
                        }
                        det_root.apply_action(pa);
                    }
                    det_root
                } else {
                    best_plan.leaf_game.clone()
                };
                let val = if leaf_sim.is_terminal() {
                    terminal_value(&leaf_sim, root_game, 0).0
                } else {
                    rollout_to_outcome_with_mlp(&mut leaf_sim, &mut rng, root_game, &playout_mlp)
                };
                nodes[0].visits[e_idx] += 1;
                nodes[0].avail_visits[e_idx] += 1;
                nodes[0].total_val[e_idx] += val;
                seeded_count += 1;
            }
        }
        if seeded_count >= target_sims {
            target_sims = target_sims.max(seeded_count + 5);
        }

        for sim in seeded_count..target_sims {
            // Racing / Sequential Halving early stopping on root edges
            let remaining = (target_sims - sim) as u32;
            let mut top1 = 0u32;
            let mut top2 = 0u32;
            for &v in &nodes[0].visits {
                if v > top1 {
                    top2 = top1;
                    top1 = v;
                } else if v > top2 {
                    top2 = v;
                }
            }
            if top1 > top2 + remaining {
                break;
            }
            let dyn_thresh = (target_sims / 2).max(20);
            if sim >= dyn_thresh && sim % 5 == 0 && top1 >= (dyn_thresh * 2 / 3) as u32 && (top2 == 0 || top1 >= 3 * top2) {
                break;
            }

            let mut sim_game = root_game.clone();
            if reseed {
                reseed_hidden_rng(&mut sim_game, seed ^ (sim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            }
            let mut path: smallvec::SmallVec<[(usize, usize); 16]> = smallvec::SmallVec::new();
            let mut cur_node = 0usize;

            loop {
                let e_idx = if cur_node == 0 {
                    match nodes[0].select_legal_edge(&valid_acts, self.c_puct) {
                        Some(e) => e,
                        None => break,
                    }
                } else {
                    sim_game.valid_actions_into(&mut cur_legal);
                    match nodes[cur_node].select_legal_edge(&cur_legal, self.c_puct) {
                        Some(e) => e,
                        None => break,
                    }
                };
                path.push((cur_node, e_idx));
                let chosen_act = nodes[cur_node].valid_acts[e_idx];
                let prev_edge_visits = nodes[cur_node].visits[e_idx];
                let child_ptr = nodes[cur_node].children[e_idx];

                let step_trans = sim_game.step_with_bod(chosen_act);
                if chosen_act == ACTION_END_TURN || step_trans.is_boundary || sim_game.is_terminal() {
                    break;
                }
                if child_ptr >= 0 {
                    cur_node = child_ptr as usize;
                    if path.len() >= MAX_TREE_DEPTH {
                        break;
                    }
                    continue;
                }
                // Expand multi-step internal child node on second visit to this edge
                if prev_edge_visits >= 1 && nodes.len() < MAX_TREE_NODES && path.len() < MAX_TREE_DEPTH {
                    sim_game.valid_actions_into(&mut child_legal);
                    let child_valid = canonicalize_internal_actions(&sim_game, &child_legal);
                    if child_valid.len() >= 2 {
                        let c_priors = crate::playout_policy::action_priors_with(&playout_mlp, &sim_game, &child_valid, 1.35);
                        let new_idx = nodes.len();
                        nodes.push(PuctNode::new(&child_valid, c_priors));
                        nodes[cur_node].children[e_idx] = new_idx as i32;
                    }
                }
                break;
            }

            let val = if sim_game.is_terminal() {
                terminal_value(&sim_game, root_game, 0).0
            } else {
                rollout_to_outcome_with_mlp(&mut sim_game, &mut rng, root_game, &playout_mlp)
            };

            for &(n_idx, e_idx) in &path {
                nodes[n_idx].visits[e_idx] += 1;
                nodes[n_idx].total_val[e_idx] += val;
            }
        }

        for (i, &a) in nodes[0].valid_acts.iter().enumerate() {
            visits[a] = nodes[0].visits[i];
            total_values[a] = nodes[0].total_val[i];
        }

        // Return best action & normalized visit distribution
        let total_v = visits.iter().sum::<u32>().max(1) as f32;
        let mut dist = [0.0f32; ACTION_SPACE_SIZE];
        let mut q_of = [0.0f32; ACTION_SPACE_SIZE];

        let debug_mcts = mcts_debug_enabled();
        for &a in &valid_acts {
            let v = visits[a];
            dist[a] = v as f32 / total_v;
            q_of[a] = total_values[a] / (v as f32).max(1.0);
            if debug_mcts {
                eprintln!(
                    "ACTION {}: v={}, q={:.4}, p={:.4}, tot_val={:.4}, nodes={}",
                    a, v, q_of[a], p_priors[a], total_values[a], nodes.len()
                );
            }
        }

        let (best_action, max_q) = pick_root_action_with_priors(
            &valid_acts,
            &visits,
            &q_of,
            &p_priors,
            pick_rule_from_env(),
            tie_eps_from_env(),
            kl_beta_from_env(),
        );
        let is_survived = max_q >= 1.0;
        (best_action, dist, max_q, is_survived)
    }
}

/// TurnLethalSolver: Micro DFS branch-and-bound solver for exact combinatorial lethal within the current turn.
/// Evaluates deterministic card and potion combinations up to depth 4 (<25us) to find guaranteed victory sequences.
/// Prioritizes preserving cards over spending durable consumable potions, and maximizes retained player HP.
pub struct TurnLethalSolver;

#[inline]
fn is_nondet_lethal_action(g: &Game, a: usize) -> bool {
    if a < 50 {
        let hand_idx = if a < 40 { a / 4 } else { a - 40 };
        if let Some(card) = g.player.hand.get(hand_idx) {
            return match card.id {
                CardId::Havoc | CardId::InfernalBlade => true,
                CardId::SpotWeakness => g.hides_enemy_intents(),
                CardId::SwordBoomerang => g.monsters.iter().filter(|m| m.alive).count() > 1,
                _ => false,
            };
        }
    } else if a < ACTION_END_TURN {
        let slot = (a - 50) / 5;
        if slot < 5 {
            if let Some(pot) = g.player.potions[slot] {
                return matches!(
                    pot,
                    PotionId::DistilledChaos
                        | PotionId::AttackPotion
                        | PotionId::SkillPotion
                        | PotionId::PowerPotion
                        | PotionId::ColorlessPotion
                        | PotionId::GamblersBrew
                        | PotionId::EntropicBrew
                );
            }
        }
    }
    false
}

impl TurnLethalSolver {
    pub fn solve(root: &Game) -> Option<usize> {
        if root.is_terminal() || root.monsters.iter().all(|m| !m.alive) {
            return None;
        }

        let mut valid: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
        root.valid_actions_into(&mut valid);
        if valid.is_empty() {
            return None;
        }

        // Preserve permanent run-EV cards when a non-minion target is still alive:
        // let full MCTS price Feed/HandOfGreed/RitualDagger/Reaper kill lines vs bare lethal.
        let has_non_minion = root.monsters.iter().any(|m| m.alive && !m.is_minion_name());
        if has_non_minion {
            let need_reaper_heal = root.player.current_hp < root.player.max_hp;
            let has_playable_perm = valid.iter().any(|&a| {
                if a >= 50 {
                    return false;
                }
                let hand_idx = if a < 40 { a / 4 } else { a - 40 };
                root.player.hand.get(hand_idx).map_or(false, |c| {
                    matches!(c.id, CardId::Feed | CardId::HandOfGreed | CardId::RitualDagger)
                        || (need_reaper_heal && c.id == CardId::Reaper)
                })
            });
            if has_playable_perm {
                return None;
            }
        }

        // Fast 1-step check (< 1us)
        let mut best_1step_card: Option<(usize, i32)> = None;
        let mut best_1step_potion: Option<(usize, i32)> = None;
        for &a in &valid {
            if a == ACTION_END_TURN || is_nondet_lethal_action(root, a) {
                continue;
            }
            let mut sim = root.clone();
            sim.apply_action(a);
            let won = (sim.victory && !sim.smoked)
                || (sim.monsters.iter().all(|m| !m.alive && !m.half_dead)
                    && sim.player.current_hp > 0
                    && !sim.smoked);
            if won {
                let hp = sim.player.current_hp;
                let is_card = a < 50;
                if is_card {
                    if let Some((_, best_hp)) = best_1step_card {
                        if hp > best_hp {
                            best_1step_card = Some((a, hp));
                        }
                    } else {
                        best_1step_card = Some((a, hp));
                    }
                } else {
                    if let Some((_, best_hp)) = best_1step_potion {
                        if hp > best_hp {
                            best_1step_potion = Some((a, hp));
                        }
                    } else {
                        best_1step_potion = Some((a, hp));
                    }
                }
            }
        }
        // If a 1-step CARD lethal exists, return it immediately (< 1us).
        // No multi-step combination can be better than killing the enemy in 1 card with zero potions.
        if let Some((act, _)) = best_1step_card {
            return Some(act);
        }

        // Multi-step combination DFS check (depth 2..=4, bounded by energy and non-terminal states).
        // Tracks whether ANY potion was consumed in the sequence (used_potion), strictly prioritizing
        // zero-potion sequences over potion-consuming sequences.
        let mut best_first_act: Option<usize> = None;
        let mut best_hp: i32 = -1;
        let mut best_used_potion: bool = true;

        fn dfs(
            g: &Game,
            depth: usize,
            first_act: Option<usize>,
            used_potion: bool,
            best_act: &mut Option<usize>,
            best_hp: &mut i32,
            best_used_potion: &mut bool,
            visited_nodes: &mut usize,
        ) -> bool {
            *visited_nodes += 1;
            if *visited_nodes > 1500 {
                return false;
            }

            if depth >= 4 || g.is_terminal() {
                return false;
            }

            let mut valid: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
            g.valid_actions_into(&mut valid);
            let mut found = false;
            for &a in &valid {
                if a == ACTION_END_TURN || is_nondet_lethal_action(g, a) {
                    continue; // Combinatorial lethal solver avoids early end turn and non-deterministic RNG effects
                }
                let mut sim = g.clone();
                let step_trans = sim.step_with_bod(a);
                if sim.player.current_hp <= 0 && !sim.victory {
                    continue; // Discard lethal sequence that commits suicide
                }
                let won = (sim.victory && !sim.smoked)
                    || (sim.monsters.iter().all(|m| !m.alive && !m.half_dead)
                        && sim.player.current_hp > 0
                        && !sim.smoked);
                let f_act = first_act.or(Some(a));
                let next_used_potion = used_potion || (a >= 50 && a < ACTION_END_TURN);
                if won {
                    let hp = sim.player.current_hp;
                    let replace = match (*best_used_potion, next_used_potion) {
                        (false, true) => false, // Never replace a pure-card lethal with one that consumes a potion
                        (true, false) => true,  // Pure-card lethal strictly overrides potion-consuming lethal
                        _ => hp > *best_hp,     // Between both-pure or both-potion, maximize retained HP
                    };
                    if replace {
                        *best_hp = hp;
                        *best_act = f_act;
                        *best_used_potion = next_used_potion;
                    }
                    found = true;
                    continue;
                }
                // BoD Horizon Truncation:
                // Once an action involves card draw or generation, subsequent hand state is non-deterministic
                // in the real POMDP environment. Truncate this path from deterministic combinatorial lethal.
                if step_trans.is_boundary {
                    continue;
                }
                if dfs(&sim, depth + 1, f_act, next_used_potion, best_act, best_hp, best_used_potion, visited_nodes) {
                    found = true;
                }
            }
            found
        }

        let mut visited_nodes = 0usize;
        dfs(root, 0, None, false, &mut best_first_act, &mut best_hp, &mut best_used_potion, &mut visited_nodes);

        // If DFS found a zero-potion combination, return it to preserve potions
        if let Some(act) = best_first_act {
            if !best_used_potion {
                return Some(act);
            }
            // If DFS only found a combination using potions, compare with 1-step potion if available
            if let Some((pot_1step_act, pot_1step_hp)) = best_1step_potion {
                if pot_1step_hp >= best_hp {
                    return Some(pot_1step_act);
                }
            }
            return Some(act);
        }

        // If DFS found no multi-step lethal, fall back to 1-step potion lethal if available
        if let Some((act, _)) = best_1step_potion {
            return Some(act);
        }

        None
    }
}

/// How a rollout ended. The value formula charges each ending differently, so a
/// probe that only reports the mean cannot tell "the playout loses" from "the
/// playout ran out of turns and was scored on damage". Both get measured here.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RolloutEnd {
    Win,
    Death,
    Horizon,
}

/// fidelity10 (Plan A+): play the battle out to its TRUE ending under a
/// lexicographic greedy policy and return the real outcome as the value.
/// No hand-weighted state evaluation exists anymore — the only numbers that
/// reach the search are the game's own victory/defeat results.
pub fn hidden_info_reseed_enabled() -> bool {
    static RESEED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RESEED.get_or_init(|| {
        !matches!(
            std::env::var("STS_HIDDEN_INFO")
                .ok()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref(),
            Some("oracle" | "off" | "0" | "false")
        )
    })
}

/// Fair information-set determinization (default ON; opt-out via
/// `STS_HIDDEN_INFO=oracle` only for controlled historical ablations).
/// Reseeds future RNG, shuffles unknown `draw_pile` order (unless Frozen Eye),
/// and under Runic Dome re-samples hidden current-turn enemy intents conditioned
/// strictly on observable pre-roll state.
pub fn reseed_hidden_rng(sim_game: &mut Game, seed: u64) {
    if hidden_info_reseed_enabled() {
        let mut det_rng = Xoshiro256PlusPlus::seed_from_u64(seed.max(1));
        if sim_game.player.draw_pile.len() >= 2
            && !sim_game.player.has_relic("FrozenEye")
            && !sim_game.player.has_relic("Frozen Eye")
        {
            use rand::seq::SliceRandom;
            crate::card::canonical_sort_cards(&mut sim_game.player.draw_pile);
            sim_game.player.draw_pile.shuffle(&mut det_rng);
        }
        if sim_game.hides_enemy_intents() {
            for m in sim_game.monsters.iter_mut() {
                m.resample_hidden_intent(&mut det_rng);
            }
        }
        sim_game.rng = det_rng;
    }
}

fn rollout_trace_with_mlp_impl(
    sim_game: &mut Game,
    rng: &mut Xoshiro256PlusPlus,
    root_game: &Game,
    mlp: &crate::playout_policy::PlayoutMlp,
    allow_truncate: bool,
) -> (f32, RolloutEnd) {
    let blend = if allow_truncate { get_leaf_value_blend() } else { 0.0 };
    let leaf_nnue = if blend > 0.0 { mlp.leaf_value.as_ref() } else { None };
    let turn_limit = if leaf_nnue.is_some() {
        get_leaf_truncate_turns().min(MAX_ROLLOUT_TURNS)
    } else {
        MAX_ROLLOUT_TURNS
    };
    let mut steps = 0usize;
    let mut turns = 0i32;
    let mut valid: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
    while !sim_game.is_terminal() && turns < turn_limit && steps < MAX_ROLLOUT_STEPS {
        sim_game.valid_actions_into(&mut valid);
        if valid.is_empty() {
            break;
        }
        if valid.len() == 1 {
            let a = valid[0];
            sim_game.apply_action(a);
            steps += 1;
            if a == ACTION_END_TURN {
                turns += 1;
            }
            continue;
        }
        let a = greedy_or_weighted_with_mlp(sim_game, &valid, rng, Some(mlp));
        sim_game.apply_action(a);
        steps += 1;
        if a == ACTION_END_TURN {
            turns += 1;
        }
    }

    let (term_v, end_kind) = terminal_value(sim_game, root_game, turns);
    if let Some(leaf) = leaf_nnue {
        if !sim_game.is_terminal() {
            let leaf_v = leaf.evaluate(sim_game);
            return ((1.0 - blend) * term_v + blend * leaf_v, RolloutEnd::Horizon);
        }
    }
    (term_v, end_kind)
}

pub fn rollout_trace_with_mlp(
    sim_game: &mut Game,
    rng: &mut Xoshiro256PlusPlus,
    root_game: &Game,
    mlp: &crate::playout_policy::PlayoutMlp,
) -> (f32, RolloutEnd) {
    rollout_trace_with_mlp_impl(sim_game, rng, root_game, mlp, true)
}

pub fn rollout_trace_untruncated_with_mlp(
    sim_game: &mut Game,
    rng: &mut Xoshiro256PlusPlus,
    root_game: &Game,
    mlp: &crate::playout_policy::PlayoutMlp,
) -> (f32, RolloutEnd) {
    rollout_trace_with_mlp_impl(sim_game, rng, root_game, mlp, false)
}

pub fn rollout_trace(
    sim_game: &mut Game,
    rng: &mut Xoshiro256PlusPlus,
    root_game: &Game,
) -> (f32, RolloutEnd) {
    let mlp = crate::playout_policy::active_mlp();
    rollout_trace_with_mlp(sim_game, rng, root_game, &mlp)
}

/// Terminal value of a played-out battle, graded so two wins of different quality
/// are distinguishable and two losses of different length are too (the teardown's
/// §2.3: a constant loss is why a boss's 2428 root children collapsed onto one
/// value). Extracted from `rollout_trace` verbatim so the learned-playout learner
/// scores exactly what the search scores.
/// The pre-2026-11-01 grading, kept verbatim behind `STS_TERMINAL_VALUE=legacy` so
/// the two can be compared with ONE binary. The earlier comparison used two
/// binaries and was invalid: `tools/eval_sim_search.py` re-inserted the workspace
/// root at the front of `sys.path` inside every worker, so both arms imported the
/// same engine (see docs/plans/2026-11-01-flat-clairvoyance.md §4).
fn legacy_terminal_value(sim_game: &Game, root_game: &Game, turns: i32) -> (f32, RolloutEnd) {
    if sim_game.victory {
        if sim_game.smoked {
            return (0.3, RolloutEnd::Win);
        }
        let hp_retained =
            (sim_game.player.current_hp as f32 / root_game.player.current_hp.max(1) as f32).min(1.0);
        let start_pots = root_game.player.potions.iter().filter(|p| p.is_some()).count() as f32;
        let end_pots = sim_game.player.potions.iter().filter(|p| p.is_some()).count() as f32;
        let pot_retention = if start_pots > 0.0 { end_pots / start_pots } else { 1.0 };
        let pot_weight = if start_pots == 0.0 {
            0.0
        } else if root_game.floors_to_boss == 0.0 && root_game.is_hard_or_boss {
            0.05
        } else {
            0.35
        };
        let hp_weight = 1.0 - pot_weight;
        (0.8 + 2.2 * (hp_retained * hp_weight + pot_retention * pot_weight), RolloutEnd::Win)
    } else if sim_game.defeat || sim_game.player.current_hp <= 0 {
        let root_mon_hp: i32 = root_game.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let sim_mon_hp: i32 = sim_game.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let damage_ratio = if root_mon_hp > 0 {
            ((root_mon_hp - sim_mon_hp).max(0) as f32) / (root_mon_hp as f32)
        } else {
            0.0
        };
        let turns_survived = (turns as f32 / MAX_ROLLOUT_TURNS as f32).clamp(0.0, 1.0);
        (-2.0 + damage_ratio * 0.5 + turns_survived * 0.2, RolloutEnd::Death)
    } else {
        let root_mon_hp: i32 = root_game.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let sim_mon_hp: i32 = sim_game.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let damage_ratio = if root_mon_hp > 0 {
            ((root_mon_hp - sim_mon_hp).max(0) as f32) / (root_mon_hp as f32)
        } else {
            0.0
        };
        (-2.0 + damage_ratio * 1.5, RolloutEnd::Horizon)
    }
}

/// `STS_TERMINAL_VALUE=legacy` selects the old grading. Cached: this is on the
/// rollout hot path (once per simulated leaf) and `env::var` takes a lock.
fn legacy_terminal_value_enabled() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| {
        std::env::var("STS_TERMINAL_VALUE")
            .map(|v| v.eq_ignore_ascii_case("legacy"))
            .unwrap_or(false)
    })
}

#[inline]
pub fn eff_mon_hp_sum(monsters: &[crate::monster::Monster]) -> i32 {
    monsters
        .iter()
        .map(|m| {
            if m.alive {
                m.current_hp
                    + if m.name == "AwakenedOne" && !m.phase2 {
                        m.max_hp
                    } else if matches!(m.name.as_str(), "SlimeBoss" | "AcidSlime_L" | "SpikeSlime_L")
                        && m.current_hp > m.max_hp / 2
                    {
                        m.max_hp / 2
                    } else {
                        0
                    }
            } else if m.half_dead && m.name == "AwakenedOne" {
                m.max_hp
            } else if m.half_dead && m.name == "Darkling" {
                m.max_hp / 2
            } else {
                0
            }
        })
        .sum()
}

#[allow(clippy::too_many_arguments)]
pub fn terminal_value_from_parts(
    end_victory: bool,
    end_smoked: bool,
    end_defeat: bool,
    end_hp: i32,
    end_max_hp: i32,
    end_pots: usize,
    end_mon_hp: i32,
    end_ritual_dagger: i32,
    end_gold_gained: i32,
    has_magic_flower: bool,
    has_meat_on_the_bone: bool,
    has_black_blood: bool,
    has_burning_blood: bool,
    root_hp_i32: i32,
    root_pots: usize,
    root_mon_hp: i32,
    root_max_hp: i32,
    root_ritual_dagger: i32,
    root_gold_gained: i32,
    root_is_true_boss: bool,
    turns: i32,
) -> (f32, RolloutEnd) {
    let root_hp = root_hp_i32.max(1) as f32;
    let self_hp_ratio = (end_hp.max(0) as f32 / root_hp).clamp(0.0, 1.0);
    let damage_ratio = if root_mon_hp > 0 {
        ((root_mon_hp - end_mon_hp).max(0) as f32) / (root_mon_hp as f32)
    } else {
        0.0
    };

    if end_victory {
        if end_smoked {
            return (0.3, RolloutEnd::Win);
        }
        let mut hp_after_heal = end_hp.max(0) as f32;
        let max_hp_f = end_max_hp.max(1) as f32;
        let mf = if has_magic_flower { 1.5f32 } else { 1.0f32 };
        if has_meat_on_the_bone && (hp_after_heal as i32) <= end_max_hp / 2 {
            hp_after_heal = (hp_after_heal + (12.0 * mf).floor()).min(max_hp_f);
        }
        if has_black_blood {
            hp_after_heal = (hp_after_heal + (12.0 * mf).floor()).min(max_hp_f);
        } else if has_burning_blood {
            hp_after_heal = (hp_after_heal + (6.0 * mf).floor()).min(max_hp_f);
        }

        let hp_retained = (hp_after_heal / root_hp).clamp(0.0, 1.0);
        let heal_bonus = ((hp_after_heal - root_hp).max(0.0) / max_hp_f * 0.15).min(0.06);
        let perm_bonus = (
            (end_max_hp - root_max_hp).max(0) as f32 * 0.015
                + (end_ritual_dagger - root_ritual_dagger).max(0) as f32 * 0.01
                + (end_gold_gained - root_gold_gained).max(0) as f32 * 0.002
        ).min(0.10);

        let start_pots = root_pots as f32;
        let pot_retention = if start_pots > 0.0 { (end_pots as f32) / start_pots } else { 1.0 };
        let pot_weight = if start_pots == 0.0 {
            0.0
        } else if root_is_true_boss {
            0.05
        } else {
            0.35
        };
        let hp_weight = 1.0 - pot_weight;
        let kept = (hp_retained * hp_weight + pot_retention * pot_weight).clamp(0.0, 1.0);
        let val = (1.0 + 0.40 * kept + (heal_bonus + perm_bonus).min(0.10)).clamp(1.0, 1.5);
        (val, RolloutEnd::Win)
    } else {
        let turns_term = turns.max(0) as f32 / (turns.max(0) as f32 + 8.0);
        let loss_quality =
            (0.6 * damage_ratio + 0.25 * self_hp_ratio + 0.15 * turns_term).clamp(0.0, 1.0);
        let kind = if end_defeat || end_hp <= 0 {
            RolloutEnd::Death
        } else {
            RolloutEnd::Horizon
        };
        (-1.0 + 0.8 * loss_quality, kind)
    }
}

pub fn terminal_value(sim_game: &Game, root_game: &Game, turns: i32) -> (f32, RolloutEnd) {
    if legacy_terminal_value_enabled() {
        return legacy_terminal_value(sim_game, root_game, turns);
    }
    let has_mf = sim_game.player.has_relic("MagicFlower") || sim_game.player.has_relic("Magic Flower");
    let has_meat = sim_game.player.has_relic("MeatOnTheBone") || sim_game.player.has_relic("Meat on the Bone");
    let has_bb = sim_game.player.has_relic("BlackBlood") || sim_game.player.has_relic("Black Blood");
    let has_burn = sim_game.player.has_relic("BurningBlood") || sim_game.player.has_relic("Burning Blood");
    terminal_value_from_parts(
        sim_game.victory,
        sim_game.smoked,
        sim_game.defeat,
        sim_game.player.current_hp,
        sim_game.player.max_hp,
        sim_game.player.potions.iter().filter(|p| p.is_some()).count(),
        eff_mon_hp_sum(&sim_game.monsters),
        sim_game.player.ritual_dagger_damage,
        sim_game.player.gold_gained_in_combat,
        has_mf,
        has_meat,
        has_bb,
        has_burn,
        root_game.player.current_hp,
        root_game.player.potions.iter().filter(|p| p.is_some()).count(),
        eff_mon_hp_sum(&root_game.monsters),
        root_game.player.max_hp,
        root_game.player.ritual_dagger_damage,
        root_game.player.gold_gained_in_combat,
        root_game.floors_to_boss == 0.0 && root_game.is_hard_or_boss,
        turns,
    )
}

/// The search only ever wants the scalar; the trace is for probes.
pub fn rollout_to_outcome_with_mlp(
    sim_game: &mut Game,
    rng: &mut Xoshiro256PlusPlus,
    root_game: &Game,
    mlp: &crate::playout_policy::PlayoutMlp,
) -> f32 {
    rollout_trace_with_mlp(sim_game, rng, root_game, mlp).0
}

pub fn rollout_to_outcome(
    sim_game: &mut Game,
    rng: &mut Xoshiro256PlusPlus,
    root_game: &Game,
) -> f32 {
    rollout_trace(sim_game, rng, root_game).0
}

use crate::monster::Intent;

pub fn compute_incoming_threat(game: &Game) -> i32 {
    let current_living = game.monsters.iter().filter(|m| m.alive).count();
    let mut incoming = 0.0f32;
    for (m_idx, m) in game.monsters.iter().enumerate().filter(|(_, m)| m.alive) {
        let attacking = matches!(
            m.intent,
            Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
        );
        if !attacking {
            // Multi-Turn Boss Threat Horizon:
            // Champ in Phase 2 on Buff turn (Anger / Limit Break), or below 50% HP triggering Anger:
            // Next turn is deterministic impending Execute: 10 base damage + strength (+ 6 Anger strength), 2 hits.
            if m.name == "Champ" && (m.phase2 || (m.current_hp as f32) < (m.max_hp as f32) / 2.0) {
                let execute_str = (m.strength + 6).max(0);
                let hit = (10 + execute_str).max(0);
                let mut hit_f = hit as f32;
                if game.player.vulnerable > 0 {
                    hit_f *= 1.5;
                }
                incoming += hit_f * 2.0;
            }
            continue;
        }
        if (m.name == "Hexaghost" || m.name == "GremlinLeader") && m.intent_damage == 0 {
            continue;
        }
        if m.name == "Hexaghost" && m.intent == Intent::AttackBuff {
            continue;
        }
        let mut hit = (m.intent_damage + m.strength).max(0);
        let is_shield_or_spear = m.name == "SpireShield"
            || m.name == "SpireSpear"
            || m.name == "Spire Shield"
            || m.name == "Spire Spear";
        if current_living > 1
            && is_shield_or_spear
            && m_idx != game.player.player_facing
        {
            hit = hit + hit / 2;
        }
        let mut hit_f = hit as f32;
        if m.weak > 0 {
            hit_f *= 0.75;
        }
        if game.player.vulnerable > 0 {
            hit_f *= 1.5;
        }
        incoming += hit_f * m.intent_hits.max(1) as f32;
    }
    incoming.ceil() as i32
}

/// Decision-maker's observable incoming threat estimate.
/// Identical to `compute_incoming_threat` normally, but when Runic Dome hides intents
/// returns an intent-independent blind expected threat from public stats only.
pub fn compute_observable_incoming_threat(game: &Game) -> i32 {
    if !game.hides_enemy_intents() {
        return compute_incoming_threat(game);
    }
    let current_living = game.monsters.iter().filter(|m| m.alive).count();
    let mut incoming = 0.0f32;
    for m in game.monsters.iter() {
        if !m.alive || m.half_dead || m.intent_locked_midturn {
            continue;
        }
        let base = if m.is_boss {
            18
        } else if m.is_elite {
            14
        } else if m.max_hp >= 50 {
            12
        } else if current_living >= 2 {
            6
        } else {
            9
        };
        let mut hit = (base + m.strength).max(0) as f32;
        if m.weak > 0 {
            hit *= 0.75;
        }
        if game.player.vulnerable > 0 {
            hit *= 1.5;
        }
        incoming += hit;
    }
    incoming.ceil() as i32
}

/// Which of the 2026-10-30 leaf refinements are active. Bits: 1 = debuff tier
/// (Weak/Vulnerable/Strength-down outranks raw damage), 2 = focus fire (equal damage
/// goes to the weakest living monster), 4 = the tightened potion gate.
///
/// **Default 0: the old leaf, restored after measurement.** On the same 450 Act-1/2
/// decisions (tools/probe_rollout_ends.py --n 32, 32 rollouts each) the three changes
/// priced separately were, for Act-1 BOSS/ELITE rollout wins (baseline 45.5%, n=5248):
/// debuff 46.2% (+0.7pp, inside noise, and Act-2 hallway wins fell 84.3% -> 78.6%),
/// focus fire **36.1% (-9.4pp, a real regression)**, potion gate 44.8% (-0.7pp). All
/// three together: 38.2%. The memo's ordering was a guess; the measurement says a
/// lexicographic reordering of this heuristic cannot reach the 70% acceptance bar.
/// The bits stay so a future change can be priced the same way -- do NOT flip the
/// default without re-running that probe.
fn leaf_features() -> i32 {
    static FEAT: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *FEAT.get_or_init(|| {
        std::env::var("STS_GREEDY_LEAF")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .unwrap_or(0)
    })
}

/// Lexicographic greedy action picker for rollouts. It only ORDERs the playout
/// moves (to reduce outcome variance); it cannot bias the value estimate.
/// Key: (kills, net_hp_saved, setup, debuff, dmg, focus, block_gain).
///
/// 2026-10-30 (memo §8.1 T1, first cut) — three changes, all of them measured with
/// tools/probe_rollout_ends.py before shipping:
///   - debuff tier: Weak/Vulnerable/Strength-down on the monsters outranks raw damage.
///     Detected behaviourally (counters before vs after), not by card name, so potions
///     and relic-granted debuffs ride the same rule. Rationale: on Act-1 boss and the
///     Act-2 Slavers fight the playout won 45.5% / 0.0% of its rollouts, and a leaf that
///     never wins hands the search a coin flip instead of a ranking.
///   - focus fire: among equal-damage non-lethal moves, damage that lands on the
///     weakest living monster wins (kills still outrank everything, so this only
///     decides which enemy to soften next).
///   - potion gate: a potion is spent only to secure a kill, to survive this turn's
///     incoming, or from turn 2 of a real boss fight. The old elite rule
///     (unblocked_before > 0 || hp < 50%) leaked potions into fights the playout
///     could win without them, and bag space is a cross-combat asset.
///   - kills: eliminating enemy units eliminates future attacks and speeds victory.
///   - net_hp_saved = threat_prevented + hp_diff:
///       * When facing incoming unblocked attacks: defending mitigates damage (+net_hp_saved > 0).
///       * When safe: normal attack has net_hp_saved = 0.
///       * Attacks into Thorns/Sharp Hide without block cause negative net_hp_saved (-3 < 0),
///         strictly worse than End Turn (0) — preventing suicide / chip bleeding into thorns.
///       * Attacks into Thorns/Sharp Hide WITH sufficient block have net_hp_saved = 0,
///         allowing safe attacks when protected by block.
///   - dmg: dealing damage to monsters advances toward victory.
///   - block_gain: extra defensive setup when safe.
/// Any action causing player defeat without combat victory is strictly penalized.
/// Ties are broken randomly to avoid positional bias.
fn greedy_pick(game: &Game, valid: &[usize], rng: &mut Xoshiro256PlusPlus) -> usize {
    let hp_before = game.player.current_hp;
    let block_before = game.player.block;
    let mon_hp_before: i32 = game
        .monsters
        .iter()
        .filter(|m| m.alive)
        .map(|m| m.current_hp)
        .sum();
    let alive_before = game.monsters.iter().filter(|m| m.alive).count() as i32;

    let incoming_before = compute_observable_incoming_threat(game);
    let unblocked_before = (incoming_before - game.player.block).max(0);

    // Baseline for End Turn (75): 0 kills, 0 net hp saved, 0 setup, 0 debuff, 0 dmg,
    // 0 focus, 0 block gained.
    let mut best_key = (0i32, 0i32, 0i32, 0i32, 0i32, 0i32, 0i32);
    let mut best: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::new();
    best.push(ACTION_END_TURN);

    for &a in valid {
        if a == ACTION_END_TURN {
            continue;
        }

        let mut c = game.clone();
        c.apply_action(a);

        // Anti-suicide guard: never choose an action that defeats the player.
        if (c.defeat || c.player.current_hp <= 0) && !c.victory {
            continue;
        }

        let alive_after = c.monsters.iter().filter(|m| m.alive).count() as i32;
        let mon_hp_after: i32 = c
            .monsters
            .iter()
            .filter(|m| m.alive)
            .map(|m| m.current_hp)
            .sum();
        let kills = alive_before - alive_after;
        let dmg = mon_hp_before - mon_hp_after;
        let block_gain = c.player.block - block_before;
        let hp_diff = c.player.current_hp - hp_before;

        let incoming_after = compute_observable_incoming_threat(&c);
        let unblocked_after = (incoming_after - c.player.block).max(0);
        let threat_prevented = unblocked_before - unblocked_after;

        // Discrete card semantics (Power deployment, Scaling skills, and Draw setup):
        let (is_power, has_draw, is_self_cost, is_scaling) = if a < 50 {
            let hand_idx = if a < 40 { a / 4 } else { a - 40 };
            if let Some(card) = game.player.hand.get(hand_idx) {
                let is_redundant_power = match card.id {
                    CardId::Barricade => game.player.barricade,
                    CardId::Corruption => game.player.corruption,
                    _ => false,
                };
                let cannot_draw = game.player.hand.len() >= 10 || game.player.no_draw_this_turn;
                let is_scaling_skill = match card.id {
                    CardId::SpotWeakness => !game.hides_enemy_intents() && {
                        let rel_t = if a < 40 { a % 4 } else { 0 };
                        game.monsters.iter().filter(|m| m.alive).nth(rel_t).map_or(false, |m| {
                            matches!(
                                m.intent,
                                Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
                            )
                        })
                    },
                    CardId::LimitBreak => game.player.strength > 0,
                    CardId::Disarm => true,
                    _ => false,
                };
                (
                    card.id.card_type() == CardType::Power && !is_redundant_power,
                    card.id.has_draw_effect() && !cannot_draw,
                    matches!(
                        card.id,
                        CardId::Offering | CardId::Bloodletting | CardId::Hemokinesis | CardId::Brutality | CardId::Combust
                    ),
                    is_scaling_skill,
                )
            } else {
                (false, false, false, false)
            }
        } else {
            (false, false, false, false)
        };

        // When safe from unblocked damage (unblocked_before == 0) and not in critical danger (> 15 HP),
        // intentional activation costs (Offering, Bloodletting, Hemokinesis) are not treated
        // as negative thorns chip damage that drops below End Turn.
        let net_hp_saved = if is_self_cost && unblocked_before == 0 && game.player.current_hp > 15 {
            threat_prevented.max(0)
        } else {
            threat_prevented + hp_diff
        };

        // Survival-only block (STS_GREEDY_LEAF bit 8): the other end of the same axis
        // the first cut probed. The default leaf pays for every point of damage it
        // stops (net_hp_saved ranks above dmg), which makes the playout trade
        // throughput for HP one turn at a time -- on Act-1 Hexaghost it blocks ~half
        // its energy every turn and finishes 18 turns later with the boss at half HP.
        // This bit prices ONLY the block that keeps us alive this turn; every other
        // point of block is worthless, so attacks outrank partial defence.
        // MEASURED (450 real decisions x 32 rollouts, same probe as bits 1/2/4):
        // Act-1 BOSS 45.5% -> 47.9% win, Act-2 hallway 84.3% -> 83.5%, Act-2 BOSS
        // still 0.0%. Both ends of the exchange rate sit at ~46-48%, far under the
        // 70% acceptance bar, so reordering/re-pricing this heuristic is exhausted
        // (docs/plans/2026-10-30-leaf-attribution.md §6). Default stays 0.
        let net_hp_saved = if leaf_features() & 8 != 0 {
            let lethal_now = unblocked_before >= game.player.current_hp;
            if lethal_now { net_hp_saved } else { 0 }
        } else {
            net_hp_saved
        };

        // Discrete setup indicator:
        // Deploy non-redundant powers and scaling skills before basic attacks.
        // Card draw is prioritized when safe (unblocked_before == 0).
        let is_power_or_scaling = is_power || is_scaling;
        let setup_action = if is_power_or_scaling || (has_draw && unblocked_before == 0) {
            1i32
        } else {
            0i32
        };

        // Debuff application, measured on the counters rather than on the card id:
        // it covers Weak/Vulnerable/Strength-down from cards, potions and relics alike.
        let mut debuff_units = 0i32;
        for (after, before) in c.monsters.iter().zip(game.monsters.iter()) {
            debuff_units += (after.weak - before.weak)
                + (after.vulnerable - before.vulnerable)
                + (before.strength - after.strength).max(0);
        }
        let debuff_action = if leaf_features() & 1 != 0 && debuff_units > 0 { 1 } else { 0 };

        // Focus fire: among non-lethal moves of equal damage, the one that leaves the
        // weakest living monster weaker wins. Kills are a higher tier, so this only
        // decides which enemy gets softened.
        let weakest_after = c
            .monsters
            .iter()
            .filter(|m| m.alive)
            .map(|m| m.current_hp)
            .min()
            .unwrap_or(0);

        let focus = if leaf_features() & 2 != 0 { -weakest_after } else { 0 };

        let key = (
            kills,
            net_hp_saved,
            setup_action,
            debuff_action,
            dmg,
            focus,
            block_gain,
        );

        let is_potion = a >= 50 && a < ACTION_END_TURN;
        if is_potion {
            // Resource economy: potions are durable cross-combat assets.
            // In true Boss fights (floors_to_boss == 0.0), potions are freely available to win the fight.
            // In Elite combats (is_hard_or_boss with floors_to_boss > 0), only consume potions
            // if facing unblocked threat, low HP (< 50%), or to secure a lethal kill.
            // In normal hallway combats, only consume potions in life-or-death emergencies
            // (unblocked lethal threat or player HP in critical zone < 25%).
            // Two gates, selected by STS_GREEDY_LEAF bit 4 while the first cut is being
            // attributed (2026-10-30). The new one is one rule for every fight kind:
            // spend a potion only if it (a) secures a kill this turn, (b) keeps this
            // turn's incoming from killing us, or (c) it is turn 2+ of a real boss fight.
            let is_true_boss = game.floors_to_boss == 0.0 && game.is_hard_or_boss;
            let allowed = if leaf_features() & 4 != 0 {
                let hp_ratio = game.player.current_hp as f32 / game.player.max_hp.max(1) as f32;
                let would_die = unblocked_before >= game.player.current_hp;
                let critical = unblocked_before > 0 && hp_ratio < 0.35;
                kills > 0 || would_die || critical || (is_true_boss && game.turn >= 2)
            } else if is_true_boss {
                true
            } else {
                let hp_ratio = game.player.current_hp as f32 / game.player.max_hp.max(1) as f32;
                if game.is_hard_or_boss {
                    unblocked_before > 0 || hp_ratio < 0.50 || kills > 0
                } else {
                    unblocked_before >= game.player.current_hp
                        || (unblocked_before > 0 && hp_ratio < 0.25)
                }
            };
            if !allowed {
                continue;
            }
        }

        if key > best_key {
            best_key = key;
            best.clear();
            best.push(a);
        } else if key == best_key {
            best.push(a);
        }
    }
    *best.choose(rng).unwrap_or(&ACTION_END_TURN)
}

// ---------------------------------------------------------------------------
// Learned playout policy (teardown section 2.1 / 5 P0-3).
//
// The shipped leaf orders candidate moves with a hand-written lexicographic key.
// A lexicographic key cannot express trade-offs: it says "a kill beats 8 damage",
// always, and reordering it measured worse (2026-10-30 leaf attribution).
// The spire-mentor fix is a learned playout policy: they report +4.67pp from
// replacing the copied STS1 heuristic playout with a fitted one, because their
// heuristic "plays out the whole hand every turn, so in long boss fights the
// playout almost never wins and the search gets no victory signal".
//
// This is the same idea with the smallest thing that can be learned instead of a
// new network: keep the quantities greedy_pick already computes, express the
// choice as a LINEAR score w . phi(s, a), and fit w by REINFORCE on playout
// outcomes. Feature vector (PLAYOUT_K = 11):
//
//   0 kills                1 net_hp_saved / 10     2 setup action
//   3 debuff applied       4 dmg / 10              5 -weakest_after / 50
//   6 block_gain / 10      7 potion used           8 unblocked_after / 20
//   9 hp_diff / 10        10 is_end_turn
//
// Default path (STS_PLAYOUT_W unset) is untouched: greedy_pick still runs, so the
// device behaves exactly as before. Weights are a deployment decision, gated the
// same way every other leaf change was: tools/probe_rollout_ends.py first
// (Act-1 boss rollout wins must climb from 45.5% toward the 70% bar), then a
// 100-seed paired simulation A/B.
// ---------------------------------------------------------------------------

/// Number of features in the learned playout score.
pub const PLAYOUT_K: usize = 11;

/// Parse a comma-separated weight vector. Rejects anything that is not exactly
/// PLAYOUT_K numbers rather than silently zero-filling: a typo must not quietly
/// change the playout on the device.
pub fn parse_playout_weights(s: &str) -> Option<[f32; PLAYOUT_K]> {
    let v: Vec<f32> = s
        .split(',')
        .map(|t| t.trim())
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse::<f32>().ok())
        .collect();
    if v.len() != PLAYOUT_K {
        return None;
    }
    let mut w = [0f32; PLAYOUT_K];
    w.copy_from_slice(&v);
    Some(w)
}

/// Weights from STS_PLAYOUT_W, read once. None = use the hand-written key.
pub fn playout_weights_env() -> Option<[f32; PLAYOUT_K]> {
    static W: std::sync::OnceLock<Option<[f32; PLAYOUT_K]>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        std::env::var("STS_PLAYOUT_W")
            .ok()
            .and_then(|s| parse_playout_weights(&s))
    })
}

/// Starting point for the learner: the shipped ordering written as a score.
pub fn default_playout_weights() -> [f32; PLAYOUT_K] {
    [3.0, 1.0, 1.5, 0.6, 0.5, 0.0, 0.1, -0.5, -0.3, 0.1, 0.0]
}

struct PlayoutCtx {
    block_before: i32,
    mon_hp_before: i32,
    alive_before: i32,
    unblocked_before: i32,
}

fn playout_ctx(game: &Game) -> PlayoutCtx {
    let mon_hp_before: i32 = game
        .monsters
        .iter()
        .filter(|m| m.alive)
        .map(|m| m.current_hp)
        .sum();
    let alive_before = game.monsters.iter().filter(|m| m.alive).count() as i32;
    let incoming_before = compute_observable_incoming_threat(game);
    let unblocked_before = (incoming_before - game.player.block).max(0);
    PlayoutCtx {
        block_before: game.player.block,
        mon_hp_before,
        alive_before,
        unblocked_before,
    }
}

/// phi(game, a) for one legal action. None means the action must not be
/// considered at all (self-defeating, or a potion outside the shipped gate);
/// those exclusions stay hard constraints, not part of the learned score.
fn playout_features(game: &Game, a: usize, ctx: &PlayoutCtx) -> Option<[f32; PLAYOUT_K]> {
    let mut f = [0f32; PLAYOUT_K];
    if a == ACTION_END_TURN {
        f[10] = 1.0;
        return Some(f);
    }
    let is_potion = a >= 50 && a < ACTION_END_TURN;
    if is_potion {
        let hp_ratio = game.player.current_hp as f32 / game.player.max_hp.max(1) as f32;
        let is_true_boss = game.floors_to_boss == 0.0 && game.is_hard_or_boss;
        let allowed = if is_true_boss {
            true
        } else if game.is_hard_or_boss {
            ctx.unblocked_before > 0 || hp_ratio < 0.50
        } else {
            ctx.unblocked_before >= game.player.current_hp
                || (ctx.unblocked_before > 0 && hp_ratio < 0.25)
        };
        if !allowed {
            return None;
        }
    }

    let hp_before = game.player.current_hp;
    let mut c = game.clone();
    c.apply_action(a);
    if (c.defeat || c.player.current_hp <= 0) && !c.victory {
        return None;
    }

    let alive_after = c.monsters.iter().filter(|m| m.alive).count() as i32;
    let mon_hp_after: i32 = c
        .monsters
        .iter()
        .filter(|m| m.alive)
        .map(|m| m.current_hp)
        .sum();
    let incoming_after = compute_observable_incoming_threat(&c);
    let unblocked_after = (incoming_after - c.player.block).max(0);

    f[0] = (ctx.alive_before - alive_after) as f32;
    f[1] = (((ctx.unblocked_before - unblocked_after) + (c.player.current_hp - hp_before)) as f32) / 10.0;
    f[2] = if a < 50 {
        let hand_idx = if a < 40 { a / 4 } else { a - 40 };
        match game.player.hand.get(hand_idx) {
            Some(card) => {
                let is_power = card.id.card_type() == CardType::Power;
                let cannot_draw = game.player.hand.len() >= 10 || game.player.no_draw_this_turn;
                let has_draw = card.id.has_draw_effect() && !cannot_draw;
                if is_power || (has_draw && ctx.unblocked_before == 0) { 1.0 } else { 0.0 }
            }
            None => 0.0,
        }
    } else {
        0.0
    };
    let mut debuff_units = 0i32;
    for (after, before) in c.monsters.iter().zip(game.monsters.iter()) {
        debuff_units += (after.weak - before.weak)
            + (after.vulnerable - before.vulnerable)
            + (before.strength - after.strength).max(0);
    }
    f[3] = if debuff_units > 0 { 1.0 } else { 0.0 };
    f[4] = ((ctx.mon_hp_before - mon_hp_after) as f32) / 10.0;
    let weakest_after = c
        .monsters
        .iter()
        .filter(|m| m.alive)
        .map(|m| m.current_hp)
        .min()
        .unwrap_or(0);
    f[5] = -(weakest_after as f32) / 50.0;
    f[6] = ((c.player.block - ctx.block_before) as f32) / 10.0;
    f[7] = if is_potion { 1.0 } else { 0.0 };
    f[8] = (unblocked_after as f32) / 20.0;
    f[9] = ((c.player.current_hp - hp_before) as f32) / 10.0;
    Some(f)
}

fn playout_dot(w: &[f32; PLAYOUT_K], f: &[f32; PLAYOUT_K]) -> f32 {
    let mut s = 0.0f32;
    for k in 0..PLAYOUT_K {
        s += w[k] * f[k];
    }
    s
}

/// Candidates for the learned path: (action, phi). End Turn is always present.
fn playout_candidates(
    game: &Game,
    valid: &[usize],
    ctx: &PlayoutCtx,
) -> Vec<(usize, [f32; PLAYOUT_K])> {
    let mut out: Vec<(usize, [f32; PLAYOUT_K])> = Vec::with_capacity(valid.len() + 1);
    if let Some(f) = playout_features(game, ACTION_END_TURN, ctx) {
        out.push((ACTION_END_TURN, f));
    }
    for &a in valid {
        if a == ACTION_END_TURN {
            continue;
        }
        if let Some(f) = playout_features(game, a, ctx) {
            out.push((a, f));
        }
    }
    out
}

/// argmax w.phi with random tie-break (the deterministic deployment policy).
pub fn weighted_pick(
    game: &Game,
    valid: &[usize],
    rng: &mut Xoshiro256PlusPlus,
    w: &[f32; PLAYOUT_K],
) -> usize {
    let ctx = playout_ctx(game);
    let cands = playout_candidates(game, valid, &ctx);
    if cands.is_empty() {
        return ACTION_END_TURN;
    }
    let mut best = f32::NEG_INFINITY;
    let mut ties: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::new();
    for (a, f) in cands.iter() {
        let s = playout_dot(w, f);
        if s > best + 1e-6 {
            best = s;
            ties.clear();
            ties.push(*a);
        } else if (s - best).abs() <= 1e-6 {
            ties.push(*a);
        }
    }
    *ties.choose(rng).unwrap_or(&ACTION_END_TURN)
}

/// One learned playout: sample from softmax(w . phi / temp), and record the
/// score-function terms -- phi of the chosen action and the probability-weighted
/// mean phi -- so a caller can do REINFORCE on the outcome.
pub fn rollout_learned(
    sim_game: &mut Game,
    root_game: &Game,
    w: &[f32; PLAYOUT_K],
    temp: f32,
    rng: &mut Xoshiro256PlusPlus,
) -> (f32, RolloutEnd, Vec<([f32; PLAYOUT_K], [f32; PLAYOUT_K])>) {
    let mut steps = 0usize;
    let mut turns = 0i32;
    let mut grad_terms: Vec<([f32; PLAYOUT_K], [f32; PLAYOUT_K])> = Vec::new();
    let temp = temp.max(1e-3);
    let mut valid: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
    while !sim_game.is_terminal() && turns < MAX_ROLLOUT_TURNS && steps < MAX_ROLLOUT_STEPS {
        sim_game.valid_actions_into(&mut valid);
        if valid.is_empty() {
            break;
        }
        let ctx = playout_ctx(sim_game);
        let cands = playout_candidates(sim_game, &valid, &ctx);
        if cands.is_empty() {
            break;
        }
        let chosen;
        if cands.len() == 1 {
            chosen = cands[0].0;
            grad_terms.push((cands[0].1, cands[0].1));
        } else {
            let mut max_s = f32::NEG_INFINITY;
            for (_, f) in cands.iter() {
                let s = playout_dot(w, f) / temp;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut z = 0.0f32;
            let mut exps: Vec<f32> = Vec::with_capacity(cands.len());
            for (_, f) in cands.iter() {
                let e = (playout_dot(w, f) / temp - max_s).exp();
                z += e;
                exps.push(e);
            }
            let u = (rng.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
            let mut r = u * z;
            let mut idx = cands.len() - 1;
            for (i, e) in exps.iter().enumerate() {
                r -= *e;
                if r <= 0.0 {
                    idx = i;
                    break;
                }
            }
            let mut mean_f = [0f32; PLAYOUT_K];
            for (i, (_, f)) in cands.iter().enumerate() {
                let p = exps[i] / z;
                for k in 0..PLAYOUT_K {
                    mean_f[k] += p * f[k];
                }
            }
            chosen = cands[idx].0;
            grad_terms.push((cands[idx].1, mean_f));
        }
        sim_game.apply_action(chosen);
        steps += 1;
        if chosen == ACTION_END_TURN {
            turns += 1;
        }
    }
    let (v, kind) = terminal_value(sim_game, root_game, turns);
    (v, kind, grad_terms)
}

/// What a learning run produced, plus the per-iteration trace a probe can print.
pub struct PlayoutLearnReport {
    pub weights: [f32; PLAYOUT_K],
    pub history: Vec<(f32, f32)>,
    pub rollouts: usize,
    /// Fraction of candidate pairs the final weights order correctly (rank
    /// learner only; 0.0 from the value-regression learner, which has no pairs).
    pub pair_acc: f32,
    /// How many pairs the last iteration compared.
    pub pairs: usize,
}

/// REINFORCE on playout outcomes. The policy is softmax(w . phi / temp), so the
/// gradient of E[v] is E[ sum_t (v - b) * (phi(a_t) - E_p[phi]) ]; b is a running
/// mean of the returns seen so far. Starting from default_playout_weights() means
/// the first iteration is already the shipped heuristic, so a fit that finds
/// nothing leaves the weights where they started instead of at noise.
pub fn learn_playout_weights(
    states: &[Game],
    iters: usize,
    rollouts_per_state: usize,
    lr: f32,
    temp: f32,
    seed: u64,
) -> PlayoutLearnReport {
    let mut w = default_playout_weights();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut baseline = 0.0f32;
    let mut seen = 0usize;
    let mut history: Vec<(f32, f32)> = Vec::new();
    let mut rollouts = 0usize;
    if states.is_empty() {
        return PlayoutLearnReport { weights: w, history, rollouts, pair_acc: 0.0, pairs: 0 };
    }
    for _ in 0..iters {
        let mut grad = [0f32; PLAYOUT_K];
        let mut returns = 0.0f32;
        let mut wins = 0usize;
        let mut n = 0usize;
        for st in states {
            for _ in 0..rollouts_per_state {
                let mut sim = st.clone();
                let (v, kind, terms) = rollout_learned(&mut sim, st, &w, temp, &mut rng);
                let adv = v - baseline;
                for (phi_a, phi_mean) in terms.iter() {
                    for k in 0..PLAYOUT_K {
                        grad[k] += adv * (phi_a[k] - phi_mean[k]);
                    }
                }
                returns += v;
                if kind == RolloutEnd::Win {
                    wins += 1;
                }
                n += 1;
                rollouts += 1;
                seen += 1;
                baseline += (v - baseline) / (seen as f32).min(400.0);
            }
        }
        if n == 0 {
            break;
        }
        let scale = lr / (n as f32);
        for k in 0..PLAYOUT_K {
            w[k] += scale * grad[k];
        }
        history.push((returns / n as f32, wins as f32 / n as f32));
    }
    PlayoutLearnReport { weights: w, history, rollouts, pair_acc: 0.0, pairs: 0 }
}

/// Fit the playout weights by *ranking the candidates at a decision* instead of
/// regressing their value.
///
/// Why a second objective: the first cut (learn_playout_weights) fits absolute
/// terminal value with REINFORCE. Measured, it raised the rollout win rate on
/// Act-1 bosses from 45.5% to 56.5% and moved floors by +0.01 +- 1.12 -- because an
/// absolute fit raises *every* candidate at a decision by roughly the same amount,
/// and only the differences between candidates can change an argmax. This learner
/// optimises exactly those differences: each candidate gets a value by forcing it
/// as the first action and playing the rest out, then every pair the current
/// weights order wrongly is pushed apart by a hinge with `margin`.
pub fn learn_playout_rank(
    states: &[Game],
    iters: usize,
    samples: usize,
    lr: f32,
    temp: f32,
    seed: u64,
    margin: f32,
) -> PlayoutLearnReport {
    let mut w = default_playout_weights();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut history: Vec<(f32, f32)> = Vec::new();
    let mut rollouts = 0usize;
    let mut pair_acc = 0.0f32;
    let mut pairs = 0usize;
    if states.is_empty() {
        return PlayoutLearnReport { weights: w, history, rollouts, pair_acc, pairs };
    }
    let samples = samples.max(1);
    for _ in 0..iters {
        let mut grad = [0f32; PLAYOUT_K];
        let mut violated = 0usize;
        let mut correct = 0usize;
        let mut seen_pairs = 0usize;
        let mut returns = 0.0f32;
        let mut wins = 0.0f32;
        let mut n = 0usize;
        for st in states {
            let valid = st.valid_actions();
            if valid.is_empty() {
                continue;
            }
            let ctx = playout_ctx(st);
            let cands = playout_candidates(st, &valid, &ctx);
            if cands.len() < 2 {
                continue;
            }
            let mut vals: Vec<f32> = Vec::with_capacity(cands.len());
            for (a, _) in cands.iter() {
                let mut sum = 0.0f32;
                for _ in 0..samples {
                    let mut sim = st.clone();
                    sim.apply_action(*a);
                    let (v, kind, _) = rollout_learned(&mut sim, st, &w, temp, &mut rng);
                    sum += v;
                    if kind == RolloutEnd::Win {
                        wins += 1.0;
                    }
                    rollouts += 1;
                }
                let mean = sum / samples as f32;
                returns += mean;
                n += 1;
                vals.push(mean);
            }
            for i in 0..cands.len() {
                for j in (i + 1)..cands.len() {
                    let dv = vals[i] - vals[j];
                    if dv.abs() <= 1e-6 {
                        continue;
                    }
                    let (hi, lo) = if dv > 0.0 { (i, j) } else { (j, i) };
                    seen_pairs += 1;
                    let d = playout_dot(&w, &cands[hi].1) - playout_dot(&w, &cands[lo].1);
                    if d > margin {
                        correct += 1;
                        continue;
                    }
                    violated += 1;
                    for k in 0..PLAYOUT_K {
                        grad[k] += cands[hi].1[k] - cands[lo].1[k];
                    }
                }
            }
        }
        if violated > 0 {
            let scale = lr / violated as f32;
            for k in 0..PLAYOUT_K {
                w[k] += scale * grad[k];
            }
        }
        if n == 0 {
            break;
        }
        history.push((returns / n as f32, wins / (n * samples) as f32));
        if seen_pairs > 0 {
            pair_acc = correct as f32 / seen_pairs as f32;
        }
        pairs = seen_pairs;
    }
    PlayoutLearnReport { weights: w, history, rollouts, pair_acc, pairs }
}

fn playout_is_greedy() -> bool {
    static GREEDY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GREEDY.get_or_init(|| {
        std::env::var("STS_PLAYOUT")
            .map(|s| s.eq_ignore_ascii_case("greedy"))
            .unwrap_or(false)
    })
}

fn mcts_debug_enabled() -> bool {
    static DBG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DBG.get_or_init(|| std::env::var("MCTS_DEBUG").is_ok())
}

/// The one dispatch point: an explicit weight vector switches the playout to the
/// learned scorer; no weights leaves the hand-written key in charge, which is why
/// the device is unaffected until somebody sets STS_PLAYOUT_W.
fn greedy_or_weighted_with_mlp(
    game: &Game,
    valid: &[usize],
    rng: &mut Xoshiro256PlusPlus,
    mlp: Option<&crate::playout_policy::PlayoutMlp>,
) -> usize {
    if let Some(w) = playout_weights_env() {
        return weighted_pick(game, valid, rng, &w);
    }
    if playout_is_greedy() {
        return greedy_pick(game, valid, rng);
    }
    match mlp {
        Some(m) => crate::playout_policy::pick_action_with(m, game, valid, rng),
        None => crate::playout_policy::pick_action(game, valid, rng),
    }
}

#[allow(dead_code)]
fn greedy_or_weighted(
    game: &Game,
    valid: &[usize],
    rng: &mut Xoshiro256PlusPlus,
) -> usize {
    greedy_or_weighted_with_mlp(game, valid, rng, None)
}

/// Root action selection rule. Exposed as a pure function so both policies can be
/// unit-tested without building a Game.
///
/// `visits` (default) — argmax visits, Q only breaks ties. Cheap and stable, but at
/// the small budgets the device runs (80/150/200 sims) the visit counts are driven
/// by the PUCT exploration term, so with a sharp policy prior this rule degenerates
/// into "follow the prior". Measured 2026-10-29: same weights, same fixed seeds —
/// 18.67 floors with the prior forwarded, 34.08 with it dropped; on the decisions
/// where the prior changed the answer, 20x the budget recovered only 28%.
///
/// `qband` — argmax Q, then among actions whose Q is within `tie_eps` of the best,
/// the most visited wins. This is the rule spire-mentor measured out of their
/// search (docs/plans/2026-10-29-spire-mentor-teardown.md `2.2): their in-band Q
/// gaps on real plies are <0.007 on a [-1.5,1.5] utility scale, so a plain argmax Q
/// would flip on rollout noise, and a flat Q region should not be decided by an
/// exploration term either. Select with `STS_MCTS_PICK=qband`, band width with
/// `STS_MCTS_TIE_EPS`.
pub fn pick_root_action(
    valid_acts: &[usize],
    visits: &[u32],
    q_of: &[f32],
    rule: &str,
    tie_eps: f32,
) -> (usize, f32) {
    debug_assert!(!valid_acts.is_empty());
    let mut best_action = valid_acts[0];
    let mut max_v = 0u32;
    let mut max_q = -f32::INFINITY;
    for &a in valid_acts {
        let v = visits[a];
        let q = q_of[a];
        if v > max_v || (v == max_v && q > max_q) {
            max_v = v;
            max_q = q;
            best_action = a;
        }
    }
    if rule != "qband" {
        return (best_action, max_q);
    }
    let mut q_best = -f32::INFINITY;
    for &a in valid_acts {
        if q_of[a] > q_best {
            q_best = q_of[a];
        }
    }
    let band = q_best - tie_eps.max(0.0);
    let mut cand = valid_acts[0];
    let mut cand_v = 0u32;
    let mut cand_q = -f32::INFINITY;
    for &a in valid_acts {
        if q_of[a] < band {
            continue;
        }
        if visits[a] > cand_v || (visits[a] == cand_v && q_of[a] > cand_q) {
            cand = a;
            cand_v = visits[a];
            cand_q = q_of[a];
        }
    }
    (cand, cand_q)
}

/// `STS_MCTS_PICK` selects the root rule: "visits" (default, pre-2026-10-30
/// behaviour) or "qband". Anything else falls back to "visits".
pub fn pick_rule_from_env() -> &'static str {
    static PICK_RULE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PICK_RULE
        .get_or_init(|| std::env::var("STS_MCTS_PICK").unwrap_or_else(|_| "visits".to_string()))
        .as_str()
}

/// Half-width of the Q band for the "qband" rule. Default 0.05 on the [-1.0, 1.5]
/// unified value scale.
pub fn tie_eps_from_env() -> f32 {
    static TIE_EPS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *TIE_EPS.get_or_init(|| {
        std::env::var("STS_MCTS_TIE_EPS")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.05)
    })
}

/// KL prior regularization weight `beta` for `STS_MCTS_PICK=kl` (`argmax (Q(a) + beta * ln pi(a))`).
/// Default 0.06 on the unified value scale.
pub fn kl_beta_from_env() -> f32 {
    static KL_BETA: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *KL_BETA.get_or_init(|| {
        std::env::var("STS_MCTS_KL_BETA")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.06)
    })
}

/// Root selection supporting `STS_MCTS_PICK=kl` in addition to `visits` and `qband`.
pub fn pick_root_action_with_priors(
    valid_acts: &[usize],
    visits: &[u32],
    q_of: &[f32],
    priors: &[f32],
    rule: &str,
    tie_eps: f32,
    kl_beta: f32,
) -> (usize, f32) {
    if rule != "kl" {
        return pick_root_action(valid_acts, visits, q_of, rule, tie_eps);
    }
    let any_visited = valid_acts.iter().any(|&a| visits[a] > 0);
    let beta = kl_beta.max(1e-4);
    let mut best_action = valid_acts[0];
    let mut best_score = -f32::INFINITY;
    let mut best_q = q_of[best_action];
    for &a in valid_acts {
        if any_visited && visits[a] == 0 {
            continue;
        }
        let p = if a < priors.len() { priors[a].max(1e-6) } else { 1e-6 };
        let score = q_of[a] + beta * p.ln();
        if score > best_score || ((score - best_score).abs() < 1e-7 && visits[a] > visits[best_action]) {
            best_score = score;
            best_action = a;
            best_q = q_of[a];
        }
    }
    (best_action, best_q)
}

#[cfg(test)]
mod greedy_baseline {
    //! fidelity12 preparation for the apply/undo incremental mechanism.
    //!
    //! greedy_pick currently clones the full Game once per candidate action —
    //! the dominant cost of collection. Before an undo mechanism replaces those
    //! clones, this test pins the CURRENT behavior: (a) measures per-call cost
    //! (instrumentation before judgment) and (b) records the action-choice
    //! distribution across a fixed battery of states. The undo implementation
    //! MUST reproduce the recorded distribution EXACTLY (differential fuzzing)
    //! and should beat the recorded cost by a wide margin.
    use super::*;
    use crate::card::{Card, CardId};

    pub(super) fn test_decks() -> Vec<(Vec<&'static str>, Vec<&'static str>)> {
        vec![
            (vec!["Strike_R"; 6], vec!["Cultist"]),
            (
                vec![
                    "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Bash",
                    "Cleave", "Iron Wave", "Shrug It Off", "Pommel Strike", "Twin Strike",
                ],
                vec!["JawWorm"],
            ),
            (
                vec![
                    "Strike_R", "Defend_R", "Bash", "Cleave", "Iron Wave",
                    "Shrug It Off", "Carnage", "Uppercut", "Thunderclap", "Flex",
                ],
                vec!["GremlinNob"],
            ),
            (
                vec![
                    "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Bash",
                    "Iron Wave", "Shrug It Off", "Entrench", "Flame Barrier", "Rage",
                ],
                vec!["Hexaghost"],
            ),
            (
                vec![
                    "Strike_R", "Defend_R", "Bash", "Cleave", "Whirlwind",
                    "Inflame", "Pummel", "Second Wind", "Battle Trance", "Bloodletting",
                ],
                vec!["TheGuardian"],
            ),
            (
                vec![
                    "Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R",
                    "Bash", "Cleave", "Iron Wave", "Shrug It Off", "Body Slam",
                ],
                vec!["Sentry_Left", "Sentry_Mid", "Sentry_Right"],
            ),
            (
                vec![
                    "Strike_R", "Defend_R", "Bash", "Carnage", "Uppercut",
                    "Shockwave", "Disarm", "Flame Barrier", "Rage", "Metallicize",
                ],
                vec!["SlimeBoss"],
            ),
            (
                vec![
                    "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Bash",
                    "SwordBoomerang", "TrueGrit", "Warcry", "Havoc", "Rupture",
                ],
                vec!["Lagavulin"],
            ),
        ]
    }

    pub(super) fn build(deck_names: &[&str], monsters: &[&str], seed: u64) -> Game {
        let deck: Vec<Card> = deck_names
            .iter()
            .map(|n| Card::new(CardId::from_str(n), false))
            .collect();
        Game::new(deck, monsters.iter().map(|s| s.to_string()).collect(), 1.0, seed, vec![])
    }

    #[test]
    fn leaf_refinements_are_off_by_default() {
        // 2026-10-30: debuff ordering, focus fire and the tightened potion gate each
        // measured at or below the leaf they replaced (focus fire -9.4pp on Act-1 boss
        // rollout wins). They stay behind STS_GREEDY_LEAF so the next idea can be priced
        // on the same 450 decisions, but the shipped default must remain the old leaf.
        assert_eq!(
            leaf_features(),
            0,
            "the shipped default is the old leaf; do not enable a refinement without \
             re-running tools/probe_rollout_ends.py on the same 450 decisions"
        );
    }

    #[test]
    fn greedy_pick_cost_and_choice_baseline() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
        let mut calls = 0usize;
        let mut action_hist = [0u32; ACTION_SPACE_SIZE];
        // Timing scope bug (fixed 2026-10-28): the stopwatch used to wrap the whole
        // battery -- six Game clones, six apply_action calls and the greedy call --
        // so `per_call_us` measured the harness, not the decision helper, and the
        // `> 1.0us` guard was true by construction. Only the greedy_pick call is
        // timed now; any "undo makes it faster" claim has to beat THIS number.
        let mut pick_ns: u128 = 0;
        for (deck_names, monsters) in test_decks() {
            for seed in 0..12u64 {
                let mut g = build(&deck_names, &monsters, seed * 101 + 7);
                // Advance a few random steps so states diversify (draws, intents).
                for _ in 0..6 {
                    if g.is_terminal() {
                        break;
                    }
                    let v = g.valid_actions();
                    if v.is_empty() {
                        break;
                    }
                    let a = *v.choose(&mut rng).unwrap();
                    g.apply_action(a);
                }
                if g.is_terminal() {
                    continue;
                }
                let v = g.valid_actions();
                if v.len() < 2 {
                    continue;
                }
                let _t = std::time::Instant::now();
                let pick = greedy_pick(&g, &v, &mut rng);
                pick_ns += _t.elapsed().as_nanos();
                action_hist[pick] += 1;
                calls += 1;
            }
        }
        let per_call_us = pick_ns as f64 / 1000.0 / calls.max(1) as f64;
        println!(
            "[GREEDY-BASELINE] calls={} pick_total={}us per_call={:.2}us action_hist_top={:?}",
            calls,
            pick_ns / 1000,
            per_call_us,
            &action_hist.iter().enumerate().filter(|(_, &c)| c > 0).collect::<Vec<_>>(),
        );
        assert!(calls >= 40, "battery produced too few decision states");
        // The undo mechanism must beat this; keep the bar honest (measure first).
        assert!(
            per_call_us > 1.0,
            "greedy unexpectedly cheap — re-check the clone-cost hypothesis before building undo"
        );
    }
    /// One playout, timed. This is the unit every speed claim is scored in.
    ///
    /// Why it lives here and not in a wall-clock of a training run: a training
    /// run mixes rollout (CPU, this crate) with the learner (GPU, torch), so the
    /// same weights at the same batch size can read +/-40% apart depending on what
    /// else the machine is doing. Compiler flags, a cheaper leaf and an undo path
    /// all show up here and nowhere else.
    #[test]
    fn rollout_cost_baseline() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4242);
        let mut calls = 0usize;
        let mut total_ns: u128 = 0;
        for (deck_names, monsters) in test_decks() {
            for seed in 0..6u64 {
                let g = build(&deck_names, &monsters, seed * 977 + 13);
                if g.is_terminal() {
                    continue;
                }
                let root = g.clone();
                let mut sim = g.clone();
                let t = std::time::Instant::now();
                let _ = rollout_to_outcome(&mut sim, &mut rng, &root);
                total_ns += t.elapsed().as_nanos();
                calls += 1;
            }
        }
        let per_call_us = total_ns as f64 / 1000.0 / calls.max(1) as f64;
        println!(
            "[ROLLOUT-BASELINE] calls={} total={}us per_rollout={:.2}us",
            calls,
            total_ns / 1000,
            per_call_us
        );
        assert!(calls >= 20, "battery produced too few rollout states");
        assert!(
            per_call_us > 1.0,
            "a playout this cheap means the harness stopped timing the rollout"
        );
    }

    fn root_monster_hp(g: &Game) -> i32 {
        g.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum()
    }

    #[test]
    fn terminal_value_grades_wins_within_half_a_point() {
        // The shape below is the regraded one. The old scale has its own pinned
        // expectations in the legacy branch of the guardian search test.
        if legacy_terminal_value_enabled() {
            return;
        }
        let root = build(&["Strike_R", "Defend_R"], &["JawWorm"], 7);
        let root_hp = root.player.current_hp;
        let mut full = root.clone();
        full.victory = true;
        full.player.current_hp = root_hp;
        let (v_full, kind) = terminal_value(&full, &root, 3);
        assert_eq!(kind, RolloutEnd::Win);
        let mut chipped = root.clone();
        chipped.victory = true;
        chipped.player.current_hp = root_hp / 2;
        let (v_chip, _) = terminal_value(&chipped, &root, 3);
        assert!(v_full > v_chip, "a full-HP win must beat a half-HP win: {v_full} vs {v_chip}");
        assert!((1.0..=1.5).contains(&v_full), "win out of range: {v_full}");
        assert!((1.0..=1.5).contains(&v_chip), "win out of range: {v_chip}");
    }

    #[test]
    fn terminal_value_grades_losses_by_damage_self_hp_and_length() {
        // The self-HP term is new in the regrade; skip under the legacy scale.
        if legacy_terminal_value_enabled() {
            return;
        }
        let root = build(&["Strike_R"], &["JawWorm"], 11);
        let mon_hp = root_monster_hp(&root).max(1);
        let mut deep = root.clone();
        deep.defeat = true;
        deep.player.current_hp = 0;
        for m in deep.monsters.iter_mut() {
            m.current_hp = mon_hp / 5;
        }
        let (v_deep, k_deep) = terminal_value(&deep, &root, 9);
        assert_eq!(k_deep, RolloutEnd::Death);
        let mut shallow = deep.clone();
        for m in shallow.monsters.iter_mut() {
            m.current_hp = mon_hp;
        }
        let (v_shallow, k_shallow) = terminal_value(&shallow, &root, 9);
        assert_eq!(k_shallow, RolloutEnd::Death);
        assert!(v_deep > v_shallow, "dying with the boss nearly dead must beat dying with it untouched");

        // The self-HP term: the same death at 1 HP left is not the same event as at 0.
        let mut hp1 = deep.clone();
        hp1.player.current_hp = 1;
        let (v_hp1, _) = terminal_value(&hp1, &root, 9);
        assert!(v_hp1 > v_deep, "1 HP left must outrank 0 HP left: {v_hp1} vs {v_deep}");

        // The length term: surviving longer with the same damage is better.
        assert!(terminal_value(&deep, &root, 20).0 > terminal_value(&deep, &root, 2).0);

        // Bounds: every loss sits in [-1.0, -0.2], below every win.
        for v in [v_deep, v_shallow, v_hp1] {
            assert!((-1.0..=-0.2).contains(&v), "loss out of range: {v}");
        }

        // A horizon cut shares the loss shape exactly, so a long fight that runs out
        // of turns does not jump a half point just for being un-terminated.
        let mut died = deep.clone();
        died.player.current_hp = 1;
        died.defeat = true;
        let mut ran_out = died.clone();
        ran_out.defeat = false;
        let (v_died, k_died) = terminal_value(&died, &root, 9);
        let (v_ran_out, k_ran_out) = terminal_value(&ran_out, &root, 9);
        assert_eq!((k_died, k_ran_out), (RolloutEnd::Death, RolloutEnd::Horizon));
        assert!((v_ran_out - v_died).abs() < 1e-6, "horizon and death must share the loss shape");
    }

    /// The failure this rewrites: spire-mentor found 2428 root children sharing one
    /// value (sd 0.0003), which leaves the search nothing to rank. Every distinct
    /// ending reachable in one fight must map to a distinct number.
    #[test]
    fn terminal_value_has_no_value_collapse() {
        let root = build(&["Strike_R"], &["JawWorm"], 13);
        let mon_hp = root_monster_hp(&root).max(1);
        let mut vals = Vec::new();
        for i in 0..40 {
            let mut g = root.clone();
            g.defeat = true;
            g.player.current_hp = 0;
            let slot = g.monsters.iter().position(|m| m.alive).expect("a live monster");
            g.monsters[slot].current_hp = mon_hp * i / 40;
            vals.push(terminal_value(&g, &root, i as i32 / 2).0);
        }
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32).sqrt();
        assert!(sd > 0.05, "terminal values collapsed onto one value: sd={sd}");
        let mut uniq = vals.clone();
        uniq.sort_by(|a, b| a.partial_cmp(b).unwrap());
        uniq.dedup();
        assert_eq!(uniq.len(), vals.len(), "two different endings share one value");
    }

    #[test]
    fn rank_learner_is_a_no_op_when_no_pair_is_out_of_order() {
        let g = build(&["Strike_R", "Defend_R", "Bash"], &["JawWorm"], 21);
        let states = vec![g];
        let base = default_playout_weights();
        // A margin every pair already satisfies means the hinge is inactive on
        // every pair, so the weights must not move at all.
        let rep = learn_playout_rank(&states, 3, 1, 0.5, 1.0, 3, -1e6);
        assert_eq!(rep.weights, base, "an inactive hinge must not touch the weights");
        assert!(rep.pairs > 0, "the state must offer more than one candidate");
        assert!((rep.pair_acc - 1.0).abs() < 1e-6, "pair_acc={}", rep.pair_acc);
    }

    #[test]
    fn rank_learner_only_moves_towards_the_better_candidate() {
        let g = build(&["Strike_R", "Defend_R", "Bash"], &["JawWorm"], 22);
        let states = vec![g];
        let base = default_playout_weights();
        // With a positive margin the learner must find pairs it orders wrongly (or
        // none, in which case it has nothing to do -- both are legal, but the report
        // must stay finite and account for its rollouts).
        let rep = learn_playout_rank(&states, 2, 1, 0.2, 0.5, 4, 0.5);
        assert!(rep.rollouts > 0);
        assert_eq!(rep.history.len(), 2);
        assert!(rep.weights.iter().all(|w| w.is_finite()), "weights went non-finite");
        assert!((0.0..=1.0).contains(&rep.pair_acc), "pair_acc={}", rep.pair_acc);
        if rep.pair_acc < 1.0 {
            assert_ne!(rep.weights, base, "pairs were mis-ordered but nothing moved");
        }
    }

    /// Why the clone-per-candidate cut is not a one-liner.

    /// `greedy_pick` clones the Game once per candidate (100.6 clones per rollout),
    /// which `rollout_phase_breakdown` prices at 14.54 of 37.72us. The obvious fix --
    /// reuse a scratch Game and `clone_from` it -- was assumed not to help. This test
    /// says why, and it is not allocation: a Game is 2696 bytes, a raw memcpy of that
    /// is ~15ns, and `Game::clone()` is ~113ns, i.e. **7.8x the memcpy floor**. The cost
    /// is the element-wise SmallVec clone (CardVec is inline 32 cards, HandVec 10,
    /// ExhaustVec 16, plus RelicList), so the only real lever is an undo journal that
    /// never copies the struct at all -- see docs/plans/2026-10-31-*.md.
    /// Run with `cargo test --release --lib clone_is_not_memcpy_bound -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn clone_is_not_memcpy_bound() {
        use std::hint::black_box;
        let (deck, monsters) = test_decks().into_iter().next().unwrap();
        let g = build(&deck, &monsters, 13);
        println!("[DIAG] size_of Game={} Player={} Card={} Monster={}",
                 std::mem::size_of::<Game>(), std::mem::size_of::<crate::player::Player>(),
                 std::mem::size_of::<crate::card::Card>(), std::mem::size_of::<crate::monster::Monster>());
        let n = 20000;
        let t = std::time::Instant::now();
        for _ in 0..n { black_box(g.clone()); }
        let clone_ns = t.elapsed().as_nanos() as f64 / n as f64;
        // memcpy floor: same number of bytes into a preallocated buffer.
        let mut buf = vec![0u8; std::mem::size_of::<Game>()];
        let src = &g as *const Game as *const u8;
        let dst = buf.as_mut_ptr();
        let t = std::time::Instant::now();
        for _ in 0..n {
            unsafe { std::ptr::copy_nonoverlapping(src, dst, std::mem::size_of::<Game>()) };
            black_box(&buf);
        }
        let memcpy_ns = t.elapsed().as_nanos() as f64 / n as f64;
        println!("[DIAG] clone={:.1}ns memcpy={:.1}ns ratio={:.2}", clone_ns, memcpy_ns, clone_ns / memcpy_ns);
    }

    /// Where the 37.72us of a rollout actually goes.
    ///
    /// The memo (S3 first cut) assumed the cost was `greedy_pick` cloning the Game once
    /// per candidate. That assumption had never been priced: greedy_pick measures 1.61us,
    /// which is 4% of a rollout, so "make greedy free" cannot close the 8.5x gap to
    /// spire-mentor by itself. This test splits the playout into valid_actions /
    /// greedy_pick / apply_action and reports the clone floor, so the next cut is aimed
    /// at the biggest bucket instead of the one that sounds heaviest.
    #[test]
    fn rollout_phase_breakdown() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4242);
        let (mut t_valid, mut t_greedy, mut t_apply, mut t_clone) = (0u128, 0u128, 0u128, 0u128);
        let (mut n_valid, mut n_greedy, mut n_apply, mut n_clone) = (0usize, 0usize, 0usize, 0usize);
        let (mut cand_sum, mut rollouts) = (0usize, 0usize);
        for (deck_names, monsters) in test_decks() {
            for seed in 0..6u64 {
                let g = build(&deck_names, &monsters, seed * 977 + 13);
                if g.is_terminal() {
                    continue;
                }
                for _ in 0..8 {
                    let tc = std::time::Instant::now();
                    let c = g.clone();
                    t_clone += tc.elapsed().as_nanos();
                    n_clone += 1;
                    std::hint::black_box(&c);
                }
                rollouts += 1;
                let mut sim = g.clone();
                let (mut steps, mut turns) = (0usize, 0i32);
                while !sim.is_terminal() && turns < MAX_ROLLOUT_TURNS && steps < MAX_ROLLOUT_STEPS {
                    let tv = std::time::Instant::now();
                    let valid = sim.valid_actions();
                    t_valid += tv.elapsed().as_nanos();
                    n_valid += 1;
                    if valid.is_empty() {
                        break;
                    }
                    let a = if valid.len() == 1 {
                        valid[0]
                    } else {
                        cand_sum += valid.len();
                        let tg = std::time::Instant::now();
                        let picked = greedy_pick(&sim, &valid, &mut rng);
                        t_greedy += tg.elapsed().as_nanos();
                        n_greedy += 1;
                        picked
                    };
                    let ta = std::time::Instant::now();
                    sim.apply_action(a);
                    t_apply += ta.elapsed().as_nanos();
                    n_apply += 1;
                    steps += 1;
                    if a == ACTION_END_TURN {
                        turns += 1;
                    }
                }
            }
        }
        let per = |ns: u128| ns as f64 / 1000.0 / rollouts.max(1) as f64;
        let each = |ns: u128, n: usize| ns as f64 / 1000.0 / n.max(1) as f64;
        let clone_us = each(t_clone, n_clone);
        let cands = cand_sum as f64 / n_greedy.max(1) as f64;
        println!(
            "[ROLLOUT-BREAKDOWN] rollouts={} actions/rollout={:.1} valid_calls/rollout={:.1} greedy_calls/rollout={:.1} candidates/greedy={:.1} clones/rollout={:.1}",
            rollouts,
            n_apply as f64 / rollouts.max(1) as f64,
            n_valid as f64 / rollouts.max(1) as f64,
            n_greedy as f64 / rollouts.max(1) as f64,
            cands,
            n_greedy as f64 * cands / rollouts.max(1) as f64,
        );
        println!(
            "[ROLLOUT-BREAKDOWN] per_rollout: valid={:.2}us greedy={:.2}us apply={:.2}us clone_floor={:.2}us | per_call: valid={:.3}us greedy={:.3}us apply={:.3}us clone1={:.3}us",
            per(t_valid),
            per(t_greedy),
            per(t_apply),
            clone_us * n_greedy as f64 * cands / rollouts.max(1) as f64,
            each(t_valid, n_valid),
            each(t_greedy, n_greedy),
            each(t_apply, n_apply),
            clone_us,
        );
        println!(
            "[ROLLOUT-BREAKDOWN] accounted={:.2}us of the ~37.72us rollout (rest = is_terminal + loop + rng)",
            per(t_valid) + per(t_greedy) + per(t_apply),
        );
        assert!(rollouts >= 20, "battery produced too few rollouts");
        assert!(cand_sum > 0, "no multi-candidate decisions in the battery");
    }

    #[test]
    fn test_mcts_racing_early_stopping() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
        ];
        let game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        let valid = game.valid_actions();
        assert!(valid.len() > 1);

        // Run MCTS with large n_sims (100) to test racing early stopping
        let mcts = RustMCTS::new(100);
        let (best_act, dist) = mcts.search(&game, 12345);
        assert!(valid.contains(&best_act), "best action must be valid");
        let sum_p: f32 = dist.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-4, "dist must sum to 1.0");
        assert!(dist[best_act] > 0.0, "best action must have positive probability");
    }

    #[test]
    fn test_greedy_pick_prefers_defense_when_threatened() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        // Ensure monster is attacking for 11 and has plenty of HP
        game.monsters[0].current_hp = 40;
        game.monsters[0].intent = Intent::Attack;
        game.monsters[0].intent_damage = 11;
        game.monsters[0].intent_hits = 1;
        game.player.block = 0;
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        // Defend is non-targeted (40 + hand_idx)
        let defend_idx = game.player.hand.iter().position(|c| c.id == CardId::Defend_R).unwrap();
        let expected_defend_action = 40 + defend_idx;
        assert_eq!(pick, expected_defend_action, "Must choose Defend when facing unblocked incoming damage");
    }

    #[test]
    fn test_greedy_pick_prefers_lethal_over_defense() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        // Monster is attacking for 11 but has only 5 HP (Strike deals 6 dmg -> lethal)
        game.monsters[0].current_hp = 5;
        game.monsters[0].intent = Intent::Attack;
        game.monsters[0].intent_damage = 11;
        game.monsters[0].intent_hits = 1;
        game.player.block = 0;
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        // Strike is targeted (hand_idx * 4 + target_0)
        let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
        let expected_strike_action = strike_idx * 4;
        assert_eq!(pick, expected_strike_action, "Must choose lethal Strike even when facing attack");
    }

    #[test]
    fn test_greedy_pick_prefers_attack_when_safe() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        // Monster is buffing (0 attack threat)
        game.monsters[0].current_hp = 40;
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[0].intent_hits = 0;
        game.player.block = 0;
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        // Strike is targeted (hand_idx * 4 + target_0)
        let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
        let expected_strike_action = strike_idx * 4;
        assert_eq!(pick, expected_strike_action, "Must choose Strike when safe from attack");
    }

    #[test]
    fn test_greedy_pick_refuses_suicide_into_sharp_hide() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
        ];
        let mut game = Game::new(deck, vec!["TheGuardian".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 200;
        game.monsters[0].move_idx = 2; // Defensive mode
        game.monsters[0].thorns = 3;   // Sharp Hide 3
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[0].intent_hits = 0;
        game.player.block = 0;
        game.player.current_hp = 10;
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        assert_eq!(pick, ACTION_END_TURN, "Must choose End Turn (ACTION_END_TURN) instead of taking unblocked Sharp Hide reflect damage");
    }

    #[test]
    fn test_greedy_pick_attacks_sharp_hide_with_block() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
        ];
        let mut game = Game::new(deck, vec!["TheGuardian".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 200;
        game.monsters[0].move_idx = 2; // Defensive mode
        game.monsters[0].thorns = 3;   // Sharp Hide 3
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[0].intent_hits = 0;
        game.player.block = 5; // 5 block absorbs the 3 reflect damage safely
        game.player.current_hp = 10;
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
        let expected_strike_action = strike_idx * 4;
        assert_eq!(pick, expected_strike_action, "Must choose Strike when block safely absorbs Sharp Hide reflect");
    }

    #[test]
    fn test_greedy_pick_avoids_suicide_at_low_hp() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
        ];
        // 2 monsters both with thorns, so attacking either is lethal suicide
        let mut game = Game::new(deck, vec!["TheGuardian".to_string(), "TheGuardian".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 5;
        game.monsters[0].move_idx = 2;
        game.monsters[0].thorns = 3;
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[1].current_hp = 40;
        game.monsters[1].move_idx = 2;
        game.monsters[1].thorns = 3;
        game.monsters[1].intent = Intent::Buff;
        game.monsters[1].intent_damage = 0;
        game.player.block = 0;
        game.player.current_hp = 2; // 2 HP means taking 3 reflect is LETHAL SUICIDE
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        assert_eq!(pick, ACTION_END_TURN, "Must never commit suicide by attacking thorns at low HP");
    }

    #[test]
    fn test_greedy_pick_prefers_safe_target_over_thorns_suicide() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let deck = vec![
            Card::new(CardId::Strike_R, false),
        ];
        // Monster 0 has thorns (attacking is suicide), monster 1 is safe Cultist
        let mut game = Game::new(deck, vec!["TheGuardian".to_string(), "Cultist".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 5;
        game.monsters[0].move_idx = 2;
        game.monsters[0].thorns = 3;
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[1].current_hp = 40;
        game.player.block = 0;
        game.player.current_hp = 2;
        let valid = game.valid_actions();
        let pick = greedy_pick(&game, &valid, &mut rng);
        // Strike on monster 1 (target index 1: hand_idx * 4 + 1 = 1)
        assert_eq!(pick, 1, "Must target safe enemy rather than committing suicide into thorns");
    }

    #[test]
    fn test_mcts_search_on_guardian_defensive() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game = Game::new(deck.clone(), vec!["TheGuardian".to_string()], 1.0, 42, vec![]);
        game.player.hand = deck.into();
        game.player.draw_pile.clear();
        game.monsters[0].current_hp = 200;
        game.monsters[0].move_idx = 2; // Defensive mode
        game.monsters[0].thorns = 3;   // Sharp Hide 3
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[0].intent_hits = 0;
        game.player.block = 0;
        let mcts = RustMCTS::new(100);
        let (pick, _dist) = mcts.search(&game, 42);
        // 2026-11-01: the regrade (docs/plans/2026-11-01-terminal-value-grading.md)
        // deliberately changed this trade-off, and it is NOT an order-preserving
        // transform: at 80 HP versus 200 HP, 3 thorns for 6 damage is a trade the
        // new loss term (self-HP weight 0.25) likes and the old horizon term
        // (damage weight 1.5) did not. The invariant worth pinning is the lethal
        // one, so it moved to test_mcts_search_blocks_when_thorns_would_kill below;
        // here we only record which of the two scales answered.
        if legacy_terminal_value_enabled() {
            assert!(pick != 0 && pick != 4, "legacy scale must not attack into Sharp Hide here; picked {}", pick);
        } else {
            // Multi-step PUCT + neural playout sees Defend_R (42/43) -> Strike_R shields Sharp Hide cleanly,
            // or plays Strike_R (0/4) trade; never ends turn idly at full energy.
            assert!(
                matches!(pick, 0 | 4 | 42 | 43),
                "regraded search must either Defend first against Sharp Hide or take the Strike trade; picked {}",
                pick
            );
        }
    }

    /// The invariant the test above used to encode, moved to where it is actually
    /// true under both scales: if a Strike into Sharp Hide would kill the player,
    /// no amount of damage progress may be worth it.
    #[test]
    fn test_mcts_search_blocks_when_thorns_would_kill() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game = Game::new(deck.clone(), vec!["TheGuardian".to_string()], 1.0, 42, vec![]);
        game.player.hand = deck.into();
        game.player.draw_pile.clear();
        game.monsters[0].current_hp = 200;
        game.monsters[0].move_idx = 2;
        game.monsters[0].thorns = 3;
        game.monsters[0].intent = Intent::Buff;
        game.monsters[0].intent_damage = 0;
        game.monsters[0].intent_hits = 0;
        game.player.block = 0;
        game.player.current_hp = 2;
        let mcts = RustMCTS::new(100);
        let (pick, _dist) = mcts.search(&game, 42);
        assert!(pick != 0 && pick != 4, "Strike into Sharp Hide is suicide at 2 HP; picked {}", pick);
    }

    /// Turn-by-turn trace of ONE real greedy playout, so a diagnosis can name the
    /// failure instead of guessing it. Set STS_TRACE=1 and run:
    ///   cargo test --release --lib trace_playout -- --nocapture
    /// Prints, per turn: the cards the leaf chose, the incoming threat it faced,
    /// the block it ended the turn with, and the monsters' HP. A fight the leaf
    /// loses on damage (unblocked > 0 turn after turn) is a different defect from
    /// one it loses on throughput (blocks fine, never kills anything).
    fn trace_action_name(g: &Game, a: usize) -> String {
        if a == ACTION_END_TURN {
            "END".to_string()
        } else if a < 50 {
            let idx = if a < 40 { a / 4 } else { a - 40 };
            g.player
                .hand
                .get(idx)
                .map(|c| format!("{:?}", c.id))
                .unwrap_or_else(|| format!("a{}", a))
        } else {
            format!("POTION{}", a)
        }
    }

    /// Is the Act-2 Slavers fight winnable FROM FULL HP by this leaf at all? Two
    /// independent probes reported 0.0% rollout wins there (14 real decisions x 32
    /// rollouts earlier today), and 30% of every 100-game eval dies in the Act-2 boss
    /// room. A 0.0% is either "those decisions were already lost" or "the fight is
    /// unwinnable in this engine", and the difference is a rule bug versus a
    /// decision-quality problem. STS_TRACE=1 cargo test --release --lib act2_winnable -- --nocapture
    #[test]
    fn act2_boss_is_winnable_from_full_hp() {
        if std::env::var("STS_TRACE").is_err() {
            return;
        }
        let deck = vec![
            "Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Defend_R",
            "Bash", "Cleave", "Iron Wave", "Pommel Strike", "Twin Strike", "Uppercut",
            "Shockwave", "Flame Barrier", "Metallicize", "Inflame", "Battle Trance",
            "Shrug It Off", "Shrug It Off", "True Grit", "Heavy Blade", "Dropkick",
        ];
        // Two decks: the stock 22 (unupgraded) and an upgraded Act-1-end deck. If the
        // upgraded one also wins ~0%, the leaf (not the deck) is the binding constraint.
        let upgraded: Vec<Card> = deck
            .iter()
            .map(|n| Card::new(CardId::from_str(n), true))
            .collect();
        for (label, monsters, use_upgraded) in [
            ("Slavers", vec!["SlaverBlue", "Taskmaster", "SlaverRed"], false),
            ("Slavers-upg", vec!["SlaverBlue", "Taskmaster", "SlaverRed"], true),
            ("Hexaghost", vec!["Hexaghost"], false),
            ("Hexaghost-upg", vec!["Hexaghost"], true),
        ] {
            let mut wins = 0;
            let mut deaths = 0;
            let mut horizon = 0;
            let n = 120u64;
            let mut hp_left = 0i32;
            for seed in 0..n {
                let mut g = if use_upgraded {
                    Game::new(
                        upgraded.clone(),
                        monsters.iter().map(|s| s.to_string()).collect(),
                        1.0,
                        seed * 31 + 17,
                        vec![],
                    )
                } else {
                    build(&deck, &monsters, seed * 31 + 17)
                };
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed * 29 + 11);
                let root = g.clone();
                let (_v, _end) = rollout_trace(&mut g, &mut rng, &root);
                if g.victory {
                    wins += 1;
                    hp_left += g.player.current_hp;
                } else if g.defeat {
                    deaths += 1;
                } else {
                    horizon += 1;
                }
            }
            println!(
                "[WINNABLE] {:<18} n={} win {:5.1}% death {:5.1}% horizon {:5.1}% mean hp left {:.1}",
                label,
                n,
                100.0 * wins as f64 / n as f64,
                100.0 * deaths as f64 / n as f64,
                100.0 * horizon as f64 / n as f64,
                if wins > 0 { hp_left as f64 / wins as f64 } else { 0.0 }
            );
        }
    }

    #[test]
    fn upgrade_marginal_value() {
        // Price ONE upgrade, not the gap between zero and twenty-two.
        // `act2_boss_is_winnable_from_full_hp` measured the extremes (0.8% at a bare
        // deck, 80% fully upgraded), but a campfire never offers that choice: it
        // offers "one more smith instead of a heal". So walk the ladder.
        //
        // Smith order is a real player's -- the card that changes the fight first,
        // Strikes and Defends last -- because upgrading Defend before Bash would
        // understate the early rungs. Deck index order is the literal list below.
        if std::env::var("STS_PROBE").is_err() {
            return;
        }
        let deck = vec![
            "Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Defend_R",
            "Bash", "Cleave", "Iron Wave", "Pommel Strike", "Twin Strike", "Uppercut",
            "Shockwave", "Flame Barrier", "Metallicize", "Inflame", "Battle Trance",
            "Shrug It Off", "Shrug It Off", "True Grit", "Heavy Blade", "Dropkick",
        ];
        // Bash(6), Uppercut(11), Heavy Blade(20), Shrug(17), Shrug(18), Flame
        // Barrier(13), Inflame(15), Metallicize(14), Shockwave(12), Pommel(9),
        // Twin Strike(10), Cleave(7), Iron Wave(8), Battle Trance(16), Dropkick(21),
        // True Grit(19), then Strikes(0,1,2) and Defends(3,4,5).
        let order = [6usize, 11, 20, 17, 18, 13, 15, 14, 12, 9, 10, 7, 8, 16, 21, 19,
                     0, 1, 2, 3, 4, 5];
        let fights: Vec<(&str, Vec<&str>)> = vec![
            ("Slavers", vec!["SlaverBlue", "Taskmaster", "SlaverRed"]),
            ("Hexaghost", vec!["Hexaghost"]),
        ];
        let n = 60u64;
        for (label, monsters) in &fights {
            for k in [0usize, 4, 8, 12, 16, 22] {
                let mut this: Vec<Card> = deck
                    .iter()
                    .map(|nm| Card::new(CardId::from_str(nm), false))
                    .collect();
                for &pos in order.iter().take(k) {
                    this[pos].upgraded = true;
                }
                let mut wins = 0u32;
                let mut hp_left = 0i32;
                for seed in 0..n {
                    let mut g = Game::new(
                        this.clone(),
                        monsters.iter().map(|s| s.to_string()).collect(),
                        1.0,
                        seed * 31 + 17,
                        vec![],
                    );
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed * 29 + 11);
                    let root = g.clone();
                    let (_v, _end) = rollout_trace(&mut g, &mut rng, &root);
                    if g.victory {
                        wins += 1;
                        hp_left += g.player.current_hp;
                    }
                }
                println!(
                    "[UPG-LADDER] {:<10} upgrades {:2}/22  win {:5.1}%  mean hp left {:.1}",
                    label,
                    k,
                    100.0 * wins as f64 / n as f64,
                    if wins > 0 { hp_left as f64 / wins as f64 } else { 0.0 }
                );
            }
        }
    }

    /// Price a CARD, not a knob.
    ///
    /// Every measurement so far says the deck decides the run (66 of 100 eval games
    /// die in a boss room; the same 22 cards win 0.8% of Act-2 Slavers unupgraded and
    /// 80% fully upgraded), while the macro policy that picks the cards sees only a
    /// one-hot per candidate. Before rebuilding that policy around card tokens, this
    /// answers the question such a rebuild depends on: can a cheap engine-side
    /// valuation tell a good card from a bad one FOR A GIVEN DECK?
    ///
    /// Driven from tools/probe_card_value.py:
    ///   STS_CARD_PROBE_IN=spec.json cargo test --release --lib card_value_probe -- --nocapture
    /// spec.json = {"boss": ["SlaverBlue", ...], "games": 60,
    ///              "decks": [{"label": "...", "cards": ["Strike_R", ...]}],
    ///              "candidates": ["Bash", "Demon Form+"]}
    /// Every row is a full greedy playout from full HP, same leaf, same seeds, so a
    /// difference between two rows is the card and nothing else.
    #[test]
    fn card_value_probe() {
        let spec_path = match std::env::var("STS_CARD_PROBE_IN") {
            Ok(p) => p,
            Err(_) => return,
        };
        let raw = std::fs::read_to_string(&spec_path).expect("probe spec unreadable");
        let spec: serde_json::Value = serde_json::from_str(&raw).expect("probe spec is not json");
        // A single fight, or none at all when "fights" lets each deck choose.
        let monsters: Vec<String> = spec["boss"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
            .unwrap_or_default();
        let games = spec["games"].as_u64().unwrap_or(60);
        // A second run with a different seed_base prices the same decks again on
        // disjoint playouts. Without that, a split-half reliability check cannot
        // tell a ranking from noise, and a distillation set built on noise is worse
        // than no distillation at all.
        let seed_base = spec["seed_base"].as_u64().unwrap_or(0);
        // Per-deck candidates are the normal case; a global list is the fallback.
        let cands: Vec<String> = spec["candidates"]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
            .unwrap_or_default();

        // A trailing + means the upgraded copy; CardId::from_str wants the base name.
        fn cards_of(names: &[String]) -> Vec<Card> {
            names
                .iter()
                .map(|n| match n.strip_suffix('+') {
                    Some(base) => Card::new(CardId::from_str(base), true),
                    None => Card::new(CardId::from_str(n), false),
                })
                .collect()
        }
        // Per-seed win flags, not just a rate: the paired difference between two
        // rows is what we will rank, and its SE has to come from the pairs. A win
        // rate at n=40 has a +-8pp SE on its own, which is larger than every effect
        // this probe is looking for.
        // Per-seed outcome, not just a rate. A win rate is a coarse, high-variance
        // reading: against a fight the deck usually loses, every candidate scores
        // zero and the probe cannot rank anything. Each seed therefore reports one
        // number -- 100 for a win plus the HP it kept -- and the delta of interest is
        // the paired difference of those numbers, seeded one to one.
        fn play(cards: &[Card], monsters: &[String], games: u64, seed_base: u64) -> (Vec<bool>, Vec<f64>) {
            let mut flags = Vec::with_capacity(games as usize);
            let mut scores = Vec::with_capacity(games as usize);
            for seed in 0..games {
                let mut g = Game::new(cards.to_vec(), monsters.to_vec(), 1.0, seed_base + seed * 31 + 17, vec![]);
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed * 29 + 11);
                let root = g.clone();
                let (_v, _end) = rollout_trace(&mut g, &mut rng, &root);
                let won = g.victory;
                let hp = if won { g.player.current_hp as f64 } else { 0.0 };
                flags.push(won);
                scores.push(if won { 100.0 + hp } else { 0.0 });
            }
            (flags, scores)
        }
        fn pct(flags: &[bool]) -> f64 {
            100.0 * flags.iter().filter(|w| **w).count() as f64 / flags.len().max(1) as f64
        }
        fn mean_hp(scores: &[f64]) -> f64 {
            let wins = scores.iter().filter(|s| **s > 0.0).count();
            if wins == 0 {
                return 0.0;
            }
            scores.iter().filter(|s| **s > 0.0).map(|s| s - 100.0).sum::<f64>() / wins as f64
        }
        fn paired(a: &[f64], b: &[f64]) -> (f64, f64) {
            let d: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
            let n = d.len().max(1) as f64;
            let mean = d.iter().sum::<f64>() / n;
            let var = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
            (mean, (var / n).sqrt())
        }

        // A fight is only informative while the deck can lose it. Against a fight the
        // deck always wins, every card scores the same and the ranking is flat; against
        // one it never wins, every card scores zero. So each deck picks its own fight:
        // the one whose base win rate lands closest to the target.
        let fights: Vec<Vec<String>> = spec["fights"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|f| {
                        f.as_array()
                            .map(|x| x.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
                            .unwrap_or_else(|| {
                                f.as_str()
                                    .unwrap_or("")
                                    .split(',')
                                    .map(|s| s.trim().to_string())
                                    .filter(|s| !s.is_empty())
                                    .collect()
                            })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let calib_games = spec["calib_games"].as_u64().unwrap_or(20);
        let target = spec["target_win"].as_f64().unwrap_or(0.5);

        println!("[CARDV] deck\tcandidate\twin%\thp_left\tdelta");
        for deck in spec["decks"].as_array().expect("decks must be a list").iter() {
            let label = deck["label"].as_str().unwrap_or("?");
            let names: Vec<String> = deck["cards"]
                .as_array()
                .expect("deck cards must be a list")
                .iter()
                .map(|v| v.as_str().unwrap_or("").to_string())
                .collect();
            let base = cards_of(&names);
            let fight: Vec<String> = if fights.is_empty() {
                monsters.clone()
            } else {
                let mut best = fights[0].clone();
                let mut best_gap = f64::MAX;
                let mut best_win = 0.0;
                for f in &fights {
                    let (fl, _) = play(&base, f, calib_games, seed_base);
                    let win = pct(&fl) / 100.0;
                    let gap = (win - target).abs();
                    if gap < best_gap {
                        best_gap = gap;
                        best_win = win;
                        best = f.clone();
                    }
                }
                println!(
                    "[CARDV] {}\tFIGHT\t{}\t{:.1}\t+0.0\t0.0",
                    label,
                    best.join("+"),
                    100.0 * best_win
                );
                best
            };
            let (bflags, bscores) = play(&base, &fight, games, seed_base);
            println!(
                "[CARDV] {}\tBASE\t{:.1}\t{:.1}\t+0.0\t0.0",
                label,
                pct(&bflags),
                mean_hp(&bscores)
            );
            let deck_cands: Vec<String> = deck["candidates"]
                .as_array()
                .map(|a| a.iter().map(|v| v.as_str().unwrap_or("").to_string()).collect())
                .unwrap_or_else(|| cands.clone());
            for c in &deck_cands {
                let mut with = base.clone();
                with.extend(cards_of(std::slice::from_ref(c)));
                let (flags, scores) = play(&with, &fight, games, seed_base);
                let (delta, se) = paired(&scores, &bscores);
                println!(
                    "[CARDV] {}\t{}\t{:.1}\t{:.1}\t{:+.1}\t{:.1}",
                    label,
                    c,
                    pct(&flags),
                    mean_hp(&scores),
                    delta,
                    se
                );
            }
        }
    }

    #[test]
    fn trace_playout() {
        if std::env::var("STS_TRACE").is_err() {
            return;
        }
        let deck = vec![
            "Strike_R", "Strike_R", "Strike_R", "Defend_R", "Defend_R", "Defend_R",
            "Bash", "Cleave", "Iron Wave", "Pommel Strike", "Twin Strike", "Uppercut",
            "Shockwave", "Flame Barrier", "Metallicize", "Inflame", "Battle Trance",
            "Shrug It Off", "Shrug It Off", "True Grit", "Heavy Blade", "Dropkick",
        ];
        let fights: Vec<(&str, Vec<&str>)> = vec![
            ("Slavers", vec!["SlaverBlue", "Taskmaster", "SlaverRed"]),
            ("Hexaghost", vec!["Hexaghost"]),
        ];
        for (label, monsters) in &fights {
            for seed in [11u64, 22] {
                let mut g = build(&deck, monsters, seed * 7 + 3);
                let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed * 13 + 5);
                let mut turns = 0i32;
                let mut steps = 0usize;
                let mut plays: Vec<(String, u32)> = Vec::new();
                let mut turn_inc = compute_incoming_threat(&g);
                println!(
                    "== {} seed {} start hp {}/{} monsters {:?} ==",
                    label,
                    seed,
                    g.player.current_hp,
                    g.player.max_hp,
                    g.monsters.iter().map(|m| (m.name.clone(), m.current_hp)).collect::<Vec<_>>()
                );
                while !g.is_terminal() && turns < MAX_ROLLOUT_TURNS && steps < MAX_ROLLOUT_STEPS {
                    let valid = g.valid_actions();
                    if valid.is_empty() {
                        break;
                    }
                    let a = if valid.len() == 1 {
                        valid[0]
                    } else {
                        greedy_pick(&g, &valid, &mut rng)
                    };
                    if a == ACTION_END_TURN {
                        println!(
                            "  T{:02} hp {:3}/{:<3} inc {:3} block {:3} mon {:?} plays {}",
                            turns + 1,
                            g.player.current_hp,
                            g.player.max_hp,
                            turn_inc,
                            g.player.block,
                            g.monsters
                                .iter()
                                .filter(|m| m.alive)
                                .map(|m| format!("{}:{}", m.name, m.current_hp))
                                .collect::<Vec<_>>(),
                            plays
                                .iter()
                                .map(|(n, c)| if *c > 1 { format!("{}x{}", n, c) } else { n.clone() })
                                .collect::<Vec<_>>()
                                .join("+")
                        );
                        plays.clear();
                    } else {
                        let name = trace_action_name(&g, a);
                        match plays.iter_mut().find(|(n, _)| *n == name) {
                            Some((_, c)) => *c += 1,
                            None => plays.push((name, 1)),
                        }
                    }
                    g.apply_action(a);
                    steps += 1;
                    if a == ACTION_END_TURN {
                        turns += 1;
                        turn_inc = compute_incoming_threat(&g);
                    }
                }
                println!(
                    "  -> {} after {} turns, hp {}/{}, monsters {:?}",
                    if g.victory { "WIN" } else if g.defeat { "DEATH" } else { "HORIZON" },
                    turns,
                    g.player.current_hp,
                    g.player.max_hp,
                    g.monsters
                        .iter()
                        .filter(|m| m.alive)
                        .map(|m| format!("{}:{}", m.name, m.current_hp))
                        .collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn test_debug_lagavulin_rollout() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
        ];
        let mut game = Game::new(deck, vec!["Lagavulin".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 80;
        game.monsters[0].max_hp = 110;
        game.monsters[0].intent = Intent::Attack;
        game.monsters[0].intent_damage = 18;
        game.monsters[0].intent_hits = 1;
        game.monsters[0].turn = 3;
        game.turn = 4;
        game.player.current_hp = 60;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

        let valid = game.valid_actions();
        println!("VALID: {:?}", valid);
        for &a in &valid {
            let mut sim = game.clone();
            sim.apply_action(a);
            let val = rollout_to_outcome(&mut sim, &mut rng, &game);
            println!("Action {}: sim.victory={}, sim.defeat={}, sim.turns={}, player_hp={}, mon_hp={}, val={}",
                a, sim.victory, sim.defeat, sim.turn, sim.player.current_hp, sim.monsters[0].current_hp, val);
        }
    }
}

/// fidelity11 neural-guided search: one horizon-limited rollout per sim.
/// Returns, per sim: the root action taken and either the TRUE terminal value
/// (battle ended inside the horizon — exact outcome, no approximation) or the
/// encoded leaf observation for the student value head to evaluate. The
/// teacher thus becomes "student + search": terminal where cheap and exact,
/// neural-valued where the fight is long (tank bosses), never hand-weighted.
pub struct LeafResult {
    pub action: usize,
    /// Some(value) when the rollout reached a real ending within the horizon.
    pub terminal: Option<f32>,
    /// Encoded leaf state when the horizon was hit (empty for terminal sims).
    pub obs: Vec<f32>,
}

pub fn rollout_leaves(
    root_game: &Game,
    n_sims: usize,
    horizon_turns: i32,
    horizon_steps: usize,
    seed: u64,
    early_stop: bool,
) -> Vec<LeafResult> {
    use crate::game::OBS_DIM;
    let valid = root_game.valid_actions();
    if valid.is_empty() {
        return Vec::new();
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n_sims);
    // fidelity11 early stop (proposal ③): when the first wave — 8 sims per
    // root action — reaches TRUE terminal outcomes for every sim and the
    // outcome class is uniform (all wins or all defeats), the remaining sims
    // would only refine residual-HP means: argmax and the smoothed dist target
    // are already settled, so truncate. Mixed-outcome fights (the informative
    // ones) and horizon-truncated (neural) leaves NEVER early-stop.
    let wave1 = if early_stop {
        (valid.len() * 8).min(n_sims)
    } else {
        n_sims
    };
    let reseed = hidden_info_reseed_enabled();
    let mlp = crate::playout_policy::active_mlp();
    let mut v: smallvec::SmallVec<[usize; 32]> = smallvec::SmallVec::new();
    for sim in 0..n_sims {
        // Even round-robin allocation over root actions (unbiased; the neural
        // leaf values carry the discrimination, so UCB is not needed).
        let a = valid[sim % valid.len()];
        let mut g = root_game.clone();
        if reseed {
            reseed_hidden_rng(
                &mut g,
                seed ^ ((sim as u64).wrapping_add(1)).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
        }
        let mut steps = 0usize;
        let mut turns = 0i32;

        g.apply_action(a);
        steps += 1;
        if a == ACTION_END_TURN {
            turns += 1;
        }

        // Horizon & damage alignment: all action branches play out the current turn
        // and resolve enemy damage symmetrically at Action 75 (TurnEnded), eliminating
        // both multi-turn clairvoyance bias and mid-turn damage evasion.
        let max_turns = horizon_turns.max(1);
        while !g.is_terminal() && turns < max_turns && steps < horizon_steps {
            g.valid_actions_into(&mut v);
            if v.is_empty() {
                break;
            }
            let x = if v.len() == 1 {
                v[0]
            } else {
                greedy_or_weighted_with_mlp(&g, &v, &mut rng, Some(&mlp))
            };
            g.apply_action(x);
            steps += 1;
            if x == ACTION_END_TURN {
                turns += 1;
            }
        }

        if g.victory || g.defeat || g.player.current_hp <= 0 {
            let (tv, _) = terminal_value(&g, root_game, turns);
            let mut obs = [0.0f32; OBS_DIM];
            g.encode_state(&mut obs);
            out.push(LeafResult {
                action: a,
                terminal: Some(tv),
                obs: obs.to_vec(),
            });
        } else {
            let mut obs = [0.0f32; OBS_DIM];
            g.encode_state(&mut obs);
            out.push(LeafResult {
                action: a,
                terminal: None,
                obs: obs.to_vec(),
            });
        }
        if early_stop && out.len() == wave1 && wave1 < n_sims {
            let all_terminal = out.iter().all(|l| l.terminal.is_some());
            if all_terminal {
                let wins = out.iter().filter(|l| l.terminal.unwrap() > 0.0).count();
                if wins == 0 || wins == out.len() {
                    // Uniform decisive outcome: remaining sims add only
                    // residual-HP variance. Stop here.
                    break;
                }
            }
        }
    }
    out
}

#[cfg(test)]
pub(crate) static TEST_ROOT_MODE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod root_pick {
    //! The two root-action rules. `visits` is the historical behaviour and must
    //! stay byte-identical; `qband` is the spire-mentor rule being A/B'd.
    use super::*;

    fn arrays(rows: &[(usize, u32, f32)]) -> (Vec<u32>, Vec<f32>) {
        let mut v = vec![0u32; ACTION_SPACE_SIZE];
        let mut q = vec![0.0f32; ACTION_SPACE_SIZE];
        for &(a, n, val) in rows {
            v[a] = n;
            q[a] = val;
        }
        (v, q)
    }

    #[test]
    fn visits_rule_takes_the_most_visited_even_when_its_value_is_worst() {
        let acts = vec![3usize, 7, 11];
        let (v, q) = arrays(&[(3, 10, 3.0), (7, 30, 0.5), (11, 20, 2.9)]);
        let (a, val) = pick_root_action(&acts, &v, &q, "visits", 0.05);
        assert_eq!(a, 7);
        assert_eq!(val, 0.5);
    }

    #[test]
    fn qband_prefers_a_value_outside_the_band() {
        let acts = vec![3usize, 7, 11];
        let (v, q) = arrays(&[(3, 10, 3.0), (7, 30, 0.5), (11, 20, 2.9)]);
        let (a, _) = pick_root_action(&acts, &v, &q, "qband", 0.05);
        assert_eq!(a, 3, "2.9 is below 3.0-0.05, so only action 3 is in the band");
    }

    #[test]
    fn qband_breaks_a_flat_region_by_visits_not_by_noise() {
        // q 2.02 vs 2.00 is inside the band; the better-visited action must win
        // even though it has the lower Q. This is the difference from plain argmax Q.
        let acts = vec![3usize, 7, 11];
        let (v, q) = arrays(&[(3, 30, 2.00), (7, 3, 2.02), (11, 1, 1.50)]);
        let (a, val) = pick_root_action(&acts, &v, &q, "qband", 0.05);
        assert_eq!(a, 3);
        assert_eq!(val, 2.00);
    }

    #[test]
    fn qband_with_zero_eps_is_plain_argmax_value() {
        let acts = vec![3usize, 7, 11];
        let (v, q) = arrays(&[(3, 30, 2.00), (7, 3, 2.02), (11, 1, 1.50)]);
        let (a, _) = pick_root_action(&acts, &v, &q, "qband", 0.0);
        assert_eq!(a, 7);
    }

    #[test]
    fn equal_visits_prefer_the_higher_value() {
        let acts = vec![3usize, 7];
        let (v, q) = arrays(&[(3, 5, 1.0), (7, 5, 2.0)]);
        let (a, _) = pick_root_action(&acts, &v, &q, "visits", 0.05);
        assert_eq!(a, 7);
    }

    #[test]
    fn unknown_rule_falls_back_to_visits() {
        let acts = vec![3usize, 7, 11];
        let (v, q) = arrays(&[(3, 10, 3.0), (7, 30, 0.5), (11, 20, 2.9)]);
        assert_eq!(pick_root_action(&acts, &v, &q, "whatever", 0.05).0, 7);
    }

    #[test]
    fn env_defaults_are_the_historical_ones() {
        // Tests run in one process, so only assert the fallback contract, not the
        // ability to set the variable (other tests may set it).
        let rule = pick_rule_from_env();
        assert!(rule == "visits" || rule == "qband", "unexpected rule {rule}");
        let eps = tie_eps_from_env();
        assert!(eps.is_finite() && eps >= 0.0);
    }

    // --- learned playout (teardown section 5, P0-3) -------------------------

    #[test]
    fn playout_weight_parsing_is_strict_about_the_count() {
        assert!(parse_playout_weights("1,2,3,4,5,6,7,8,9,10,11").is_some());
        assert!(parse_playout_weights(" 1, 2 ,3,4,5,6,7,8,9,10,11 ").is_some());
        assert!(parse_playout_weights("1,2,3").is_none());
        assert!(parse_playout_weights("1,2,3,4,5,6,7,8,9,10,11,12").is_none());
        assert!(parse_playout_weights("").is_none());
        assert!(parse_playout_weights("1,2,3,4,5,6,7,8,9,10,oops").is_none());
        let w = parse_playout_weights("0,-1,2,3,4,5,6,7,8,9,10").unwrap();
        assert_eq!(w[1], -1.0);
        assert_eq!(w[10], 10.0);
    }

    #[test]
    fn the_default_weights_are_a_valid_vector() {
        let w = default_playout_weights();
        assert_eq!(w.len(), PLAYOUT_K);
        assert!(w.iter().all(|x| x.is_finite()));
        assert!(w[0] > w[1] && w[1] > w[4]);
    }

    #[test]
    fn weighted_pick_only_returns_legal_actions() {
        let w = default_playout_weights();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut seen = 0usize;
        for (deck_names, monsters) in greedy_baseline::test_decks() {
            for seed in 0..4u64 {
                let g = greedy_baseline::build(&deck_names, &monsters, seed * 977 + 13);
                if g.is_terminal() {
                    continue;
                }
                let valid = g.valid_actions();
                if valid.is_empty() {
                    continue;
                }
                let a = weighted_pick(&g, &valid, &mut rng, &w);
                assert!(
                    a == ACTION_END_TURN || valid.contains(&a),
                    "weighted_pick returned an action outside the legal set"
                );
                seen += 1;
            }
        }
        assert!(seen > 0, "no playable test state");
    }

    #[test]
    fn weighted_pick_is_deterministic_for_a_seed() {
        let w = default_playout_weights();
        let g = greedy_baseline::build(&greedy_baseline::test_decks()[0].0, &greedy_baseline::test_decks()[0].1, 13);
        let valid = g.valid_actions();
        let mut a = Xoshiro256PlusPlus::seed_from_u64(3);
        let p1 = weighted_pick(&g, &valid, &mut a, &w);
        let mut b = Xoshiro256PlusPlus::seed_from_u64(3);
        let p2 = weighted_pick(&g, &valid, &mut b, &w);
        assert_eq!(p1, p2, "same seed, different pick");
    }

    #[test]
    fn learning_moves_the_weights_and_reports_finite_numbers() {
        let mut states: Vec<Game> = Vec::new();
        for (deck_names, monsters) in greedy_baseline::test_decks().into_iter().take(2) {
            let g = greedy_baseline::build(&deck_names, &monsters, 13);
            if !g.is_terminal() {
                states.push(g);
            }
        }
        assert!(!states.is_empty(), "no test state to learn from");
        let before = default_playout_weights();
        let rep = learn_playout_weights(&states, 2, 2, 0.05, 1.0, 5);
        assert_eq!(rep.history.len(), 2);
        assert!(rep.rollouts == states.len() * 4);
        assert!(rep.weights.iter().all(|x| x.is_finite()));
        let moved = rep
            .weights
            .iter()
            .zip(before.iter())
            .any(|(a, b)| (a - b).abs() > 1e-9);
        assert!(moved, "one gradient step changed nothing");
        for (mean_v, win_rate) in rep.history.iter() {
            assert!(mean_v.is_finite());
            assert!(*win_rate >= 0.0 && *win_rate <= 1.0);
        }
    }

    #[test]
    fn no_weights_means_neural_playout_runs_valid_action() {
        let _mode_guard = super::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let g = greedy_baseline::build(&greedy_baseline::test_decks()[0].0, &greedy_baseline::test_decks()[0].1, 13);
        let valid = g.valid_actions();
        if playout_weights_env().is_none() {
            let mut a = Xoshiro256PlusPlus::seed_from_u64(11);
            let mut b = Xoshiro256PlusPlus::seed_from_u64(11);
            assert_eq!(
                greedy_or_weighted(&g, &valid, &mut a),
                crate::playout_policy::pick_action(&g, &valid, &mut b)
            );
        }
    }

    #[test]
    fn puct_tree_handles_multi_step_turn_and_valid_dist() {
        let _mode_guard = super::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::card::{Card, CardId};
        let deck = vec![
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 77, vec![]);
        let mcts = RustMCTS::new(96);
        let (act, dist, q, _) = mcts.search_with_outcome(&g, 42, None);
        assert!(g.valid_actions().contains(&act));
        assert!((dist.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(q.is_finite());
    }

    #[test]
    fn reseed_hidden_rng_default_on_shuffles_draw_pile_unless_frozen_eye() {
        use crate::card::{Card, CardId};
        assert!(
            hidden_info_reseed_enabled(),
            "Honest information-set determinization must be enabled by default"
        );
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Inflame, false),
            Card::new(CardId::DemonForm, false),
            Card::new(CardId::Offering, false),
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::BattleTrance, false),
        ];
        let base = Game::new(deck.clone(), vec!["Cultist".to_string()], 1.0, 42, vec![]);
        let orig_order: Vec<CardId> = base.player.draw_pile.iter().map(|c| c.id).collect();
        let mut g1 = base.clone();
        reseed_hidden_rng(&mut g1, 12345);
        let shuf1: Vec<CardId> = g1.player.draw_pile.iter().map(|c| c.id).collect();
        let mut g2 = base.clone();
        reseed_hidden_rng(&mut g2, 99999);
        let shuf2: Vec<CardId> = g2.player.draw_pile.iter().map(|c| c.id).collect();
        assert_ne!(shuf1, shuf2, "reseed_hidden_rng must hide/shuffle unknown draw_pile order across seeds");
        assert_eq!(shuf1.len(), orig_order.len());

        let with_eye = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["FrozenEye".to_string()]);
        let eye_orig: Vec<CardId> = with_eye.player.draw_pile.iter().map(|c| c.id).collect();
        let mut eye_sim = with_eye.clone();
        reseed_hidden_rng(&mut eye_sim, 12345);
        let eye_after: Vec<CardId> = eye_sim.player.draw_pile.iter().map(|c| c.id).collect();
        assert_eq!(eye_after, eye_orig, "FrozenEye makes draw_pile order public");
    }

    #[test]
    fn awakened_one_terminal_value_treats_phase1_and_half_dead_monotonically() {
        use crate::card::{Card, CardId};
        let deck = vec![Card::new(CardId::Strike_R, false); 6];
        let mut root = Game::new(deck, vec!["AwakenedOne".to_string()], 1.0, 9, vec![]);
        root.is_hard_or_boss = true;
        root.floors_to_boss = 0.0;
        root.monsters[0].current_hp = 300;
        root.monsters[0].max_hp = 300;
        root.monsters[0].phase2 = false;

        let mut mid_p1 = root.clone();
        mid_p1.defeat = true;
        mid_p1.player.current_hp = 0;
        mid_p1.monsters[0].current_hp = 150;

        let mut half_dead = root.clone();
        half_dead.defeat = true;
        half_dead.player.current_hp = 0;
        half_dead.monsters[0].current_hp = 0;
        half_dead.monsters[0].alive = false;
        half_dead.monsters[0].half_dead = true;

        let mut mid_p2 = root.clone();
        mid_p2.defeat = true;
        mid_p2.player.current_hp = 0;
        mid_p2.monsters[0].phase2 = true;
        mid_p2.monsters[0].alive = true;
        mid_p2.monsters[0].current_hp = 150;

        let (v_p1, _) = terminal_value(&mid_p1, &root, 6);
        let (v_half, _) = terminal_value(&half_dead, &root, 8);
        let (v_p2, _) = terminal_value(&mid_p2, &root, 10);
        assert!(v_half > v_p1, "Killing AwakenedOne Phase 1 must rank higher than mid-Phase 1 ({v_half} > {v_p1})");
        assert!(v_p2 > v_half, "Damaging AwakenedOne Phase 2 must rank higher than half_dead ({v_p2} > {v_half})");
    }

    #[test]
    fn gumbel_root_search_returns_valid_improved_policy_and_overturns_bad_prior() {
        let _mode_guard = super::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::card::{Card, CardId};
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::PommelStrike, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 55, vec![]);
        g.player.energy = 3;
        g.player.hand = vec![
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
        ]
        .into();
        // Commutative deduplication must collapse two identical Defend_R into one
        let raw_v = g.valid_actions();
        let canon = canonicalize_internal_actions(&g, &raw_v);
        assert!(canon.len() < raw_v.len(), "identical Defend_R must deduplicate in internal tree");

        let prev_mode = get_search_root_mode();
        let prev_tau = get_search_prior_tau();
        set_search_root_mode("gumbel").unwrap();
        set_search_prior_tau(1.6).unwrap();

        // Feed a terrible prior putting 0.95 mass on End Turn while JawWorm attacks for heavy damage
        g.monsters[0].intent = crate::monster::Intent::Attack;
        g.monsters[0].intent_damage = 14;
        g.monsters[0].intent_hits = 1;
        g.player.current_hp = 12;
        let mut bad_prior = [0.005f32; ACTION_SPACE_SIZE];
        bad_prior[ACTION_END_TURN] = 0.95;

        let mcts = RustMCTS::new(48);
        let (act, dist, q, _) = mcts.search_with_outcome(&g, 101, Some(&bad_prior));
        assert!(raw_v.contains(&act));
        assert_ne!(act, ACTION_END_TURN, "Gumbel Sequential Halving + tau=1.6 must overturn suicidal EndTurn prior");
        assert!((dist.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert!(q.is_finite());

        set_search_root_mode(if prev_mode == RootSearchMode::Gumbel { "gumbel" } else { "puct" }).unwrap();
        set_search_prior_tau(prev_tau).unwrap();
    }
}

#[cfg(test)]
mod runic_dome_tests {
    use super::*;
    use crate::card::{Card, CardId};
    use crate::game::OBS_DIM;
    use crate::monster::Intent;

    #[test]
    fn runic_dome_hides_intents_across_threat_solver_playout_and_preview() {
        let _mode_guard = super::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let deck = vec![
            Card::new(CardId::SpotWeakness, false),
            Card::new(CardId::HeavyBlade, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
        ];

        // 1. TurnLethalSolver: SpotWeakness (+3 Str -> HeavyBlade = 23 dmg) kills 20 HP enemy
        //    ONLY when intent is observable. Under RunicDome it must NOT exploit hidden Attack intent.
        let mut g_no_dome = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 99, vec![]);
        g_no_dome.player.energy = 3;
        g_no_dome.player.hand = vec![
            Card::new(CardId::SpotWeakness, false),
            Card::new(CardId::HeavyBlade, false),
        ].into();
        g_no_dome.monsters[0].current_hp = 20;
        g_no_dome.monsters[0].intent = Intent::Attack;
        g_no_dome.monsters[0].intent_damage = 11;
        g_no_dome.monsters[0].intent_hits = 1;
        assert!(
            TurnLethalSolver::solve(&g_no_dome).is_some(),
            "without RunicDome, SpotWeakness+HeavyBlade lethal must be proven"
        );

        let mut g_dome_lethal = g_no_dome.clone();
        g_dome_lethal.player.relics = vec!["RunicDome".to_string()].into();
        assert!(g_dome_lethal.hides_enemy_intents());
        assert!(
            TurnLethalSolver::solve(&g_dome_lethal).is_none(),
            "with RunicDome, TurnLethalSolver must NOT peek at enemy Attack intent for SpotWeakness lethal"
        );

        // 2. Identical observable state differing ONLY in hidden ground-truth intent (32 Attack vs Buff)
        let mut g_atk = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 123, vec!["RunicDome".to_string()]);
        g_atk.player.energy = 3;
        g_atk.player.hand = vec![
            Card::new(CardId::SpotWeakness, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
        ].into();
        g_atk.monsters[0].current_hp = 60;
        g_atk.monsters[0].turn = 2;
        let mut init_rng = Xoshiro256PlusPlus::seed_from_u64(555);
        g_atk.monsters[0].roll_intent(g_atk.player.current_hp, &mut init_rng);

        let mut g_buf = g_atk.clone();
        g_atk.monsters[0].intent = Intent::Attack;
        g_atk.monsters[0].intent_damage = 32;
        g_atk.monsters[0].intent_hits = 1;
        g_atk.monsters[0].move_idx = 1;

        g_buf.monsters[0].intent = Intent::Buff;
        g_buf.monsters[0].intent_damage = 0;
        g_buf.monsters[0].intent_hits = 0;
        g_buf.monsters[0].move_idx = 2;

        // Threat helpers + TurnSequencePlanner threat must agree and ignore 32 vs 0
        assert_eq!(
            compute_observable_incoming_threat(&g_atk),
            compute_observable_incoming_threat(&g_buf)
        );
        assert!(compute_observable_incoming_threat(&g_atk) > 0);
        assert_eq!(
            crate::turn_planner::TurnSequencePlanner::compute_incoming_threat(&g_atk),
            crate::turn_planner::TurnSequencePlanner::compute_incoming_threat(&g_buf)
        );

        // Greedy / Weighted playout must make identical decisions
        let valid = g_atk.valid_actions();
        let w = default_playout_weights();
        let mut r1 = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut r2 = Xoshiro256PlusPlus::seed_from_u64(7);
        assert_eq!(greedy_pick(&g_atk, &valid, &mut r1), greedy_pick(&g_buf, &valid, &mut r2));
        let mut r3 = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut r4 = Xoshiro256PlusPlus::seed_from_u64(11);
        assert_eq!(weighted_pick(&g_atk, &valid, &mut r3, &w), weighted_pick(&g_buf, &valid, &mut r4, &w));

        // preview_action must hide threat_prevented and give identical outputs
        let defend_act = 1 * 4; // Defend_R in hand slot 1
        let (sim_a, rew_a, done_a, win_a) = g_atk.preview_action(defend_act, 0.02);
        let (sim_b, rew_b, done_b, win_b) = g_buf.preview_action(defend_act, 0.02);
        let mut obs_a = [0.0f32; OBS_DIM];
        let mut obs_b = [0.0f32; OBS_DIM];
        sim_a.encode_state(&mut obs_a);
        sim_b.encode_state(&mut obs_b);
        assert_eq!(obs_a, obs_b);
        assert_eq!(sim_a.monsters[0].intent, sim_b.monsters[0].intent);
        assert_eq!(rew_a, rew_b);
        assert_eq!(done_a, done_b);
        assert_eq!(win_a, win_b);

        // Full MCTS must produce bit-identical decision & policy distribution
        let mcts = RustMCTS::new(32);
        let (act_a, dist_a, q_a, surv_a) = mcts.search_with_outcome(&g_atk, 303, None);
        let (act_b, dist_b, q_b, surv_b) = mcts.search_with_outcome(&g_buf, 303, None);
        assert_eq!(act_a, act_b);
        assert_eq!(dist_a, dist_b);
        assert_eq!(q_a, q_b);
        assert_eq!(surv_a, surv_b);
    }

    #[test]
    fn runic_dome_reseed_resamples_random_intents_and_preserves_midturn_locks() {
        // 1. JawWorm turn 2 rolls multiple distinct moves when reseeded across seeds
        let deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut g = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 17, vec!["RunicDome".to_string()]);
        g.monsters[0].turn = 2;
        let mut init_rng = Xoshiro256PlusPlus::seed_from_u64(1);
        g.monsters[0].roll_intent(80, &mut init_rng);

        let mut seen = std::collections::HashSet::new();
        for s in 1..40u64 {
            let mut copy = g.clone();
            reseed_hidden_rng(&mut copy, s * 7919);
            seen.insert((copy.monsters[0].move_idx, copy.monsters[0].intent_damage));
        }
        assert!(
            seen.len() >= 2,
            "reseed_hidden_rng must resample JawWorm turn-2 hidden intents across determinization seeds, saw only {:?}",
            seen
        );

        // 2. Observable mid-turn Byrd stun must remain locked across reseed_hidden_rng
        let mut g_byrd = Game::new(deck, vec!["Byrd".to_string()], 1.0, 29, vec!["RunicDome".to_string()]);
        g_byrd.player.energy = 3;
        g_byrd.player.hand = vec![Card::new(CardId::Pummel, false)].into(); // 4 hits -> breaks 3 Flight -> Stun
        let pummel_act = 0; // hand slot 0 targeting monster 0
        g_byrd.apply_action(pummel_act);
        assert_eq!(g_byrd.monsters[0].intent, Intent::Stun, "Pummel must knock Byrd down to Stun");
        assert!(g_byrd.monsters[0].intent_locked_midturn, "Byrd Stun must lock mid-turn intent");

        for s in 1..10u64 {
            let mut copy = g_byrd.clone();
            reseed_hidden_rng(&mut copy, s * 101);
            assert_eq!(copy.monsters[0].intent, Intent::Stun, "reseed must preserve public mid-turn Stun");
            assert!(copy.monsters[0].intent_locked_midturn);
        }
    }

    #[test]
    fn leaf_value_truncated_rollout_blend_and_low_budget_lethal_solver() {
        let _mode_guard = super::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Game::new(
            vec![Card::new(CardId::Defend_R, false); 5],
            vec!["GiantHead".to_string()],
            1.0,
            77,
            vec![],
        );
        g.is_hard_or_boss = true;
        g.monsters[0].max_hp = 500;
        g.monsters[0].current_hp = 500;
        let base_w = crate::playout_policy::get_active_mlp_weights();
        let leaf_w = vec![0.0f32; crate::playout_policy::LEAF_VALUE_W_COUNT]; // outputs exact 0.25
        let mlp = crate::playout_policy::PlayoutMlp::from_flat_all(&base_w, None, Some(&leaf_w)).unwrap();

        let prev_blend = get_leaf_value_blend();
        let prev_turns = get_leaf_truncate_turns();
        set_leaf_truncate_turns(2).unwrap();
        set_leaf_value_blend(1.0).unwrap();
        let mut s1 = g.clone();
        let mut rng1 = Xoshiro256PlusPlus::seed_from_u64(99);
        let (v_blend, end_blend) = rollout_trace_with_mlp(&mut s1, &mut rng1, &g, &mlp);
        assert_eq!(end_blend, RolloutEnd::Horizon);
        assert!((v_blend - 0.25).abs() < 1e-5, "blend=1.0 non-terminal truncated rollout must return LeafValueNnue output 0.25, got {v_blend}");

        set_leaf_value_blend(0.0).unwrap();
        let mut s0 = g.clone();
        let mut rng0 = Xoshiro256PlusPlus::seed_from_u64(99);
        let (_v_full, _end_full) = rollout_trace_with_mlp(&mut s0, &mut rng0, &g, &mlp);
        // Restore defaults cleanly for parallel tests in same process.
        let _ = set_leaf_truncate_turns(prev_turns);
        let _ = set_leaf_value_blend(prev_blend);

        // Ensure low-sim MCTS skips plan_pareto yet retains TurnLethalSolver for exact 1-turn lethal.
        let mut g_lethal = Game::new(
            vec![Card::new(CardId::Strike_R, false)],
            vec!["JawWorm".to_string()],
            1.0,
            11,
            vec![],
        );
        g_lethal.is_hard_or_boss = false;
        g_lethal.player.energy = 1;
        g_lethal.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        g_lethal.monsters[0].current_hp = 5;
        let mcts = RustMCTS::new(16);
        let (act, _dist, q, survived) = mcts.search_with_outcome(&g_lethal, 5, None);
        assert_eq!(act, 0);
        assert!(survived && q >= 1.4);
    }

    #[test]
    fn crn_gumbel_canonicalize_hand_and_kl_pick() {
        let _mode_guard = super::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = Game::new(
            vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Strike_R, false), Card::new(CardId::Defend_R, false)],
            vec!["JawWorm".to_string()],
            1.0,
            42,
            vec![],
        );
        g.player.energy = 3;
        g.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ].into();
        let valid = g.valid_actions();
        let mut priors = [0.0f32; ACTION_SPACE_SIZE];
        priors[0] = 0.25; // first Strike targeting m0
        priors[4] = 0.35; // second identical Strike targeting m0
        priors[42] = 0.30; // Defend
        priors[ACTION_END_TURN] = 0.10;
        let (dedup_acts, dedup_priors) = canonicalize_root_hand_priors(&g, &valid, &priors);
        assert!(!dedup_acts.contains(&4), "duplicate Strike slot should collapse");
        assert!(dedup_acts.contains(&0));
        assert!((dedup_priors[0] - 0.60).abs() < 1e-5, "prior mass must sum to 0.60, got {}", dedup_priors[0]);
        let kept_sum: f32 = dedup_acts.iter().map(|&a| dedup_priors[a]).sum();
        assert!((kept_sum - 1.0).abs() < 1e-5);

        // KL pick overrides tiny noisy Q gap when prior strongly prefers action 0,
        // yet allows a large decisive Q gap to overcome the prior.
        let mut visits = [0u32; ACTION_SPACE_SIZE];
        visits[0] = 16;
        visits[42] = 16;
        let mut q_small_gap = [0.0f32; ACTION_SPACE_SIZE];
        q_small_gap[0] = 0.50;
        q_small_gap[42] = 0.54;
        let mut p_kl = [0.0f32; ACTION_SPACE_SIZE];
        p_kl[0] = 0.80;
        p_kl[42] = 0.05;
        let (pick_small, _) = pick_root_action_with_priors(&[0, 42], &visits, &q_small_gap, &p_kl, "kl", 0.05, 0.06);
        assert_eq!(pick_small, 0, "KL regularization should protect high-prior arm from 0.04 rollout noise");
        let mut q_large_gap = [0.0f32; ACTION_SPACE_SIZE];
        q_large_gap[0] = 0.20;
        q_large_gap[42] = 0.90;
        let (pick_large, _) = pick_root_action_with_priors(&[0, 42], &visits, &q_large_gap, &p_kl, "kl", 0.05, 0.06);
        assert_eq!(pick_large, 42, "Large Q gain must overcome KL penalty");

        // CRN Gumbel search is deterministic on identical seed and returns normalized valid distribution
        // without mutating process-global root mode (which would race parallel Rust tests).
        let gmcts = RustMCTS::new(32);
        let (a1, d1, q1, _) = gmcts.search_with_mode(&g, 12345, Some(&priors), RootSearchMode::Gumbel);
        let (a2, d2, q2, _) = gmcts.search_with_mode(&g, 12345, Some(&priors), RootSearchMode::Gumbel);
        assert_eq!(a1, a2);
        assert!((q1 - q2).abs() < 1e-6);
        let dsum: f32 = d1.iter().sum();
        assert!((dsum - 1.0).abs() < 1e-4);
        assert_eq!(d1[a1], d2[a2]);
    }
}
