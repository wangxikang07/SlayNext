use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rand_xoshiro::rand_core::SeedableRng;

use crate::full_run::{FullRunEngine, RunPhase};
use crate::game::ACTION_SPACE_SIZE;
use crate::preview::{
    encode_unified_macro_opt_priv, DEC_BOSS_RELIC, DEC_CARD_REWARD, DEC_DECK_REMOVE, DEC_SHOP,
    UNIFIED_PRIV_DIM, UNIFIED_WIRE_BYTES,
};
use crate::py_binding::WorkPool;

use super::env::{validate_dst_soa_ptrs, RustVecUnifiedEnv};
use super::slot::VecSlot;
use super::{SyncConstPtr, SyncMutPtr};

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn derive_crn_seed(vine_seed: u64, k_idx: usize) -> u64 {
    if k_idx == 0 {
        vine_seed
    } else {
        splitmix64(vine_seed ^ (k_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    }
}

#[inline]
fn maybe_reseed_map_floor(slot: &mut VecSlot, vine_seed: u64, last_key: &mut (i32, i32)) {
    if let Some(ref mut e) = slot.engine {
        if e.phase == RunPhase::Map {
            let k = (e.act as i32, e.current_floor as i32);
            if k != *last_key {
                *last_key = k;
                let s = splitmix64(
                    vine_seed ^ ((k.0 as u64) << 32) ^ (k.1 as u64).wrapping_mul(0x517C_C1B7_2722_0A95),
                );
                e.seed = s;
                e.rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(s);
            }
        }
    }
}

#[inline]
fn is_crn_multi_eligible(dec_type: i64, n_cands: usize) -> bool {
    matches!(
        dec_type,
        DEC_SHOP | DEC_BOSS_RELIC | DEC_DECK_REMOVE | DEC_CARD_REWARD
    ) && n_cands <= 12
}

struct MacroVineBranch {
    group_id: usize,
    cand_idx: usize,
    slot: VecSlot,
    vine_seed: u64,
    last_reseed_key: (i32, i32),
    start_act: i32,
    start_floor: i32,
    prev_act: i32,
    prev_floor: i32,
    prev_keys: (bool, bool, bool),
    horizon_floors: i32,
    require_elite_or_boss: bool,
    to_boss: bool,
    saw_elite_or_boss: bool,
    cum_reward: f32,
    cum_true_reward: f32,
    done: bool,
    reached_terminal: bool,
    won: bool,
    steps: usize,
}

#[derive(Clone, Copy)]
struct VineRewardParams {
    floor_bonus: f32,
    act_clear_bonus: f32,
    win_reward: f32,
    decoupled: bool,
    act3_clear_bonus: f32,
    act4_elite_bonus: f32,
    heart_win_bonus: f32,
    key_shaping_bonus: f32,
}

#[inline]
fn compute_vine_step_reward(
    p: VineRewardParams,
    prev_act: i32,
    prev_floor: i32,
    new_act: i32,
    new_floor: i32,
    run_won: bool,
    battle_over: bool,
    battle_won: bool,
    prev_keys: (bool, bool, bool),
    new_keys: (bool, bool, bool),
) -> f32 {
    let mut rew = (new_floor - prev_floor).max(0) as f32 * p.floor_bonus;
    if !p.decoupled {
        if new_act > prev_act {
            rew += p.act_clear_bonus;
        }
        if run_won {
            rew += p.win_reward;
        }
        return rew;
    }
    if new_act > prev_act {
        if prev_act < 3 {
            rew += p.act_clear_bonus;
        } else if prev_act == 3 && new_act >= 4 {
            rew += p.act3_clear_bonus;
        }
    } else if run_won && new_act <= 3 {
        rew += p.act3_clear_bonus;
    }
    if battle_over && battle_won && new_act >= 4 && new_floor == 54 && !run_won {
        rew += p.act4_elite_bonus;
    }
    if run_won && new_act >= 4 {
        rew += p.heart_win_bonus;
    }
    if p.key_shaping_bonus > 0.0 {
        let gained = (new_keys.0 && !prev_keys.0) as i32
            + (new_keys.1 && !prev_keys.1) as i32
            + (new_keys.2 && !prev_keys.2) as i32;
        if gained > 0 {
            rew += (gained as f32) * p.key_shaping_bonus;
        }
    }
    rew
}

#[inline]
fn true_reward_params(p: VineRewardParams) -> VineRewardParams {
    VineRewardParams {
        floor_bonus: 0.0,
        act_clear_bonus: 0.0,
        key_shaping_bonus: 0.0,
        ..p
    }
}

struct SlotVinePlan {
    dec_type: i64,
    macro_map: Vec<usize>,
    cands: Vec<usize>,
}

struct SpawnBranchJob {
    slot_pos: usize,
    gid: usize,
    seed_k: u64,
    cand_idx: usize,
}

fn spawn_single_branch(
    eng: &FullRunEngine,
    dec_type: i64,
    macro_map: &[usize],
    seed_k: u64,
    cand_idx: usize,
    gid: usize,
    horizon_floors: i32,
    require_elite_or_boss: bool,
    to_boss: bool,
    rew_params: VineRewardParams,
    per_floor_crn: bool,
) -> MacroVineBranch {
    let pre_act = eng.act as i32;
    let pre_floor = eng.current_floor as i32;
    let pre_keys = eng.has_keys();
    let pre_is_boss_relic = matches!(eng.phase, RunPhase::BossRelic);

    let mut eng_clone = eng.clone();
    // Fresh CRN seed shared across all candidates of this group replicate,
    // updating BOTH `seed` (for future battles) and `rng` (for map/events)
    // so vine rollouts never leak the main slot's future RNG.
    eng_clone.seed = seed_k;
    eng_clone.rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed_k);
    let mut br_slot = VecSlot::new_vine_branch(eng_clone, dec_type, macro_map.to_vec());
    let r0 = br_slot.step_one(cand_idx);
    let keys0 = br_slot.engine.as_ref().map_or(pre_keys, |e| e.has_keys());
    let rew0 = compute_vine_step_reward(
        rew_params,
        pre_act,
        pre_floor,
        r0.new_act,
        r0.new_floor,
        r0.run_won,
        r0.battle_over,
        r0.battle_won,
        pre_keys,
        keys0,
    );
    let true_rew0 = compute_vine_step_reward(
        true_reward_params(rew_params),
        pre_act,
        pre_floor,
        r0.new_act,
        r0.new_floor,
        r0.run_won,
        r0.battle_over,
        r0.battle_won,
        pre_keys,
        keys0,
    );
    let mut saw_eb = false;
    if let Some(ref e_after) = br_slot.engine {
        if let Some(ref b_after) = e_after.active_battle {
            if b_after.monsters.iter().any(|m| m.is_elite || m.is_boss) {
                saw_eb = true;
            }
        }
    }
    // Normalize start_act for BossRelic choices (Astrolabe/EmptyCage enter DeckSelect
    // before enter_next_act(), whereas other relics advance act immediately).
    let branch_start_act = if pre_is_boss_relic {
        (pre_act + 1).max(r0.new_act)
    } else {
        r0.new_act
    };
    if !pre_is_boss_relic && r0.new_act > pre_act {
        saw_eb = true;
    }
    let mut reseed_k = (pre_act, pre_floor);
    if per_floor_crn {
        maybe_reseed_map_floor(&mut br_slot, seed_k, &mut reseed_k);
    }
    MacroVineBranch {
        group_id: gid,
        cand_idx,
        slot: br_slot,
        vine_seed: seed_k,
        last_reseed_key: reseed_k,
        start_act: branch_start_act,
        start_floor: r0.new_floor,
        prev_act: r0.new_act,
        prev_floor: r0.new_floor,
        prev_keys: keys0,
        horizon_floors,
        require_elite_or_boss,
        to_boss,
        saw_elite_or_boss: saw_eb,
        cum_reward: rew0,
        cum_true_reward: true_rew0,
        done: r0.run_over,
        reached_terminal: r0.run_over,
        won: r0.run_won,
        steps: 0,
    }
}

enum VineSpawnError {
    Index(String),
    Value(String),
}

impl From<VineSpawnError> for PyErr {
    fn from(err: VineSpawnError) -> Self {
        match err {
            VineSpawnError::Index(msg) => pyo3::exceptions::PyIndexError::new_err(msg),
            VineSpawnError::Value(msg) => pyo3::exceptions::PyValueError::new_err(msg),
        }
    }
}

/// Phase 4: Same-seed Common Random Numbers (CRN) parallel macro counterfactual rollout batch.
///
/// Spawns M legal macro candidates from immutable `&RustVecUnifiedEnv` snapshots under one
/// shared freshly-derived RNG seed per group (or `K` CRN replicates for high-leverage macro
/// decisions), rolls all branches forward in parallel across `WorkPool` with intra-battle
/// `auto_end_turn=true`, and exposes surviving horizon frames for privileged critic (`v_priv`)
/// bootstrapping.
#[pyclass]
pub struct RustMacroVineBatch {
    branches: Vec<MacroVineBranch>,
    num_groups: usize,
    rew_params: VineRewardParams,
    max_steps: usize,
    per_floor_crn: bool,
}

#[pymethods]
impl RustMacroVineBatch {
    #[new]
    #[pyo3(signature = (
        floor_bonus=0.005,
        act_clear_bonus=0.25,
        win_reward=1.0,
        max_steps=160,
        reward_mode="legacy",
        act3_clear_bonus=1.0,
        act4_elite_bonus=0.3,
        heart_win_bonus=1.5,
        key_shaping_bonus=0.0,
        per_floor_crn=false,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        floor_bonus: f32,
        act_clear_bonus: f32,
        win_reward: f32,
        max_steps: usize,
        reward_mode: &str,
        act3_clear_bonus: f32,
        act4_elite_bonus: f32,
        heart_win_bonus: f32,
        key_shaping_bonus: f32,
        per_floor_crn: bool,
    ) -> Self {
        Self {
            branches: Vec::new(),
            num_groups: 0,
            rew_params: VineRewardParams {
                floor_bonus,
                act_clear_bonus,
                win_reward,
                decoupled: reward_mode == "act4_decoupled",
                act3_clear_bonus,
                act4_elite_bonus,
                heart_win_bonus,
                key_shaping_bonus,
            },
            max_steps: max_steps.max(8),
            per_floor_crn,
        }
    }

    pub fn __len__(&self) -> usize {
        self.num_groups
    }

    pub fn num_branches(&self) -> usize {
        self.branches.len()
    }

    pub fn clear(&mut self) {
        self.branches.clear();
        self.num_groups = 0;
    }

    #[pyo3(signature = (vec, slots, vine_seeds, horizon_floors=6, require_elite_or_boss=false, to_boss=false, crn_k=1, max_total_branches=384))]
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_from_vec(
        &mut self,
        py: Python<'_>,
        vec: &RustVecUnifiedEnv,
        slots: Vec<usize>,
        vine_seeds: Vec<u64>,
        horizon_floors: i32,
        require_elite_or_boss: bool,
        to_boss: bool,
        crn_k: usize,
        max_total_branches: usize,
    ) -> PyResult<Vec<Vec<usize>>> {
        py.allow_threads(|| {
            self.spawn_from_vec_core(
                vec,
                slots,
                vine_seeds,
                horizon_floors,
                require_elite_or_boss,
                to_boss,
                crn_k,
                max_total_branches,
            )
        })
        .map_err(Into::into)
    }

    pub fn active_count(&self) -> usize {
        self.branches.iter().filter(|b| !b.done).count()
    }

    pub fn encode_active<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (Bound<'py, PyBytes>, Vec<f32>, Vec<usize>) {
        let active: Vec<usize> = self
            .branches
            .iter()
            .enumerate()
            .filter_map(|(i, b)| if !b.done { Some(i) } else { None })
            .collect();
        let m = active.len();
        if m == 0 {
            return (PyBytes::new(py, &[]), Vec::new(), Vec::new());
        }
        let mut wire_buf = vec![0u8; m * UNIFIED_WIRE_BYTES];
        let mut priv_buf = vec![0.0f32; m * UNIFIED_PRIV_DIM];
        let br_ptr = SyncMutPtr(self.branches.as_mut_ptr());
        let act_ptr = SyncConstPtr(active.as_ptr());
        let wires_ptr = SyncMutPtr(wire_buf.as_mut_ptr());
        let privs_ptr = SyncMutPtr(priv_buf.as_mut_ptr());
        py.allow_threads(|| {
            WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                let bp = br_ptr;
                let ap = act_ptr;
                let wp = wires_ptr;
                let pp = privs_ptr;
                for pos in start..end {
                    let b_idx = *ap.0.add(pos);
                    let b = &mut *bp.0.add(b_idx);
                    let w_slice = std::slice::from_raw_parts_mut(
                        wp.0.add(pos * UNIFIED_WIRE_BYTES),
                        UNIFIED_WIRE_BYTES,
                    );
                    let p_slice = std::slice::from_raw_parts_mut(
                        pp.0.add(pos * UNIFIED_PRIV_DIM),
                        UNIFIED_PRIV_DIM,
                    );
                    b.slot.encode_into(w_slice, p_slice, Some(1));
                }
            });
        });
        (PyBytes::new(py, &wire_buf), priv_buf, active)
    }

    #[pyo3(signature = (dst_ptrs, priv_ptr=None, raw_wire_ptr=None))]
    #[allow(clippy::type_complexity)]
    pub fn encode_active_into_ptrs(
        &mut self,
        py: Python<'_>,
        dst_ptrs: Vec<(usize, usize)>,
        priv_ptr: Option<(usize, usize)>,
        raw_wire_ptr: Option<(usize, usize)>,
    ) -> PyResult<Vec<usize>> {
        if dst_ptrs.len() != 14 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected 14 dst_ptrs, got {}",
                dst_ptrs.len()
            )));
        }
        let active: Vec<usize> = self
            .branches
            .iter()
            .enumerate()
            .filter_map(|(i, b)| if !b.done { Some(i) } else { None })
            .collect();
        let m = active.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        let (dst_addrs, dst_ranges) = validate_dst_soa_ptrs(&dst_ptrs, m)?;
        let (priv_addr_opt, priv_range_opt) = match priv_ptr {
            Some((ptr, cap_bytes)) => {
                let req_bytes = m.checked_mul(UNIFIED_PRIV_DIM * 4).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("priv_ptr byte size overflow")
                })?;
                if ptr == 0 || cap_bytes < req_bytes || (ptr % 4) != 0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "invalid priv buffer: ptr={ptr} cap={cap_bytes} need>={req_bytes} align4={}",
                        (ptr % 4) == 0
                    )));
                }
                let end = ptr.checked_add(req_bytes).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("priv_ptr overflow")
                })?;
                (Some(ptr), Some((ptr, end)))
            }
            None => (None, None),
        };
        let (wire_addr_opt, wire_range_opt) = match raw_wire_ptr {
            Some((ptr, cap_bytes)) => {
                let req_bytes = m.checked_mul(UNIFIED_WIRE_BYTES).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("raw_wire_ptr byte size overflow")
                })?;
                if ptr == 0 || cap_bytes < req_bytes {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "invalid raw_wire buffer: ptr={ptr} cap={cap_bytes} need>={req_bytes}"
                    )));
                }
                let end = ptr.checked_add(req_bytes).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("raw_wire_ptr overflow")
                })?;
                (Some(ptr), Some((ptr, end)))
            }
            None => (None, None),
        };
        if let Some((p0, p1)) = priv_range_opt {
            for &(d0, d1) in &dst_ranges {
                if p0 < d1 && d0 < p1 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "priv and destination buffers must not overlap",
                    ));
                }
            }
            if let Some((w0, w1)) = wire_range_opt {
                if p0 < w1 && w0 < p1 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "priv and raw_wire buffers must not overlap",
                    ));
                }
            }
        }
        if let Some((w0, w1)) = wire_range_opt {
            for &(d0, d1) in &dst_ranges {
                if w0 < d1 && d0 < w1 {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "raw_wire and destination buffers must not overlap",
                    ));
                }
            }
        }

        let br_ptr = SyncMutPtr(self.branches.as_mut_ptr());
        let act_ptr = SyncConstPtr(active.as_ptr());
        py.allow_threads(|| {
            WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                let bp = br_ptr;
                let ap = act_ptr;
                for pos in start..end {
                    let b_idx = *ap.0.add(pos);
                    let b = &mut *bp.0.add(b_idx);
                    let w_opt = wire_addr_opt.map(|base| {
                        std::slice::from_raw_parts_mut(
                            (base + pos * UNIFIED_WIRE_BYTES) as *mut u8,
                            UNIFIED_WIRE_BYTES,
                        )
                    });
                    let p_opt = priv_addr_opt.map(|base| {
                        std::slice::from_raw_parts_mut(
                            (base + pos * UNIFIED_PRIV_DIM * 4) as *mut f32,
                            UNIFIED_PRIV_DIM,
                        )
                    });
                    b.slot.encode_into_opt_priv(w_opt, Some((&dst_addrs, pos)), p_opt, Some(1));
                }
            });
        });
        Ok(active)
    }

    pub fn step_active(
        &mut self,
        py: Python<'_>,
        branch_indices: Vec<usize>,
        actions: Vec<usize>,
    ) -> PyResult<usize> {
        let m = branch_indices.len();
        if actions.len() != m {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                m,
                actions.len()
            )));
        }
        let n_br = self.branches.len();
        let mut seen = vec![false; n_br];
        for &b_idx in &branch_indices {
            if b_idx >= n_br {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "branch index {b_idx} out of range ({n_br})"
                )));
            }
            if seen[b_idx] {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "duplicate branch index {b_idx} in step_active"
                )));
            }
            seen[b_idx] = true;
        }
        if m > 0 {
            let rew_params = self.rew_params;
            let max_steps = self.max_steps;
            let per_floor_crn = self.per_floor_crn;
            let br_ptr = SyncMutPtr(self.branches.as_mut_ptr());
            let idx_ptr = SyncConstPtr(branch_indices.as_ptr());
            let acts_ptr = SyncConstPtr(actions.as_ptr());
            py.allow_threads(|| {
                WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                    let bp = br_ptr;
                    let ip = idx_ptr;
                    let ap = acts_ptr;
                    for pos in start..end {
                        let b_idx = *ip.0.add(pos);
                        let b = &mut *bp.0.add(b_idx);
                        if b.done {
                            continue;
                        }
                        let act = *ap.0.add(pos);
                        let r = b.slot.step_one(act);
                        b.steps += 1;
                        let new_keys = b.slot.engine.as_ref().map_or(b.prev_keys, |e| e.has_keys());
                        let rew = compute_vine_step_reward(
                            rew_params,
                            b.prev_act,
                            b.prev_floor,
                            r.new_act,
                            r.new_floor,
                            r.run_won,
                            r.battle_over,
                            r.battle_won,
                            b.prev_keys,
                            new_keys,
                        );
                        let true_rew = compute_vine_step_reward(
                            true_reward_params(rew_params),
                            b.prev_act,
                            b.prev_floor,
                            r.new_act,
                            r.new_floor,
                            r.run_won,
                            r.battle_over,
                            r.battle_won,
                            b.prev_keys,
                            new_keys,
                        );
                        b.cum_reward += rew;
                        b.cum_true_reward += true_rew;
                        b.prev_act = r.new_act;
                        b.prev_floor = r.new_floor;
                        b.prev_keys = new_keys;
                        let in_battle_now = b
                            .slot
                            .engine
                            .as_ref()
                            .map_or(false, |e| e.phase == RunPhase::Battle);
                        if per_floor_crn && !r.run_over && !in_battle_now {
                            maybe_reseed_map_floor(&mut b.slot, b.vine_seed, &mut b.last_reseed_key);
                        }
                        if in_battle_now {
                            if let Some(ref e) = b.slot.engine {
                                if let Some(ref battle) = e.active_battle {
                                    if battle.monsters.iter().any(|m| m.is_elite || m.is_boss) {
                                        b.saw_elite_or_boss = true;
                                    }
                                }
                            }
                        }
                        if r.new_act > b.start_act {
                            b.saw_elite_or_boss = true;
                        }
                        let floor_delta = r.new_floor - b.start_floor;
                        let horizon_met = if b.to_boss {
                            r.new_act > b.start_act || floor_delta >= b.horizon_floors.max(12)
                        } else if b.require_elite_or_boss {
                            (floor_delta >= b.horizon_floors && b.saw_elite_or_boss)
                                || floor_delta >= b.horizon_floors + 4
                                || r.new_act > b.start_act
                        } else {
                            floor_delta >= b.horizon_floors || r.new_act > b.start_act
                        };
                        let eff_max_steps = if b.to_boss {
                            max_steps.max(360)
                        } else if b.require_elite_or_boss {
                            max_steps.max(240)
                        } else {
                            max_steps
                        };
                        if r.run_over {
                            b.done = true;
                            b.reached_terminal = true;
                            b.won = r.run_won;
                        } else if b.steps >= eff_max_steps {
                            b.done = true;
                        } else if !in_battle_now && horizon_met {
                            // Never stop mid-combat so surviving branches consistently bootstrap
                            // with the uncentered macro value head (`value_mlp_macro`).
                            b.done = true;
                        }
                    }
                });
            });
        }
        let rem = self.branches.iter().filter(|b| !b.done).count();
        Ok(rem)
    }

    #[allow(clippy::type_complexity)]
    pub fn encode_bootstrap<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (Bound<'py, PyBytes>, Vec<f32>, Vec<usize>, Vec<i64>, Vec<i32>) {
        let non_term: Vec<usize> = self
            .branches
            .iter()
            .enumerate()
            .filter_map(|(i, b)| if !b.reached_terminal { Some(i) } else { None })
            .collect();
        let m = non_term.len();
        if m == 0 {
            return (PyBytes::new(py, &[]), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let mut wire_buf = vec![0u8; m * UNIFIED_WIRE_BYTES];
        let mut priv_buf = vec![0.0f32; m * UNIFIED_PRIV_DIM];
        let mut dec_types = vec![0i64; m];
        let mut acts = vec![1i32; m];
        let br_ptr = SyncMutPtr(self.branches.as_mut_ptr());
        let idx_ptr = SyncConstPtr(non_term.as_ptr());
        let wires_ptr = SyncMutPtr(wire_buf.as_mut_ptr());
        let privs_ptr = SyncMutPtr(priv_buf.as_mut_ptr());
        let decs_ptr = SyncMutPtr(dec_types.as_mut_ptr());
        let acts_ptr = SyncMutPtr(acts.as_mut_ptr());
        py.allow_threads(|| {
            WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                let bp = br_ptr;
                let ip = idx_ptr;
                let wp = wires_ptr;
                let pp = privs_ptr;
                let dp = decs_ptr;
                let ap = acts_ptr;
                for pos in start..end {
                    let b_idx = *ip.0.add(pos);
                    let b = &mut *bp.0.add(b_idx);
                    let w_slice = std::slice::from_raw_parts_mut(
                        wp.0.add(pos * UNIFIED_WIRE_BYTES),
                        UNIFIED_WIRE_BYTES,
                    );
                    let p_slice = std::slice::from_raw_parts_mut(
                        pp.0.add(pos * UNIFIED_PRIV_DIM),
                        UNIFIED_PRIV_DIM,
                    );
                    let (dt, _md, act_i, _fl, _hp, _mhp) =
                        b.slot.encode_into(w_slice, p_slice, Some(1));
                    *dp.0.add(pos) = dt;
                    *ap.0.add(pos) = act_i;
                }
            });
        });
        (PyBytes::new(py, &wire_buf), priv_buf, non_term, dec_types, acts)
    }

    #[allow(clippy::type_complexity)]
    pub fn peek_branch_meta(&self) -> (Vec<usize>, Vec<f32>, Vec<bool>) {
        let mut group_ids = Vec::with_capacity(self.branches.len());
        let mut cum_rewards = Vec::with_capacity(self.branches.len());
        let mut reached_terminal = Vec::with_capacity(self.branches.len());
        for b in &self.branches {
            group_ids.push(b.group_id);
            cum_rewards.push(b.cum_reward);
            reached_terminal.push(b.reached_terminal);
        }
        (group_ids, cum_rewards, reached_terminal)
    }

    pub fn peek_branch_true_rewards(&self) -> Vec<f32> {
        self.branches.iter().map(|b| b.cum_true_reward).collect()
    }

    #[allow(clippy::type_complexity)]
    pub fn finish_summary_with_true_rewards(
        &mut self,
    ) -> (Vec<usize>, Vec<usize>, Vec<f32>, Vec<f32>, Vec<bool>, Vec<bool>) {
        let n = self.branches.len();
        let mut gids = Vec::with_capacity(n);
        let mut cands = Vec::with_capacity(n);
        let mut rews = Vec::with_capacity(n);
        let mut true_rews = Vec::with_capacity(n);
        let mut terms = Vec::with_capacity(n);
        let mut wons = Vec::with_capacity(n);
        for b in &self.branches {
            gids.push(b.group_id);
            cands.push(b.cand_idx);
            rews.push(b.cum_reward);
            true_rews.push(b.cum_true_reward);
            terms.push(b.reached_terminal);
            wons.push(b.won);
        }
        self.branches.clear();
        self.num_groups = 0;
        (gids, cands, rews, true_rews, terms, wons)
    }

    pub fn finish_summary(&mut self) -> (Vec<usize>, Vec<usize>, Vec<f32>, Vec<bool>, Vec<bool>) {
        let n = self.branches.len();
        let mut gids = Vec::with_capacity(n);
        let mut cands = Vec::with_capacity(n);
        let mut rews = Vec::with_capacity(n);
        let mut terms = Vec::with_capacity(n);
        let mut wons = Vec::with_capacity(n);
        for b in &self.branches {
            gids.push(b.group_id);
            cands.push(b.cand_idx);
            rews.push(b.cum_reward);
            terms.push(b.reached_terminal);
            wons.push(b.won);
        }
        self.branches.clear();
        self.num_groups = 0;
        (gids, cands, rews, terms, wons)
    }
}

impl RustMacroVineBatch {
    #[allow(clippy::too_many_arguments)]
    fn spawn_from_vec_core(
        &mut self,
        vec: &RustVecUnifiedEnv,
        slots: Vec<usize>,
        vine_seeds: Vec<u64>,
        horizon_floors: i32,
        require_elite_or_boss: bool,
        to_boss: bool,
        crn_k: usize,
        max_total_branches: usize,
    ) -> Result<Vec<Vec<usize>>, VineSpawnError> {
        let m = slots.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if vine_seeds.len() != m {
            return Err(VineSpawnError::Value(format!(
                "expected {} vine_seeds, got {}",
                m,
                vine_seeds.len()
            )));
        }
        for &slot in &slots {
            if slot >= vec.slots.len() {
                return Err(VineSpawnError::Index(format!("slot {slot} out of range")));
            }
        }

        let h_floors = horizon_floors.max(1);
        let rew_params = self.rew_params;
        let per_floor_crn = self.per_floor_crn;
        let mut slot_plans: Vec<Option<SlotVinePlan>> = (0..m).map(|_| None).collect();

        {
            let vec_slots_ptr = SyncConstPtr(vec.slots.as_ptr());
            let slots_idx_ptr = SyncConstPtr(slots.as_ptr());
            let plans_ptr = SyncMutPtr(slot_plans.as_mut_ptr());
            WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                let vsp = vec_slots_ptr;
                let sip = slots_idx_ptr;
                let plp = plans_ptr;
                for i in start..end {
                    let s = &*vsp.0.add(*sip.0.add(i));
                    if s.mode != 1 {
                        continue;
                    }
                    let Some(ref eng) = s.engine else { continue };
                    if matches!(eng.phase, RunPhase::Battle | RunPhase::GameOver | RunPhase::Victory)
                    {
                        continue;
                    }
                    let (frame, macro_map) = encode_unified_macro_opt_priv(eng, false);
                    let mut cands = Vec::new();
                    for c_idx in 0..ACTION_SPACE_SIZE {
                        if frame.cand_mask[c_idx] >= 0.5 {
                            cands.push(c_idx);
                        }
                    }
                    if cands.len() >= 2 {
                        *plp.0.add(i) = Some(SlotVinePlan {
                            dec_type: frame.decision_type,
                            macro_map,
                            cands,
                        });
                    }
                }
            });
        }

        let k_req = crn_k.max(1);
        let cap = max_total_branches;
        let mut projected = self.branches.len();
        let mut next_gid = self.num_groups;
        let mut per_slot_cands: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut jobs: Vec<SpawnBranchJob> = Vec::new();

        for i in 0..m {
            let Some(ref plan) = slot_plans[i] else {
                continue;
            };
            let n_cands = plan.cands.len();
            let mut eff_k = if k_req > 1 && is_crn_multi_eligible(plan.dec_type, n_cands) {
                k_req
            } else {
                1
            };
            while eff_k > 1 && projected.saturating_add(n_cands.saturating_mul(eff_k)) > cap {
                eff_k -= 1;
            }
            if projected.saturating_add(n_cands.saturating_mul(eff_k)) > cap && projected > 0 {
                continue;
            }
            let gid = next_gid;
            next_gid += 1;
            projected = projected.saturating_add(n_cands.saturating_mul(eff_k));
            per_slot_cands[i] = plan.cands.clone();

            let base_seed = vine_seeds[i];
            for k_idx in 0..eff_k {
                let seed_k = derive_crn_seed(base_seed, k_idx);
                for &c_idx in &plan.cands {
                    jobs.push(SpawnBranchJob {
                        slot_pos: i,
                        gid,
                        seed_k,
                        cand_idx: c_idx,
                    });
                }
            }
        }

        let n_jobs = jobs.len();
        if n_jobs > 0 {
            let mut built: Vec<Option<MacroVineBranch>> = (0..n_jobs).map(|_| None).collect();
            let vec_slots_ptr = SyncConstPtr(vec.slots.as_ptr());
            let slots_idx_ptr = SyncConstPtr(slots.as_ptr());
            let plans_ptr = SyncConstPtr(slot_plans.as_ptr());
            let jobs_ptr = SyncConstPtr(jobs.as_ptr());
            let out_ptr = SyncMutPtr(built.as_mut_ptr());
            WorkPool::global().run_range(n_jobs, 1, move |start, end| unsafe {
                let vsp = vec_slots_ptr;
                let sip = slots_idx_ptr;
                let plp = plans_ptr;
                let jbp = jobs_ptr;
                let op = out_ptr;
                for j_idx in start..end {
                    let job = &*jbp.0.add(j_idx);
                    let s = &*vsp.0.add(*sip.0.add(job.slot_pos));
                    let eng = s.engine.as_ref().unwrap();
                    let plan = (*plp.0.add(job.slot_pos)).as_ref().unwrap();
                    *op.0.add(j_idx) = Some(spawn_single_branch(
                        eng,
                        plan.dec_type,
                        &plan.macro_map,
                        job.seed_k,
                        job.cand_idx,
                        job.gid,
                        h_floors,
                        require_elite_or_boss,
                        to_boss,
                        rew_params,
                        per_floor_crn,
                    ));
                }
            });
            self.branches.reserve(n_jobs);
            for br in built.into_iter().flatten() {
                self.branches.push(br);
            }
        }
        self.num_groups = next_gid;
        Ok(per_slot_cands)
    }
}

#[cfg(test)]
mod macro_vine_tests {
    use super::*;
    use crate::shop::Shop;

    fn make_shop_slot(seed: u64, gold: i32) -> VecSlot {
        let mut slot = VecSlot::new_full(seed, 0, 0);
        {
            let e = slot.engine.as_mut().unwrap();
            e.gold = gold;
            e.phase = RunPhase::Shop;
            e.active_battle = None;
            e.current_shop = Some(Shop::new(&e.player, e.removal_count, &mut e.rng));
        }
        slot
    }

    #[test]
    fn crn_k2_duplicates_high_leverage_and_keeps_map_at_k1() {
        // Slot 0: Shop @ 120g (<= 12 cands -> K=2)
        // Slot 1: Map (not eligible for K=2 -> stays K=1)
        // Slot 2: CardReward (<= 12 cands -> K=2)
        // Slot 3: Shop @ 9999g (> 12 cands -> capped to K=1)
        let s0 = make_shop_slot(1001, 120);
        let mut s1 = VecSlot::new_full(1002, 0, 0);
        {
            let e = s1.engine.as_mut().unwrap();
            e.phase = RunPhase::Map;
            e.active_battle = None;
        }
        let mut s2 = VecSlot::new_full(1003, 0, 0);
        {
            let e = s2.engine.as_mut().unwrap();
            e.generate_card_rewards(false);
            e.phase = RunPhase::CardReward;
            e.active_battle = None;
        }
        let s3 = make_shop_slot(1004, 9999);

        let vec_env = RustVecUnifiedEnv::from_slots_for_test(vec![s0, s1, s2, s3]);

        let mut vb1 = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "legacy", 1.0, 0.3, 1.5, 0.0, false,
        );
        let cands1 = vb1
            .spawn_from_vec_core(
                &vec_env,
                vec![0, 1, 2, 3],
                vec![111, 222, 333, 444],
                4,
                false,
                false,
                1,
                384,
            )
            .ok()
            .unwrap();

        let mut vb2 = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "legacy", 1.0, 0.3, 1.5, 0.0, false,
        );
        let cands2 = vb2
            .spawn_from_vec_core(
                &vec_env,
                vec![0, 1, 2, 3],
                vec![111, 222, 333, 444],
                4,
                false,
                false,
                2,
                384,
            )
            .ok()
            .unwrap();

        assert_eq!(cands1, cands2);
        assert!(cands2[0].len() >= 2 && cands2[0].len() <= 12);
        assert!(cands2[1].len() >= 2);
        assert!(cands2[2].len() >= 2 && cands2[2].len() <= 12);
        assert!(cands2[3].len() > 12, "9999g shop should exceed 12 cands");

        let n_groups = vb2.__len__();
        assert_eq!(n_groups, 4);
        let expected_total =
            cands2[0].len() * 2 + cands2[1].len() + cands2[2].len() * 2 + cands2[3].len();
        assert_eq!(vb2.num_branches(), expected_total);

        let (gids1, c1, r1, t1, w1) = vb1.finish_summary();
        assert_eq!(gids1.first().copied(), Some(0));
        assert_eq!(gids1.last().copied(), Some(3));
        let (gids2, c2, r2, t2, w2) = vb2.finish_summary();
        assert_eq!(gids2.len(), expected_total);

        // First K=0 replicate of group 0 matches K=1 bit-identically.
        let n0 = cands1[0].len();
        assert_eq!(&c2[..n0], &c1[..n0]);
        assert_eq!(&r2[..n0], &r1[..n0]);
        assert_eq!(&t2[..n0], &t1[..n0]);
        assert_eq!(&w2[..n0], &w1[..n0]);

        let mut seen_gids = gids2;
        seen_gids.dedup();
        assert_eq!(seen_gids, vec![0, 1, 2, 3]);
    }

    #[test]
    fn crn_k2_enforces_max_total_branches_and_dense_group_ids() {
        let s0 = make_shop_slot(2001, 120);
        let s1 = make_shop_slot(2002, 120);
        let s2 = make_shop_slot(2003, 120);
        let vec_env = RustVecUnifiedEnv::from_slots_for_test(vec![s0, s1, s2]);

        let mut probe = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "legacy", 1.0, 0.3, 1.5, 0.0, false,
        );
        let probe_cands = probe
            .spawn_from_vec_core(&vec_env, vec![0], vec![55], 4, false, false, 1, 384)
            .ok()
            .unwrap();
        let n0 = probe_cands[0].len();
        assert!(n0 >= 2 && n0 <= 12);
        let _ = probe.finish_summary();

        let mut vb = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "legacy", 1.0, 0.3, 1.5, 0.0, false,
        );
        let per_cands = vb
            .spawn_from_vec_core(
                &vec_env,
                vec![0, 1, 2],
                vec![55, 56, 57],
                4,
                false,
                false,
                2,
                n0 + 1,
            )
            .ok()
            .unwrap();
        assert_eq!(per_cands[0].len(), n0);
        assert!(per_cands[1].is_empty());
        assert!(per_cands[2].is_empty());
        assert_eq!(vb.__len__(), 1);
        assert_eq!(vb.num_branches(), n0);
        let (gids, ..) = vb.finish_summary();
        assert!(gids.iter().all(|&g| g == 0));

        let mut vec_mixed_slots = vec![
            make_shop_slot(3001, 120),
            make_shop_slot(3002, 120),
            make_shop_slot(3003, 120),
        ];
        vec_mixed_slots[0].mode = 0; // skipped non-macro
        let vec_mixed = RustVecUnifiedEnv::from_slots_for_test(vec_mixed_slots);
        let mut vb_m = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "legacy", 1.0, 0.3, 1.5, 0.0, false,
        );
        let per_cands_m = vb_m
            .spawn_from_vec_core(
                &vec_mixed,
                vec![0, 1, 2],
                vec![71, 72, 73],
                4,
                false,
                false,
                2,
                384,
            )
            .ok()
            .unwrap();
        assert!(per_cands_m[0].is_empty());
        assert!(!per_cands_m[1].is_empty());
        assert!(!per_cands_m[2].is_empty());
        let n_groups_m = vb_m.__len__();
        assert_eq!(n_groups_m, 2);
        let (gids_m, ..) = vb_m.finish_summary();
        let mut uniq = gids_m;
        uniq.dedup();
        assert_eq!(uniq, (0..n_groups_m).collect::<Vec<_>>());
    }

    #[test]
    fn crn_k2_supports_boss_relic_and_deck_remove() {
        let mut s_relic = VecSlot::new_full(4001, 0, 0);
        {
            let e = s_relic.engine.as_mut().unwrap();
            e.phase = RunPhase::BossRelic;
            e.active_battle = None;
            e.current_boss_relics = vec![
                "Sozu".to_string(),
                "CoffeeDripper".to_string(),
                "PhilosophersStone".to_string(),
            ];
        }
        let mut s_remove = VecSlot::new_full(4002, 0, 0);
        {
            let e = s_remove.engine.as_mut().unwrap();
            e.active_battle = None;
            assert!(e.open_deck_select(
                crate::full_run::DeckSelectKind::Purge,
                1,
                false,
                false,
                false,
            ));
        }
        let vec_env = RustVecUnifiedEnv::from_slots_for_test(vec![s_relic, s_remove]);
        let mut vb = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "legacy", 1.0, 0.3, 1.5, 0.0, false,
        );
        let per_cands = vb
            .spawn_from_vec_core(&vec_env, vec![0, 1], vec![901, 902], 4, false, false, 2, 384)
            .ok()
            .unwrap();
        assert_eq!(per_cands[0].len(), 3);
        assert!(per_cands[1].len() >= 2 && per_cands[1].len() <= 12);
        assert_eq!(vb.__len__(), 2);
        assert_eq!(
            vb.num_branches(),
            per_cands[0].len() * 2 + per_cands[1].len() * 2
        );
        let (gids, ..) = vb.finish_summary();
        let mut uniq = gids;
        uniq.dedup();
        assert_eq!(uniq, vec![0, 1]);
    }

    #[test]
    fn true_reward_tracking_excludes_shaping_and_matches_terminals() {
        let mut s_relic = VecSlot::new_full(5001, 0, 0);
        {
            let e = s_relic.engine.as_mut().unwrap();
            e.act = 1;
            e.current_floor = 16;
            e.phase = RunPhase::BossRelic;
            e.pending_boss_advance = Some(crate::full_run::BossAdvance::NextAct);
            e.active_battle = None;
            e.current_boss_relics = vec![
                "Sozu".to_string(),
                "CoffeeDripper".to_string(),
                "PhilosophersStone".to_string(),
            ];
        }
        let vec_env = RustVecUnifiedEnv::from_slots_for_test(vec![s_relic]);
        let mut vb = RustMacroVineBatch::new(
            0.005, 0.25, 1.0, 160, "act4_decoupled", 1.0, 0.3, 1.5, 0.05, false,
        );
        let per_cands = vb
            .spawn_from_vec_core(&vec_env, vec![0], vec![999], 4, false, false, 1, 384)
            .ok()
            .unwrap();
        assert_eq!(per_cands[0].len(), 3);
        let t0_true = vb.peek_branch_true_rewards();
        assert_eq!(t0_true.len(), 3);
        // BossRelic enters Act 2 (act_clear_bonus=0.25, floor_bonus=0.005), true reward excludes both.
        assert!(t0_true.iter().all(|&x| x.abs() < 1e-6));
        let (_g, _c, shaped, true_r, _t, _w) = vb.finish_summary_with_true_rewards();
        assert!(shaped.iter().any(|&x| x >= 0.25));
        assert!(true_r.iter().all(|&x| x.abs() < 1e-6));

        let base_p = VineRewardParams {
            floor_bonus: 0.005,
            act_clear_bonus: 0.25,
            win_reward: 1.0,
            decoupled: true,
            act3_clear_bonus: 1.0,
            act4_elite_bonus: 0.3,
            heart_win_bonus: 1.5,
            key_shaping_bonus: 0.05,
        };
        let tp = true_reward_params(base_p);
        assert_eq!(
            compute_vine_step_reward(tp, 1, 16, 2, 17, false, false, false, (false, false, false), (true, false, false)),
            0.0
        );
        assert!(
            (compute_vine_step_reward(tp, 3, 50, 3, 51, true, true, true, (false, false, false), (false, false, false)) - 1.0).abs()
                < 1e-6
        );
        assert!(
            (compute_vine_step_reward(tp, 4, 54, 4, 54, false, true, true, (true, true, true), (true, true, true)) - 0.3).abs()
                < 1e-6
        );
        assert!(
            (compute_vine_step_reward(tp, 4, 55, 4, 56, true, true, true, (true, true, true), (true, true, true)) - 1.5).abs()
                < 1e-6
        );
    }
}
