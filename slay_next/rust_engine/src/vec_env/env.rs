use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::full_run::RunPhase;
use crate::preview::{
    encode_unified_combat, UNIFIED_PRIV_DIM, UNIFIED_WIRE_BYTES, UNIFIED_WIRE_FIELD_OFFS,
    UNIFIED_WIRE_FIELD_SIZES,
};
use crate::py_binding::{CombatSnapshot, RunSnapshot, WorkPool};

use super::slot::{
    battle_encounter_label, engine_room_type_label, CapturedResPair, EncodeMeta, SlotStepResult,
    VecSlot,
};
use super::{SyncConstPtr, SyncMutPtr};

#[pyclass]
pub struct RustVecUnifiedEnv {
    pub(super) slots: Vec<VecSlot>,
    pending_run_snaps: Vec<RunSnapshot>,
    pending_res_pairs: Vec<(usize, CapturedResPair)>,
    auto_end_turn: bool,
    canonical_res_ref: bool,
    auto_end_turns_total: u64,
}

#[pymethods]
impl RustVecUnifiedEnv {
    #[new]
    #[pyo3(signature = (k_envs, base_seed=1, scaffold_keys=0, ascension_level=0))]
    pub fn new(
        k_envs: usize,
        base_seed: u64,
        scaffold_keys: usize,
        ascension_level: u8,
    ) -> PyResult<Self> {
        let k = k_envs.max(1);
        let mut slots = Vec::with_capacity(k);
        for i in 0..k {
            let seed = base_seed.wrapping_add(i as u64 + 1);
            slots.push(VecSlot::new_full(seed, scaffold_keys, ascension_level));
        }
        Ok(Self {
            slots,
            pending_run_snaps: Vec::new(),
            pending_res_pairs: Vec::new(),
            auto_end_turn: false,
            canonical_res_ref: false,
            auto_end_turns_total: 0,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (seeds, scaffold_keys=0, ascension_level=0, interactive_unified=true))]
    pub fn from_seeds(
        py: Python<'_>,
        seeds: Vec<u64>,
        scaffold_keys: usize,
        ascension_level: u8,
        interactive_unified: bool,
    ) -> PyResult<Self> {
        if seeds.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "seeds must not be empty",
            ));
        }
        let n = seeds.len();
        let mut opt_slots: Vec<Option<VecSlot>> = vec![None; n];
        let out_ptr = SyncMutPtr(opt_slots.as_mut_ptr());
        let seeds_ptr = SyncConstPtr(seeds.as_ptr());
        py.allow_threads(|| {
            WorkPool::global().run_range(n, 4, move |start, end| unsafe {
                let op = out_ptr;
                let sp = seeds_ptr;
                for i in start..end {
                    let sd = *sp.0.add(i);
                    *op.0.add(i) = Some(VecSlot::new_full_with_config(
                        sd,
                        scaffold_keys,
                        ascension_level,
                        interactive_unified,
                    ));
                }
            });
        });
        let slots = opt_slots.into_iter().map(|s| s.unwrap()).collect();
        Ok(Self {
            slots,
            pending_run_snaps: Vec::new(),
            pending_res_pairs: Vec::new(),
            auto_end_turn: false,
            canonical_res_ref: false,
            auto_end_turns_total: 0,
        })
    }

    pub fn set_auto_end_turn(&mut self, enabled: bool) {
        self.auto_end_turn = enabled;
        for s in &mut self.slots {
            s.auto_end_turn = enabled;
        }
    }

    pub fn set_canonical_res_ref(&mut self, enabled: bool) {
        self.canonical_res_ref = enabled;
        for s in &mut self.slots {
            s.canonical_res_ref = enabled;
        }
    }

    pub fn total_auto_end_turns(&self) -> u64 {
        self.auto_end_turns_total
    }

    pub fn slot_outcomes(&self) -> Vec<(i32, i32, bool, bool)> {
        self.slots
            .iter()
            .map(|s| {
                if s.mode == 0 {
                    let g = s.practice.as_ref().expect("practice slot missing game");
                    (
                        s.practice_act as i32,
                        s.practice_floor as i32,
                        g.is_terminal(),
                        g.victory,
                    )
                } else {
                    let eng = s.engine.as_ref().expect("full-run slot missing engine");
                    (
                        eng.act as i32,
                        eng.current_floor as i32,
                        eng.phase == RunPhase::GameOver || eng.phase == RunPhase::Victory,
                        eng.phase == RunPhase::Victory,
                    )
                }
            })
            .collect()
    }

    #[allow(clippy::type_complexity)]
    pub fn slot_details(&self) -> Vec<(i32, i32, bool, bool, bool, bool, bool, String, String)> {
        self.slots
            .iter()
            .map(|s| {
                if s.mode == 0 {
                    let g = s.practice.as_ref().expect("practice slot missing game");
                    (
                        s.practice_act as i32,
                        s.practice_floor as i32,
                        g.is_terminal(),
                        g.victory,
                        false,
                        false,
                        false,
                        battle_encounter_label(g),
                        "Practice".to_string(),
                    )
                } else {
                    let eng = s.engine.as_ref().expect("full-run slot missing engine");
                    let (enc, rtype) = if eng.phase == RunPhase::Battle {
                        if let Some(ref b) = eng.active_battle {
                            let enc_name = if eng.is_boss() {
                                eng.current_act_boss.clone()
                            } else {
                                battle_encounter_label(b)
                            };
                            (enc_name, engine_room_type_label(eng))
                        } else {
                            (s.last_encounter.clone(), s.last_room_type.clone())
                        }
                    } else if s.last_encounter.is_empty() && eng.is_boss() {
                        (eng.current_act_boss.clone(), engine_room_type_label(eng))
                    } else {
                        (s.last_encounter.clone(), s.last_room_type.clone())
                    };
                    (
                        eng.act as i32,
                        eng.current_floor as i32,
                        eng.phase == RunPhase::GameOver || eng.phase == RunPhase::Victory,
                        eng.phase == RunPhase::Victory,
                        eng.player.has_ruby_key,
                        eng.player.has_emerald_key,
                        eng.player.has_sapphire_key,
                        enc,
                        rtype,
                    )
                }
            })
            .collect()
    }

    /// Returns parallel arrays `(is_elite, is_boss, turn, battle_seq)` across all slots
    /// (`false / 0` when a slot is not `mode == 1` in an active combat).
    pub fn combat_frontier_meta(&self) -> (Vec<bool>, Vec<bool>, Vec<usize>, Vec<i64>) {
        let k = self.slots.len();
        let mut is_elite = Vec::with_capacity(k);
        let mut is_boss = Vec::with_capacity(k);
        let mut turns = Vec::with_capacity(k);
        let mut battle_seqs = Vec::with_capacity(k);
        for s in &self.slots {
            if s.mode == 1 {
                if let Some(ref eng) = s.engine {
                    if eng.phase == RunPhase::Battle {
                        if let Some(ref b) = eng.active_battle {
                            let boss = eng.is_boss() || b.monsters.iter().any(|m| m.is_boss);
                            let elite = !boss
                                && (eng.is_elite_or_boss()
                                    || b.monsters.iter().any(|m| m.is_elite));
                            is_elite.push(elite);
                            is_boss.push(boss);
                            turns.push(b.turn.max(0) as usize);
                            battle_seqs.push(s.battle_seq);
                            continue;
                        }
                    }
                }
            }
            is_elite.push(false);
            is_boss.push(false);
            turns.push(0);
            battle_seqs.push(0);
        }
        (is_elite, is_boss, turns, battle_seqs)
    }

    pub fn __len__(&self) -> usize {
        self.slots.len()
    }

    #[pyo3(signature = (slot, seed, scaffold_keys=0, ascension_level=0))]
    pub fn reset_slot_full(
        &mut self,
        slot: usize,
        seed: u64,
        scaffold_keys: usize,
        ascension_level: u8,
    ) -> PyResult<()> {
        if slot >= self.slots.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err("slot out of range"));
        }
        let mut s = VecSlot::new_full(seed, scaffold_keys, ascension_level);
        s.auto_end_turn = self.auto_end_turn;
        s.canonical_res_ref = self.canonical_res_ref;
        self.slots[slot] = s;
        Ok(())
    }

    pub fn reset_slot_practice(
        &mut self,
        slot: usize,
        snapshot: &CombatSnapshot,
        fresh_seed: u64,
    ) -> PyResult<()> {
        if slot >= self.slots.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err("slot out of range"));
        }
        let mut s = VecSlot::new_practice(snapshot, fresh_seed);
        s.auto_end_turn = self.auto_end_turn;
        s.canonical_res_ref = self.canonical_res_ref;
        self.slots[slot] = s;
        Ok(())
    }

    pub fn reset_slot_fork(
        &mut self,
        slot: usize,
        snapshot: &RunSnapshot,
        fresh_seed: u64,
    ) -> PyResult<()> {
        if slot >= self.slots.len() {
            return Err(pyo3::exceptions::PyIndexError::new_err("slot out of range"));
        }
        let mut s = VecSlot::new_fork(snapshot, fresh_seed);
        s.auto_end_turn = self.auto_end_turn;
        s.canonical_res_ref = self.canonical_res_ref;
        self.slots[slot] = s;
        Ok(())
    }

    pub fn capture_run_snapshot(&self, slot: usize) -> PyResult<RunSnapshot> {
        let s = self
            .slots
            .get(slot)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("slot out of range"))?;
        let eng = s.engine.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("slot does not hold a full-run engine")
        })?;
        Ok(RunSnapshot::with_meta(
            eng.clone(),
            String::new(),
            0,
            String::new(),
            false,
        ))
    }

    pub fn drain_run_snapshots(&mut self) -> Vec<RunSnapshot> {
        std::mem::take(&mut self.pending_run_snaps)
    }

    #[allow(clippy::type_complexity)]
    pub fn drain_combat_res_pairs<'py>(
        &mut self,
        py: Python<'py>,
    ) -> Vec<(
        usize,
        Bound<'py, PyBytes>,
        Vec<f32>,
        Bound<'py, PyBytes>,
        Vec<f32>,
        Bound<'py, PyBytes>,
        Vec<f32>,
    )> {
        let items = std::mem::take(&mut self.pending_res_pairs);
        items
            .into_iter()
            .map(|(slot_idx, (tw, tp, aw, ap, bw, bp))| {
                (
                    slot_idx,
                    PyBytes::new(py, &tw),
                    tp,
                    PyBytes::new(py, &aw),
                    ap,
                    PyBytes::new(py, &bw),
                    bp,
                )
            })
            .collect()
    }

    pub fn get_slot_macro_map(&self, slot: usize) -> PyResult<Vec<usize>> {
        let s = self
            .slots
            .get(slot)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("slot out of range"))?;
        Ok(s.last_macro_map.clone())
    }

    pub fn slot_battle_ids(&self) -> Vec<i64> {
        self.slots.iter().map(|s| s.battle_seq).collect()
    }

    /// Deterministically reseed a full-run slot's `seed` and `rng` (for CRN probes).
    pub fn reseed_slot_crn(&mut self, slot: usize, new_seed: u64) -> PyResult<()> {
        use rand_xoshiro::rand_core::SeedableRng;
        let s = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("slot out of range"))?;
        let eng = s.engine.as_mut().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("slot does not hold a full-run engine")
        })?;
        eng.seed = new_seed;
        eng.rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(new_seed);
        Ok(())
    }

    /// Diagnostic probe (Retest R4): clone an active combat slot, apply counterfactual resource
    /// mutations (without mutating the live slot), and return `(wire_mode1, wire_mode0)`.
    /// `potion_op`: `"none"`, `"set_fairy"`, `"set_blood"`, `"set_strength"`, `"clear_potion"`.
    #[pyo3(signature = (slot, potion_op="none", delta_max_hp=0, delta_gold=0, set_pen_nib9=false))]
    pub fn probe_mutate_combat_wire<'py>(
        &self,
        py: Python<'py>,
        slot: usize,
        potion_op: &str,
        delta_max_hp: i32,
        delta_gold: i32,
        set_pen_nib9: bool,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        use crate::player::PotionId;
        let s = self
            .slots
            .get(slot)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("slot out of range"))?;
        let eng_orig = s.engine.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("slot does not hold a full-run engine")
        })?;
        let b_orig = eng_orig.active_battle.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("full-run slot is not in combat")
        })?;

        let mut eng = eng_orig.clone();
        let mut b = b_orig.clone();

        if delta_gold != 0 {
            eng.gold = (eng.gold + delta_gold).max(0);
        }
        if delta_max_hp != 0 {
            b.player.max_hp = (b.player.max_hp + delta_max_hp).max(1);
            if delta_max_hp > 0 {
                b.player.current_hp = (b.player.current_hp + delta_max_hp).min(b.player.max_hp);
            } else {
                b.player.current_hp = b.player.current_hp.min(b.player.max_hp);
            }
            eng.player.max_hp = b.player.max_hp;
            eng.player.current_hp = b.player.current_hp;
        }
        if set_pen_nib9 {
            if !(b.player.has_relic("PenNib") || b.player.has_relic("Pen Nib")) {
                b.player.relics.push("Pen Nib".to_string());
                eng.player.relics.push("Pen Nib".to_string());
            }
            b.player.pen_nib_count = 9;
            b.player.pen_nib_active = true;
            b.player.pen_nib_power = true;
        }

        let target_pot = match potion_op {
            "none" => None,
            "set_fairy" => Some(PotionId::FairyInABottle),
            "set_blood" => Some(PotionId::BloodPotion),
            "set_strength" => Some(PotionId::StrengthPotion),
            "clear_potion" => None,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unsupported potion_op: {other}"
                )));
            }
        };
        if potion_op == "clear_potion" {
            if let Some(pos) = b.player.potions.iter().position(|p| p.is_some()) {
                b.player.potions[pos] = None;
                eng.player.potions[pos] = None;
            }
        } else if let Some(pot) = target_pot {
            let pos = b
                .player
                .potions
                .iter()
                .position(|p| p.is_none())
                .unwrap_or(0);
            b.player.potions[pos] = Some(pot);
            eng.player.potions[pos] = Some(pot);
        }

        let f1 = encode_unified_combat(&b, Some(&eng), 1);
        let f0 = encode_unified_combat(&b, None, 0);
        let mut w1 = vec![0u8; UNIFIED_WIRE_BYTES];
        let mut w0 = vec![0u8; UNIFIED_WIRE_BYTES];
        f1.write_public_to_bytes(&mut w1);
        f0.write_public_to_bytes(&mut w0);
        Ok((PyBytes::new(py, &w1), PyBytes::new(py, &w0)))
    }

    /// Wave 3B-1 + Retest R1: Enumerate deduplicated post-leave Shop bundles including full action sequences.
    /// Returns `(flat_wire_bytes, slot_bundle_counts, bundle_first_cand_indices, bundle_native_action_seqs)`.
    #[pyo3(signature = (slots, width=6, max_depth=4))]
    #[allow(clippy::type_complexity)]
    pub fn enumerate_shop_bundles_with_seq_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        width: usize,
        max_depth: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>, Vec<usize>, Vec<Vec<usize>>)> {
        for &slot in &slots {
            if slot >= self.slots.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "slot {slot} out of range"
                )));
            }
        }
        let mut flat_wires: Vec<u8> = Vec::new();
        let mut slot_counts: Vec<usize> = Vec::with_capacity(slots.len());
        let mut bundle_cands: Vec<usize> = Vec::new();
        let mut bundle_seqs: Vec<Vec<usize>> = Vec::new();
        let mut scratch = vec![0u8; UNIFIED_WIRE_BYTES];
        for &slot in &slots {
            let s = &self.slots[slot];
            let mut cnt = 0usize;
            if s.mode == 1 && s.last_dec_type == crate::preview::DEC_SHOP {
                if let Some(ref eng) = s.engine {
                    if eng.phase == RunPhase::Shop && s.last_macro_map.contains(&99) {
                        let bundles =
                            crate::shop_search::enumerate_shop_bundles_with_seq(eng, width, max_depth);
                        if bundles.first().map_or(false, |b| b.first_act == 99) {
                            for b in bundles {
                                if let Some(c_idx) =
                                    s.last_macro_map.iter().position(|&a| a == b.first_act)
                                {
                                    b.post_leave_frame.write_public_to_bytes(&mut scratch);
                                    flat_wires.extend_from_slice(&scratch);
                                    bundle_cands.push(c_idx);
                                    bundle_seqs.push(b.action_seq);
                                    cnt += 1;
                                }
                            }
                        }
                    }
                }
            }
            slot_counts.push(cnt);
        }
        Ok((
            PyBytes::new(py, &flat_wires),
            slot_counts,
            bundle_cands,
            bundle_seqs,
        ))
    }

    /// Wave 3B-1: Enumerate deduplicated post-leave Shop bundles for the requested slots in one call.
    /// Returns `(flat_wire_bytes, slot_bundle_counts, bundle_first_cand_indices)`.
    #[pyo3(signature = (slots, width=6, max_depth=4))]
    pub fn enumerate_shop_bundles_for_slots<'py>(
        &self,
        py: Python<'py>,
        slots: Vec<usize>,
        width: usize,
        max_depth: usize,
    ) -> PyResult<(Bound<'py, PyBytes>, Vec<usize>, Vec<usize>)> {
        for &slot in &slots {
            if slot >= self.slots.len() {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "slot {slot} out of range"
                )));
            }
        }
        let mut flat_wires: Vec<u8> = Vec::new();
        let mut slot_counts: Vec<usize> = Vec::with_capacity(slots.len());
        let mut bundle_cands: Vec<usize> = Vec::new();
        let mut scratch = vec![0u8; UNIFIED_WIRE_BYTES];
        for &slot in &slots {
            let s = &self.slots[slot];
            let mut cnt = 0usize;
            if s.mode == 1 && s.last_dec_type == crate::preview::DEC_SHOP {
                if let Some(ref eng) = s.engine {
                    if eng.phase == RunPhase::Shop && s.last_macro_map.contains(&99) {
                        let bundles =
                            crate::shop_search::enumerate_shop_bundles(eng, width, max_depth);
                        if bundles.first().map_or(false, |b| b.0 == 99) {
                            for (first_act, frame) in bundles {
                                if let Some(c_idx) =
                                    s.last_macro_map.iter().position(|&a| a == first_act)
                                {
                                    frame.write_public_to_bytes(&mut scratch);
                                    flat_wires.extend_from_slice(&scratch);
                                    bundle_cands.push(c_idx);
                                    cnt += 1;
                                }
                            }
                        }
                    }
                }
            }
            slot_counts.push(cnt);
        }
        Ok((PyBytes::new(py, &flat_wires), slot_counts, bundle_cands))
    }

    /// Wave 3B-2: Exact O(V+E) Act-level 3-key reachability DP for Map decision slots.
    /// Returns per-slot `(act, has_ruby, has_emerald, has_sapphire, [(can_flame, max_rests, can_treas)...])`.
    #[allow(clippy::type_complexity)]
    pub fn map_key_reach_for_slots(
        &self,
        slots: Vec<usize>,
    ) -> PyResult<Vec<(u8, bool, bool, bool, Vec<(bool, u8, bool)>)>> {
        let mut out = Vec::with_capacity(slots.len());
        for &slot in &slots {
            let s = self.slots.get(slot).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!("slot {slot} out of range"))
            })?;
            if s.mode == 1 {
                if let Some(ref eng) = s.engine {
                    if eng.phase == RunPhase::Map {
                        let reach = eng.map.compute_key_reachability(eng.flame_elite_node_idx);
                        let nexts = eng.next_travelable_nodes();
                        let per_cand: Vec<(bool, u8, bool)> = nexts
                            .iter()
                            .take(7)
                            .map(|&nidx| reach.get(nidx).copied().unwrap_or((false, 0u8, false)))
                            .collect();
                        out.push((
                            eng.act as u8,
                            eng.player.has_ruby_key,
                            eng.player.has_emerald_key,
                            eng.player.has_sapphire_key,
                            per_cand,
                        ));
                        continue;
                    }
                }
            }
            out.push((0, false, false, false, Vec::new()));
        }
        Ok(out)
    }

    #[pyo3(signature = (slot, n_sims=8, seed=1, kl_beta=0.02, uncertainty_gate=0.98, max_root_actions=4, auto_end_turn=true))]
    pub fn spawn_is_tree_session(
        &self,
        slot: usize,
        n_sims: usize,
        seed: u64,
        kl_beta: f32,
        uncertainty_gate: f32,
        max_root_actions: usize,
        auto_end_turn: bool,
    ) -> PyResult<crate::py_binding::RustIsTreeSession> {
        let s = self
            .slots
            .get(slot)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("slot out of range"))?;
        if s.mode == 0 {
            let g = s.practice.as_ref().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("practice slot missing game")
            })?;
            return Ok(crate::py_binding::RustIsTreeSession::from_game_and_ctx_with_opts(
                g.clone(),
                None,
                n_sims,
                seed,
                kl_beta,
                uncertainty_gate,
                max_root_actions,
                auto_end_turn,
            ));
        }
        let eng = s.engine.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("full-run slot missing engine")
        })?;
        let g = eng.active_battle.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("full-run slot not in combat")
        })?;
        Ok(crate::py_binding::RustIsTreeSession::from_game_and_ctx_with_opts(
            g.clone(),
            Some(eng.clone()),
            n_sims,
            seed,
            kl_beta,
            uncertainty_gate,
            max_root_actions,
            auto_end_turn,
        ))
    }

    #[pyo3(signature = (mode_override=None))]
    #[allow(clippy::type_complexity)]
    pub fn encode_batch<'py>(
        &mut self,
        py: Python<'py>,
        mode_override: Option<i64>,
    ) -> (
        Bound<'py, PyBytes>,
        Vec<f32>,
        Vec<i64>,
        Vec<i64>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
    ) {
        let k = self.slots.len();
        let mut wire_buf = vec![0u8; k * UNIFIED_WIRE_BYTES];
        let mut priv_buf = vec![0.0f32; k * UNIFIED_PRIV_DIM];
        let mut metas = vec![EncodeMeta::default(); k];

        let slots_ptr = SyncMutPtr(self.slots.as_mut_ptr());
        let wires_ptr = SyncMutPtr(wire_buf.as_mut_ptr());
        let privs_ptr = SyncMutPtr(priv_buf.as_mut_ptr());
        let metas_ptr = SyncMutPtr(metas.as_mut_ptr());

        py.allow_threads(|| {
            WorkPool::global().run_range(k, 4, move |start, end| unsafe {
                let sp = slots_ptr;
                let wp = wires_ptr;
                let pp = privs_ptr;
                let mp = metas_ptr;
                for i in start..end {
                    let s = &mut *sp.0.add(i);
                    let w_slice = std::slice::from_raw_parts_mut(
                        wp.0.add(i * UNIFIED_WIRE_BYTES),
                        UNIFIED_WIRE_BYTES,
                    );
                    let p_slice = std::slice::from_raw_parts_mut(
                        pp.0.add(i * UNIFIED_PRIV_DIM),
                        UNIFIED_PRIV_DIM,
                    );
                    let (dt, md, act, fl, hp, mhp) = s.encode_into(w_slice, p_slice, mode_override);
                    *mp.0.add(i) = EncodeMeta {
                        dec_type: dt,
                        mode: md,
                        act,
                        floor: fl,
                        hp,
                        max_hp: mhp,
                    };
                }
            });
        });

        let (dec_types, modes, acts, floors, hps, max_hps) = unpack_encode_metas(metas);
        (
            PyBytes::new(py, &wire_buf),
            priv_buf,
            dec_types,
            modes,
            acts,
            floors,
            hps,
            max_hps,
        )
    }

    /// Zero-allocation direct-write batch encoding into caller-pinned host buffers (`wire_ptr`, `priv_ptr`).
    /// Caller MUST keep backing tensors/arrays alive for the duration of this synchronous call.
    #[pyo3(signature = (wire_ptr, wire_nbytes, priv_ptr, priv_nfloats, mode_override=None))]
    #[allow(clippy::type_complexity)]
    pub fn encode_batch_into_ptr(
        &mut self,
        py: Python<'_>,
        wire_ptr: usize,
        wire_nbytes: usize,
        priv_ptr: usize,
        priv_nfloats: usize,
        mode_override: Option<i64>,
    ) -> PyResult<(Vec<i64>, Vec<i64>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>)> {
        let k = self.slots.len();
        let req_wire = k * UNIFIED_WIRE_BYTES;
        let req_priv = k * UNIFIED_PRIV_DIM;
        let req_priv_bytes = req_priv.saturating_mul(std::mem::size_of::<f32>());
        if wire_ptr == 0 || wire_nbytes < req_wire {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "invalid wire buffer: ptr={wire_ptr} len={wire_nbytes} need>={req_wire}"
            )));
        }
        if priv_ptr == 0
            || priv_nfloats < req_priv
            || (priv_ptr % std::mem::align_of::<f32>()) != 0
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "invalid priv buffer: ptr={priv_ptr} align_ok={} len={priv_nfloats} need>={req_priv}",
                (priv_ptr % std::mem::align_of::<f32>()) == 0
            )));
        }
        let wire_end = wire_ptr.checked_add(req_wire).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("wire_ptr address overflow")
        })?;
        let priv_end = priv_ptr.checked_add(req_priv_bytes).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("priv_ptr address overflow")
        })?;
        if wire_ptr < priv_end && priv_ptr < wire_end {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "wire_ptr and priv_ptr memory regions must not overlap",
            ));
        }
        let mut metas = vec![EncodeMeta::default(); k];
        let slots_ptr = SyncMutPtr(self.slots.as_mut_ptr());
        let wires_ptr = SyncMutPtr(wire_ptr as *mut u8);
        let privs_ptr = SyncMutPtr(priv_ptr as *mut f32);
        let metas_ptr = SyncMutPtr(metas.as_mut_ptr());

        py.allow_threads(|| {
            WorkPool::global().run_range(k, 4, move |start, end| unsafe {
                let sp = slots_ptr;
                let wp = wires_ptr;
                let pp = privs_ptr;
                let mp = metas_ptr;
                for i in start..end {
                    let s = &mut *sp.0.add(i);
                    let w_slice = std::slice::from_raw_parts_mut(
                        wp.0.add(i * UNIFIED_WIRE_BYTES),
                        UNIFIED_WIRE_BYTES,
                    );
                    let p_slice = std::slice::from_raw_parts_mut(
                        pp.0.add(i * UNIFIED_PRIV_DIM),
                        UNIFIED_PRIV_DIM,
                    );
                    let (dt, md, act, fl, hp, mhp) = s.encode_into(w_slice, p_slice, mode_override);
                    *mp.0.add(i) = EncodeMeta {
                        dec_type: dt,
                        mode: md,
                        act,
                        floor: fl,
                        hp,
                        max_hp: mhp,
                    };
                }
            });
        });

        Ok(unpack_encode_metas(metas))
    }

    #[allow(clippy::type_complexity)]
    pub fn step_batch(
        &mut self,
        py: Python<'_>,
        actions: Vec<usize>,
    ) -> PyResult<(
        Vec<bool>,
        Vec<bool>,
        Vec<bool>,
        Vec<bool>,
        Vec<bool>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<bool>,
        Vec<(usize, CombatSnapshot)>,
    )> {
        let k = self.slots.len();
        if actions.len() != k {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                k,
                actions.len()
            )));
        }

        let mut results: Vec<SlotStepResult> = vec![SlotStepResult::default(); k];
        let slots_ptr = SyncMutPtr(self.slots.as_mut_ptr());
        let acts_ptr = SyncConstPtr(actions.as_ptr());
        let res_ptr = SyncMutPtr(results.as_mut_ptr());
        py.allow_threads(|| {
            WorkPool::global().run_range(k, 4, move |start, end| unsafe {
                let sp = slots_ptr;
                let ap = acts_ptr;
                let rp = res_ptr;
                for i in start..end {
                    let s = &mut *sp.0.add(i);
                    let a = *ap.0.add(i);
                    *rp.0.add(i) = s.step_one(a);
                }
            });
        });

        let mut is_battle_steps = Vec::with_capacity(k);
        let mut battle_overs = Vec::with_capacity(k);
        let mut battle_wons = Vec::with_capacity(k);
        let mut run_overs = Vec::with_capacity(k);
        let mut run_wons = Vec::with_capacity(k);
        let mut new_acts = Vec::with_capacity(k);
        let mut new_floors = Vec::with_capacity(k);
        let mut hps_after = Vec::with_capacity(k);
        let mut max_hps_after = Vec::with_capacity(k);
        let mut last_battle_wons = Vec::with_capacity(k);
        let mut snapshots = Vec::new();

        for (i, r) in results.into_iter().enumerate() {
            is_battle_steps.push(r.is_battle_step);
            battle_overs.push(r.battle_over);
            battle_wons.push(r.battle_won);
            run_overs.push(r.run_over);
            run_wons.push(r.run_won);
            new_acts.push(r.new_act);
            new_floors.push(r.new_floor);
            hps_after.push(r.hp_after);
            max_hps_after.push(r.max_hp_after);
            last_battle_wons.push(r.last_battle_won);
            self.auto_end_turns_total = self
                .auto_end_turns_total
                .saturating_add(r.auto_end_turns_skipped as u64);
            if let Some(snap) = r.captured_snapshot {
                snapshots.push((i, snap));
            }
            self.push_captured_side_outputs(i, r.captured_run_snapshot, r.captured_res_pair);
        }

        Ok((
            is_battle_steps,
            battle_overs,
            battle_wons,
            run_overs,
            run_wons,
            new_acts,
            new_floors,
            hps_after,
            max_hps_after,
            last_battle_wons,
            snapshots,
        ))
    }

    #[pyo3(signature = (slots, mode_override=None))]
    #[allow(clippy::type_complexity)]
    pub fn encode_active_batch<'py>(
        &mut self,
        py: Python<'py>,
        slots: Vec<usize>,
        mode_override: Option<i64>,
    ) -> PyResult<(
        Bound<'py, PyBytes>,
        Vec<f32>,
        Vec<i64>,
        Vec<i64>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
    )> {
        let k = self.slots.len();
        let m = slots.len();
        validate_unique_slot_indices(&slots, k, "encode_active_batch")?;
        let mut wire_buf = vec![0u8; m * UNIFIED_WIRE_BYTES];
        let mut priv_buf = vec![0.0f32; m * UNIFIED_PRIV_DIM];
        let mut metas = vec![EncodeMeta::default(); m];
        if m > 0 {
            let slots_ptr = SyncMutPtr(self.slots.as_mut_ptr());
            let idx_ptr = SyncConstPtr(slots.as_ptr());
            let wires_ptr = SyncMutPtr(wire_buf.as_mut_ptr());
            let privs_ptr = SyncMutPtr(priv_buf.as_mut_ptr());
            let metas_ptr = SyncMutPtr(metas.as_mut_ptr());
            py.allow_threads(|| {
                WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                    let sp = slots_ptr;
                    let ip = idx_ptr;
                    let wp = wires_ptr;
                    let pp = privs_ptr;
                    let mp = metas_ptr;
                    for pos in start..end {
                        let s_idx = *ip.0.add(pos);
                        let s = &mut *sp.0.add(s_idx);
                        let w_slice = std::slice::from_raw_parts_mut(
                            wp.0.add(pos * UNIFIED_WIRE_BYTES),
                            UNIFIED_WIRE_BYTES,
                        );
                        let p_slice = std::slice::from_raw_parts_mut(
                            pp.0.add(pos * UNIFIED_PRIV_DIM),
                            UNIFIED_PRIV_DIM,
                        );
                        let (dt, md, act, fl, hp, mhp) =
                            s.encode_into(w_slice, p_slice, mode_override);
                        *mp.0.add(pos) = EncodeMeta {
                            dec_type: dt,
                            mode: md,
                            act,
                            floor: fl,
                            hp,
                            max_hp: mhp,
                        };
                    }
                });
            });
        }

        let (dec_types, modes, acts, floors, hps, max_hps) = unpack_encode_metas(metas);
        Ok((
            PyBytes::new(py, &wire_buf),
            priv_buf,
            dec_types,
            modes,
            acts,
            floors,
            hps,
            max_hps,
        ))
    }

    pub fn step_active_batch(
        &mut self,
        py: Python<'_>,
        slots: Vec<usize>,
        actions: Vec<usize>,
    ) -> PyResult<(Vec<bool>, Vec<bool>, Vec<i32>, Vec<i32>)> {
        let k = self.slots.len();
        let m = slots.len();
        if actions.len() != m {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} actions, got {}",
                m,
                actions.len()
            )));
        }
        validate_unique_slot_indices(&slots, k, "step_active_batch")?;
        let mut results: Vec<SlotStepResult> = vec![SlotStepResult::default(); m];
        if m > 0 {
            let slots_ptr = SyncMutPtr(self.slots.as_mut_ptr());
            let idx_ptr = SyncConstPtr(slots.as_ptr());
            let acts_ptr = SyncConstPtr(actions.as_ptr());
            let res_ptr = SyncMutPtr(results.as_mut_ptr());
            py.allow_threads(|| {
                WorkPool::global().run_range(m, 4, move |start, end| unsafe {
                    let sp = slots_ptr;
                    let ip = idx_ptr;
                    let ap = acts_ptr;
                    let rp = res_ptr;
                    for pos in start..end {
                        let s_idx = *ip.0.add(pos);
                        let s = &mut *sp.0.add(s_idx);
                        let a = *ap.0.add(pos);
                        *rp.0.add(pos) = s.step_one(a);
                    }
                });
            });
        }
        let mut run_overs = Vec::with_capacity(m);
        let mut run_wons = Vec::with_capacity(m);
        let mut new_acts = Vec::with_capacity(m);
        let mut new_floors = Vec::with_capacity(m);
        for (&slot_idx, r) in slots.iter().zip(results.into_iter()) {
            run_overs.push(r.run_over);
            run_wons.push(r.run_won);
            new_acts.push(r.new_act);
            new_floors.push(r.new_floor);
            self.auto_end_turns_total = self
                .auto_end_turns_total
                .saturating_add(r.auto_end_turns_skipped as u64);
            self.push_captured_side_outputs(slot_idx, r.captured_run_snapshot, r.captured_res_pair);
        }
        Ok((run_overs, run_wons, new_acts, new_floors))
    }
}

impl RustVecUnifiedEnv {
    #[cfg(test)]
    pub(super) fn from_slots_for_test(slots: Vec<VecSlot>) -> Self {
        Self {
            slots,
            pending_run_snaps: Vec::new(),
            pending_res_pairs: Vec::new(),
            auto_end_turn: false,
            canonical_res_ref: false,
            auto_end_turns_total: 0,
        }
    }

    #[inline]
    fn push_captured_side_outputs(
        &mut self,
        slot_idx: usize,
        run_snap: Option<RunSnapshot>,
        res_pair: Option<CapturedResPair>,
    ) {
        if let Some(rsnap) = run_snap {
            // Bounded FIFO cap prevents unbounded RAM growth when `--fork-frac 0.0` does not drain snapshots.
            if self.pending_run_snaps.len() >= 256 {
                self.pending_run_snaps.remove(0);
            }
            self.pending_run_snaps.push(rsnap);
        }
        if let Some(rp) = res_pair {
            if self.pending_res_pairs.len() >= 512 {
                self.pending_res_pairs.remove(0);
            }
            self.pending_res_pairs.push((slot_idx, rp));
        }
    }
}

#[inline]
fn validate_unique_slot_indices(slots: &[usize], k: usize, caller: &str) -> PyResult<()> {
    let mut seen = vec![false; k];
    for &s_idx in slots {
        if s_idx >= k {
            return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                "slot {s_idx} out of range ({k})"
            )));
        }
        if seen[s_idx] {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "duplicate slot {s_idx} in {caller}"
            )));
        }
        seen[s_idx] = true;
    }
    Ok(())
}

#[inline]
fn unpack_encode_metas(
    metas: Vec<EncodeMeta>,
) -> (Vec<i64>, Vec<i64>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
    let k = metas.len();
    let mut dec_types = Vec::with_capacity(k);
    let mut modes = Vec::with_capacity(k);
    let mut acts = Vec::with_capacity(k);
    let mut floors = Vec::with_capacity(k);
    let mut hps = Vec::with_capacity(k);
    let mut max_hps = Vec::with_capacity(k);
    for m in metas {
        dec_types.push(m.dec_type);
        modes.push(m.mode);
        acts.push(m.act);
        floors.push(m.floor);
        hps.push(m.hp);
        max_hps.push(m.max_hp);
    }
    (dec_types, modes, acts, floors, hps, max_hps)
}

pub(super) fn validate_dst_soa_ptrs(
    dst_ptrs: &[(usize, usize)],
    total_rows: usize,
) -> PyResult<([usize; 14], [(usize, usize); 14])> {
    if dst_ptrs.len() != 14 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected 14 dst_ptrs, got {}",
            dst_ptrs.len()
        )));
    }
    let mut dst_addrs = [0usize; 14];
    let mut dst_ranges = [(0usize, 0usize); 14];
    for f in 0..14 {
        let (ptr, cap_bytes) = dst_ptrs[f];
        let req_bytes = total_rows.checked_mul(UNIFIED_WIRE_FIELD_SIZES[f]).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("dst byte size overflow")
        })?;
        if ptr == 0 || cap_bytes < req_bytes || (ptr % 4) != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "invalid dst buffer {f}: ptr={ptr} cap={cap_bytes} need>={req_bytes} align4={}",
                (ptr % 4) == 0
            )));
        }
        let end = ptr.checked_add(req_bytes).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("dst pointer overflow")
        })?;
        dst_addrs[f] = ptr;
        dst_ranges[f] = (ptr, end);
    }
    for i in 0..14 {
        let (a0, a1) = dst_ranges[i];
        for j in (i + 1)..14 {
            let (b0, b1) = dst_ranges[j];
            if a0 < b1 && b0 < a1 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "destination buffers must not overlap",
                ));
            }
        }
    }
    Ok((dst_addrs, dst_ranges))
}

/// Parallel zero-concat wire unpacker: scatters `UNIFIED_WIRE_BYTES` (17804B) episode chunks directly
/// into 14 caller-owned pinned host field buffers using the persistent Rust `WorkPool`.
/// Caller MUST keep all source chunk arrays and destination tensors alive during this synchronous call.
#[pyfunction]
pub fn unpack_wire_chunks_into_ptrs(
    py: Python<'_>,
    chunk_ptrs: Vec<(usize, usize)>,
    dst_ptrs: Vec<(usize, usize)>,
    total_rows: usize,
) -> PyResult<()> {
    if dst_ptrs.len() != 14 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected 14 dst_ptrs, got {}",
            dst_ptrs.len()
        )));
    }
    if total_rows == 0 {
        return Ok(());
    }

    let mut sum_rows = 0usize;
    let mut src_ranges: Vec<(usize, usize)> = Vec::with_capacity(chunk_ptrs.len());
    for &(ptr, rows) in &chunk_ptrs {
        if rows == 0 {
            continue;
        }
        let nbytes = rows.checked_mul(UNIFIED_WIRE_BYTES).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("chunk byte size overflow")
        })?;
        let end = ptr.checked_add(nbytes).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("chunk pointer overflow")
        })?;
        if ptr == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "null source chunk pointer",
            ));
        }
        src_ranges.push((ptr, end));
        sum_rows = sum_rows.checked_add(rows).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("total_rows overflow")
        })?;
    }
    if sum_rows != total_rows {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "chunk row sum ({sum_rows}) != total_rows ({total_rows})"
        )));
    }

    let (dst_addrs, dst_ranges) = validate_dst_soa_ptrs(&dst_ptrs, total_rows)?;
    for &(a0, a1) in &dst_ranges {
        for &(s0, s1) in &src_ranges {
            if a0 < s1 && s0 < a1 {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "source and destination buffers must not overlap",
                ));
            }
        }
    }

    let mut row_src_ptrs: Vec<usize> = Vec::with_capacity(total_rows);
    for &(ptr, rows) in &chunk_ptrs {
        for r in 0..rows {
            row_src_ptrs.push(ptr + r * UNIFIED_WIRE_BYTES);
        }
    }

    let row_src_base = SyncConstPtr(row_src_ptrs.as_ptr());
    py.allow_threads(|| {
        WorkPool::global().run_range(total_rows, 64, move |start, end| unsafe {
            let rbase = row_src_base;
            for i in start..end {
                let src = (*rbase.0.add(i)) as *const u8;
                for f in 0..14 {
                    let sz = UNIFIED_WIRE_FIELD_SIZES[f];
                    let dst = (dst_addrs[f] + i * sz) as *mut u8;
                    std::ptr::copy_nonoverlapping(src.add(UNIFIED_WIRE_FIELD_OFFS[f]), dst, sz);
                }
            }
        });
    });
    Ok(())
}

#[cfg(test)]
mod env_tests {
    use super::*;

    #[test]
    fn combat_frontier_meta_reports_hallway_elite_boss_and_non_battle() {
        // Slot 0: macro (Map), Slot 1: hallway battle, Slot 2: Elite battle, Slot 3: Boss battle
        let mut s_macro = VecSlot::new_full(101, 0, 0);
        s_macro.engine.as_mut().unwrap().phase = RunPhase::Map;
        s_macro.engine.as_mut().unwrap().active_battle = None;

        let mut s_hall = VecSlot::new_full(102, 0, 0);
        {
            let e = s_hall.engine.as_mut().unwrap();
            e.current_node_idx = None;
            e.start_battle(vec!["JawWorm".to_string()]);
            e.active_battle.as_mut().unwrap().turn = 3;
            s_hall.battle_seq = 7;
        }

        let mut s_elite = VecSlot::new_full(103, 0, 0);
        {
            let e = s_elite.engine.as_mut().unwrap();
            e.current_node_idx = None;
            e.start_battle(vec!["GremlinNob".to_string()]);
            e.active_battle.as_mut().unwrap().turn = 2;
            s_elite.battle_seq = 11;
        }

        let mut s_boss = VecSlot::new_full(104, 0, 0);
        {
            let e = s_boss.engine.as_mut().unwrap();
            let boss_idx = e.map.boss_node_idx;
            e.current_node_idx = Some(boss_idx);
            e.current_act_boss = "TheGuardian".to_string();
            e.start_battle(vec!["TheGuardian".to_string()]);
            e.active_battle.as_mut().unwrap().turn = 5;
            s_boss.battle_seq = 15;
        }

        let env = RustVecUnifiedEnv {
            slots: vec![s_macro, s_hall, s_elite, s_boss],
            pending_run_snaps: Vec::new(),
            pending_res_pairs: Vec::new(),
            auto_end_turn: false,
            canonical_res_ref: false,
            auto_end_turns_total: 0,
        };

        let (is_elite, is_boss, turns, seqs) = env.combat_frontier_meta();
        assert_eq!(is_elite, vec![false, false, true, false]);
        assert_eq!(is_boss, vec![false, false, false, true]);
        assert_eq!(turns, vec![0, 3, 2, 5]);
        assert_eq!(seqs, vec![0, 7, 11, 15]);
    }
}
