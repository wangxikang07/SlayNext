use std::collections::HashMap;

use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::game::ACTION_SPACE_SIZE;
use crate::is_tree_search::{IsTreeConfig, IsTreeSession};
use crate::preview::{CombatRunContext, UNIFIED_WIRE_BYTES};
use crate::py_binding::WorkPool;

use super::env::RustVecUnifiedEnv;
use super::slot::{battle_encounter_label, resolve_slot_sims};
use super::{bytes_to_f32_vec, SyncConstPtr, SyncMutPtr};

struct CachedTreeSlot {
    mode: i64,
    act: usize,
    floor: usize,
    encounter: String,
    last_action: usize,
    session: IsTreeSession,
}

#[inline]
fn is_tree_reuse_cfg_match(cached_cfg: &IsTreeConfig, cfg: &IsTreeConfig) -> bool {
    cached_cfg.leaf_eval_mode == cfg.leaf_eval_mode
        && cached_cfg.enable_dag == cfg.enable_dag
        && cached_cfg.auto_end_turn == cfg.auto_end_turn
        && cached_cfg.reuse_mode == cfg.reuse_mode
        && cached_cfg.pub_res_at_terminal == cfg.pub_res_at_terminal
        && cached_cfg.unified_vpub_terminal == cfg.unified_vpub_terminal
        && (cached_cfg.vpub_rel_dv_eps - cfg.vpub_rel_dv_eps).abs() < 1e-6
        && (cached_cfg.res_delta_scale - cfg.res_delta_scale).abs() < 1e-6
}

/// Batched Rust-parallel IS-Tree session pool for lockstep multi-thread CPU expansion + batched GPU eval.
#[pyclass]
pub struct RustIsTreeBatch {
    sessions: Vec<IsTreeSession>,
    active_slots: Vec<usize>,
    active_meta: Vec<(i64, usize, usize, String)>,
    reuse_enabled: bool,
    cached_by_slot: HashMap<usize, CachedTreeSlot>,
    last_reuse_hits: usize,
    total_reuse_hits: usize,
}

#[pymethods]
impl RustIsTreeBatch {
    #[new]
    pub fn new() -> Self {
        Self {
            sessions: Vec::new(),
            active_slots: Vec::new(),
            active_meta: Vec::new(),
            reuse_enabled: false,
            cached_by_slot: HashMap::new(),
            last_reuse_hits: 0,
            total_reuse_hits: 0,
        }
    }

    pub fn __len__(&self) -> usize {
        self.sessions.len()
    }

    pub fn clear(&mut self) {
        self.sessions.clear();
        self.active_slots.clear();
        self.active_meta.clear();
    }

    pub fn clear_reuse_cache(&mut self) {
        self.cached_by_slot.clear();
        self.last_reuse_hits = 0;
        self.total_reuse_hits = 0;
    }

    pub fn last_reuse_hits(&self) -> usize {
        self.last_reuse_hits
    }

    pub fn total_reuse_hits(&self) -> usize {
        self.total_reuse_hits
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        vec,
        slots,
        n_sims,
        seeds,
        root_logits_bytes,
        root_values_bytes,
        kl_beta=0.02,
        uncertainty_gate=0.98,
        leaf_mode=1,
        auto_end_turn=true,
        enable_dag=false,
        max_root_actions=4,
        hall_sims=None,
        elite_sims=None,
        boss_sims=None,
        sims_override=None,
        res_delta_scale=0.0,
        reuse_tree=false,
        reuse_mode=1,
        pub_res_at_terminal=false,
        unified_vpub_terminal=false,
        vpub_rel_dv_eps=0.0,
        gate_temp=1.0,
    ))]
    pub fn spawn_from_vec(
        &mut self,
        py: Python<'_>,
        vec: &RustVecUnifiedEnv,
        slots: Vec<usize>,
        n_sims: usize,
        seeds: Vec<u64>,
        root_logits_bytes: &[u8],
        root_values_bytes: &[u8],
        kl_beta: f32,
        uncertainty_gate: f32,
        leaf_mode: i64,
        auto_end_turn: bool,
        enable_dag: bool,
        max_root_actions: usize,
        hall_sims: Option<usize>,
        elite_sims: Option<usize>,
        boss_sims: Option<usize>,
        sims_override: Option<Vec<usize>>,
        res_delta_scale: f32,
        reuse_tree: bool,
        reuse_mode: u8,
        pub_res_at_terminal: bool,
        unified_vpub_terminal: bool,
        vpub_rel_dv_eps: f32,
        gate_temp: f32,
    ) -> PyResult<usize> {
        let m = slots.len();
        self.reuse_enabled = reuse_tree;
        self.last_reuse_hits = 0;
        if !reuse_tree && !self.cached_by_slot.is_empty() {
            self.cached_by_slot.clear();
        }
        if m == 0 {
            return Ok(self.sessions.len());
        }
        if seeds.len() != m {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} seeds, got {}",
                m,
                seeds.len()
            )));
        }
        if let Some(ref ov) = sims_override {
            if ov.len() != m {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "expected {} sims_override entries, got {}",
                    m,
                    ov.len()
                )));
            }
        }
        if root_logits_bytes.len() != m * ACTION_SPACE_SIZE * 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} root_logits bytes, got {}",
                m * ACTION_SPACE_SIZE * 4,
                root_logits_bytes.len()
            )));
        }
        if root_values_bytes.len() != m * 4 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} root_values bytes, got {}",
                m * 4,
                root_values_bytes.len()
            )));
        }

        // Validate all slots up front before releasing GIL
        for &slot in &slots {
            let s = vec.slots.get(slot).ok_or_else(|| {
                pyo3::exceptions::PyIndexError::new_err(format!("slot {slot} out of range"))
            })?;
            if s.mode == 0 {
                if s.practice.is_none() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "practice slot missing game",
                    ));
                }
            } else {
                let eng = s.engine.as_ref().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("full-run slot missing engine")
                })?;
                if eng.active_battle.is_none() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "full-run slot not in combat",
                    ));
                }
            }
        }

        let per_slot_sims: Vec<usize> = if let Some(ov) = sims_override {
            ov
        } else if hall_sims.is_some() || elite_sims.is_some() || boss_sims.is_some() {
            slots
                .iter()
                .map(|&slot| resolve_slot_sims(&vec.slots[slot], n_sims, hall_sims, elite_sims, boss_sims))
                .collect()
        } else {
            vec![n_sims; m]
        };

        let logits_all = bytes_to_f32_vec(root_logits_bytes);
        let values_all = bytes_to_f32_vec(root_values_bytes);

        let base_idx = self.sessions.len();
        let mut base_cfg = IsTreeConfig::default();
        base_cfg.n_sims = n_sims;
        base_cfg.max_root_actions = max_root_actions.max(2);
        base_cfg.kl_beta = kl_beta;
        base_cfg.uncertainty_gate = uncertainty_gate;
        base_cfg.leaf_eval_mode = leaf_mode;
        base_cfg.auto_end_turn = auto_end_turn;
        base_cfg.enable_dag = enable_dag;
        base_cfg.res_delta_scale = if res_delta_scale.is_finite() && res_delta_scale > 0.0 {
            res_delta_scale.clamp(0.0, 2.5)
        } else {
            0.0
        };
        base_cfg.reuse_mode = reuse_mode;
        base_cfg.pub_res_at_terminal = pub_res_at_terminal && leaf_mode != 0;
        base_cfg.unified_vpub_terminal = unified_vpub_terminal;
        base_cfg.vpub_rel_dv_eps = if vpub_rel_dv_eps.is_finite() && vpub_rel_dv_eps > 0.0 {
            vpub_rel_dv_eps.clamp(0.0, 2.0)
        } else {
            0.0
        };
        base_cfg.gate_temp = if gate_temp.is_finite() {
            gate_temp.max(0.05)
        } else {
            1.0
        };

        let slot_meta: Vec<(i64, usize, usize, String)> = slots
            .iter()
            .map(|&slot| {
                let s = &vec.slots[slot];
                if s.mode == 0 {
                    let g = s.practice.as_ref().unwrap();
                    (0i64, s.practice_act, s.practice_floor, battle_encounter_label(g))
                } else {
                    let eng = s.engine.as_ref().unwrap();
                    let g = eng.active_battle.as_ref().unwrap();
                    (1i64, eng.act, eng.current_floor, battle_encounter_label(g))
                }
            })
            .collect();

        let mut prev_candidates: Vec<Option<CachedTreeSlot>> = if reuse_tree {
            slots
                .iter()
                .map(|&slot| self.cached_by_slot.remove(&slot))
                .collect()
        } else {
            (0..m).map(|_| None).collect()
        };
        let mut reused_flags: Vec<u8> = vec![0u8; m];
        let mut built: Vec<Option<IsTreeSession>> = (0..m).map(|_| None).collect();
        let mut errs: Vec<Option<String>> = vec![None; m];
        let vec_slots_ptr = SyncConstPtr(vec.slots.as_ptr());
        let slots_idx_ptr = SyncConstPtr(slots.as_ptr());
        let meta_ptr = SyncConstPtr(slot_meta.as_ptr());
        let sims_ptr = SyncConstPtr(per_slot_sims.as_ptr());
        let seeds_ptr = SyncConstPtr(seeds.as_ptr());
        let logits_ptr = SyncConstPtr(logits_all.as_ptr());
        let values_ptr = SyncConstPtr(values_all.as_ptr());
        let prev_ptr = SyncMutPtr(prev_candidates.as_mut_ptr());
        let reused_ptr = SyncMutPtr(reused_flags.as_mut_ptr());
        let built_ptr = SyncMutPtr(built.as_mut_ptr());
        let errs_ptr = SyncMutPtr(errs.as_mut_ptr());

        py.allow_threads(|| {
            WorkPool::global().run_range(m, 2, move |start, end| unsafe {
                let vsp = vec_slots_ptr;
                let sip = slots_idx_ptr;
                let mtp = meta_ptr;
                let smp = sims_ptr;
                let sdp = seeds_ptr;
                let lgp = logits_ptr;
                let vlp = values_ptr;
                let pvp = prev_ptr;
                let rfp = reused_ptr;
                let btp = built_ptr;
                let erp = errs_ptr;
                for i in start..end {
                    let slot = *sip.0.add(i);
                    let s = &*vsp.0.add(slot);
                    let (cur_mode, cur_act, cur_floor, ref cur_enc) = *mtp.0.add(i);
                    let mut cfg = base_cfg;
                    cfg.n_sims = *smp.0.add(i);
                    let l_slice = std::slice::from_raw_parts(
                        lgp.0.add(i * ACTION_SPACE_SIZE),
                        ACTION_SPACE_SIZE,
                    );
                    let val_i = *vlp.0.add(i);
                    let seed_i = *sdp.0.add(i);

                    let mut reused_sess: Option<IsTreeSession> = None;
                    if reuse_tree {
                        if let Some(mut cached) = (*pvp.0.add(i)).take() {
                            let cfg_match = is_tree_reuse_cfg_match(&cached.session.config, &cfg);
                            let fight_match = cached.mode == cur_mode
                                && cached.act == cur_act
                                && cached.floor == cur_floor
                                && cached.encounter == *cur_enc;
                            if cfg_match && fight_match {
                                cached.session.config.kl_beta = cfg.kl_beta;
                                cached.session.config.uncertainty_gate = cfg.uncertainty_gate;
                                cached.session.config.max_root_actions = cfg.max_root_actions;
                                cached.session.config.gate_temp = cfg.gate_temp;
                                let g_ref = if s.mode == 0 {
                                    s.practice.as_ref().unwrap()
                                } else {
                                    s.engine.as_ref().unwrap().active_battle.as_ref().unwrap()
                                };
                                if cached.session.try_re_root(
                                    cached.last_action,
                                    g_ref.clone(),
                                    l_slice,
                                    val_i,
                                    cfg.n_sims,
                                    seed_i,
                                ) {
                                    *rfp.0.add(i) = 1;
                                    reused_sess = Some(cached.session);
                                }
                            }
                        }
                    }

                    if let Some(sess) = reused_sess {
                        *btp.0.add(i) = Some(sess);
                        continue;
                    }

                    let mut sess = if s.mode == 0 {
                        let g = s.practice.as_ref().unwrap();
                        IsTreeSession::new_with_combat_ctx(g.clone(), None, cfg, seed_i)
                    } else {
                        let eng = s.engine.as_ref().unwrap();
                        let g = eng.active_battle.as_ref().unwrap();
                        let ctx = if cfg.leaf_eval_mode == 0 {
                            None
                        } else {
                            Some(CombatRunContext::from_full_run(eng))
                        };
                        IsTreeSession::new_with_combat_ctx(g.clone(), ctx, cfg, seed_i)
                    };
                    if let Err(e) = sess.set_root_prior(l_slice, val_i) {
                        *erp.0.add(i) = Some(e);
                    } else {
                        *btp.0.add(i) = Some(sess);
                    }
                }
            });
        });

        for e in errs.into_iter().flatten() {
            return Err(pyo3::exceptions::PyValueError::new_err(e));
        }
        let hits = reused_flags.iter().filter(|&&f| f != 0).count();
        self.last_reuse_hits = hits;
        self.total_reuse_hits = self.total_reuse_hits.saturating_add(hits);

        self.sessions.reserve(m);
        self.active_slots.reserve(m);
        self.active_meta.reserve(m);
        for ((slot, meta), s_opt) in slots
            .into_iter()
            .zip(slot_meta.into_iter())
            .zip(built.into_iter())
        {
            if let Some(sess) = s_opt {
                self.sessions.push(sess);
                self.active_slots.push(slot);
                self.active_meta.push(meta);
            }
        }
        Ok(base_idx)
    }

    pub fn next_wave<'py>(
        &mut self,
        py: Python<'py>,
        max_batch: usize,
    ) -> (Bound<'py, PyBytes>, usize, Vec<usize>, Vec<usize>) {
        let active: Vec<usize> = self
            .sessions
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if !s.is_done() { Some(i) } else { None })
            .collect();
        if active.is_empty() {
            return (PyBytes::new(py, &[]), 0, Vec::new(), Vec::new());
        }
        let per_sess_lim = (max_batch.max(1) / active.len().max(1)).clamp(1, 8);
        let mut per_session_wires: Vec<Vec<Vec<u8>>> = vec![Vec::new(); active.len()];
        let sess_ptr = SyncMutPtr(self.sessions.as_mut_ptr());
        let act_ptr = SyncConstPtr(active.as_ptr());
        let out_ptr = SyncMutPtr(per_session_wires.as_mut_ptr());

        py.allow_threads(|| {
            WorkPool::global().run_range(active.len(), 2, move |start, end| unsafe {
                let sp = sess_ptr;
                let ap = act_ptr;
                let op = out_ptr;
                for pos in start..end {
                    let s_idx = *ap.0.add(pos);
                    let sess = &mut *sp.0.add(s_idx);
                    *op.0.add(pos) = sess.next_leaf_batch(per_sess_lim);
                }
            });
        });

        let mut pending_indices = Vec::new();
        let mut pending_counts = Vec::new();
        let mut total_leaves = 0usize;
        for (pos, wires) in per_session_wires.iter().enumerate() {
            if !wires.is_empty() {
                pending_indices.push(active[pos]);
                pending_counts.push(wires.len());
                total_leaves += wires.len();
            }
        }
        let mut flat_wires = Vec::with_capacity(total_leaves * UNIFIED_WIRE_BYTES);
        for wires in per_session_wires {
            for w in wires {
                flat_wires.extend_from_slice(&w);
            }
        }
        (
            PyBytes::new(py, &flat_wires),
            total_leaves,
            pending_indices,
            pending_counts,
        )
    }

    pub fn apply_wave(
        &mut self,
        py: Python<'_>,
        pending_indices: Vec<usize>,
        pending_counts: Vec<usize>,
        logits_bytes: &[u8],
        values_bytes: &[u8],
    ) -> PyResult<()> {
        self.apply_wave_with_res(
            py,
            pending_indices,
            pending_counts,
            logits_bytes,
            values_bytes,
            None,
        )
    }

    #[pyo3(signature = (pending_indices, pending_counts, logits_bytes, values_bytes, res_values_bytes=None))]
    pub fn apply_wave_with_res(
        &mut self,
        py: Python<'_>,
        pending_indices: Vec<usize>,
        pending_counts: Vec<usize>,
        logits_bytes: &[u8],
        values_bytes: &[u8],
        res_values_bytes: Option<&[u8]>,
    ) -> PyResult<()> {
        if pending_indices.len() != pending_counts.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "pending_indices and pending_counts length mismatch",
            ));
        }
        if pending_indices.is_empty() {
            return Ok(());
        }

        let n_sess = self.sessions.len();
        let mut seen = vec![false; n_sess];
        let mut items: Vec<(usize, usize, usize)> = Vec::with_capacity(pending_indices.len());
        let mut total_leaves = 0usize;
        for (&s_idx, &cnt) in pending_indices.iter().zip(pending_counts.iter()) {
            if s_idx >= n_sess {
                return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                    "session index {s_idx} out of range ({n_sess})"
                )));
            }
            if seen[s_idx] {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "duplicate session index {s_idx} in apply_wave"
                )));
            }
            seen[s_idx] = true;
            items.push((s_idx, total_leaves, cnt));
            total_leaves = total_leaves.checked_add(cnt).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("pending_counts sum overflow")
            })?;
        }
        let exp_logits_bytes = total_leaves
            .checked_mul(ACTION_SPACE_SIZE)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("logits byte length overflow")
            })?;
        if logits_bytes.len() != exp_logits_bytes {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} logits bytes, got {}",
                exp_logits_bytes,
                logits_bytes.len()
            )));
        }
        let exp_values_bytes = total_leaves.checked_mul(4).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("values byte length overflow")
        })?;
        if values_bytes.len() != exp_values_bytes {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "expected {} values bytes, got {}",
                exp_values_bytes,
                values_bytes.len()
            )));
        }
        let res_values_opt: Option<Vec<f32>> = if let Some(rb) = res_values_bytes {
            if rb.is_empty() {
                None
            } else if rb.len() != exp_values_bytes {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "expected {} res_values bytes, got {}",
                    exp_values_bytes,
                    rb.len()
                )));
            } else {
                Some(bytes_to_f32_vec(rb))
            }
        } else {
            None
        };

        let logits = bytes_to_f32_vec(logits_bytes);
        let values = bytes_to_f32_vec(values_bytes);
        let mut errs: Vec<Option<String>> = vec![None; items.len()];
        let sess_ptr = SyncMutPtr(self.sessions.as_mut_ptr());
        let items_ptr = SyncConstPtr(items.as_ptr());
        let logits_ptr = SyncConstPtr(logits.as_ptr());
        let values_ptr = SyncConstPtr(values.as_ptr());
        let res_ptr_opt: Option<SyncConstPtr<f32>> =
            res_values_opt.as_ref().map(|v| SyncConstPtr(v.as_ptr()));
        let errs_ptr = SyncMutPtr(errs.as_mut_ptr());

        py.allow_threads(|| {
            WorkPool::global().run_range(items.len(), 2, move |start, end| unsafe {
                let sp = sess_ptr;
                let itp = items_ptr;
                let lgp = logits_ptr;
                let vlp = values_ptr;
                let erp = errs_ptr;
                for pos in start..end {
                    let (s_idx, leaf_start, count) = *itp.0.add(pos);
                    let sess = &mut *sp.0.add(s_idx);
                    let l_slice = std::slice::from_raw_parts(
                        lgp.0.add(leaf_start * ACTION_SPACE_SIZE),
                        count * ACTION_SPACE_SIZE,
                    );
                    let v_slice = std::slice::from_raw_parts(vlp.0.add(leaf_start), count);
                    let r_slice = res_ptr_opt
                        .as_ref()
                        .map(|rp| std::slice::from_raw_parts(rp.0.add(leaf_start), count));
                    if let Err(e) = sess.apply_leaf_eval_ex(l_slice, v_slice, r_slice) {
                        *erp.0.add(pos) = Some(e);
                    }
                }
            });
        });

        for e in errs.into_iter().flatten() {
            return Err(pyo3::exceptions::PyValueError::new_err(e));
        }
        Ok(())
    }

    pub fn finish_all<'py>(&mut self, py: Python<'py>) -> (Bound<'py, PyBytes>, Vec<usize>) {
        let n = self.sessions.len();
        let mut pi_bytes = Vec::with_capacity(n * ACTION_SPACE_SIZE * 4);
        let mut best_actions = Vec::with_capacity(n);
        let sessions = std::mem::take(&mut self.sessions);
        let slots = std::mem::take(&mut self.active_slots);
        let metas = std::mem::take(&mut self.active_meta);
        let reuse = self.reuse_enabled;
        for ((sess, slot), (mode, act, floor, encounter)) in sessions
            .into_iter()
            .zip(slots.into_iter())
            .zip(metas.into_iter())
        {
            let res = sess.finish();
            best_actions.push(res.best_action);
            for &p in &res.root_pi {
                pi_bytes.extend_from_slice(&p.to_le_bytes());
            }
            if reuse && !res.gate_skipped && res.best_action != crate::game::ACTION_END_TURN {
                self.cached_by_slot.insert(
                    slot,
                    CachedTreeSlot {
                        mode,
                        act,
                        floor,
                        encounter,
                        last_action: res.best_action,
                        session: sess,
                    },
                );
            }
        }
        (PyBytes::new(py, &pi_bytes), best_actions)
    }

    #[allow(clippy::type_complexity)]
    pub fn finish_all_stats<'py>(
        &mut self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Vec<usize>,
        Vec<f32>,
        Vec<usize>,
        Vec<bool>,
    ) {
        let n = self.sessions.len();
        let mut pi_bytes = Vec::with_capacity(n * ACTION_SPACE_SIZE * 4);
        let mut best_actions = Vec::with_capacity(n);
        let mut root_qs = Vec::with_capacity(n);
        let mut sims_executed = Vec::with_capacity(n);
        let mut gate_skipped = Vec::with_capacity(n);
        let sessions = std::mem::take(&mut self.sessions);
        let slots = std::mem::take(&mut self.active_slots);
        let metas = std::mem::take(&mut self.active_meta);
        let reuse = self.reuse_enabled;
        for ((sess, slot), (mode, act, floor, encounter)) in sessions
            .into_iter()
            .zip(slots.into_iter())
            .zip(metas.into_iter())
        {
            let res = sess.finish();
            best_actions.push(res.best_action);
            root_qs.push(res.root_q);
            sims_executed.push(res.sims_executed);
            gate_skipped.push(res.gate_skipped);
            for &p in &res.root_pi {
                pi_bytes.extend_from_slice(&p.to_le_bytes());
            }
            if reuse && !res.gate_skipped && res.best_action != crate::game::ACTION_END_TURN {
                self.cached_by_slot.insert(
                    slot,
                    CachedTreeSlot {
                        mode,
                        act,
                        floor,
                        encounter,
                        last_action: res.best_action,
                        session: sess,
                    },
                );
            }
        }
        (
            PyBytes::new(py, &pi_bytes),
            best_actions,
            root_qs,
            sims_executed,
            gate_skipped,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_cfg_match_rejects_vpub_rel_dv_eps_mismatch() {
        let mut a = IsTreeConfig::default();
        a.unified_vpub_terminal = true;
        a.vpub_rel_dv_eps = 0.0;
        let mut b = a;
        assert!(is_tree_reuse_cfg_match(&a, &b));
        b.vpub_rel_dv_eps = 0.20;
        assert!(!is_tree_reuse_cfg_match(&a, &b));
    }
}
