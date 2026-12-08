pub mod campfire;
pub mod card;
pub mod events;
pub mod full_run;
pub mod game;
pub mod is_tree_search;
pub mod map;
pub mod mcts;
pub mod monster;
pub mod player;
pub mod playout_policy;
pub mod playout_weights_default;
pub mod preview;
pub mod py_binding;
pub mod shop;
pub mod shop_search;
pub mod sync;
pub mod jni_bridge;
pub mod turn_planner;
pub mod vec_env;

/// Simulation fidelity epoch identifier compiled into the Rust library and
/// exposed to Python (`SIM_VERSION`) for parity/checkpoint tracking.
pub const SIM_VERSION: &str = "epoch16-fidelity-flywheel";

#[pyfunction]
pub fn engine_build_hash() -> &'static str {
    option_env!("SLAY_ENGINE_BUILD_HASH").unwrap_or("")
}

#[cfg(not(all(target_os = "windows", target_env = "gnu")))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use pyo3::prelude::*;
use py_binding::{
    batched_battle_leaves, batched_battle_mcts, batch_rollout_scores, collect_playout_expert_data,
    encode_snapshot_json, eval_leaf_value_parts, event_outcome, extract_leaf_value_features_json,
    get_leaf_value_weights, get_playout_nnue_weights, get_playout_weights, jni_search,
    learn_playout_rank_json, learn_playout_weights_json, playout_trace_json, rollout_probe_json,
    route_dp_from_edges, set_gumbel_noise, set_leaf_truncate_turns, set_leaf_value_blend,
    set_leaf_value_weights, set_playout_nnue_weights, set_playout_weights, set_search_prior_tau,
    set_search_root_mode, simulate_full_runs_parallel, step_snapshot_json, sync_battle_encode,
    sync_battle_encode_unified, sync_battle_leaves, sync_battle_mcts, sync_battle_mcts_with_outcome,
    sync_battle_search, sync_battle_step, sync_battle_turn_plan, sync_battle_valid_actions,
    CombatSnapshot, PyTransition, RunSnapshot, RustBattleEnv, RustCombatPracticeEnv, RustFullRunEnv,
    RustIsTreeSession,
};

#[pymodule]
fn sts_rust_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustBattleEnv>()?;
    m.add_class::<RustFullRunEnv>()?;
    m.add_class::<CombatSnapshot>()?;
    m.add_class::<RunSnapshot>()?;
    m.add_class::<RustCombatPracticeEnv>()?;
    m.add_class::<RustIsTreeSession>()?;
    m.add_class::<vec_env::RustVecUnifiedEnv>()?;
    m.add_class::<vec_env::RustIsTreeBatch>()?;
    m.add_class::<vec_env::RustMacroVineBatch>()?;
    m.add_class::<PyTransition>()?;
    m.add_function(wrap_pyfunction!(simulate_full_runs_parallel, m)?)?;
    m.add_function(wrap_pyfunction!(batched_battle_mcts, m)?)?;
    m.add_function(wrap_pyfunction!(batched_battle_leaves, m)?)?;
    m.add_function(wrap_pyfunction!(batch_rollout_scores, m)?)?;
    m.add_function(wrap_pyfunction!(event_outcome, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_encode, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_encode_unified, m)?)?;
    m.add_function(wrap_pyfunction!(route_dp_from_edges, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_valid_actions, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_mcts, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_mcts_with_outcome, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_leaves, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_turn_plan, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_step, m)?)?;
    m.add_function(wrap_pyfunction!(sync_battle_search, m)?)?;
    m.add_function(wrap_pyfunction!(jni_search, m)?)?;
    m.add_function(wrap_pyfunction!(step_snapshot_json, m)?)?;
    m.add_function(wrap_pyfunction!(encode_snapshot_json, m)?)?;
    m.add_function(wrap_pyfunction!(rollout_probe_json, m)?)?;
    m.add_function(wrap_pyfunction!(learn_playout_weights_json, m)?)?;
    m.add_function(wrap_pyfunction!(learn_playout_rank_json, m)?)?;
    m.add_function(wrap_pyfunction!(collect_playout_expert_data, m)?)?;
    m.add_function(wrap_pyfunction!(playout_trace_json, m)?)?;
    m.add_function(wrap_pyfunction!(set_playout_weights, m)?)?;
    m.add_function(wrap_pyfunction!(get_playout_weights, m)?)?;
    m.add_function(wrap_pyfunction!(set_playout_nnue_weights, m)?)?;
    m.add_function(wrap_pyfunction!(get_playout_nnue_weights, m)?)?;
    m.add_function(wrap_pyfunction!(set_leaf_value_weights, m)?)?;
    m.add_function(wrap_pyfunction!(get_leaf_value_weights, m)?)?;
    m.add_function(wrap_pyfunction!(set_leaf_value_blend, m)?)?;
    m.add_function(wrap_pyfunction!(set_leaf_truncate_turns, m)?)?;
    m.add_function(wrap_pyfunction!(eval_leaf_value_parts, m)?)?;
    m.add_function(wrap_pyfunction!(extract_leaf_value_features_json, m)?)?;
    m.add_function(wrap_pyfunction!(set_search_root_mode, m)?)?;
    m.add_function(wrap_pyfunction!(set_search_prior_tau, m)?)?;
    m.add_function(wrap_pyfunction!(set_gumbel_noise, m)?)?;
    m.add_function(wrap_pyfunction!(vec_env::unpack_wire_chunks_into_ptrs, m)?)?;
    m.add_function(wrap_pyfunction!(engine_build_hash, m)?)?;
    m.add("SIM_VERSION", SIM_VERSION)?;
    m.add("BUILD_HASH", engine_build_hash())?;
    Ok(())
}

#[cfg(test)]
mod lib_tests {
    use super::*;

    #[test]
    fn epoch16_sim_version_and_deterministic_build_hash() {
        assert_eq!(SIM_VERSION, "epoch16-fidelity-flywheel");
        let bh = engine_build_hash();
        assert_eq!(bh.len(), 32, "BUILD_HASH must be 32 lowercase hex chars, got {bh:?}");
        assert!(
            bh.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f')),
            "BUILD_HASH must be lowercase hex, got {bh:?}"
        );
    }
}

