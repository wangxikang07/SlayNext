// PyO3 Python bindings for Rust Game Engine, MCTS, and Full-Run Dungeon Map.

use crate::card::{Card, CardId};
use crate::full_run::{FullRunEngine, RunPhase};
use crate::game::{Game, OBS_DIM, ACTION_SPACE_SIZE, ACTION_END_TURN};
use crate::mcts::RustMCTS;
use crate::preview::{
    encode_unified_combat, encode_unified_macro, UnifiedFrameRust, UNIFIED_CAND_FEAT_DIM,
    UNIFIED_N_CANDS, UNIFIED_N_CORE, UNIFIED_N_POOLS, UNIFIED_POOL_CAP, UNIFIED_POOL_FEAT_DIM,
    UNIFIED_TOK_FEAT_DIM, UNIFIED_WIRE_BYTES,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use rand::seq::SliceRandom;
use rand::RngCore;
use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[pyclass]
#[derive(Clone)]
pub struct RunSnapshot {
    pub(crate) engine: FullRunEngine,
    #[pyo3(get)]
    pub act: usize,
    #[pyo3(get)]
    pub floor: usize,
    #[pyo3(get)]
    pub bucket: String,
    #[pyo3(get)]
    pub target_floor: usize,
    #[pyo3(get)]
    pub killer_encounter: String,
    #[pyo3(get)]
    pub is_death_backtrack: bool,
}

impl RunSnapshot {
    pub fn with_meta(
        engine: FullRunEngine,
        bucket: String,
        target_floor: usize,
        killer_encounter: String,
        is_death_backtrack: bool,
    ) -> Self {
        let act = engine.act;
        let floor = engine.current_floor;
        Self {
            engine,
            act,
            floor,
            bucket,
            target_floor,
            killer_encounter,
            is_death_backtrack,
        }
    }
}

#[pyclass]
#[derive(Clone, Debug)]
pub struct PyTransition {
    #[pyo3(get)]
    pub obs: Vec<f32>,
    #[pyo3(get)]
    pub mask: Vec<f32>,
    #[pyo3(get)]
    pub action: usize,
    #[pyo3(get)]
    pub old_logp: f32,
    #[pyo3(get)]
    pub reward: f32,
    #[pyo3(get)]
    pub value: f32,
    #[pyo3(get)]
    pub done: bool,
    /// 0=battle 1=map 2=campfire 3=event 4=card_reward 5=shop
    #[pyo3(get)]
    pub phase: u8,
    /// Full 66-dim MCTS visit distribution (battle); all-zero for macro samples.
    #[pyo3(get)]
    pub mcts_dist: Vec<f32>,
}

#[pyfunction]
#[pyo3(signature = (event_name, choice, hp, max_hp, gold, deck_names, seed=0, ascension_level=0))]
pub fn event_outcome(
    py: Python<'_>,
    event_name: String,
    choice: usize,
    hp: i32,
    max_hp: i32,
    gold: i32,
    deck_names: Vec<String>,
    seed: u64,
    ascension_level: u8,
) -> Option<(i32, i32, i32, Vec<(String, bool)>, Vec<String>)> {
    py.allow_threads(|| {
        crate::events::event_outcome_with_ascension(
            &event_name,
            choice,
            hp,
            max_hp,
            gold,
            &deck_names,
            seed,
            ascension_level,
        )
    })
}

#[pyfunction]
#[pyo3(signature = (n_runs=24, mcts_sims=50, base_seed=0, shaping_coef=0.02))]
pub fn simulate_full_runs_parallel(
    py: Python<'_>,
    n_runs: usize,
    mcts_sims: usize,
    base_seed: u64,
    shaping_coef: f32,
) -> PyResult<(Vec<PyTransition>, f32, f32, f32, usize)> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(n_runs)
        .max(1);
    let runs_per_thread = (n_runs + num_threads - 1) / num_threads;

    let results: Vec<(Vec<crate::full_run::TrajectoryStep>, crate::full_run::RunSummary)> =
        py.allow_threads(|| {
            let mut handles = Vec::with_capacity(num_threads);
            let all_indices: Vec<usize> = (0..n_runs).collect();

            for chunk in all_indices.chunks(runs_per_thread) {
                let chunk_vec = chunk.to_vec();
                let handle = std::thread::spawn(move || {
                    let mut thread_res = Vec::with_capacity(chunk_vec.len());
                    for i in chunk_vec {
                        let seed = base_seed.wrapping_add(i as u64 * 10007);
                        let mut engine = FullRunEngine::new(seed);
                        engine.shaping_coef = shaping_coef;
                        thread_res.push(engine.run_full_trajectory(mcts_sims));
                    }
                    thread_res
                });
                handles.push(handle);
            }

            let mut all_res = Vec::with_capacity(n_runs);
            for h in handles {
                if let Ok(res) = h.join() {
                    all_res.extend(res);
                }
            }
            all_res
        });

    let mut py_transitions = Vec::with_capacity(results.len() * 40);
    let mut total_floors = 0;
    let mut act1_clears = 0;
    let mut wins = 0;
    let mut total_steps = 0;

    for (steps, summary) in results {
        total_floors += summary.final_floor;
        if summary.act1_clear {
            act1_clears += 1;
        }
        if summary.won {
            wins += 1;
        }
        total_steps += summary.total_steps;

        for step in steps {
            let chosen_p = step.mcts_dist.get(step.action).copied().unwrap_or(0.0);
            let old_logp = if chosen_p > 1e-6 { chosen_p.ln() } else { -6.0 };
            py_transitions.push(PyTransition {
                obs: step.obs.to_vec(),
                mask: step.mask.to_vec(),
                action: step.action,
                old_logp,
                reward: step.reward,
                value: step.value_estimate,
                done: step.done,
                phase: step.phase,
                mcts_dist: step.mcts_dist.to_vec(),
            });
        }
    }

    let n = n_runs.max(1) as f32;
    let avg_floor = total_floors as f32 / n;
    let act1_rate = (act1_clears as f32 / n) * 100.0;
    let win_rate = (wins as f32 / n) * 100.0;

    Ok((py_transitions, avg_floor, act1_rate, win_rate, total_steps))
}

/// A single lock-step MCTS job: raw pointer into an env's active battle.
/// Safety: each job points at a distinct battle owned by a RustFullRunEnv whose
/// PyRefMut borrow is kept alive for the whole duration of the scope.
#[derive(Clone, Copy)]
struct MctsJob {
    battle: *mut Game,
    seed: u64,
}
unsafe impl Send for MctsJob {}

impl MctsJob {
    /// By-value accessor so closures capture the whole (Send) job rather than
    /// the raw !Send pointer field via disjoint capture analysis.
    #[inline]
    fn battle_ptr(self) -> *mut Game {
        self.battle
    }
}

pub(crate) struct PoolQueue {
    queue: std::collections::VecDeque<Box<dyn FnOnce() + Send + 'static>>,
    shutdown: bool,
}

struct ActiveRangeJob {
    total: usize,
    grain: usize,
    next: std::sync::atomic::AtomicUsize,
    panicked: std::sync::atomic::AtomicBool,
    trampoline: unsafe fn(*const u8, usize, usize),
    ctx: *const u8,
}

struct RangeDispatcher {
    call_lock: std::sync::Mutex<()>,
    epoch: std::sync::atomic::AtomicU64, // even = idle, odd = active
    active_workers: std::sync::atomic::AtomicUsize,
    job: std::cell::UnsafeCell<Option<ActiveRangeJob>>,
}
unsafe impl Send for RangeDispatcher {}
unsafe impl Sync for RangeDispatcher {}

pub(crate) struct WorkPool {
    shared: std::sync::Arc<(std::sync::Mutex<PoolQueue>, std::sync::Condvar)>,
    has_batch: std::sync::Arc<std::sync::atomic::AtomicBool>,
    range: std::sync::Arc<RangeDispatcher>,
}

struct RangeCleanup<'a> {
    pool: &'a WorkPool,
    done_epoch: u64,
}

impl Drop for RangeCleanup<'_> {
    fn drop(&mut self) {
        self.pool
            .range
            .epoch
            .store(self.done_epoch, std::sync::atomic::Ordering::SeqCst);
        while self
            .pool
            .range
            .active_workers
            .load(std::sync::atomic::Ordering::SeqCst)
            > 0
        {
            std::hint::spin_loop();
        }
        unsafe {
            *self.pool.range.job.get() = None;
        }
    }
}

impl WorkPool {
    fn run_worker_range(range: &RangeDispatcher, expected_epoch: u64) {
        use std::sync::atomic::Ordering;
        range.active_workers.fetch_add(1, Ordering::SeqCst);
        if range.epoch.load(Ordering::SeqCst) == expected_epoch {
            if let Some(ref job) = unsafe { &*range.job.get() } {
                loop {
                    if job.panicked.load(Ordering::Acquire) {
                        break;
                    }
                    let start = job.next.fetch_add(job.grain, Ordering::Relaxed);
                    if start >= job.total {
                        break;
                    }
                    let end = (start + job.grain).min(job.total);
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                        (job.trampoline)(job.ctx, start, end);
                    }))
                    .is_err()
                    {
                        job.panicked.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        }
        range.active_workers.fetch_sub(1, Ordering::SeqCst);
    }

    pub(crate) fn global() -> &'static Self {
        static POOL: std::sync::OnceLock<WorkPool> = std::sync::OnceLock::new();
        POOL.get_or_init(|| {
            let n_workers = std::env::var("STS_WORKPOOL_THREADS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(8)
                })
                .clamp(1, 16);
            let shared = std::sync::Arc::new((
                std::sync::Mutex::new(PoolQueue {
                    queue: std::collections::VecDeque::new(),
                    shutdown: false,
                }),
                std::sync::Condvar::new(),
            ));
            let has_batch = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let range = std::sync::Arc::new(RangeDispatcher {
                call_lock: std::sync::Mutex::new(()),
                epoch: std::sync::atomic::AtomicU64::new(0),
                active_workers: std::sync::atomic::AtomicUsize::new(0),
                job: std::cell::UnsafeCell::new(None),
            });
            for i in 0..n_workers {
                let s = std::sync::Arc::clone(&shared);
                let hb = std::sync::Arc::clone(&has_batch);
                let rg = std::sync::Arc::clone(&range);
                let _ = std::thread::Builder::new()
                    .name(format!("sts-worker-{}", i))
                    .spawn(move || {
                        use std::sync::atomic::Ordering;
                        let mut last_seen_ep: u64 = 0;
                        let mut spin_budget: u32 = 0;
                        loop {
                            let ep = rg.epoch.load(Ordering::Acquire);
                            if (ep & 1) == 1 && ep != last_seen_ep {
                                last_seen_ep = ep;
                                Self::run_worker_range(&rg, ep);
                                spin_budget = 256;
                                continue;
                            }
                            if spin_budget > 0 {
                                spin_budget -= 1;
                                std::hint::spin_loop();
                                if !hb.load(Ordering::Relaxed) {
                                    continue;
                                }
                            }
                            let task = {
                                let (lock, cv) = &*s;
                                let mut guard = match lock.lock() {
                                    Ok(g) => g,
                                    Err(p) => p.into_inner(),
                                };
                                loop {
                                    if let Some(t) = guard.queue.pop_front() {
                                        hb.store(!guard.queue.is_empty(), Ordering::Relaxed);
                                        break Some(t);
                                    }
                                    let ep_now = rg.epoch.load(Ordering::Acquire);
                                    if (ep_now & 1) == 1 && ep_now != last_seen_ep {
                                        break None;
                                    }
                                    if guard.shutdown {
                                        return;
                                    }
                                    guard = match cv.wait(guard) {
                                        Ok(g) => g,
                                        Err(p) => p.into_inner(),
                                    };
                                }
                            };
                            if let Some(f) = task {
                                f();
                                spin_budget = 256;
                                continue;
                            }
                            let ep_now = rg.epoch.load(Ordering::Acquire);
                            if (ep_now & 1) == 1 && ep_now != last_seen_ep {
                                last_seen_ep = ep_now;
                                Self::run_worker_range(&rg, ep_now);
                                spin_budget = 256;
                            }
                        }
                    });
            }
            WorkPool {
                shared,
                has_batch,
                range,
            }
        })
    }

    /// Execute `f(start, end)` across `[0, total)` in dynamically stolen chunks of size `grain`.
    /// The calling thread also steals chunks, and a Drop guard ensures all workers exit before return.
    pub(crate) fn run_range<F>(&self, total: usize, grain: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        use std::sync::atomic::{AtomicUsize, Ordering};
        if total == 0 {
            return;
        }
        let g = grain.max(1);
        if total <= g {
            f(0, total);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const u8, start: usize, end: usize) {
            let func = &*(ctx as *const F);
            func(start, end);
        }

        let _call_guard = match self.range.call_lock.lock() {
            Ok(guard) => guard,
            Err(p) => p.into_inner(),
        };
        while self.range.active_workers.load(Ordering::SeqCst) > 0 {
            std::hint::spin_loop();
        }
        unsafe {
            *self.range.job.get() = Some(ActiveRangeJob {
                total,
                grain: g,
                next: AtomicUsize::new(0),
                panicked: std::sync::atomic::AtomicBool::new(false),
                trampoline: trampoline::<F>,
                ctx: (&f as *const F) as *const u8,
            });
        }
        let cur_even = self.range.epoch.load(Ordering::Relaxed);
        let active_ep = cur_even.wrapping_add(1);
        let done_ep = active_ep.wrapping_add(1);
        let mut worker_panicked = false;
        {
            let _cleanup = RangeCleanup {
                pool: self,
                done_epoch: done_ep,
            };
            self.range.epoch.store(active_ep, Ordering::SeqCst);
            {
                let (lock, cv) = &*self.shared;
                let _guard = match lock.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                cv.notify_all();
            }

            if let Some(ref job) = unsafe { &*self.range.job.get() } {
                loop {
                    if job.panicked.load(Ordering::Acquire) {
                        break;
                    }
                    let start = job.next.fetch_add(job.grain, Ordering::Relaxed);
                    if start >= job.total {
                        break;
                    }
                    let end = (start + job.grain).min(job.total);
                    f(start, end);
                }
                worker_panicked = job.panicked.load(Ordering::Acquire);
            }
        }
        if worker_panicked {
            panic!("WorkPool worker panicked during run_range");
        }
    }

    pub(crate) fn run_batch<F>(&self, jobs: impl IntoIterator<Item = F>)
    where
        F: FnOnce() + Send + 'static,
    {
        let items: Vec<Box<dyn FnOnce() + Send + 'static>> = jobs
            .into_iter()
            .map(|f| Box::new(f) as Box<dyn FnOnce() + Send + 'static>)
            .collect();
        let total = items.len();
        if total == 0 {
            return;
        }
        let latch = std::sync::Arc::new((std::sync::Mutex::new(total), std::sync::Condvar::new()));
        {
            let (lock, cv) = &*self.shared;
            let mut guard = match lock.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            for item in items {
                let l = std::sync::Arc::clone(&latch);
                guard.queue.push_back(Box::new(move || {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(item));
                    let (llock, lcv) = &*l;
                    let mut rem = match llock.lock() {
                        Ok(g) => g,
                        Err(p) => p.into_inner(),
                    };
                    *rem = rem.saturating_sub(1);
                    if *rem == 0 {
                        lcv.notify_all();
                    }
                }));
            }
            self.has_batch.store(true, std::sync::atomic::Ordering::Relaxed);
            cv.notify_all();
        }
        let (llock, lcv) = &*latch;
        let mut rem = match llock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        while *rem > 0 {
            rem = match lcv.wait(rem) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
    }
}

/// Batched battle MCTS across many RustFullRunEnv instances.
/// Semantics match per-env `get_battle_mcts`: each env's seed advances by 1
/// first, then MCTS searches the active battle. Envs without an active battle
/// yield (0, zeros). All searches run on a persistent WorkPool with the GIL released.
#[pyfunction]
pub fn batched_battle_mcts(
    py: Python<'_>,
    envs: &Bound<'_, PyList>,
    n_sims: usize,
) -> PyResult<(Vec<usize>, Vec<Vec<f32>>)> {
    let n = envs.len();
    let mut jobs: Vec<MctsJob> = Vec::with_capacity(n);
    // The mutable borrows must stay alive across the whole WorkPool wait; keep
    // them in a separate binding so jobs only carry Send MctsJob pointers.
    let env_refs = {
        let mut refs: Vec<PyRefMut<RustFullRunEnv>> = Vec::with_capacity(n);
        for item in envs.iter() {
            refs.push(item.extract::<PyRefMut<RustFullRunEnv>>()?);
        }
        for r in refs.iter_mut() {
            r.seed = r.seed.wrapping_add(1);
        }
        for r in refs.iter_mut() {
            let seed = r.seed;
            let ptr = match r.engine.active_battle.as_mut() {
                Some(b) => b as *mut Game,
                None => std::ptr::null_mut(),
            };
            jobs.push(MctsJob { battle: ptr, seed });
        }
        refs
    };

    let out_slots: std::sync::Arc<Vec<std::sync::Mutex<Option<(usize, Vec<f32>)>>>> =
        std::sync::Arc::new((0..n).map(|_| std::sync::Mutex::new(None)).collect());
    py.allow_threads(|| {
        let out_ref = std::sync::Arc::clone(&out_slots);
        WorkPool::global().run_batch(jobs.into_iter().enumerate().map(move |(idx, job)| {
            let slots = std::sync::Arc::clone(&out_ref);
            move || {
                let ptr = job.battle_ptr();
                let res = if ptr.is_null() {
                    (0, vec![0.0f32; ACTION_SPACE_SIZE])
                } else {
                    let battle = unsafe { &*ptr };
                    let mcts = RustMCTS::new(n_sims);
                    let (best_act, pol) = mcts.search(battle, job.seed);
                    (best_act, pol.to_vec())
                };
                if let Ok(mut g) = slots[idx].lock() {
                    *g = Some(res);
                }
            }
        }));
    });

    let mut acts = Vec::with_capacity(n);
    let mut dists = Vec::with_capacity(n);
    for slot in out_slots.iter() {
        let (a, d) = slot
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_else(|| (0, vec![0.0f32; ACTION_SPACE_SIZE]));
        acts.push(a);
        dists.push(d);
    }
    drop(env_refs);
    Ok((acts, dists))
}

/// fidelity11 neural-guided search: batched horizon-limited leaf rollouts.
/// Returns per env: (root action per sim, terminal value per sim — None when
/// the horizon was hit, encoded leaf obs per sim — empty for terminal sims).
/// Python values the None leaves with the student value head, so the teacher
/// becomes "student + search". Envs without an active battle yield empties.
#[pyfunction]
pub fn batched_battle_leaves(
    py: Python<'_>,
    envs: &Bound<'_, PyList>,
    n_sims: usize,
    horizon_turns: i32,
    horizon_steps: usize,
    early_stop: bool,
) -> PyResult<Vec<(Vec<usize>, Vec<Option<f32>>, Vec<Vec<f32>>)>> {
    let n = envs.len();
    let mut jobs: Vec<MctsJob> = Vec::with_capacity(n);
    let env_refs = {
        let mut refs: Vec<PyRefMut<RustFullRunEnv>> = Vec::with_capacity(n);
        for item in envs.iter() {
            refs.push(item.extract::<PyRefMut<RustFullRunEnv>>()?);
        }
        for r in refs.iter_mut() {
            r.seed = r.seed.wrapping_add(1);
        }
        for r in refs.iter_mut() {
            let seed = r.seed;
            let ptr = match r.engine.active_battle.as_ref() {
                Some(b) => b as *const Game as *mut Game,
                None => std::ptr::null_mut(),
            };
            jobs.push(MctsJob { battle: ptr, seed });
        }
        refs
    };

    let out_slots: std::sync::Arc<Vec<std::sync::Mutex<Option<(Vec<usize>, Vec<Option<f32>>, Vec<Vec<f32>>)>>>> =
        std::sync::Arc::new((0..n).map(|_| std::sync::Mutex::new(None)).collect());
    py.allow_threads(|| {
        let out_ref = std::sync::Arc::clone(&out_slots);
        WorkPool::global().run_batch(jobs.into_iter().enumerate().map(move |(idx, job)| {
            let slots = std::sync::Arc::clone(&out_ref);
            move || {
                let ptr = job.battle_ptr();
                let res = if ptr.is_null() {
                    (Vec::new(), Vec::new(), Vec::new())
                } else {
                    let battle = unsafe { &*ptr };
                    let leaves = crate::mcts::rollout_leaves(
                        battle,
                        n_sims,
                        horizon_turns,
                        horizon_steps,
                        job.seed,
                        early_stop,
                    );
                    (
                        leaves.iter().map(|l| l.action).collect(),
                        leaves.iter().map(|l| l.terminal).collect(),
                        leaves.into_iter().map(|l| l.obs).collect(),
                    )
                };
                if let Ok(mut g) = slots[idx].lock() {
                    *g = Some(res);
                }
            }
        }));
    });

    let mut results = Vec::with_capacity(n);
    for slot in out_slots.iter() {
        let item = slot
            .lock()
            .ok()
            .and_then(|mut g| g.take())
            .unwrap_or_else(|| (Vec::new(), Vec::new(), Vec::new()));
        results.push(item);
    }
    drop(env_refs);
    Ok(results)
}

#[pyclass]
pub struct RustBattleEnv {
    game: Game,
    initial_deck: Vec<Card>,
    monster_names: Vec<String>,
    hp_scale: f32,
    seed: u64,
    relics: Vec<String>,
}

#[pymethods]
impl RustBattleEnv {
    #[new]
    #[pyo3(signature = (deck_names, monster_names, hp_scale=None, seed=None, relics=None))]
    pub fn new(
        deck_names: Vec<String>,
        monster_names: Vec<String>,
        hp_scale: Option<f32>,
        seed: Option<u64>,
        relics: Option<&Bound<'_, PyAny>>,
    ) -> Self {
        let deck: Vec<Card> = deck_names
            .iter()
            .map(|name| {
                let upgraded = name.ends_with('+');
                let clean_name = name.trim_end_matches('+');
                Card::new(CardId::from_str(clean_name), upgraded)
            })
            .collect();

        let relic_list = relics.map(parse_py_relics).unwrap_or_default();
        let actual_hp_scale = hp_scale.unwrap_or(1.0);
        let actual_seed = seed.unwrap_or(0);
        let game = Game::new(
            deck.clone(),
            monster_names.clone(),
            actual_hp_scale,
            actual_seed,
            relic_list.clone(),
        );
        Self {
            game,
            initial_deck: deck,
            monster_names,
            hp_scale: actual_hp_scale,
            seed: actual_seed,
            relics: relic_list,
        }
    }

    pub fn reset(&mut self) -> Vec<f32> {
        self.seed = self.seed.wrapping_add(1);
        self.game = Game::new(
            self.initial_deck.clone(),
            self.monster_names.clone(),
            self.hp_scale,
            self.seed,
            self.relics.clone(),
        );
        let mut obs = [0.0f32; OBS_DIM];
        self.game.encode_state(&mut obs);
        obs.to_vec()
    }

    pub fn valid_actions(&self) -> Vec<usize> {
        self.game.valid_actions()
    }

    pub fn step(&mut self, action: usize) -> (Vec<f32>, f32, bool, bool) {
        let threat_before = crate::mcts::compute_incoming_threat(&self.game);
        let unblocked_before = (threat_before - self.game.player.block).max(0);
        let total_monster_hp_before: i32 = self.game.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let prev_hp = self.game.player.current_hp;

        self.game.apply_action(action);

        let threat_after = crate::mcts::compute_incoming_threat(&self.game);
        let unblocked_after = (threat_after - self.game.player.block).max(0);
        let threat_prevented = if action != ACTION_END_TURN {
            (unblocked_before - unblocked_after).max(0)
        } else {
            0
        };

        let total_monster_hp_after: i32 = self.game.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let dmg_dealt = (total_monster_hp_before - total_monster_hp_after).max(0);
        let current_hp = self.game.player.current_hp;
        let dmg_taken = (prev_hp - current_hp).max(0);
        let hp_healed = (current_hp - prev_hp).max(0);

        let mut reward = (dmg_dealt as f32 + threat_prevented as f32 - 2.0 * dmg_taken as f32 + hp_healed as f32) * 0.02;

        let done = self.game.is_terminal();
        let won = self.game.victory;
        if done {
            if won {
                reward += 1.0;
            } else {
                reward -= 1.0;
            }
        }

        let mut obs = [0.0f32; OBS_DIM];
        self.game.encode_state(&mut obs);
        (obs.to_vec(), reward, done, won)
    }

    /// Advances the battle by one action using Break-on-Draw (BoD) horizon truncation.
    /// Returns: (is_boundary, Option<break_reason_str>)
    pub fn step_with_bod(&mut self, action: usize) -> (bool, Option<String>) {
        let trans = self.game.step_with_bod(action);
        let reason = trans.break_reason.map(|r| format!("{:?}", r));
        (trans.is_boundary, reason)
    }

    pub fn player_hp(&self) -> i32 {
        self.game.player.current_hp
    }

    pub fn is_victory(&self) -> bool {
        self.game.victory
    }

    pub fn is_defeat(&self) -> bool {
        self.game.defeat
    }

    pub fn run_mcts(&mut self, num_sims: usize, seed: u64) -> (usize, Vec<f32>) {
        let mcts = RustMCTS::new(num_sims);
        let (best_act, dist) = mcts.search(&self.game, seed);
        (best_act, dist.to_vec())
    }

    /// Evaluates multi-action sequences using TurnSequencePlanner (Break-on-Draw Pareto Search).
    /// Returns: List of plan dicts containing actions, first_action, has_power, and outcome metrics.
    #[pyo3(signature = (beam_width=16, max_depth=8))]
    pub fn turn_plan(
        &self,
        py: Python<'_>,
        beam_width: usize,
        max_depth: usize,
    ) -> PyResult<Vec<Py<PyDict>>> {
        let mut sanitized: Option<Game> = None;
        if self.game.hides_enemy_intents() && crate::mcts::hidden_info_reseed_enabled() {
            let mut g = self.game.clone();
            crate::mcts::reseed_hidden_rng(&mut g, self.seed.wrapping_add(1).max(1));
            sanitized = Some(g);
        }
        let target = sanitized.as_ref().unwrap_or(&self.game);
        let plans = crate::turn_planner::TurnSequencePlanner::plan_pareto(target, beam_width, max_depth);
        let mut py_plans = Vec::with_capacity(plans.len());
        for p in plans {
            let d = PyDict::new(py);
            d.set_item("first_action", p.first_action)?;
            d.set_item("actions", p.actions)?;
            d.set_item("has_power", p.has_power)?;
            d.set_item("delta_hp", p.outcome.delta_hp)?;
            d.set_item("effective_block", p.outcome.effective_block)?;
            d.set_item("delta_damage", p.outcome.delta_damage)?;
            d.set_item("kills", p.outcome.kills)?;
            d.set_item("potions_used", p.outcome.potions_used)?;
            d.set_item("terminal", p.terminal)?;
            py_plans.push(d.unbind());
        }
        Ok(py_plans)
    }


    /// fidelity11 neural-guided search leaves (see batched_battle_leaves).
    pub fn battle_leaves(
        &self,
        num_sims: usize,
        horizon_turns: i32,
        horizon_steps: usize,
        seed: u64,
        early_stop: bool,
    ) -> (Vec<usize>, Vec<Option<f32>>, Vec<Vec<f32>>) {
        let leaves = crate::mcts::rollout_leaves(&self.game, num_sims, horizon_turns, horizon_steps, seed, early_stop);
        (
            leaves.iter().map(|l| l.action).collect(),
            leaves.iter().map(|l| l.terminal).collect(),
            leaves.into_iter().map(|l| l.obs).collect(),
        )
    }

    pub fn simulate_full_game(&mut self, n_sims: usize) -> (bool, i32, usize) {
        let mut steps = 0;
        let mut seed = self.seed;
        while !self.game.is_terminal() && steps < 100 {
            let valid = self.game.valid_actions();
            if valid.is_empty() {
                break;
            }
            seed = seed.wrapping_add(1);
            let mcts = RustMCTS::new(n_sims);
            let (best_act, _) = mcts.search(&self.game, seed);
            self.game.apply_action(best_act);
            steps += 1;
        }
        (self.game.victory, self.game.player.current_hp, steps)
    }
}

#[pyclass]
pub struct RustFullRunEnv {
    engine: FullRunEngine,
    seed: u64,
    shaping_coef: f32,
    ascension_level: u8,
    interactive_unified: bool,
    // Threat-block telemetry (conditional-defense metric): accumulated across the
    // env's lifetime. High-threat turns = incoming attack damage >= 8.
    threat_total: i32,
    threat_blocked: i32,
    high_threat_turns: i32,
    high_threat_total: i32,
    high_threat_blocked: i32,
    last_battle_end_meta: Option<(bool, bool, bool, i32, i32, usize, i32, i32, i32, bool, bool, bool, bool, i32)>,
}

#[pymethods]
impl RustFullRunEnv {
    #[new]
    #[pyo3(signature = (seed=0, shaping_coef=0.02, ascension_level=0, interactive_unified=false))]
    pub fn new(seed: u64, shaping_coef: f32, ascension_level: u8, interactive_unified: bool) -> Self {
        let mut engine = FullRunEngine::new_with_config(seed, ascension_level, interactive_unified);
        engine.shaping_coef = shaping_coef;
        Self {
            engine,
            seed,
            shaping_coef,
            ascension_level: ascension_level.min(20),
            interactive_unified,
            threat_total: 0,
            threat_blocked: 0,
            high_threat_turns: 0,
            high_threat_total: 0,
            high_threat_blocked: 0,
            last_battle_end_meta: None,
        }
    }

    pub fn reset(&mut self) -> (String, usize, i32) {
        self.seed = self.seed.wrapping_add(1);
        self.engine = FullRunEngine::new_with_config(self.seed, self.ascension_level, self.interactive_unified);
        self.engine.shaping_coef = self.shaping_coef;
        self.last_battle_end_meta = None;
        (self.phase_string(), self.engine.current_floor, self.engine.player.current_hp)
    }

    fn phase_string(&self) -> String {
        match self.engine.phase {
            RunPhase::Map => "MAP".to_string(),
            RunPhase::Battle => "BATTLE".to_string(),
            RunPhase::Shop => "SHOP".to_string(),
            RunPhase::Campfire => "CAMPFIRE".to_string(),
            RunPhase::Event => "EVENT".to_string(),
            RunPhase::CardReward => "CARD_REWARD".to_string(),
            RunPhase::GameOver => "GAME_OVER".to_string(),
            RunPhase::Victory => "VICTORY".to_string(),
            RunPhase::Treasure => "TREASURE".to_string(),
            RunPhase::BossRelic => "BOSS_RELIC".to_string(),
            RunPhase::DeckSelect => "DECK_SELECT".to_string(),
            RunPhase::Neow => "NEOW".to_string(),
        }
    }

    pub fn phase_str(&self, py: Python<'_>) -> String {
        py.allow_threads(|| self.phase_string())
    }

    pub fn get_current_floor(&self) -> usize {
        self.engine.current_floor
    }

    pub fn get_current_hp(&self) -> i32 {
        if self.engine.phase == RunPhase::Battle {
            if let Some(ref b) = self.engine.active_battle {
                return b.player.current_hp;
            }
        }
        self.engine.player.current_hp
    }

    pub fn get_last_combat_damage_taken(&self) -> i32 {
        self.engine.last_combat_damage_taken
    }

    pub fn valid_actions(&self, py: Python<'_>) -> Vec<usize> {
        py.allow_threads(|| {
            if self.engine.phase == RunPhase::Battle {
                if let Some(ref battle) = self.engine.active_battle {
                    battle.valid_actions()
                } else {
                    Vec::new()
                }
            } else {
                self.engine.valid_macro_actions()
            }
        })
    }

    pub fn get_battle_obs(&self, py: Python<'_>) -> Vec<f32> {
        py.allow_threads(|| {
            let mut obs = [0.0f32; OBS_DIM];
            if let Some(ref b) = self.engine.active_battle {
                b.encode_state(&mut obs);
            }
            obs.to_vec()
        })
    }

    #[pyo3(signature = (n_sims, prior=None))]
    pub fn get_battle_mcts(&mut self, py: Python<'_>, n_sims: usize, prior: Option<Vec<f32>>) -> (usize, Vec<f32>) {
        py.allow_threads(|| {
            if let Some(ref b) = self.engine.active_battle {
                self.seed = self.seed.wrapping_add(1);

                // Multi-Determinization ISMCTS: reduce hidden draw-pool permutation & RunicDome intent clairvoyance variance
                // Exactly mirrors JNI bridge jni_bridge.rs:411-475
                let hide_intents = b.hides_enemy_intents();
                let num_dets = if b.player.draw_pile.len() >= 2 || hide_intents { 3 } else { 1 };
                let mcts = RustMCTS::new(n_sims);

                let mut all_acts = Vec::with_capacity(num_dets);
                let mut all_dists = Vec::with_capacity(num_dets);
                let mut all_qs = Vec::with_capacity(num_dets);
                let mut all_survived = Vec::with_capacity(num_dets);

                for d in 0..num_dets {
                    let mut sim_game = b.clone();
                    let d_seed = self.seed.wrapping_add(d as u64 * 10007).max(1);
                    let mut det_rng = Xoshiro256PlusPlus::seed_from_u64(d_seed);

                    // Determinization shuffle: hidden draw pile permutation (d=0 is grounded)
                    let n = sim_game.player.draw_pile.len();
                    if d > 0 && n >= 2 {
                        sim_game.player.draw_pile.shuffle(&mut det_rng);
                    }
                    sim_game.rng = det_rng;
                    if hide_intents {
                        crate::mcts::reseed_hidden_rng(&mut sim_game, d_seed);
                    }

                    let (act, dist, q, survived) = mcts.search_with_outcome(&sim_game, d_seed, prior.as_deref());
                    all_acts.push(act);
                    all_dists.push(dist);
                    all_qs.push(q);
                    all_survived.push(survived);
                }

                let grounded_act = all_acts.first().copied().unwrap_or(ACTION_END_TURN);

                let best_act = if num_dets <= 1 {
                    grounded_act
                } else {
                    let incoming_threat = crate::mcts::compute_observable_incoming_threat(b);
                    let unblocked_threat = (incoming_threat - b.player.block).max(0);
                    let lambda_risk = if hide_intents || unblocked_threat > 0 { 0.40f32 } else { 0.15f32 };

                    let mut best_candidate = grounded_act;
                    let mut best_score = -1e9f32;

                    for a in 0..ACTION_SPACE_SIZE {
                        let total_p: f32 = all_dists.iter().map(|d| d[a]).sum();
                        if total_p < 1e-5 {
                            continue;
                        }

                        let mean_p = total_p / (num_dets as f32);
                        let var_p = all_dists.iter()
                            .map(|d| (d[a] - mean_p).powi(2))
                            .sum::<f32>() / (num_dets as f32);
                        let std_p = var_p.sqrt();
                        let robust_score = mean_p - lambda_risk * std_p;

                        if robust_score > best_score || (robust_score == best_score && all_dists[0][a] > all_dists[0][best_candidate]) {
                            best_score = robust_score;
                            best_candidate = a;
                        }
                    }
                    best_candidate
                };

                let mut aggregate_policy = vec![0.0f32; ACTION_SPACE_SIZE];
                for dist in &all_dists {
                    for a in 0..ACTION_SPACE_SIZE {
                        aggregate_policy[a] += dist[a] / (num_dets as f32);
                    }
                }

                (best_act, aggregate_policy)
            } else {
                (0, vec![0.0; ACTION_SPACE_SIZE])
            }
        })
    }

    /// fidelity11 neural-guided search leaves for this env's active battle.
    ///
    /// Multi-Determinization ISMCTS, exactly mirroring `get_battle_mcts`: the
    /// hidden draw-pile permutation is resampled for d>0 so the search cannot
    /// play clairvoyantly off the grounded draw order. Without this the neural
    /// leaf value would be scored on a state that assumes knowledge the real
    /// client does not have (the deployed search server resamples the same way
    /// in `scripts/search_server.py`, so this keeps teacher and deployment on
    /// one algorithm). `n_dets` is capped to the pile size and defaults to 3.
    #[pyo3(signature = (n_sims, horizon_turns=2, horizon_steps=12, early_stop=true, n_dets=3))]
    pub fn get_battle_leaves(
        &mut self,
        py: Python<'_>,
        n_sims: usize,
        horizon_turns: i32,
        horizon_steps: usize,
        early_stop: bool,
        n_dets: usize,
    ) -> (Vec<usize>, Vec<Option<f32>>, Vec<Vec<f32>>) {
        py.allow_threads(|| {
            if let Some(ref b) = self.engine.active_battle {
                self.seed = self.seed.wrapping_add(1);
                let hide_intents = b.hides_enemy_intents();
                let pile = b.player.draw_pile.len();
                let num_dets = if n_dets > 1 && (pile >= 2 || hide_intents) {
                    if hide_intents {
                        n_dets.min(pile.max(3))
                    } else {
                        n_dets.min(pile)
                    }
                } else {
                    1
                };
                let mut acts = Vec::new();
                let mut terms = Vec::new();
                let mut obss = Vec::new();
                // Measurement knob (2026-11-01). On device the battle is rebuilt
                // by Game::from_sync_state, so determinization 0 keeps the REAL
                // draw order but gets a FRESH rng: it does not know the stream
                // that will decide future reshuffles and monster intents. In the
                // simulator determinization 0 is a clone, so it does know. That
                // asymmetry is the leading suspect for "the simulator flat arm is
                // 6.3 floors more optimistic than the client" (search-structure 8.2).
                // STS_LEAF_DET0=reseed reproduces the device information set;
                // =shuffle also hides the draw order. Default is grounded, i.e.
                // byte-for-byte the old behaviour.
                // `STS_HIDDEN_INFO=reseed` is the coarse form of the same knob: it
                // makes EVERY arm honest (see mcts::reseed_hidden_rng), so a future
                // A/B only has to remember one variable.
                let det0 = if let Ok(v) = std::env::var("STS_LEAF_DET0") {
                    v.to_lowercase()
                } else if crate::mcts::hidden_info_reseed_enabled() {
                    "shuffle".to_string()
                } else {
                    String::new()
                };
                for d in 0..num_dets {
                    let mut sim_game = b.clone();
                    let d_seed = self.seed.wrapping_add(d as u64 * 10007).max(1);
                    if d > 0 && pile >= 2 {
                        let mut det_rng = Xoshiro256PlusPlus::seed_from_u64(d_seed);
                        sim_game.player.draw_pile.shuffle(&mut det_rng);
                        sim_game.rng = det_rng;
                    }
                    if d == 0 {
                        match det0.as_str() {
                            "reseed" => {
                                sim_game.rng = Xoshiro256PlusPlus::seed_from_u64(d_seed);
                            }
                            "shuffle" if pile >= 2 => {
                                let mut det_rng = Xoshiro256PlusPlus::seed_from_u64(d_seed);
                                sim_game.player.draw_pile.shuffle(&mut det_rng);
                                sim_game.rng = det_rng;
                            }
                            _ => {}
                        }
                    }
                    if hide_intents {
                        crate::mcts::reseed_hidden_rng(&mut sim_game, d_seed);
                    }
                    let leaves = crate::mcts::rollout_leaves(
                        &sim_game, n_sims, horizon_turns, horizon_steps, d_seed, early_stop,
                    );
                    for l in leaves {
                        acts.push(l.action);
                        terms.push(l.terminal);
                        obss.push(l.obs);
                    }
                }
                (acts, terms, obss)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            }
        })
    }

    pub fn step_battle(&mut self, py: Python<'_>, action: usize) -> (Vec<f32>, f32, bool, bool) {
        py.allow_threads(|| {
            let mut obs = [0.0f32; OBS_DIM];
            let mut reward = 0.0f32;
            let mut is_over = false;
            let mut is_win = false;

            if let Some(ref mut b) = self.engine.active_battle {
                let threat_before = crate::mcts::compute_incoming_threat(b);
                let unblocked_before = (threat_before - b.player.block).max(0);
                let block_at_end = if action == ACTION_END_TURN { b.player.block } else { 0 };

                let total_monster_hp_before: i32 = b.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
                let player_hp_before: i32 = b.player.current_hp;

                b.apply_action(action);

                let threat_after = crate::mcts::compute_incoming_threat(b);
                let unblocked_after = (threat_after - b.player.block).max(0);
                let threat_prevented = if action != ACTION_END_TURN {
                    (unblocked_before - unblocked_after).max(0)
                } else {
                    0
                };

                let total_monster_hp_after: i32 = b.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
                let dmg_dealt = (total_monster_hp_before - total_monster_hp_after).max(0);
                let dmg_taken = (player_hp_before - b.player.current_hp).max(0);
                let hp_healed = (b.player.current_hp - player_hp_before).max(0);

                // Objective physical combat reward without artificial bias:
                // 1. Offense: dealing damage advances combat towards victory (+dmg_dealt).
                // 2. Defense: reducing unblocked incoming threat prevents damage (+threat_prevented).
                // 3. Penalty: unblocked damage taken is penalized symmetrically to HP value (-2.0 * dmg_taken).
                //    (Player max HP 80 is persistent, while monster HP is ephemeral; 2.0x factor reflects real STS survival value).
                // 4. Healing: recovering HP is credited (+hp_healed).
                reward = (dmg_dealt as f32 + threat_prevented as f32 - 2.0 * dmg_taken as f32 + hp_healed as f32) * self.shaping_coef;

                // Telemetry tracking (purely observational, does not bias reward)
                if threat_before > 0 {
                    let blocked = block_at_end.min(threat_before);
                    self.threat_total += threat_before;
                    self.threat_blocked += blocked;
                    if threat_before >= 8 {
                        self.high_threat_turns += 1;
                        self.high_threat_total += threat_before;
                        self.high_threat_blocked += blocked;
                    }
                }

                b.encode_state(&mut obs);

                if b.is_terminal() {
                    is_over = true;
                    is_win = b.victory;
                    let hp_lost_in_battle = (b.initial_player_hp - b.player.current_hp).max(0);
                    if is_win {
                        // fidelity7 ④: lexicographic reward structure (AlphaStS):
                        // winning must dominate HP-preservation shaping, so the
                        // win bonus is raised well above any survivable-damage scale.
                        reward += 30.0 - (hp_lost_in_battle as f32 * 0.25);
                    } else {
                        reward -= 25.0; // Aligned with full_run.rs battle-loss penalty
                    }
                }
            }

            if is_over {
                let (end_hp, meta) = if let Some(ref b) = self.engine.active_battle {
                    let has_mf = b.player.has_relic("MagicFlower") || b.player.has_relic("Magic Flower");
                    let has_meat = b.player.has_relic("MeatOnTheBone") || b.player.has_relic("Meat on the Bone");
                    let has_bb = b.player.has_relic("BlackBlood") || b.player.has_relic("Black Blood");
                    let has_burn = b.player.has_relic("BurningBlood") || b.player.has_relic("Burning Blood");
                    let m = (
                        b.victory,
                        b.smoked,
                        b.defeat,
                        b.player.current_hp,
                        b.player.max_hp,
                        b.player.potions.iter().filter(|p| p.is_some()).count(),
                        crate::mcts::eff_mon_hp_sum(&b.monsters),
                        b.player.ritual_dagger_damage,
                        b.player.gold_gained_in_combat,
                        has_mf,
                        has_meat,
                        has_bb,
                        has_burn,
                        b.turn,
                    );
                    (b.player.current_hp, Some(m))
                } else {
                    (0, None)
                };
                self.last_battle_end_meta = meta;
                self.engine.resolve_battle_end(is_win, end_hp);
            }

            (obs.to_vec(), reward, is_over, is_win)
        })
    }

    /// Previews multiple candidate actions without mutating the active battle.
    /// Returns a list of (successor_obs, immediate_reward, is_over, is_win).
    #[pyo3(signature = (actions))]
    pub fn preview_battle_actions(&self, py: Python<'_>, actions: Vec<usize>) -> Vec<(Vec<f32>, f32, bool, bool)> {
        py.allow_threads(|| {
            let mut results = Vec::with_capacity(actions.len());
            if let Some(ref b) = self.engine.active_battle {
                for &action in &actions {
                    let (sim, reward, is_over, is_win) = b.preview_action(action, self.shaping_coef);
                    let mut obs = [0.0f32; OBS_DIM];
                    sim.encode_state(&mut obs);
                    results.push((obs.to_vec(), reward, is_over, is_win));
                }
            }
            results
        })
    }

    /// Threat-block telemetry: (threat_total, threat_blocked, high_threat_turns,
    /// high_threat_total, high_threat_blocked). Block rate = blocked/total;
    /// the high-threat variant (turn damage >= 8) is the conditional-defense metric.
    pub fn get_threat_stats(&self) -> (i32, i32, i32, i32, i32) {
        (
            self.threat_total,
            self.threat_blocked,
            self.high_threat_turns,
            self.high_threat_total,
            self.high_threat_blocked,
        )
    }

    #[pyo3(signature = (action, card_pos=None))]
    pub fn step_macro(&mut self, py: Python<'_>, action: usize, card_pos: Option<usize>) -> (String, usize, i32, bool, bool) {
        py.allow_threads(|| {
            match self.engine.phase {
                RunPhase::Map => self.engine.select_map_node(action),
                RunPhase::Campfire => self.engine.execute_campfire_choice_with_target(action, card_pos),
                RunPhase::Event => self.engine.execute_event_choice_with_target(action, card_pos),
                RunPhase::CardReward => self.engine.pick_card_reward(action),
                RunPhase::Treasure => self.engine.execute_treasure_choice(action),
                RunPhase::BossRelic => self.engine.execute_boss_relic_choice(action),
                RunPhase::DeckSelect => self.engine.execute_deck_select_choice(action),
                RunPhase::Neow => self.engine.execute_neow_choice(action),
                RunPhase::Shop => {
                    let success = self.engine.execute_shop_action_with_target(action, card_pos);
                    if action == 99 || !success {
                        self.engine.current_shop = None;
                        self.engine.phase = RunPhase::Map;
                    }
                }
                _ => {}
            }
            if self.engine.phase == RunPhase::Battle || self.engine.active_battle.is_some() {
                self.last_battle_end_meta = None;
            }
            let is_over = self.engine.phase == RunPhase::GameOver || self.engine.phase == RunPhase::Victory;
            let is_win = self.engine.phase == RunPhase::Victory;
            let ph = self.phase_string();
            let current_hp = if self.engine.phase == RunPhase::Battle {
                if let Some(ref b) = self.engine.active_battle {
                    b.player.current_hp
                } else {
                    self.engine.player.current_hp
                }
            } else {
                self.engine.player.current_hp
            };
            (ph, self.engine.current_floor, current_hp, is_over, is_win)
        })
    }

    pub fn get_card_rewards(&self) -> Vec<String> {
        self.engine.get_card_reward_names()
    }

    /// Boss-chest candidates while the phase is BOSS_RELIC (epoch 5). Empty in
    /// every other phase, so callers can treat it as "no decision pending".
    pub fn get_boss_relic_choices(&self) -> Vec<String> {
        self.engine.current_boss_relics.clone()
    }

    pub fn get_master_deck(&self) -> Vec<String> {
        self.engine.get_master_deck_names()
    }

    pub fn set_master_deck(&mut self, cards: Vec<String>) {
        let mut new_deck = Vec::with_capacity(cards.len());
        for name in cards {
            let (clean_name, upgrade_count) = if let Some(pos) = name.rfind('+') {
                let tail = &name[pos + 1..];
                if pos > 0 && (tail.is_empty() || tail.chars().all(|c| c.is_ascii_digit())) {
                    let cnt = if tail.is_empty() {
                        1u8
                    } else {
                        tail.parse::<u32>().unwrap_or(1).clamp(1, u8::MAX as u32) as u8
                    };
                    (&name[..pos], cnt)
                } else {
                    (name.as_str(), 0u8)
                }
            } else {
                (name.as_str(), 0u8)
            };
            let cid = crate::card::CardId::from_str(clean_name);
            new_deck.push(crate::card::Card::new_with_upgrades(cid, upgrade_count));
        }
        self.engine.set_master_deck(new_deck);
    }

    pub fn get_act(&self) -> usize {
        self.engine.act
    }

    pub fn jump_to_act4(&mut self) {
        self.engine.jump_to_act4();
    }

    /// Training-only mid-game entry: start at the first floor of act `act` (2 or 3)
    /// keeping the current deck/relics. Used by the mid-game curriculum so the
    /// Act-2/3 bosses actually get practised -- measured 2026-10-19, a run reaches
    /// an Act-1 boss on ~85% of attempts but an Act-3 boss on ~25%, and 5 of 8
    /// Act-2 deaths plus 5 of 8 Act-3 deaths are boss fights. Observation and
    /// action encodings are untouched.
    pub fn jump_to_act(&mut self, act: usize) {
        self.engine.jump_to_act(act);
    }

    #[pyo3(signature = (act, boss_name=None))]
    pub fn jump_to_boss(&mut self, act: usize, boss_name: Option<String>) {
        self.engine.jump_to_boss(act, boss_name.as_deref());
    }

    pub fn get_potions(&self) -> Vec<String> {
        let src = if self.engine.phase == RunPhase::Battle {
            if let Some(ref b) = self.engine.active_battle {
                &b.player.potions
            } else {
                &self.engine.player.potions
            }
        } else {
            &self.engine.player.potions
        };
        src.iter()
            .map(|slot| match slot {
                Some(p) => format!("{:?}", p),
                None => String::new(),
            })
            .collect()
    }

    pub fn set_potions(&mut self, potions: Vec<String>) {
        self.engine.player.potions = [None; 5];
        for (i, raw) in potions.into_iter().take(5).enumerate() {
            let t = raw.trim();
            if !t.is_empty() && !t.eq_ignore_ascii_case("none") {
                self.engine.player.potions[i] = crate::sync::parse_potion(t);
            }
        }
        if let Some(ref mut b) = self.engine.active_battle {
            b.player.potions = self.engine.player.potions;
        }
    }

    pub fn get_battle_playout_candidates(&self) -> (Vec<usize>, Vec<f32>) {
        if let Some(ref b) = self.engine.active_battle {
            crate::playout_policy::extract_candidates_flat(b)
        } else {
            (Vec::new(), Vec::new())
        }
    }

    pub fn get_battle_playout_candidates_ex(&self) -> (Vec<usize>, Vec<f32>, Vec<u16>, u16, u32) {
        if let Some(ref b) = self.engine.active_battle {
            crate::playout_policy::extract_candidates_with_ids(b)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), 0, 0)
        }
    }

    pub fn get_battle_leaf_snapshot(&self) -> (Vec<f32>, u16, u32, i32, i32, i32, usize, i32, i32, i32, bool) {
        if let Some(ref b) = self.engine.active_battle {
            let dense = crate::playout_policy::extract_leaf_value_dense(b);
            let mon_id = crate::playout_policy::extract_primary_monster_id(b);
            let rmask = crate::playout_policy::extract_relic_synergy_mask(b);
            let pots = b.player.potions.iter().filter(|p| p.is_some()).count();
            let eff_mon = crate::mcts::eff_mon_hp_sum(&b.monsters);
            (
                dense.to_vec(),
                mon_id,
                rmask,
                b.player.current_hp,
                b.player.max_hp,
                eff_mon,
                pots,
                b.turn,
                b.player.ritual_dagger_damage,
                b.player.gold_gained_in_combat,
                b.floors_to_boss == 0.0 && b.is_hard_or_boss,
            )
        } else {
            (Vec::new(), 0, 0, 0, 1, 0, 0, 0, 0, 0, false)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compute_last_battle_leaf_target(
        &self,
        root_hp: i32,
        root_max_hp: i32,
        root_mon_hp: i32,
        root_pots: usize,
        root_turn: i32,
        root_ritual_dagger: i32,
        root_gold_gained: i32,
        root_is_true_boss: bool,
    ) -> f32 {
        if let Some(ref b) = self.engine.active_battle {
            let has_mf = b.player.has_relic("MagicFlower") || b.player.has_relic("Magic Flower");
            let has_meat = b.player.has_relic("MeatOnTheBone") || b.player.has_relic("Meat on the Bone");
            let has_bb = b.player.has_relic("BlackBlood") || b.player.has_relic("Black Blood");
            let has_burn = b.player.has_relic("BurningBlood") || b.player.has_relic("Burning Blood");
            let turns = (b.turn - root_turn).max(0);
            crate::mcts::terminal_value_from_parts(
                b.victory,
                b.smoked,
                b.defeat,
                b.player.current_hp,
                b.player.max_hp,
                b.player.potions.iter().filter(|p| p.is_some()).count(),
                crate::mcts::eff_mon_hp_sum(&b.monsters),
                b.player.ritual_dagger_damage,
                b.player.gold_gained_in_combat,
                has_mf,
                has_meat,
                has_bb,
                has_burn,
                root_hp,
                root_pots,
                root_mon_hp,
                root_max_hp,
                root_ritual_dagger,
                root_gold_gained,
                root_is_true_boss,
                turns,
            )
            .0
        } else if let Some((
            end_victory,
            end_smoked,
            end_defeat,
            end_hp,
            end_max_hp,
            end_pots,
            end_mon_hp,
            end_ritual_dagger,
            end_gold_gained,
            has_mf,
            has_meat,
            has_bb,
            has_burn,
            end_turn,
        )) = self.last_battle_end_meta
        {
            let turns = (end_turn - root_turn).max(0);
            crate::mcts::terminal_value_from_parts(
                end_victory,
                end_smoked,
                end_defeat,
                end_hp,
                end_max_hp,
                end_pots,
                end_mon_hp,
                end_ritual_dagger,
                end_gold_gained,
                has_mf,
                has_meat,
                has_bb,
                has_burn,
                root_hp,
                root_pots,
                root_mon_hp,
                root_max_hp,
                root_ritual_dagger,
                root_gold_gained,
                root_is_true_boss,
                turns,
            )
            .0
        } else {
            -1.0
        }
    }

    /// Replace the run's relic set and (optionally) its HP / gold.
    ///
    /// Used by the reverse-curriculum Act-4 scaffolding: `jump_to_act4` keeps the
    /// *deck* but leaves the player with only the starter relic, so Shield &
    /// Spear / the heart are tested under a loadout that no real Act-3-clear run
    /// ever has. That systematically teaches "Act 4 = certain death" and, in
    /// turn, prices the Ruby Key (and therefore campfire Recall) at ~0.
    ///
    /// `relics` REPLACES the current set (deduplicated, order preserved), so a
    /// harvested Act-3-clear loadout reproduces the real end-of-Act-3 state.
    #[pyo3(signature = (relics, max_hp=None, current_hp=None, gold=None))]
    pub fn set_player_loadout(
        &mut self,
        relics: Vec<String>,
        max_hp: Option<i32>,
        current_hp: Option<i32>,
        gold: Option<i32>,
    ) {
        let mut seen: Vec<String> = Vec::new();
        for r in relics {
            if !r.is_empty() && !seen.iter().any(|s| s == &r) {
                seen.push(r);
            }
        }
        self.engine.player.relics = crate::player::RelicList::from(seen);
        if let Some(m) = max_hp {
            self.engine.player.max_hp = m.max(1);
        }
        match current_hp {
            Some(h) => self.engine.player.current_hp = h.clamp(1, self.engine.player.max_hp),
            None => {
                if self.engine.player.current_hp > self.engine.player.max_hp {
                    self.engine.player.current_hp = self.engine.player.max_hp;
                }
            }
        }
        if let Some(g) = gold {
            self.engine.gold = g.max(0);
        }
        if self.engine.player.has_relic("Omamori") && self.engine.player.omamori_charges == 0 {
            self.engine.player.omamori_charges = 2;
        }
        self.engine.player.apply_relics_at_battle_start();
    }

    pub fn get_player_loadout(&self) -> (Vec<String>, i32, i32, i32) {
        (
            self.engine.player.relics.0.to_vec(),
            self.engine.player.max_hp,
            self.engine.player.current_hp,
            self.engine.gold,
        )
    }

    pub fn set_keys(&mut self, ruby: bool, emerald: bool, sapphire: bool) {
        self.engine.set_keys(ruby, emerald, sapphire);
    }

    pub fn has_keys(&self) -> (bool, bool, bool) {
        self.engine.has_keys()
    }

    pub fn is_heart_win(&self) -> bool {
        self.engine.is_heart_win()
    }

    pub fn get_map_reachability(&self, node_idx: usize) -> Vec<usize> {
        let stats = self.engine.map.compute_reachability(node_idx);
        vec![stats.elites, stats.rests, stats.shops, stats.path_count]
    }

    pub fn get_best_value_guided_map_node(&self) -> usize {
        self.engine.get_best_value_guided_map_node()
    }

    /// Diagnostic baseline for student-eval agreement tracking (Phase 1).
    pub fn get_heuristic_macro_choice(&mut self, py: Python<'_>) -> usize {
        py.allow_threads(|| self.engine.get_heuristic_macro_choice())
    }

    /// fidelity10 (Plan B): outcome-based draft scores (candidates + skip last).
    /// Preference oracle for the contrastive draft loss — no hand-written rules.
    pub fn get_draft_scores(&mut self, py: Python<'_>) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_draft_scores())
    }

    pub fn get_player_max_hp(&self) -> i32 {
        if self.engine.phase == RunPhase::Battle {
            if let Some(ref b) = self.engine.active_battle {
                return b.player.max_hp;
            }
        }
        self.engine.player.max_hp
    }

    pub fn get_gold(&self) -> i32 {
        self.engine.gold
    }

    pub fn get_player_relics(&self) -> Vec<String> {
        self.engine.player.relics.to_vec()
    }

    pub fn get_current_event_name(&self) -> String {
        self.engine.current_event.as_ref().map(|e| e.name.clone()).unwrap_or_default()
    }

    /// Option labels of the live event, in the order `valid_macro_actions` numbers
    /// them. Needed by the training side so the MacroScorer's event descriptor can
    /// set the OFF_PASS bit on leave/skip options the same way
    /// `MacroEncoder.encodeEventCandidate` does from the live button text — without
    /// it the model is trained on a bit that is always 0 and then receives 1.0 at
    /// deployment (audit M2).
    pub fn get_current_event_options(&self) -> Vec<String> {
        self.engine
            .current_event
            .as_ref()
            .map(|e| e.options.clone())
            .unwrap_or_default()
    }

    /// Girya strength-lift counter (0..3). Mirrors `MacroEncoder.encodeRestCandidate`'s
    /// LIFT price `max(0, 3 - counter)/3`, so the training-side descriptor decays
    /// with the relic's charge count exactly like the deployment side (audit M7).
    pub fn get_girya_counter(&self) -> i32 {
        self.engine.player.girya_counter
    }

    pub fn get_map_node_room_type(&self, node_idx: usize) -> usize {
        if node_idx < self.engine.map.nodes.len() {
            self.engine.map.nodes[node_idx].room_type as usize
        } else {
            6 // Boss
        }
    }

    pub fn get_map_node_children(&self, node_idx: usize) -> Vec<usize> {
        if node_idx < self.engine.map.nodes.len() {
            self.engine.map.nodes[node_idx].children.clone()
        } else {
            Vec::new()
        }
    }

    pub fn get_map_node_coords(&self, node_idx: usize) -> (usize, usize) {
        if node_idx < self.engine.map.nodes.len() {
            (self.engine.map.nodes[node_idx].x, self.engine.map.nodes[node_idx].y)
        } else {
            (3, 15)
        }
    }

    pub fn is_flame_elite_node(&self, node_idx: usize) -> bool {
        self.engine.is_flame_elite_node(node_idx)
    }

    pub fn get_chest_relic(&self) -> String {
        self.engine.get_chest_relic()
    }

    pub fn has_ruby_key(&self) -> bool {
        self.engine.player.has_ruby_key
    }

    pub fn has_emerald_key(&self) -> bool {
        self.engine.player.has_emerald_key
    }

    pub fn has_sapphire_key(&self) -> bool {
        self.engine.player.has_sapphire_key
    }

    /// Shop inventory as (cards, relics, potions, purge_cost, purge_used).
    ///
    /// The lists are returned UNFILTERED, i.e. index-aligned with `shop.red_cards`
    /// / `shop.colorless_cards` / `shop.relics` / `shop.potions`, which is exactly
    /// the index space `get_valid_shop_choices` and `execute_shop_action_with_target`
    /// use (red 0..2, colourless 3..4, relic 5..6, purge 7, potion 8..9, leave 99).
    ///
    /// These used to be `.filter(|i| !i.sold)` (compacted). After the first
    /// purchase that shifted every entry down by one, so the Python macro encoder
    /// built a descriptor naming `red_cards[2]` for action 1 while action 1 actually
    /// bought `red_cards[1]`, action 0 silently no-op'd on an already-sold item, and
    /// the colourless/relic/potion slots all pointed at the wrong entity. The Java
    /// side rebuilds its candidates from the live `ShopScreen` on every decision and
    /// is self-consistent, so the training signal and the deployment descriptor
    /// disagreed for the 2nd..10th purchase in a shop (audit finding M5).
    ///
    /// Callers that need "what can I still afford" already filter on
    /// `get_valid_shop_choices()`, which skips sold items itself, so nothing
    /// downstream needs the compaction.
    pub fn get_current_shop_items(&self) -> (Vec<(String, i32)>, Vec<(String, i32)>, Vec<(String, i32)>, i32, bool) {
        if let Some(ref shop) = self.engine.current_shop {
            let cards = shop.red_cards.iter().chain(shop.colorless_cards.iter())
                .map(|item| (item.item.name(), item.price))
                .collect();
            let relics = shop.relics.iter()
                .map(|item| (item.item.clone(), item.price))
                .collect();
            let potions = shop.potions.iter()
                .map(|item| (format!("{:?}", item.item), item.price))
                .collect();
            (cards, relics, potions, shop.purge_cost, shop.purge_used)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), 75, true)
        }
    }

    pub fn is_elite_or_boss(&self) -> bool {
        self.engine.is_elite_or_boss()
    }

    pub fn is_boss(&self) -> bool {
        self.engine.is_boss()
    }

    pub fn get_act_boss_name(&self) -> String {
        self.engine.get_act_boss_name()
    }

    pub fn get_hypothetical_card_obs(&self, py: Python<'_>, choice: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_card_obs(choice))
    }

    pub fn get_hypothetical_campfire_obs(&self, py: Python<'_>, choice: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_campfire_obs(choice))
    }

    pub fn get_hypothetical_card_upgrade_obs(&self, py: Python<'_>, card_pos: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_card_upgrade_obs(card_pos))
    }

    pub fn get_hypothetical_card_purge_obs(&self, py: Python<'_>, card_pos: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_card_purge_obs(card_pos))
    }

    pub fn get_upgradable_card_indices(&self, py: Python<'_>) -> Vec<usize> {
        py.allow_threads(|| self.engine.get_upgradable_card_indices())
    }

    pub fn get_best_smith_index(&self) -> Option<usize> {
        crate::full_run::best_smith_pos(&self.engine.master_deck)
    }

    pub fn get_purgeable_card_indices(&self, py: Python<'_>) -> Vec<usize> {
        py.allow_threads(|| self.engine.get_purgeable_card_indices())
    }

    pub fn get_map_dag_features(&self, py: Python<'_>, node_idx: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.compute_map_dag_features(node_idx).to_vec())
    }

    pub fn get_hypothetical_map_obs(&self, py: Python<'_>, next_node_idx: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_map_obs(next_node_idx))
    }

    pub fn get_hypothetical_event_obs(&self, py: Python<'_>, choice: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_event_obs(choice))
    }

    pub fn get_event_card_candidates(&self, py: Python<'_>, choice: usize) -> Vec<usize> {
        py.allow_threads(|| self.engine.get_event_card_candidates(choice))
    }

    pub fn is_event_upgrade_choice(&self, py: Python<'_>, choice: usize) -> bool {
        py.allow_threads(|| self.engine.is_event_upgrade_choice(choice))
    }

    pub fn get_hypothetical_shop_obs(&self, py: Python<'_>, choice: usize) -> Vec<f32> {
        py.allow_threads(|| self.engine.get_hypothetical_shop_obs(choice))
    }

    pub fn get_valid_shop_choices(&self, py: Python<'_>) -> Vec<usize> {
        py.allow_threads(|| self.engine.get_valid_shop_choices())
    }

    pub fn execute_shop_action(&mut self, choice: usize) -> bool {
        self.engine.execute_shop_action(choice)
    }

    pub fn simulate_full_run(&mut self, mcts_sims: usize) -> (bool, usize, i32, usize) {
        let mut battles_won = 0;
        let max_steps = 500;
        let mut steps = 0;

        while self.engine.phase != RunPhase::GameOver && self.engine.phase != RunPhase::Victory && steps < max_steps {
            steps += 1;
            match self.engine.phase {
                RunPhase::Map => {
                    let valid = self.engine.valid_macro_actions();
                    if valid.is_empty() {
                        break;
                    }
                    let chosen = valid[0]; // Take first valid path
                    self.engine.select_map_node(chosen);
                }
                RunPhase::Battle => {
                    let mut battle_seed = self.seed.wrapping_add(steps as u64);
                    let mut battle_steps = 0;
                    while let Some(ref mut b) = self.engine.active_battle {
                        if b.is_terminal() || battle_steps > 100 {
                            break;
                        }
                        let v = b.valid_actions();
                        if v.is_empty() {
                            break;
                        }
                        battle_seed = battle_seed.wrapping_add(1);
                        let mcts = RustMCTS::new(mcts_sims);
                        let (best_act, _) = mcts.search(b, battle_seed);
                        b.apply_action(best_act);
                        battle_steps += 1;
                    }

                    if let Some(ref b) = self.engine.active_battle {
                        let won = b.victory;
                        let hp = b.player.current_hp;
                        if won {
                            battles_won += 1;
                        }
                        self.engine.resolve_battle_end(won, hp);
                    }
                }
                RunPhase::Campfire => {
                    let acts = self.engine.valid_macro_actions();
                    let act = if acts.contains(&0) && self.engine.player.current_hp < 40 {
                        0 // Rest if low HP
                    } else if acts.contains(&1) {
                        1 // Smith
                    } else {
                        0
                    };
                    self.engine.execute_campfire_choice(act);
                }
                RunPhase::Event => {
                    let choice = if let Some(ref ev) = self.engine.current_event {
                        self.engine.eval_safe_event_choice(ev)
                    } else {
                        0
                    };
                    self.engine.execute_event_choice(choice);
                }
                RunPhase::CardReward => {
                    let choice = self.engine.get_best_unbiased_card_reward_choice();
                    self.engine.pick_card_reward(choice);
                }
                RunPhase::Shop => {
                    self.engine.phase = RunPhase::Map;
                }
                RunPhase::Treasure => {
                    self.engine.execute_treasure_choice(0);
                }
                _ => break,
            }
        }

        let won = self.engine.phase == RunPhase::Victory;
        (won, self.engine.current_floor, self.engine.player.current_hp, battles_won)
    }

    #[pyo3(signature = (mode=1))]
    pub fn get_unified_obs(&self, py: Python<'_>, mode: i64) -> PyResult<Py<PyDict>> {
        let (frame, macro_map) = py.allow_threads(|| {
            if self.engine.phase == RunPhase::Battle {
                if let Some(ref b) = self.engine.active_battle {
                    (encode_unified_combat(b, Some(&self.engine), mode), Vec::new())
                } else {
                    encode_unified_macro(&self.engine)
                }
            } else {
                encode_unified_macro(&self.engine)
            }
        });
        unified_frame_to_pydict(py, &frame, &macro_map)
    }

    pub fn grant_keys(&mut self, n_keys: usize) {
        let sd = self.engine.seed;
        grant_scaffold_keys_seeded(&mut self.engine, n_keys, sd);
    }

    #[pyo3(signature = (mode=1))]
    pub fn get_unified_wire<'py>(
        &self,
        py: Python<'py>,
        mode: i64,
    ) -> (Bound<'py, PyBytes>, Vec<f32>, Vec<usize>, i64) {
        let (frame, macro_map) = py.allow_threads(|| {
            if self.engine.phase == RunPhase::Battle {
                if let Some(ref b) = self.engine.active_battle {
                    (encode_unified_combat(b, Some(&self.engine), mode), Vec::new())
                } else {
                    encode_unified_macro(&self.engine)
                }
            } else {
                encode_unified_macro(&self.engine)
            }
        });
        let mut wire = vec![0u8; UNIFIED_WIRE_BYTES];
        frame.write_public_to_bytes(&mut wire);
        let bytes = PyBytes::new(py, &wire);
        (bytes, frame.priv_feats.to_vec(), macro_map, frame.decision_type)
    }

    #[pyo3(signature = (width=6, max_depth=4))]
    pub fn shop_beam_candidates<'py>(
        &self,
        py: Python<'py>,
        width: usize,
        max_depth: usize,
    ) -> (Vec<usize>, Bound<'py, PyBytes>) {
        let (actions, packed) = py.allow_threads(|| {
            let bundles = crate::shop_search::enumerate_shop_bundles(&self.engine, width, max_depth);
            let mut acts = Vec::with_capacity(bundles.len());
            let mut buf = vec![0u8; bundles.len() * UNIFIED_WIRE_BYTES];
            for (i, (act, frame)) in bundles.iter().enumerate() {
                acts.push(*act);
                let off = i * UNIFIED_WIRE_BYTES;
                frame.write_public_to_bytes(&mut buf[off..off + UNIFIED_WIRE_BYTES]);
            }
            (acts, buf)
        });
        (actions, PyBytes::new(py, &packed))
    }

    pub fn capture_combat_snapshot(&self) -> Option<CombatSnapshot> {
        capture_combat_snapshot_from_engine(&self.engine)
    }

    pub fn capture_run_snapshot(&self) -> RunSnapshot {
        RunSnapshot::with_meta(
            self.engine.clone(),
            String::new(),
            0,
            String::new(),
            false,
        )
    }

    pub fn get_route_summary_for_next(&self) -> Vec<(usize, Vec<f32>)> {
        let nexts = self.engine.next_travelable_nodes();
        if nexts.is_empty() {
            return Vec::new();
        }
        let summaries = self.engine.map.compute_route_summary_all();
        nexts
            .into_iter()
            .map(|idx| {
                let feats = crate::map::route_summary_to_features(
                    self.engine.map.nodes.get(idx),
                    summaries.get(idx),
                    self.engine.map.height,
                    self.engine.visited_rest_since_elite,
                );
                (idx, feats.to_vec())
            })
            .collect()
    }

    pub fn step_battle_sparse(&mut self, py: Python<'_>, action: usize) -> (bool, bool, i32, i32) {
        py.allow_threads(|| {
            let mut is_over = false;
            let mut is_win = false;
            let mut hp_after = self.engine.player.current_hp;
            let mut max_hp = self.engine.player.max_hp;

            if let Some(ref mut b) = self.engine.active_battle {
                b.apply_action(action);
                hp_after = b.player.current_hp;
                max_hp = b.player.max_hp;
                if b.is_terminal() {
                    is_over = true;
                    is_win = b.victory;
                }
            }
            if is_over {
                self.engine.resolve_battle_end(is_win, hp_after);
            }
            (is_over, is_win, hp_after, max_hp)
        })
    }
}

fn unified_frame_to_pydict(
    py: Python<'_>,
    f: &UnifiedFrameRust,
    macro_map: &[usize],
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    let tok_ints: Vec<Vec<i32>> = f.tok_ints.iter().map(|r| r.to_vec()).collect();
    let tok_feats: Vec<Vec<f32>> = f.tok_feats.iter().map(|r| r.to_vec()).collect();
    let pool_ids: Vec<Vec<i32>> = f.pool_ids.iter().map(|r| r.to_vec()).collect();
    let pool_feats: Vec<Vec<Vec<f32>>> = f
        .pool_feats
        .iter()
        .map(|p| p.iter().map(|r| r.to_vec()).collect())
        .collect();
    let cand_refs: Vec<Vec<i32>> = f.cand_refs.iter().map(|r| r.to_vec()).collect();
    let cand_feats: Vec<Vec<f32>> = f.cand_feats.iter().map(|r| r.to_vec()).collect();
    let pw_ints: Vec<Vec<i32>> = f.pw_ints.iter().map(|r| r.to_vec()).collect();
    let pw_feats: Vec<Vec<f32>> = f.pw_feats.iter().map(|r| r.to_vec()).collect();
    let mv_ints: Vec<Vec<i32>> = f.mv_ints.iter().map(|r| r.to_vec()).collect();
    let mv_feats: Vec<Vec<f32>> = f.mv_feats.iter().map(|r| r.to_vec()).collect();

    d.set_item("tok_ints", tok_ints)?;
    d.set_item("tok_feats", tok_feats)?;
    d.set_item("pool_ids", pool_ids)?;
    d.set_item("pool_feats", pool_feats)?;
    d.set_item("pool_counts", f.pool_counts.to_vec())?;
    d.set_item("cand_refs", cand_refs)?;
    d.set_item("cand_feats", cand_feats)?;
    d.set_item("cand_mask", f.cand_mask.to_vec())?;
    d.set_item("mode", f.mode)?;
    d.set_item("decision_type", f.decision_type)?;
    d.set_item("pw_ints", pw_ints)?;
    d.set_item("pw_feats", pw_feats)?;
    d.set_item("mv_ints", mv_ints)?;
    d.set_item("mv_feats", mv_feats)?;
    d.set_item("priv_feats", f.priv_feats.to_vec())?;
    d.set_item("macro_action_map", macro_map.to_vec())?;
    Ok(d.unbind())
}

#[pyclass]
#[derive(Clone)]
pub struct CombatSnapshot {
    pub game: Game,
    #[pyo3(get)]
    pub act: usize,
    #[pyo3(get)]
    pub floor: usize,
    #[pyo3(get)]
    pub is_elite: bool,
    #[pyo3(get)]
    pub is_boss: bool,
    #[pyo3(get)]
    pub encounter_name: String,
    #[pyo3(get)]
    pub category: String,
}

pub(crate) fn grant_scaffold_keys_seeded(eng: &mut FullRunEngine, mode: usize, seed: u64) {
    match mode {
        0 => eng.set_keys(false, false, false),
        1 => eng.set_keys(false, false, true),
        2 => eng.set_keys(false, true, true),
        3 => eng.set_keys(true, true, true),
        // Missing Sapphire ONLY (chest key curriculum)
        4 => eng.set_keys(true, true, false),
        // Missing Emerald ONLY (burning elite key curriculum)
        5 => eng.set_keys(true, false, true),
        // Uniform random 2-of-3 keys
        6 => match seed % 3 {
            0 => eng.set_keys(false, true, true),
            1 => eng.set_keys(true, false, true),
            _ => eng.set_keys(true, true, false),
        },
        // Uniform random 1-of-3 keys
        7 => match seed % 3 {
            0 => eng.set_keys(true, false, false),
            1 => eng.set_keys(false, true, false),
            _ => eng.set_keys(false, false, true),
        },
        _ => eng.set_keys(true, true, true),
    }
}

pub(crate) fn grant_scaffold_keys_impl(eng: &mut FullRunEngine, n_keys: usize) {
    let sd = eng.seed;
    grant_scaffold_keys_seeded(eng, n_keys, sd);
}

pub(crate) fn capture_combat_snapshot_from_engine(eng: &FullRunEngine) -> Option<CombatSnapshot> {
    if eng.phase != RunPhase::Battle {
        return None;
    }
    let b = eng.active_battle.as_ref()?;
    let is_elite = eng.is_elite_or_boss() && !eng.is_boss();
    let is_boss = eng.is_boss();
    let enc_name = b
        .monsters
        .iter()
        .map(|m| m.name.as_str())
        .collect::<Vec<_>>()
        .join("+");
    let category = if eng.act >= 4 {
        "act4".to_string()
    } else if is_boss {
        format!("act{}_boss", eng.act)
    } else if is_elite {
        format!("act{}_elite", eng.act)
    } else {
        format!("act{}_normal", eng.act)
    };
    Some(CombatSnapshot {
        game: b.clone(),
        act: eng.act,
        floor: eng.current_floor,
        is_elite,
        is_boss,
        encounter_name: enc_name,
        category,
    })
}

pub(crate) fn init_practice_game(snap_game: &Game, fresh_seed: u64) -> Game {
    let mut g = snap_game.clone();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(fresh_seed.max(1));
    let hand_n = g.player.hand.len();
    // Return opening hand into draw pile, reshuffle under fresh_seed, and redraw same count
    // so combat replay never memorizes the original draw order.
    let mut hand_cards: Vec<Card> = g.player.hand.drain(..).collect();
    for c in &mut hand_cards {
        c.cost_override = None;
    }
    g.player.draw_pile.extend(hand_cards);
    g.player.draw_pile.shuffle(&mut rng);
    let is_confused = g.player.confused
        || g.player.has_relic("SneckoEye")
        || g.player.has_relic("Snecko Eye");
    for _ in 0..hand_n {
        if let Some(mut c) = g.player.draw_pile.pop() {
            if is_confused && c.id.cost(c.upgraded) >= 0 {
                c.cost_override = Some((rng.next_u32() % 4) as i32);
            }
            g.player.hand.push(c);
        }
    }
    g.rng = rng;
    if g.hides_enemy_intents() {
        crate::mcts::reseed_hidden_rng(&mut g, fresh_seed.wrapping_add(17).max(1));
    }
    g
}

#[pyclass]
pub struct RustCombatPracticeEnv {
    game: Game,
    act: usize,
    floor: usize,
}

#[pymethods]
impl RustCombatPracticeEnv {
    #[new]
    pub fn new(snapshot: &CombatSnapshot, fresh_seed: u64) -> Self {
        let g = init_practice_game(&snapshot.game, fresh_seed);
        Self {
            game: g,
            act: snapshot.act,
            floor: snapshot.floor,
        }
    }

    pub fn valid_actions(&self) -> Vec<usize> {
        self.game.valid_actions()
    }

    pub fn get_unified_obs(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let frame = py.allow_threads(|| encode_unified_combat(&self.game, None, 0));
        unified_frame_to_pydict(py, &frame, &[])
    }

    pub fn get_unified_wire<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyBytes>, Vec<f32>, i64) {
        let frame = py.allow_threads(|| encode_unified_combat(&self.game, None, 0));
        let mut wire = vec![0u8; UNIFIED_WIRE_BYTES];
        frame.write_public_to_bytes(&mut wire);
        (PyBytes::new(py, &wire), frame.priv_feats.to_vec(), frame.decision_type)
    }

    pub fn step(&mut self, py: Python<'_>, action: usize) -> (bool, bool, i32, i32) {
        py.allow_threads(|| {
            self.game.apply_action(action);
            (
                self.game.is_terminal(),
                self.game.victory,
                self.game.player.current_hp,
                self.game.player.max_hp,
            )
        })
    }

    pub fn is_over(&self) -> bool {
        self.game.is_terminal()
    }

    pub fn is_win(&self) -> bool {
        self.game.victory
    }

    pub fn get_player_hp(&self) -> (i32, i32) {
        (self.game.player.current_hp, self.game.player.max_hp)
    }

    #[getter]
    pub fn act(&self) -> usize {
        self.act
    }

    #[getter]
    pub fn floor(&self) -> usize {
        self.floor
    }
}

#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, monster_move_history=None, ascension_level=0))]
#[allow(clippy::too_many_arguments)]
pub fn sync_battle_encode_unified(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    monster_move_history: Option<Vec<(i32, i32)>>,
    ascension_level: u8,
) -> PyResult<Py<PyDict>> {
    let relic_strings = parse_py_relics(relics);
    let mut state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    if let Some(ref hist) = monster_move_history {
        for (i, &(lm, slm)) in hist.iter().enumerate() {
            if let Some(sm) = state.monsters.get_mut(i) {
                sm.last_move_id = lm;
                sm.second_last_move_id = slm;
            }
        }
    }
    let frame = py.allow_threads(|| {
        let g = Game::from_sync_state(&state, sim_idx);
        encode_unified_combat(&g, None, 1)
    });
    unified_frame_to_pydict(py, &frame, &[])
}

#[pyfunction]
pub fn route_dp_from_edges(
    width: usize,
    height: usize,
    room_types: Vec<usize>,
    edges: Vec<(usize, usize)>,
    query_nodes: Vec<usize>,
    fire_since_elite: bool,
) -> Vec<Vec<f32>> {
    use crate::map::{DungeonMap, MapNode, RoomType};
    let n = room_types.len();
    let rt_from_code = |c: usize| -> RoomType {
        match c {
            0 => RoomType::Monster,
            1 => RoomType::Elite,
            2 => RoomType::Rest,
            3 => RoomType::Shop,
            4 => RoomType::Event,
            5 => RoomType::Treasure,
            _ => RoomType::Boss,
        }
    };
    let mut nodes: Vec<MapNode> = Vec::with_capacity(n);
    for (idx, &code) in room_types.iter().enumerate() {
        let rt = rt_from_code(code);
        let (x, y) = if rt == RoomType::Boss && idx >= width * height {
            (width / 2, height)
        } else {
            (idx % width.max(1), idx / width.max(1))
        };
        nodes.push(MapNode {
            idx,
            x,
            y,
            room_type: rt,
            children: Vec::new(),
            parents: Vec::new(),
        });
    }
    for (u, v) in edges {
        if u < n && v < n && !nodes[u].children.contains(&v) {
            nodes[u].children.push(v);
            nodes[v].parents.push(u);
        }
    }
    let boss_idx = nodes
        .iter()
        .rposition(|nd| nd.room_type == RoomType::Boss)
        .unwrap_or_else(|| n.saturating_sub(1));
    let dm = DungeonMap {
        nodes,
        width,
        height,
        boss_node_idx: boss_idx,
    };
    let summaries = dm.compute_route_summary_all();
    query_nodes
        .into_iter()
        .map(|qid| {
            crate::map::route_summary_to_features(
                dm.nodes.get(qid),
                summaries.get(qid),
                dm.height,
                fire_since_elite,
            )
            .to_vec()
        })
        .collect()
}

pub fn unified_schema_info() -> (usize, usize, usize, usize, usize, usize, usize) {
    (
        UNIFIED_N_CORE,
        UNIFIED_TOK_FEAT_DIM,
        UNIFIED_N_POOLS,
        UNIFIED_POOL_CAP,
        UNIFIED_POOL_FEAT_DIM,
        UNIFIED_N_CANDS,
        UNIFIED_CAND_FEAT_DIM,
    )
}

// ---------------------------------------------------------------------------
// fidelity12 M2/M3: SYNC bindings — mid-battle state injection (sync.rs).
// The Python side (real-game dump tools now, the socket bridge later) passes
// the mod snapshot fields; the engine re-encodes them for injection parity
// and supplies legal actions for search wiring. Card tokens use the mod
// format "CardId" / "CardId+N". monster tuples:
//   (name, hp, max_hp, block, alive, intent, dmg, hits, block_intent, slimed)
// monster_powers aligns by index: list of (power_name, amount) pairs.
// ---------------------------------------------------------------------------

type SyncMonsterTuple = (String, i32, i32, i32, bool, String, i32, i32, i32, i32);
/// Card token + optional live costForTurn (fidelity13 M3 cost-override channel).
type SyncCardTuple = (String, Option<i32>);

#[allow(clippy::too_many_arguments)]
fn build_sync_state(
    player: &(i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: &[Option<String>],
    relics: &[String],
    hand: &[SyncCardTuple],
    draw_pool: &[SyncCardTuple],
    discard: &[SyncCardTuple],
    exhaust: &[SyncCardTuple],
    monsters: &[SyncMonsterTuple],
    monster_powers: &[Vec<(String, i32)>],
    turn: i32,
    rng_seed: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    monster_misc: Option<&[i32]>,
    ascension_level: u8,
) -> crate::sync::SyncBattleState {
    use crate::sync::{parse_card_token_with_cost, SyncBattleState, SyncCard, SyncMonster, SyncPlayer};
    let cards = |v: &[SyncCardTuple]| -> Vec<SyncCard> {
        v.iter().map(|(tok, cost)| parse_card_token_with_cost(tok, *cost)).collect()
    };
    SyncBattleState {
        player: SyncPlayer {
            hp: player.0,
            max_hp: player.1,
            block: player.2,
            energy: player.3,
            max_energy: player.4,
            powers: player.5.clone(),
            potions: potions.to_vec(),
            relics: relics.to_vec(),
        },
        hand: cards(hand),
        draw_pool: cards(draw_pool),
        discard: cards(discard),
        exhaust: cards(exhaust),
        monsters: monsters
            .iter()
            .enumerate()
            .map(|(i, m)| SyncMonster {
                name: m.0.clone(),
                hp: m.1,
                max_hp: m.2,
                block: m.3,
                alive: m.4,
                intent: m.5.clone(),
                intent_damage: m.6,
                intent_hits: m.7,
                intent_block: m.8,
                intent_slimed: m.9,
                powers: monster_powers.get(i).cloned().unwrap_or_default(),
                move_id: -1,
                last_move_id: -1,
                second_last_move_id: -1,
                stasis_card: None,
            })
            .collect(),
        turn,
        rng_seed,
        monster_misc: monster_misc
            .map(|m| m.to_vec())
            .unwrap_or_else(|| vec![0; monsters.len()]),
        rng_state: None,
        floor: floor.unwrap_or(0),
        act: act.unwrap_or(0),
        is_hard_or_boss,
        floors_to_boss,
        player_facing: None,
        ascension_level: ascension_level.min(20),
    }
}

pub(crate) fn parse_py_relics(obj: &Bound<'_, PyAny>) -> Vec<String> {
    if obj.is_none() {
        return Vec::new();
    }
    if let Ok(strings) = obj.extract::<Vec<String>>() {
        return strings;
    }
    if let Ok(list) = obj.downcast::<PyList>() {
        let mut out = Vec::with_capacity(list.len());
        for item in list.iter() {
            if let Ok(s) = item.extract::<String>() {
                out.push(s);
            } else if let Ok(dict) = item.downcast::<PyDict>() {
                if let Ok(Some(id_obj)) = dict.get_item("id") {
                    let id_str = id_obj.extract::<String>().unwrap_or_default();
                    if let Ok(Some(counter_obj)) = dict.get_item("counter") {
                        if let Ok(counter) = counter_obj.extract::<i32>() {
                            out.push(format!(r#"{{"id":"{}","counter":{}}}"#, id_str, counter));
                            continue;
                        }
                    }
                    out.push(id_str);
                }
            } else if let Ok((id, counter)) = item.extract::<(String, i32)>() {
                out.push(format!(r#"{{"id":"{}","counter":{}}}"#, id, counter));
            }
        }
        return out;
    }
    Vec::new()
}

/// Re-encode an injected battle state -> 460-dim obs (injection parity and
/// the search pilot's state channel). `sim_idx` selects the determinization.
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, ascension_level=0))]
pub fn sync_battle_encode(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    ascension_level: u8,
) -> Vec<f32> {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    py.allow_threads(|| {
        let g = Game::from_sync_state(&state, sim_idx);
        let mut obs = [0.0f32; OBS_DIM];
        g.encode_state(&mut obs);
        obs.to_vec()
    })
}

/// Legal actions of an injected battle state (search wiring).
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, ascension_level=0))]
pub fn sync_battle_valid_actions(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    ascension_level: u8,
) -> Vec<usize> {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    py.allow_threads(|| Game::from_sync_state(&state, sim_idx).valid_actions())
}

/// MCTS search on an injected battle state (real-game search server unification).
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=50, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, prior=None, ascension_level=0))]
pub fn sync_battle_mcts(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    n_sims: usize,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    prior: Option<Vec<f32>>,
    ascension_level: u8,
) -> (usize, Vec<f32>) {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    py.allow_threads(|| {
        let g = Game::from_sync_state(&state, sim_idx);
        let mcts = RustMCTS::new(n_sims);
        let (best_act, pol) = mcts.search_with_prior(
            &g,
            rng_seed.wrapping_add(sim_idx),
            prior.as_deref(),
        );
        (best_act, pol.to_vec())
    })
}

#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=50, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, prior=None, ascension_level=0))]
pub fn sync_battle_mcts_with_outcome(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    n_sims: usize,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    prior: Option<Vec<f32>>,
    ascension_level: u8,
) -> (usize, Vec<f32>, f32, bool) {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    py.allow_threads(|| {
        let g = Game::from_sync_state(&state, sim_idx);
        let mcts = RustMCTS::new(n_sims);
        let (best_act, pol, max_q, is_survived) = mcts.search_with_outcome(
            &g,
            rng_seed.wrapping_add(sim_idx),
            prior.as_deref(),
        );
        (best_act, pol.to_vec(), max_q, is_survived)
    })
}

/// Neural-guided search leaves on an injected battle state (real-game search server unification).
/// Returns: (root_obs, Vec<(root_action, Option<terminal_val>, leaf_obs)>)
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=50, horizon_turns=2, horizon_steps=12, sim_idx=0, early_stop=true, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, ascension_level=0))]
pub fn sync_battle_leaves(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    n_sims: usize,
    horizon_turns: i32,
    horizon_steps: usize,
    sim_idx: u64,
    early_stop: bool,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    ascension_level: u8,
) -> (Vec<f32>, Vec<(usize, Option<f32>, Vec<f32>)>) {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    py.allow_threads(|| {
        let g = Game::from_sync_state(&state, sim_idx);
        let mut root_obs = [0.0f32; OBS_DIM];
        g.encode_state(&mut root_obs);
        let leaves = crate::mcts::rollout_leaves(
            &g,
            n_sims,
            horizon_turns,
            horizon_steps,
            rng_seed.wrapping_add(sim_idx),
            early_stop,
        );
        let res = leaves.into_iter().map(|l| (l.action, l.terminal, l.obs)).collect();
        (root_obs.to_vec(), res)
    })
}

/// Evaluates multi-action sequences via TurnSequencePlanner (Break-on-Draw Pareto Search) on a synced battle state.
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, beam_width=16, max_depth=8, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, ascension_level=0))]
pub fn sync_battle_turn_plan(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    beam_width: usize,
    max_depth: usize,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    ascension_level: u8,
) -> PyResult<Vec<Py<PyDict>>> {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, None,
        ascension_level,
    );
    let g = Game::from_sync_state(&state, sim_idx);
    let plans = crate::turn_planner::TurnSequencePlanner::plan_pareto(&g, beam_width, max_depth);
    let mut py_plans = Vec::with_capacity(plans.len());
    for p in plans {
        let d = PyDict::new(py);
        d.set_item("first_action", p.first_action)?;
        d.set_item("actions", p.actions)?;
        d.set_item("has_power", p.has_power)?;
        d.set_item("delta_hp", p.outcome.delta_hp)?;
        d.set_item("effective_block", p.outcome.effective_block)?;
        d.set_item("delta_damage", p.outcome.delta_damage)?;
        d.set_item("kills", p.outcome.kills)?;
        d.set_item("potions_used", p.outcome.potions_used)?;
        d.set_item("terminal", p.terminal)?;
        py_plans.push(d.unbind());
    }
    Ok(py_plans)
}

/// Step an action on an injected battle state using Break-on-Draw (BoD) horizon truncation.
/// Returns a detailed dict with successor state (player hp/block/energy, monster states, hand, cards, terminal status, obs).
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, action, sim_idx=0, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, monster_misc=None, ascension_level=0))]
pub fn sync_battle_step(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    action: usize,
    sim_idx: u64,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    monster_misc: Option<Vec<i32>>,
    ascension_level: u8,
) -> PyResult<Py<PyDict>> {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, monster_misc.as_deref(),
        ascension_level,
    );
    let (g, trans) = py.allow_threads(|| {
        let mut game = Game::from_sync_state(&state, sim_idx);
        let t = game.step_with_bod(action);
        (game, t)
    });

    let mut obs = [0.0f32; OBS_DIM];
    g.encode_state(&mut obs);

    let d = PyDict::new(py);
    d.set_item("player_hp", g.player.current_hp)?;
    d.set_item("player_max_hp", g.player.max_hp)?;
    d.set_item("player_block", g.player.block)?;
    d.set_item("player_energy", g.player.energy)?;

    let m_list = PyList::empty(py);
    for m in &g.monsters {
        let md = PyDict::new(py);
        md.set_item("name", m.name.as_str())?;
        md.set_item("hp", m.current_hp)?;
        md.set_item("max_hp", m.max_hp)?;
        md.set_item("block", m.block)?;
        md.set_item("alive", m.alive)?;
        md.set_item("intent", format!("{:?}", m.intent))?;
        md.set_item("intent_dmg", m.intent_damage)?;
        md.set_item("intent_hits", m.intent_hits)?;
        m_list.append(md)?;
    }
    d.set_item("monsters", m_list)?;

    let hand_list = PyList::empty(py);
    for c in &g.player.hand {
        hand_list.append(c.name())?;
    }
    d.set_item("hand", hand_list)?;
    d.set_item("discard_len", g.player.discard_pile.len())?;
    d.set_item("draw_len", g.player.draw_pile.len())?;
    d.set_item("exhaust_len", g.player.exhaust_pile.len())?;
    d.set_item("cards_played_this_turn", g.player.cards_played_this_turn)?;
    d.set_item("turn", g.turn)?;
    d.set_item("is_terminal", g.is_terminal())?;
    d.set_item("victory", g.victory)?;
    d.set_item("obs", obs.to_vec())?;
    d.set_item("valid_actions", g.valid_actions())?;

    let reason_str = match trans.break_reason {
        Some(crate::game::BreakReason::CardDraw) => Some("CardDraw"),
        Some(crate::game::BreakReason::CardGenerated) => Some("CardGenerated"),
        Some(crate::game::BreakReason::ShuffleOccurred) => Some("ShuffleOccurred"),
        Some(crate::game::BreakReason::TurnEnded) => Some("TurnEnded"),
        Some(crate::game::BreakReason::BattleEnded) => Some("BattleEnded"),
        None => None,
    };
    d.set_item("break_reason", reason_str)?;

    Ok(d.unbind())
}

/// Multi-Determinization ISMCTS search matching the on-device JNI bridge exactly.
#[pyfunction]
#[pyo3(signature = (player, potions, relics, hand, draw_pool, discard, exhaust, monsters, monster_powers, turn, rng_seed, n_sims=50, floor=None, act=None, is_hard_or_boss=None, floors_to_boss=None, prior=None, monster_misc=None, ascension_level=0))]
pub fn sync_battle_search(
    py: Python<'_>,
    player: (i32, i32, i32, i32, i32, Vec<(String, i32)>),
    potions: Vec<Option<String>>,
    relics: &Bound<'_, PyAny>,
    hand: Vec<SyncCardTuple>,
    draw_pool: Vec<SyncCardTuple>,
    discard: Vec<SyncCardTuple>,
    exhaust: Vec<SyncCardTuple>,
    monsters: Vec<SyncMonsterTuple>,
    monster_powers: Vec<Vec<(String, i32)>>,
    turn: i32,
    rng_seed: u64,
    n_sims: usize,
    floor: Option<i32>,
    act: Option<i32>,
    is_hard_or_boss: Option<bool>,
    floors_to_boss: Option<f32>,
    prior: Option<Vec<f32>>,
    monster_misc: Option<Vec<i32>>,
    ascension_level: u8,
) -> (usize, Vec<f32>, f32, bool) {
    let relic_strings = parse_py_relics(relics);
    let state = build_sync_state(
        &player, &potions, &relic_strings, &hand, &draw_pool, &discard, &exhaust,
        &monsters, &monster_powers, turn, rng_seed, floor, act, is_hard_or_boss, floors_to_boss, monster_misc.as_deref(),
        ascension_level,
    );
    py.allow_threads(|| {
        let (act, pol, max_q, is_survived, _, _) =
            crate::jni_bridge::search_sync_state(&state, prior.as_deref(), n_sims);
        (act, pol, max_q, is_survived)
    })
}

/// Direct JSON JNI search invocation: passes snapshot JSON string to native JNI search engine.
#[pyfunction]
pub fn jni_search(py: Python<'_>, json_str: &str, simulations: i32) -> String {
    py.allow_threads(|| crate::jni_bridge::run_native_search(json_str, simulations))
}

/// Step an action directly from a snapshot JSON string.
#[pyfunction]
#[pyo3(signature = (json_str, action, sim_idx=0))]
pub fn step_snapshot_json(
    py: Python<'_>,
    json_str: &str,
    action: usize,
    sim_idx: u64,
) -> PyResult<Py<PyDict>> {
    let (state, _) = match crate::jni_bridge::parse_snapshot_json_with_prior(json_str) {
        Ok(s) => s,
        Err(e) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("JSON parse error: {}", e)));
        }
    };

    let (g, trans) = py.allow_threads(|| {
        let mut game = Game::from_sync_state(&state, sim_idx);
        let t = game.step_with_bod(action);
        (game, t)
    });

    let mut obs = [0.0f32; OBS_DIM];
    g.encode_state(&mut obs);

    let d = PyDict::new(py);
    d.set_item("player_hp", g.player.current_hp)?;
    d.set_item("player_max_hp", g.player.max_hp)?;
    d.set_item("player_block", g.player.block)?;
    d.set_item("player_energy", g.player.energy)?;

    let m_list = PyList::empty(py);
    for m in &g.monsters {
        let md = PyDict::new(py);
        md.set_item("name", m.name.as_str())?;
        md.set_item("hp", m.current_hp)?;
        md.set_item("max_hp", m.max_hp)?;
        md.set_item("block", m.block)?;
        md.set_item("alive", m.alive)?;
        md.set_item("intent", format!("{:?}", m.intent))?;
        md.set_item("intent_dmg", m.intent_damage)?;
        md.set_item("intent_hits", m.intent_hits)?;
        m_list.append(md)?;
    }
    d.set_item("monsters", m_list)?;

    let hand_list = PyList::empty(py);
    for c in &g.player.hand {
        hand_list.append(c.name())?;
    }
    d.set_item("hand", hand_list)?;
    d.set_item("discard_len", g.player.discard_pile.len())?;
    d.set_item("draw_len", g.player.draw_pile.len())?;
    d.set_item("exhaust_len", g.player.exhaust_pile.len())?;
    d.set_item("cards_played_this_turn", g.player.cards_played_this_turn)?;
    d.set_item("turn", g.turn)?;
    d.set_item("is_terminal", g.is_terminal())?;
    d.set_item("victory", g.victory)?;
    d.set_item("obs", obs.to_vec())?;
    d.set_item("valid_actions", g.valid_actions())?;

    let reason_str = match trans.break_reason {
        Some(crate::game::BreakReason::CardDraw) => Some("CardDraw"),
        Some(crate::game::BreakReason::CardGenerated) => Some("CardGenerated"),
        Some(crate::game::BreakReason::ShuffleOccurred) => Some("ShuffleOccurred"),
        Some(crate::game::BreakReason::TurnEnded) => Some("TurnEnded"),
        Some(crate::game::BreakReason::BattleEnded) => Some("BattleEnded"),
        None => None,
    };
    d.set_item("break_reason", reason_str)?;

    Ok(d.unbind())
}



/// Encode the snapshot's state WITHOUT playing any action.
///
/// Snapshot fidelity probe: the mod hands the engine a JSON view of the live
/// fight; the only honest test of that handoff is to compare the 460 features
/// the engine derives from it against the 460 the Java encoder produced for the
/// same decision (obsdump.jsonl). Step-then-compare cannot do this, because the
/// step mutates the state first.
#[pyfunction]
pub fn encode_snapshot_json(py: Python<'_>, json_str: &str) -> PyResult<Py<PyDict>> {
    let (state, _) = match crate::jni_bridge::parse_snapshot_json_with_prior(json_str) {
        Ok(s) => s,
        Err(e) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("JSON parse error: {}", e)));
        }
    };
    let g = Game::from_sync_state(&state, 0);
    let mut obs = [0.0f32; OBS_DIM];
    g.encode_state(&mut obs);

    let d = PyDict::new(py);
    d.set_item("obs", obs.to_vec())?;
    d.set_item("player_hp", g.player.current_hp)?;
    d.set_item("player_max_hp", g.player.max_hp)?;
    d.set_item("player_block", g.player.block)?;
    d.set_item("player_energy", g.player.energy)?;
    d.set_item("turn", g.turn)?;
    d.set_item("is_terminal", g.is_terminal())?;
    let m_list = PyList::empty(py);
    for m in &g.monsters {
        let md = PyDict::new(py);
        md.set_item("name", m.name.as_str())?;
        md.set_item("hp", m.current_hp)?;
        md.set_item("max_hp", m.max_hp)?;
        md.set_item("alive", m.alive)?;
        md.set_item("intent_dmg", m.intent_damage)?;
        md.set_item("intent_hits", m.intent_hits)?;
        m_list.append(md)?;
    }
    d.set_item("monsters", m_list)?;
    let hand_list = PyList::empty(py);
    for c in &g.player.hand {
        hand_list.append(c.name())?;
    }
    d.set_item("hand", hand_list)?;
    d.set_item("draw_len", g.player.draw_pile.len())?;
    d.set_item("discard_len", g.player.discard_pile.len())?;
    d.set_item("exhaust_len", g.player.exhaust_pile.len())?;
    d.set_item("valid_actions", g.valid_actions())?;

    Ok(d.unbind())
}

/// Rollout outcome probe: the search's leaf value is a scalar from a greedy
/// playout, and a scalar cannot tell you WHY it is pessimistic. The playout can
/// lose the fight (Death) or run out of turns and be scored on damage dealt
/// (Horizon) — both land near -2, but only the second one is a value-formula
/// bug rather than a policy bug. This reports the mix directly.
#[pyfunction]
#[pyo3(signature = (json_str, n=64, seed=1, det=0))]
pub fn rollout_probe_json(
    py: Python<'_>,
    json_str: &str,
    n: usize,
    seed: u64,
    det: u64,
) -> PyResult<Py<PyDict>> {
    let (state, _) = match crate::jni_bridge::parse_snapshot_json_with_prior(json_str) {
        Ok(s) => s,
        Err(e) => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!("JSON parse error: {}", e)));
        }
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut wins = 0usize;
    let mut deaths = 0usize;
    let mut horizon = 0usize;
    let mut vals: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let root = Game::from_sync_state(&state, det);
        let mut sim = root.clone();
        let (v, kind) = crate::mcts::rollout_trace(&mut sim, &mut rng, &root);
        match kind {
            crate::mcts::RolloutEnd::Win => wins += 1,
            crate::mcts::RolloutEnd::Death => deaths += 1,
            crate::mcts::RolloutEnd::Horizon => horizon += 1,
        }
        vals.push(v);
    }
    let mean = if vals.is_empty() {
        0.0
    } else {
        vals.iter().sum::<f32>() / vals.len() as f32
    };
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pct = |q: f32| -> f32 {
        if vals.is_empty() {
            return 0.0;
        }
        let i = ((vals.len() - 1) as f32 * q) as usize;
        vals[i.min(vals.len() - 1)]
    };
    let p10 = pct(0.10);
    let p50 = pct(0.50);
    let p90 = pct(0.90);
    let d = PyDict::new(py);
    d.set_item("n", n)?;
    d.set_item("wins", wins)?;
    d.set_item("deaths", deaths)?;
    d.set_item("horizon", horizon)?;
    d.set_item("mean_value", mean)?;
    d.set_item("p10", p10)?;
    d.set_item("p50", p50)?;
    d.set_item("p90", p90)?;
    Ok(d.unbind())
}

/// Fit the learned playout weights (teardown section 5, P0-3) on real decisions.
/// Every string is one snapshot JSON, exactly as written to snapdump.jsonl. The
/// returned weights are what STS_PLAYOUT_W takes, so a fit can be priced with
/// tools/probe_rollout_ends.py before anything is deployed.
#[pyfunction]
#[pyo3(signature = (json_strs, iters=20, rollouts=8, lr=0.05, temp=1.0, seed=1))]
pub fn learn_playout_weights_json(
    py: Python<'_>,
    json_strs: Vec<String>,
    iters: usize,
    rollouts: usize,
    lr: f64,
    temp: f64,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let mut states: Vec<Game> = Vec::with_capacity(json_strs.len());
    for (i, s) in json_strs.iter().enumerate() {
        match crate::jni_bridge::parse_snapshot_json_with_prior(s) {
            Ok((state, _)) => states.push(Game::from_sync_state(&state, 0)),
            Err(e) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "JSON parse error at row {}: {}",
                    i, e
                )))
            }
        }
    }
    let report = crate::mcts::learn_playout_weights(
        &states,
        iters,
        rollouts,
        lr as f32,
        temp as f32,
        seed,
    );
    let d = PyDict::new(py);
    d.set_item("weights", report.weights.to_vec())?;
    let hist = PyList::empty(py);
    for (v, w) in report.history.iter() {
        hist.append((*v, *w))?;
    }
    d.set_item("history", hist)?;
    d.set_item("rollouts", report.rollouts)?;
    d.set_item("states", states.len())?;
    Ok(d.unbind())
}

/// Pairwise variant: rank the candidates at each decision instead of regressing
/// their value. See `mcts::learn_playout_rank` for why the absolute fit cannot
/// move an argmax. Returns `pair_acc` (share of candidate pairs ordered
/// correctly) and `pairs`, so a probe can tell a real fit from a dead one.
#[pyfunction]
#[pyo3(signature = (json_strs, iters=8, samples=8, lr=0.05, temp=1.0, seed=1, margin=0.05))]
pub fn learn_playout_rank_json(
    py: Python<'_>,
    json_strs: Vec<String>,
    iters: usize,
    samples: usize,
    lr: f64,
    temp: f64,
    seed: u64,
    margin: f64,
) -> PyResult<Py<PyDict>> {
    let mut states: Vec<Game> = Vec::with_capacity(json_strs.len());
    for (i, s) in json_strs.iter().enumerate() {
        match crate::jni_bridge::parse_snapshot_json_with_prior(s) {
            Ok((state, _)) => states.push(Game::from_sync_state(&state, 0)),
            Err(e) => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "JSON parse error at row {}: {}",
                    i, e
                )))
            }
        }
    }
    let report = crate::mcts::learn_playout_rank(
        &states,
        iters,
        samples,
        lr as f32,
        temp as f32,
        seed,
        margin as f32,
    );
    let d = PyDict::new(py);
    d.set_item("weights", report.weights.to_vec())?;
    d.set_item("pair_acc", report.pair_acc)?;
    d.set_item("pairs", report.pairs)?;
    let hist = PyList::empty(py);
    for (v, w) in report.history.iter() {
        hist.append((*v, *w))?;
    }
    d.set_item("history", hist)?;
    d.set_item("rollouts", report.rollouts)?;
    d.set_item("states", states.len())?;
    Ok(d.unbind())
}

/// Collect high-compute PUCT MCTS combat trajectories across Act 1-3 normal, elite,
/// and boss encounters for cross-entropy training of the `48 -> 32 -> 1` playout MLP.
#[pyfunction]
#[pyo3(signature = (n_fights=360, sims_per_ply=200, seed=1, only_wins=false))]
pub fn collect_playout_expert_data(
    py: Python<'_>,
    n_fights: usize,
    sims_per_ply: usize,
    seed: u64,
    only_wins: bool,
) -> PyResult<Py<PyDict>> {
    let batch = py.allow_threads(|| {
        crate::playout_policy::collect_playout_expert_samples(n_fights, sims_per_ply, seed, only_wins)
    });
    let d = PyDict::new(py);
    d.set_item("cand_feats_flat", batch.cand_feats_flat)?;
    d.set_item("group_lens", batch.group_lens)?;
    d.set_item("chosen_indices", batch.chosen_indices)?;
    d.set_item("target_dists_flat", batch.target_dists_flat)?;
    d.set_item("weights", batch.weights)?;
    d.set_item("wins", batch.wins)?;
    d.set_item("total_fights", batch.total_fights)?;
    d.set_item("feat_dim", crate::playout_policy::PLAYOUT_FEAT_DIM)?;
    d.set_item("hidden_dim", crate::playout_policy::PLAYOUT_HIDDEN)?;
    d.set_item("w_count", crate::playout_policy::PLAYOUT_W_COUNT)?;
    Ok(d.unbind())
}

#[pyfunction]
#[pyo3(signature = (json_str, max_steps=60, seed=1))]
pub fn playout_trace_json(
    py: Python<'_>,
    json_str: &str,
    max_steps: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    let (state, _) = crate::jni_bridge::parse_snapshot_json_with_prior(json_str)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("JSON parse error: {}", e)))?;
    let mut game = Game::from_sync_state(&state, 0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mlp = crate::playout_policy::active_mlp();

    let steps_list = PyList::empty(py);
    let mut step = 0usize;
    while !game.is_terminal() && step < max_steps {
        step += 1;
        let valid = game.valid_actions();
        if valid.is_empty() {
            break;
        }
        let (scores, _) = crate::playout_policy::score_candidates(&mlp, &game, &valid);
        let picked = if valid.len() == 1 {
            valid[0]
        } else {
            crate::playout_policy::pick_action(&game, &valid, &mut rng)
        };
        let row = PyDict::new(py);
        row.set_item("turn", game.turn)?;
        row.set_item("hp", game.player.current_hp)?;
        row.set_item("block", game.player.block)?;
        row.set_item("energy", game.player.energy)?;
        row.set_item("picked", picked)?;
        let cands = PyList::empty(py);
        for (&a, &s) in valid.iter().zip(scores.iter()) {
            let desc = if a == 75 {
                "EndTurn".to_string()
            } else if a >= 50 {
                let slot = (a - 50) / 5;
                format!("Pot({:?})", game.player.potions.get(slot).and_then(|p| *p))
            } else {
                let h = if a < 40 { a / 4 } else { a - 40 };
                let tgt = if a < 40 { a % 4 } else { 0 };
                format!("{:?}@{}", game.player.hand.get(h).map(|c| c.id), tgt)
            };
            cands.append((a, desc, s))?;
        }
        row.set_item("cands", cands)?;
        steps_list.append(row)?;
        game.apply_action(picked);
    }
    let out = PyDict::new(py);
    out.set_item("victory", game.victory)?;
    out.set_item("defeat", game.defeat)?;
    out.set_item("hp_end", game.player.current_hp)?;
    out.set_item("steps", steps_list)?;
    Ok(out.unbind())
}

#[pyfunction]
pub fn set_playout_weights(weights: Vec<f32>) -> PyResult<()> {
    crate::playout_policy::set_active_mlp_weights(&weights)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn get_playout_weights() -> Vec<f32> {
    crate::playout_policy::get_active_mlp_weights()
}

#[pyfunction]
#[pyo3(signature = (weights, nnue_weights=None, leaf_value_weights=None))]
pub fn set_playout_nnue_weights(
    weights: Vec<f32>,
    nnue_weights: Option<Vec<f32>>,
    leaf_value_weights: Option<Vec<f32>>,
) -> PyResult<()> {
    crate::playout_policy::set_active_mlp_weights_all(
        &weights,
        nnue_weights.as_deref(),
        leaf_value_weights.as_deref(),
    )
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn get_playout_nnue_weights() -> Option<Vec<f32>> {
    crate::playout_policy::get_active_nnue_weights()
}

#[pyfunction]
#[pyo3(signature = (weights=None))]
pub fn set_leaf_value_weights(weights: Option<Vec<f32>>) -> PyResult<()> {
    crate::playout_policy::set_active_leaf_value_weights(weights.as_deref())
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn get_leaf_value_weights() -> Option<Vec<f32>> {
    crate::playout_policy::get_active_leaf_value_weights()
}

#[pyfunction]
pub fn set_leaf_value_blend(blend: f32) -> PyResult<()> {
    crate::mcts::set_leaf_value_blend(blend).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn set_leaf_truncate_turns(turns: i32) -> PyResult<()> {
    crate::mcts::set_leaf_truncate_turns(turns).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn eval_leaf_value_parts(
    dense: Vec<f32>,
    mon_id: u16,
    relic_mask: u32,
    weights: Vec<f32>,
) -> PyResult<f32> {
    if dense.len() != crate::playout_policy::LEAF_DENSE_DIM {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "expected {} dense leaf features, got {}",
            crate::playout_policy::LEAF_DENSE_DIM,
            dense.len()
        )));
    }
    let leaf = crate::playout_policy::LeafValueNnue::from_flat(&weights).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "expected {} finite leaf_value weights, got {}",
            crate::playout_policy::LEAF_VALUE_W_COUNT,
            weights.len()
        ))
    })?;
    let mut arr = [0.0f32; crate::playout_policy::LEAF_DENSE_DIM];
    arr.copy_from_slice(&dense);
    Ok(leaf.evaluate_parts(&arr, mon_id, relic_mask))
}

#[pyfunction]
pub fn extract_leaf_value_features_json(json_str: &str) -> PyResult<(Vec<f32>, u16, u32)> {
    let (state, _) = crate::jni_bridge::parse_snapshot_json_with_prior(json_str)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("JSON parse error: {}", e)))?;
    let g = Game::from_sync_state(&state, 0);
    let dense = crate::playout_policy::extract_leaf_value_dense(&g);
    let mon_id = crate::playout_policy::extract_primary_monster_id(&g);
    let rmask = crate::playout_policy::extract_relic_synergy_mask(&g);
    Ok((dense.to_vec(), mon_id, rmask))
}

#[pyfunction]
pub fn set_search_root_mode(mode: &str) -> PyResult<()> {
    crate::mcts::set_search_root_mode(mode).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn set_search_prior_tau(tau: f32) -> PyResult<()> {
    crate::mcts::set_search_prior_tau(tau).map_err(pyo3::exceptions::PyValueError::new_err)
}

#[pyfunction]
pub fn set_gumbel_noise(scale: f32) -> PyResult<()> {
    crate::mcts::set_gumbel_noise(scale).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Fast parallel counterfactual combat rollout evaluator using the persistent WorkPool.
/// Each spec is `(deck_card_names, monster_names, relic_names, seed_base, n_games)`.
#[pyfunction]
pub fn batch_rollout_scores(
    py: Python<'_>,
    specs: Vec<(Vec<String>, Vec<String>, Vec<String>, u64, usize)>,
) -> Vec<Vec<f32>> {
    if specs.is_empty() {
        return Vec::new();
    }
    let n = specs.len();
    let specs_arc = std::sync::Arc::new(specs);
    let mlp_arc = crate::playout_policy::active_mlp();
    let out_slots: std::sync::Arc<Vec<std::sync::Mutex<Option<Vec<f32>>>>> =
        std::sync::Arc::new((0..n).map(|_| std::sync::Mutex::new(None)).collect());
    py.allow_threads(|| {
        let out_ref = std::sync::Arc::clone(&out_slots);
        WorkPool::global().run_batch((0..n).map(|idx| {
            let sp = std::sync::Arc::clone(&specs_arc);
            let mlp = std::sync::Arc::clone(&mlp_arc);
            let slots = std::sync::Arc::clone(&out_ref);
            move || {
                let (deck_names, monsters, relics, seed_base, n_games) = &sp[idx];
                let deck: Vec<Card> = deck_names
                    .iter()
                    .map(|name| {
                        let st = name.trim();
                        let (base, upg) = if let Some(b) = st.strip_suffix("+1") {
                            (b, true)
                        } else if let Some(b) = st.strip_suffix('+') {
                            (b, true)
                        } else {
                            (st, false)
                        };
                        Card::new(CardId::from_str(base), upg)
                    })
                    .collect();
                let mut scores = Vec::with_capacity(*n_games);
                for seed in 0..(*n_games as u64) {
                    let mut g = Game::new(
                        deck.clone(),
                        monsters.clone(),
                        1.0,
                        seed_base.wrapping_add(seed.wrapping_mul(31)).wrapping_add(17),
                        relics.clone(),
                    );
                    let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                        seed.wrapping_mul(29).wrapping_add(11),
                    );
                    let root = g.clone();
                    let (_v, _end) = crate::mcts::rollout_trace_untruncated_with_mlp(&mut g, &mut rng, &root, &mlp);
                    let sc = if g.victory {
                        100.0 + g.player.current_hp.max(0) as f32
                    } else {
                        0.0
                    };
                    scores.push(sc);
                }
                if let Ok(mut guard) = slots[idx].lock() {
                    *guard = Some(scores);
                }
            }
        }));
    });
    let mut results = Vec::with_capacity(n);
    for slot in out_slots.iter() {
        results.push(slot.lock().ok().and_then(|mut g| g.take()).unwrap_or_default());
    }
    results
}

#[pyclass]
pub struct RustIsTreeSession {
    inner: crate::is_tree_search::IsTreeSession,
}

impl RustIsTreeSession {
    pub fn from_game_and_ctx(
        game: Game,
        run_ctx: Option<FullRunEngine>,
        n_sims: usize,
        seed: u64,
        kl_beta: f32,
        uncertainty_gate: f32,
    ) -> Self {
        Self::from_game_and_ctx_with_opts(
            game,
            run_ctx,
            n_sims,
            seed,
            kl_beta,
            uncertainty_gate,
            4,
            true,
        )
    }

    pub fn from_game_and_ctx_with_opts(
        game: Game,
        run_ctx: Option<FullRunEngine>,
        n_sims: usize,
        seed: u64,
        kl_beta: f32,
        uncertainty_gate: f32,
        max_root_actions: usize,
        auto_end_turn: bool,
    ) -> Self {
        let mut cfg = crate::is_tree_search::IsTreeConfig::default();
        cfg.n_sims = n_sims;
        cfg.kl_beta = kl_beta;
        cfg.uncertainty_gate = uncertainty_gate;
        cfg.max_root_actions = max_root_actions.max(2);
        cfg.auto_end_turn = auto_end_turn;
        Self {
            inner: crate::is_tree_search::IsTreeSession::new_with_run_ctx(game, run_ctx, cfg, seed),
        }
    }
}

#[pymethods]
impl RustIsTreeSession {
    #[staticmethod]
    #[pyo3(signature = (env, n_sims=32, seed=1, kl_beta=0.02, uncertainty_gate=0.98, max_root_actions=4, auto_end_turn=true))]
    pub fn from_run_env(
        env: &RustFullRunEnv,
        n_sims: usize,
        seed: u64,
        kl_beta: f32,
        uncertainty_gate: f32,
        max_root_actions: usize,
        auto_end_turn: bool,
    ) -> PyResult<Self> {
        let game = env.engine.active_battle.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err("RustFullRunEnv is not currently in combat")
        })?;
        Ok(Self::from_game_and_ctx_with_opts(
            game.clone(),
            Some(env.engine.clone()),
            n_sims,
            seed,
            kl_beta,
            uncertainty_gate,
            max_root_actions,
            auto_end_turn,
        ))
    }

    #[staticmethod]
    #[pyo3(signature = (snap, n_sims=32, seed=1, kl_beta=0.02, uncertainty_gate=0.98, max_root_actions=4, auto_end_turn=true))]
    pub fn from_snapshot(
        snap: &CombatSnapshot,
        n_sims: usize,
        seed: u64,
        kl_beta: f32,
        uncertainty_gate: f32,
        max_root_actions: usize,
        auto_end_turn: bool,
    ) -> PyResult<Self> {
        let mut cfg = crate::is_tree_search::IsTreeConfig::default();
        cfg.n_sims = n_sims;
        cfg.kl_beta = kl_beta;
        cfg.uncertainty_gate = uncertainty_gate;
        cfg.max_root_actions = max_root_actions.max(2);
        cfg.auto_end_turn = auto_end_turn;
        Ok(Self {
            inner: crate::is_tree_search::IsTreeSession::new(snap.game.clone(), cfg, seed),
        })
    }

    pub fn root_public_wire<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let bytes = self.inner.root_public_wire();
        PyBytes::new(py, &bytes)
    }

    pub fn set_root_prior(&mut self, logits: Vec<f32>, value: f32) -> PyResult<()> {
        self.inner
            .set_root_prior(&logits, value)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    pub fn next_leaf_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_batch: usize,
    ) -> Vec<Bound<'py, PyBytes>> {
        self.inner
            .next_leaf_batch(max_batch)
            .into_iter()
            .map(|w| PyBytes::new(py, &w))
            .collect()
    }

    pub fn apply_leaf_eval(&mut self, logits_flat: Vec<f32>, values: Vec<f32>) -> PyResult<()> {
        self.inner
            .apply_leaf_eval(&logits_flat, &values)
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    pub fn is_done(&self) -> bool {
        self.inner.is_done()
    }

    pub fn finish(&self) -> (usize, Vec<f32>, f32, usize, bool) {
        let res = self.inner.finish();
        (
            res.best_action,
            res.root_pi.to_vec(),
            res.root_q,
            res.sims_executed,
            res.gate_skipped,
        )
    }
}

#[cfg(test)]
mod scaffold_key_tests {
    use super::*;

    #[test]
    fn grant_scaffold_keys_seeded_preserves_0_to_3_and_supports_4_to_7() {
        let mut eng = FullRunEngine::new(100);
        grant_scaffold_keys_seeded(&mut eng, 0, 0);
        assert_eq!(eng.has_keys(), (false, false, false));
        grant_scaffold_keys_seeded(&mut eng, 1, 1);
        assert_eq!(eng.has_keys(), (false, false, true));
        grant_scaffold_keys_seeded(&mut eng, 2, 2);
        assert_eq!(eng.has_keys(), (false, true, true));
        grant_scaffold_keys_seeded(&mut eng, 3, 3);
        assert_eq!(eng.has_keys(), (true, true, true));
        grant_scaffold_keys_seeded(&mut eng, 8, 4);
        assert_eq!(eng.has_keys(), (true, true, true));

        // 4: missing Sapphire only; 5: missing Emerald only
        grant_scaffold_keys_seeded(&mut eng, 4, 42);
        assert_eq!(eng.has_keys(), (true, true, false));
        grant_scaffold_keys_seeded(&mut eng, 5, 42);
        assert_eq!(eng.has_keys(), (true, false, true));

        // 6: uniform 2-of-3 across seed % 3
        let mut seen6 = std::collections::HashSet::new();
        for sd in 0..9u64 {
            grant_scaffold_keys_seeded(&mut eng, 6, sd);
            let k = eng.has_keys();
            let cnt = (k.0 as u8) + (k.1 as u8) + (k.2 as u8);
            assert_eq!(cnt, 2, "mode 6 must grant exactly 2 keys (seed={sd})");
            seen6.insert(k);
        }
        assert_eq!(seen6.len(), 3, "mode 6 must cover all three 2-of-3 key patterns");

        // 7: uniform 1-of-3 across seed % 3
        let mut seen7 = std::collections::HashSet::new();
        for sd in 0..9u64 {
            grant_scaffold_keys_seeded(&mut eng, 7, sd);
            let k = eng.has_keys();
            let cnt = (k.0 as u8) + (k.1 as u8) + (k.2 as u8);
            assert_eq!(cnt, 1, "mode 7 must grant exactly 1 key (seed={sd})");
            seen7.insert(k);
        }
        assert_eq!(seen7.len(), 3, "mode 7 must cover all three 1-of-3 key patterns");
    }

    #[test]
    fn build_sync_state_threads_and_clamps_ascension_level() {
        let player = (70, 80, 0, 3, 3, Vec::new());
        let potions = vec![None; 3];
        let relics: Vec<String> = Vec::new();
        let hand: Vec<SyncCardTuple> = Vec::new();
        let draw_pool: Vec<SyncCardTuple> = Vec::new();
        let discard: Vec<SyncCardTuple> = Vec::new();
        let exhaust: Vec<SyncCardTuple> = Vec::new();
        let monsters = vec![("Cultist".to_string(), 50, 50, 0, true, "BUFF".to_string(), 0, 0, 0, 0)];
        let mpowers = vec![Vec::new()];

        let st17 = build_sync_state(
            &player, &potions, &relics, &hand, &draw_pool, &discard, &exhaust,
            &monsters, &mpowers, 1, 99, Some(1), Some(1), None, None, None, 17,
        );
        assert_eq!(st17.ascension_level, 17);

        let st_clamp = build_sync_state(
            &player, &potions, &relics, &hand, &draw_pool, &discard, &exhaust,
            &monsters, &mpowers, 1, 99, Some(1), Some(1), None, None, None, 25,
        );
        assert_eq!(st_clamp.ascension_level, 20);
    }
}
