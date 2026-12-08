use std::collections::VecDeque;

use crate::full_run::{FullRunEngine, RunPhase};
use crate::game::{Game, ACTION_END_TURN};
use crate::player::PotionId;
use crate::preview::{
    encode_unified_combat, encode_unified_combat_with_ctx_opt_priv, encode_unified_macro,
    encode_unified_macro_opt_priv, DEC_COMBAT, UNIFIED_WIRE_BYTES,
};
use crate::py_binding::{
    capture_combat_snapshot_from_engine, grant_scaffold_keys_seeded, init_practice_game,
    CombatSnapshot, RunSnapshot,
};

#[derive(Clone, Copy)]
pub(super) struct PreBattleRes {
    pub(super) max_hp: i32,
    pub(super) gold: i32,
    pub(super) girya_counter: i32,
    pub(super) ritual_dagger_damage: i32,
}

#[inline]
pub(super) fn capture_pre_battle_res(eng: &FullRunEngine) -> PreBattleRes {
    PreBattleRes {
        max_hp: eng.player.max_hp,
        gold: eng.gold,
        girya_counter: eng.player.girya_counter,
        ritual_dagger_damage: eng.player.ritual_dagger_damage,
    }
}

pub(super) type CapturedResPair = (Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>, Vec<u8>, Vec<f32>);

#[derive(Default, Clone)]
pub(super) struct SlotStepResult {
    pub(super) is_battle_step: bool,
    pub(super) battle_over: bool,
    pub(super) battle_won: bool,
    pub(super) run_over: bool,
    pub(super) run_won: bool,
    pub(super) new_act: i32,
    pub(super) new_floor: i32,
    pub(super) hp_after: i32,
    pub(super) max_hp_after: i32,
    pub(super) last_battle_won: bool,
    pub(super) captured_snapshot: Option<CombatSnapshot>,
    pub(super) captured_run_snapshot: Option<RunSnapshot>,
    pub(super) captured_res_pair: Option<CapturedResPair>,
    pub(super) auto_end_turns_skipped: u32,
}

#[derive(Default, Clone, Copy)]
pub(super) struct EncodeMeta {
    pub(super) dec_type: i64,
    pub(super) mode: i64,
    pub(super) act: i32,
    pub(super) floor: i32,
    pub(super) hp: i32,
    pub(super) max_hp: i32,
}

/// Maps `(act, floor)` into the canonical 6-bucket run snapshot partition.
#[inline]
pub(super) fn canonical_bucket(act: usize, floor: usize) -> &'static str {
    if act <= 1 {
        "act1_boss_pre"
    } else if act == 2 {
        if floor < 27 {
            "act2_mid"
        } else {
            "act2_preboss"
        }
    } else if act == 3 {
        if floor < 44 {
            "act3_mid"
        } else {
            "act3_preboss"
        }
    } else {
        "act4_entry"
    }
}

pub(super) fn battle_encounter_label(g: &Game) -> String {
    if let Some(boss) = g.monsters.iter().find(|m| m.is_boss) {
        return boss.name.as_str().to_string();
    }
    if let Some(elite) = g.monsters.iter().find(|m| m.is_elite) {
        return elite.name.as_str().to_string();
    }
    let mut names: Vec<&str> = Vec::new();
    for m in &g.monsters {
        let n = m.name.as_str();
        if !names.contains(&n) {
            names.push(n);
        }
    }
    if names.is_empty() {
        "Unknown".to_string()
    } else {
        names.join("+")
    }
}

pub(super) fn engine_room_type_label(eng: &FullRunEngine) -> String {
    if eng.pending_event_combat.is_some() {
        return "EventCombat".to_string();
    }
    if let Some(idx) = eng.current_node_idx {
        if let Some(node) = eng.map.nodes.get(idx) {
            return match node.room_type {
                crate::map::RoomType::Monster => "Monster",
                crate::map::RoomType::Elite => "Elite",
                crate::map::RoomType::Boss => "Boss",
                crate::map::RoomType::Rest => "Rest",
                crate::map::RoomType::Shop => "Shop",
                crate::map::RoomType::Event => "Event",
                crate::map::RoomType::Treasure => "Treasure",
            }
            .to_string();
        }
    }
    "Unknown".to_string()
}

pub(super) fn resolve_slot_sims(
    s: &VecSlot,
    default_sims: usize,
    hall_sims: Option<usize>,
    elite_sims: Option<usize>,
    boss_sims: Option<usize>,
) -> usize {
    if s.mode == 0 {
        let g = s.practice.as_ref().expect("practice slot missing game");
        if g.monsters.iter().any(|m| m.is_boss) {
            boss_sims.unwrap_or(default_sims)
        } else if g.monsters.iter().any(|m| m.is_elite) {
            elite_sims.unwrap_or(default_sims)
        } else {
            hall_sims.unwrap_or(default_sims)
        }
    } else {
        let eng = s.engine.as_ref().expect("full-run slot missing engine");
        let b = eng.active_battle.as_ref().expect("full-run slot not in combat");
        if eng.is_boss() || b.monsters.iter().any(|m| m.is_boss) {
            boss_sims.unwrap_or(default_sims)
        } else if eng.is_elite_or_boss() || b.monsters.iter().any(|m| m.is_elite) {
            elite_sims.unwrap_or(default_sims)
        } else {
            hall_sims.unwrap_or(default_sims)
        }
    }
}

#[inline]
pub(super) fn init_macro_slot_state(eng: &FullRunEngine, in_battle: bool) -> (i64, Vec<usize>) {
    if in_battle {
        (0i64, Vec::new())
    } else {
        let (fr, mmap) = encode_unified_macro_opt_priv(eng, false);
        (fr.decision_type, mmap)
    }
}

#[derive(Clone)]
pub(super) struct VecSlot {
    pub(super) mode: i64, // 1 = full run, 0 = combat practice
    pub(super) engine: Option<FullRunEngine>,
    pub(super) practice: Option<Game>,
    pub(super) practice_act: usize,
    pub(super) practice_floor: usize,
    pub(super) prev_max_hp: i32,
    pub(super) last_battle_won: bool,
    pub(super) battle_snap_taken: bool,
    pub(super) last_dec_type: i64,
    pub(super) last_macro_map: Vec<usize>,
    pub(super) auto_end_turn: bool,
    pub(super) canonical_res_ref: bool,
    pub(super) last_encounter: String,
    pub(super) last_room_type: String,
    pub(super) pre_battle_res: Option<PreBattleRes>,
    pub(super) battle_seq: i64,
    pub(super) is_fork: bool,
    pub(super) macro_ring: VecDeque<(usize, usize, FullRunEngine)>,
    pub(super) ring_last_floor: usize,
    pub(super) milestone_stage: u8,
}

impl VecSlot {
    pub(super) fn new_full(seed: u64, scaffold_keys: usize, ascension_level: u8) -> Self {
        Self::new_full_with_config(seed, scaffold_keys, ascension_level, true)
    }

    pub(super) fn new_full_with_config(
        seed: u64,
        scaffold_keys: usize,
        ascension_level: u8,
        interactive_unified: bool,
    ) -> Self {
        let mut eng = FullRunEngine::new_with_config(seed, ascension_level, interactive_unified);
        if scaffold_keys > 0 {
            grant_scaffold_keys_seeded(&mut eng, scaffold_keys, seed);
        }
        let max_hp = eng.player.max_hp;
        let in_battle = eng.phase == RunPhase::Battle;
        let pre_res = if in_battle { Some(capture_pre_battle_res(&eng)) } else { None };
        let (init_dec_type, init_macro_map) = init_macro_slot_state(&eng, in_battle);
        let mut slot = Self {
            mode: 1,
            engine: Some(eng),
            practice: None,
            practice_act: 1,
            practice_floor: 0,
            prev_max_hp: max_hp,
            last_battle_won: false,
            battle_snap_taken: in_battle,
            last_dec_type: init_dec_type,
            last_macro_map: init_macro_map,
            auto_end_turn: false,
            canonical_res_ref: false,
            last_encounter: String::new(),
            last_room_type: String::new(),
            pre_battle_res: pre_res,
            battle_seq: 0,
            is_fork: false,
            macro_ring: VecDeque::with_capacity(4),
            ring_last_floor: 0,
            milestone_stage: 0,
        };
        slot.maybe_capture_macro_ring();
        slot
    }

    pub(super) fn new_fork(snapshot: &RunSnapshot, fresh_seed: u64) -> Self {
        use rand_xoshiro::rand_core::SeedableRng;
        let mut eng = snapshot.engine.clone();
        eng.seed = fresh_seed;
        eng.rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(fresh_seed);
        let max_hp = eng.player.max_hp;
        let in_battle = eng.phase == RunPhase::Battle;
        let pre_res = if in_battle { Some(capture_pre_battle_res(&eng)) } else { None };
        let (init_dec_type, init_macro_map) = init_macro_slot_state(&eng, in_battle);
        Self {
            mode: 1,
            engine: Some(eng),
            practice: None,
            practice_act: 1,
            practice_floor: 0,
            prev_max_hp: max_hp,
            last_battle_won: false,
            battle_snap_taken: in_battle,
            last_dec_type: init_dec_type,
            last_macro_map: init_macro_map,
            auto_end_turn: false,
            canonical_res_ref: false,
            last_encounter: String::new(),
            last_room_type: String::new(),
            pre_battle_res: pre_res,
            battle_seq: 0,
            is_fork: true,
            macro_ring: VecDeque::new(),
            ring_last_floor: 0,
            milestone_stage: 0,
        }
    }

    pub(super) fn new_practice(snapshot: &CombatSnapshot, fresh_seed: u64) -> Self {
        let game = init_practice_game(&snapshot.game, fresh_seed);
        let max_hp = game.player.max_hp;
        let enc = battle_encounter_label(&game);
        Self {
            mode: 0,
            engine: None,
            practice: Some(game),
            practice_act: snapshot.act,
            practice_floor: snapshot.floor,
            prev_max_hp: max_hp,
            last_battle_won: false,
            battle_snap_taken: true,
            last_dec_type: 0,
            last_macro_map: Vec::new(),
            auto_end_turn: false,
            canonical_res_ref: false,
            last_encounter: enc,
            last_room_type: "Practice".to_string(),
            pre_battle_res: None,
            battle_seq: 0,
            is_fork: false,
            macro_ring: VecDeque::new(),
            ring_last_floor: 0,
            milestone_stage: 0,
        }
    }

    pub(super) fn new_vine_branch(
        eng: FullRunEngine,
        dec_type: i64,
        macro_map: Vec<usize>,
    ) -> Self {
        let max_hp = eng.player.max_hp;
        Self {
            mode: 1,
            engine: Some(eng),
            practice: None,
            practice_act: 1,
            practice_floor: 0,
            prev_max_hp: max_hp,
            last_battle_won: false,
            battle_snap_taken: false,
            last_dec_type: dec_type,
            last_macro_map: macro_map,
            auto_end_turn: true,
            canonical_res_ref: false,
            last_encounter: String::new(),
            last_room_type: String::new(),
            pre_battle_res: None,
            battle_seq: 0,
            is_fork: true,
            macro_ring: VecDeque::new(),
            ring_last_floor: 0,
            milestone_stage: 0,
        }
    }

    #[inline]
    pub(super) fn encode_into(
        &mut self,
        wire_dst: &mut [u8],
        priv_dst: &mut [f32],
        mode_override: Option<i64>,
    ) -> (i64, i64, i32, i32, i32, i32) {
        self.encode_into_opt_priv(Some(wire_dst), None, Some(priv_dst), mode_override)
    }

    #[inline]
    pub(super) fn encode_into_opt_priv(
        &mut self,
        wire_dst: Option<&mut [u8]>,
        soa_dst: Option<(&[usize; 14], usize)>,
        priv_dst: Option<&mut [f32]>,
        mode_override: Option<i64>,
    ) -> (i64, i64, i32, i32, i32, i32) {
        let compute_priv = priv_dst.is_some();
        if self.mode == 0 {
            let g = self.practice.as_ref().expect("practice slot missing game");
            let m = mode_override.unwrap_or(0);
            let frame = encode_unified_combat_with_ctx_opt_priv(g, None, None, m, compute_priv);
            if let Some(dst) = wire_dst {
                frame.write_public_to_bytes(dst);
            }
            if let Some((addrs, row_idx)) = soa_dst {
                unsafe {
                    frame.write_public_to_soa_ptrs(row_idx, addrs);
                }
            }
            if let Some(pd) = priv_dst {
                pd.copy_from_slice(&frame.priv_feats);
            }
            self.last_dec_type = frame.decision_type;
            self.last_macro_map.clear();
            return (
                frame.decision_type,
                0,
                self.practice_act as i32,
                self.practice_floor as i32,
                g.player.current_hp,
                g.player.max_hp,
            );
        }

        let eng = self.engine.as_ref().expect("full-run slot missing engine");
        let m = mode_override.unwrap_or(1);
        if eng.phase == RunPhase::Battle && self.pre_battle_res.is_none() {
            self.pre_battle_res = Some(capture_pre_battle_res(eng));
        }
        let (frame, macro_map) = if eng.phase == RunPhase::Battle {
            if let Some(ref b) = eng.active_battle {
                let ctx_opt = if m == 0 { None } else { Some(eng) };
                (
                    encode_unified_combat_with_ctx_opt_priv(b, None, ctx_opt, m, compute_priv),
                    Vec::new(),
                )
            } else {
                encode_unified_macro_opt_priv(eng, compute_priv)
            }
        } else {
            encode_unified_macro_opt_priv(eng, compute_priv)
        };
        if let Some(dst) = wire_dst {
            frame.write_public_to_bytes(dst);
        }
        if let Some((addrs, row_idx)) = soa_dst {
            unsafe {
                frame.write_public_to_soa_ptrs(row_idx, addrs);
            }
        }
        if let Some(pd) = priv_dst {
            pd.copy_from_slice(&frame.priv_feats);
        }
        self.last_dec_type = frame.decision_type;
        self.last_macro_map = macro_map;

        let (hp, max_hp) = if eng.phase == RunPhase::Battle {
            if let Some(ref b) = eng.active_battle {
                (b.player.current_hp, b.player.max_hp)
            } else {
                (eng.player.current_hp, eng.player.max_hp)
            }
        } else {
            (eng.player.current_hp, eng.player.max_hp)
        };
        (
            frame.decision_type,
            1,
            eng.act as i32,
            eng.current_floor as i32,
            hp,
            max_hp,
        )
    }

    #[inline]
    pub(super) fn maybe_capture_macro_ring(&mut self) {
        if self.is_fork || self.mode != 1 {
            return;
        }
        let Some(ref eng) = self.engine else { return };
        if eng.phase != RunPhase::Battle
            && !matches!(eng.phase, RunPhase::GameOver | RunPhase::Victory)
            && eng.active_battle.is_none()
            && eng.current_floor >= 1
            && eng.current_floor > self.ring_last_floor
        {
            self.ring_last_floor = eng.current_floor;
            if self.macro_ring.len() >= 4 {
                self.macro_ring.pop_front();
            }
            self.macro_ring
                .push_back((eng.act, eng.current_floor, eng.clone()));
        }
    }

    #[inline]
    fn maybe_emit_run_snapshot(&mut self, was_terminal: bool) -> Option<RunSnapshot> {
        if self.is_fork || self.mode != 1 {
            return None;
        }
        let Some(ref eng) = self.engine else { return None };
        if !was_terminal && eng.phase == RunPhase::GameOver {
            let snap = if eng.current_floor >= 12 && !self.macro_ring.is_empty() {
                let max_back = eng.current_floor.saturating_sub(2);
                let chosen = self
                    .macro_ring
                    .iter()
                    .rev()
                    .find(|&&(_, s_floor, _)| s_floor <= max_back)
                    .unwrap_or_else(|| self.macro_ring.front().unwrap());
                let (s_act, s_floor, ref s_eng) = *chosen;
                let bucket = canonical_bucket(s_act, s_floor).to_string();
                Some(RunSnapshot::with_meta(
                    s_eng.clone(),
                    bucket,
                    eng.current_floor + 1,
                    self.last_encounter.clone(),
                    true,
                ))
            } else {
                None
            };
            self.macro_ring.clear();
            return snap;
        }
        if matches!(eng.phase, RunPhase::GameOver | RunPhase::Victory) {
            self.macro_ring.clear();
            return None;
        }
        if eng.phase == RunPhase::Battle || eng.active_battle.is_some() {
            return None;
        }
        let act = eng.act;
        let floor = eng.current_floor;
        let milestone: Option<(u8, &'static str, usize)> =
            if act == 1 && floor >= 15 && (self.milestone_stage & (1 << 0)) == 0 {
                Some((1 << 0, "act1_boss_pre", 17))
            } else if act == 2 && (24..=26).contains(&floor) && (self.milestone_stage & (1 << 1)) == 0 {
                Some((1 << 1, "act2_mid", 28))
            } else if act == 2 && (30..=32).contains(&floor) && (self.milestone_stage & (1 << 2)) == 0 {
                Some((1 << 2, "act2_preboss", 34))
            } else if act == 3 && (41..=43).contains(&floor) && (self.milestone_stage & (1 << 3)) == 0 {
                Some((1 << 3, "act3_mid", 45))
            } else if act == 3 && (47..=49).contains(&floor) && (self.milestone_stage & (1 << 4)) == 0 {
                Some((1 << 4, "act3_preboss", 51))
            } else if act >= 4 && floor == 51 && (self.milestone_stage & (1 << 5)) == 0 {
                Some((1 << 5, "act4_entry", 56))
            } else {
                None
            };
        let (bit, bucket, target_floor) = milestone?;
        self.milestone_stage |= bit;
        Some(RunSnapshot::with_meta(
            eng.clone(),
            bucket.to_string(),
            target_floor,
            String::new(),
            false,
        ))
    }

    fn capture_post_battle_res_pair(
        eng: &mut FullRunEngine,
        pre_res: Option<PreBattleRes>,
        pre_resolve_potions: [Option<PotionId>; 5],
        combat_gold: i32,
        combat_max_hp_gain: i32,
        term_pair_opt: Option<(Vec<u8>, Vec<f32>)>,
        canonical_res_ref: bool,
    ) -> Option<CapturedResPair> {
        if !canonical_res_ref {
            let has_kept_pots = (0..5).any(|k| {
                pre_resolve_potions[k].is_some() && eng.player.potions[k] == pre_resolve_potions[k]
            });
            let has_cyclic = eng.player.pen_nib_count != 0
                || eng.player.pen_nib_active
                || eng.player.happy_flower_counter != 0
                || eng.player.incense_burner_counter != 0
                || eng.player.sundial_counter != 0
                || eng.player.nunchaku_count != 0
                || eng.player.ink_bottle_count != 0;
            let has_gains = pre_res.map_or(false, |pr| {
                combat_max_hp_gain != 0
                    || combat_gold != 0
                    || eng.player.girya_counter != pr.girya_counter
                    || eng.player.ritual_dagger_damage != pr.ritual_dagger_damage
            });
            if !(has_kept_pots || has_cyclic || has_gains) {
                return None;
            }
        }
        let (term_wire, term_priv) = term_pair_opt?;
        let (act_fr, _) = encode_unified_macro(eng);
        let mut act_wire = vec![0u8; UNIFIED_WIRE_BYTES];
        act_fr.write_public_to_bytes(&mut act_wire);
        let act_priv = act_fr.priv_feats.to_vec();

        let saved_potions = eng.player.potions;
        let saved_max_hp = eng.player.max_hp;
        let saved_hp = eng.player.current_hp;
        let saved_gold = eng.gold;
        let saved_pen_c = eng.player.pen_nib_count;
        let saved_pen_a = eng.player.pen_nib_active;
        let saved_pen_p = eng.player.pen_nib_power;
        let saved_hf = eng.player.happy_flower_counter;
        let saved_ib = eng.player.incense_burner_counter;
        let saved_sd = eng.player.sundial_counter;
        let saved_nu = eng.player.nunchaku_count;
        let saved_ink = eng.player.ink_bottle_count;
        let saved_girya = eng.player.girya_counter;
        let saved_ritual = eng.player.ritual_dagger_damage;

        if canonical_res_ref {
            eng.player.potions = [None; 5];
        } else {
            for k in 0..5 {
                if pre_resolve_potions[k].is_some() && eng.player.potions[k] == pre_resolve_potions[k] {
                    eng.player.potions[k] = None;
                }
            }
        }
        eng.player.pen_nib_count = 0;
        eng.player.pen_nib_active = false;
        eng.player.pen_nib_power = false;
        eng.player.happy_flower_counter = 0;
        eng.player.incense_burner_counter = 0;
        eng.player.sundial_counter = 0;
        eng.player.nunchaku_count = 0;
        eng.player.ink_bottle_count = 0;
        if canonical_res_ref {
            let base_mhp = if let Some(pr) = pre_res {
                eng.gold = pr.gold;
                eng.player.girya_counter = pr.girya_counter;
                eng.player.ritual_dagger_damage = pr.ritual_dagger_damage;
                pr.max_hp.max(1)
            } else {
                eng.gold = (eng.gold - combat_gold).max(0);
                (eng.player.max_hp - combat_max_hp_gain).max(1)
            };
            eng.player.max_hp = base_mhp;
            eng.player.current_hp = ((0.75 * base_mhp as f32).round() as i32).clamp(1, base_mhp);
        } else if let Some(pr) = pre_res {
            let base_mhp = (eng.player.max_hp - combat_max_hp_gain).max(1);
            eng.player.max_hp = base_mhp;
            eng.player.current_hp = eng.player.current_hp.min(base_mhp);
            eng.gold = (eng.gold - combat_gold).max(0);
            eng.player.girya_counter = pr.girya_counter;
            eng.player.ritual_dagger_damage = pr.ritual_dagger_damage;
        }
        let (base_fr, _) = encode_unified_macro(eng);
        let mut base_wire = vec![0u8; UNIFIED_WIRE_BYTES];
        base_fr.write_public_to_bytes(&mut base_wire);
        let base_priv = base_fr.priv_feats.to_vec();

        eng.player.potions = saved_potions;
        eng.player.max_hp = saved_max_hp;
        eng.player.current_hp = saved_hp;
        eng.gold = saved_gold;
        eng.player.pen_nib_count = saved_pen_c;
        eng.player.pen_nib_active = saved_pen_a;
        eng.player.pen_nib_power = saved_pen_p;
        eng.player.happy_flower_counter = saved_hf;
        eng.player.incense_burner_counter = saved_ib;
        eng.player.sundial_counter = saved_sd;
        eng.player.nunchaku_count = saved_nu;
        eng.player.ink_bottle_count = saved_ink;
        eng.player.girya_counter = saved_girya;
        eng.player.ritual_dagger_damage = saved_ritual;

        Some((term_wire, term_priv, act_wire, act_priv, base_wire, base_priv))
    }

    #[inline]
    pub(super) fn step_one(&mut self, action: usize) -> SlotStepResult {
        if self.mode == 0 {
            let g = self.practice.as_mut().expect("practice slot missing game");
            g.apply_action(action);
            let mut auto_skipped = 0u32;
            if self.auto_end_turn {
                while auto_skipped < 4 && !g.is_terminal() && g.pending_select.is_none() {
                    let va = g.valid_actions();
                    if va.len() == 1 && va[0] == ACTION_END_TURN {
                        g.apply_action(ACTION_END_TURN);
                        auto_skipped += 1;
                    } else {
                        break;
                    }
                }
            }
            let over = g.is_terminal();
            let won = g.victory;
            if over {
                self.battle_seq += 1;
            }
            return SlotStepResult {
                is_battle_step: true,
                battle_over: over,
                battle_won: won,
                run_over: over,
                run_won: won,
                new_act: self.practice_act as i32,
                new_floor: self.practice_floor as i32,
                hp_after: g.player.current_hp,
                max_hp_after: g.player.max_hp,
                last_battle_won: won,
                captured_snapshot: None,
                captured_run_snapshot: None,
                captured_res_pair: None,
                auto_end_turns_skipped: auto_skipped,
            };
        }

        let (in_battle, was_terminal) = {
            let eng = self.engine.as_ref().expect("full-run slot missing engine");
            (
                eng.phase == RunPhase::Battle && eng.active_battle.is_some(),
                matches!(eng.phase, RunPhase::GameOver | RunPhase::Victory),
            )
        };
        let mut battle_over = false;
        let mut battle_won = false;
        let mut hp_after;
        let mut max_hp_after;
        let mut auto_skipped = 0u32;
        let mut captured_res_pair: Option<CapturedResPair> = None;
        let canonical_res_ref = self.canonical_res_ref;

        {
            let eng = self.engine.as_mut().expect("full-run slot missing engine");
            hp_after = eng.player.current_hp;
            max_hp_after = eng.player.max_hp;

            if in_battle {
                if self.pre_battle_res.is_none() {
                    self.pre_battle_res = Some(capture_pre_battle_res(eng));
                }
                if let Some(ref b) = eng.active_battle {
                    self.last_room_type = engine_room_type_label(eng);
                    self.last_encounter = if eng.is_boss() {
                        eng.current_act_boss.clone()
                    } else {
                        battle_encounter_label(b)
                    };
                }
                if let Some(ref mut b) = eng.active_battle {
                    b.apply_action(action);
                    if self.auto_end_turn {
                        while auto_skipped < 4 && !b.is_terminal() && b.pending_select.is_none() {
                            let va = b.valid_actions();
                            if va.len() == 1 && va[0] == ACTION_END_TURN {
                                b.apply_action(ACTION_END_TURN);
                                auto_skipped += 1;
                            } else {
                                break;
                            }
                        }
                    }
                    hp_after = b.player.current_hp;
                    max_hp_after = b.player.max_hp;
                    if b.is_terminal() {
                        battle_over = true;
                        battle_won = b.victory;
                    }
                }
                if battle_over {
                    let pre_res = self.pre_battle_res.take();
                    let (pre_resolve_potions, combat_gold, combat_max_hp_gain, term_pair_opt) =
                        if battle_won {
                            if let Some(ref b) = eng.active_battle {
                                let mut t_wire = vec![0u8; UNIFIED_WIRE_BYTES];
                                let t_fr = encode_unified_combat(b, Some(eng), 1);
                                t_fr.write_public_to_bytes(&mut t_wire);
                                let t_priv = t_fr.priv_feats.to_vec();
                                let mhp_gain =
                                    pre_res.map_or(0, |pr| (b.player.max_hp - pr.max_hp).max(0));
                                (
                                    b.player.potions,
                                    b.player.gold_gained_in_combat,
                                    mhp_gain,
                                    Some((t_wire, t_priv)),
                                )
                            } else {
                                ([None; 5], 0, 0, None)
                            }
                        } else {
                            ([None; 5], 0, 0, None)
                        };
                    self.last_battle_won = battle_won;
                    self.battle_seq += 1;
                    eng.resolve_battle_end(battle_won, hp_after);
                    self.prev_max_hp = eng.player.max_hp;
                    max_hp_after = eng.player.max_hp;
                    if battle_won
                        && !matches!(
                            eng.phase,
                            RunPhase::GameOver | RunPhase::Victory | RunPhase::Battle
                        )
                        && eng.current_floor < 55
                    {
                        captured_res_pair = Self::capture_post_battle_res_pair(
                            eng,
                            pre_res,
                            pre_resolve_potions,
                            combat_gold,
                            combat_max_hp_gain,
                            term_pair_opt,
                            canonical_res_ref,
                        );
                    }
                }
            } else {
                let native = if was_terminal {
                    0
                } else {
                    assert!(
                        !self.last_macro_map.is_empty(),
                        "step_one called in macro phase with empty last_macro_map (dec={})",
                        self.last_dec_type
                    );
                    if action < self.last_macro_map.len() {
                        self.last_macro_map[action]
                    } else {
                        self.last_macro_map[0]
                    }
                };
                let pre_macro_enc_name = if eng.phase == RunPhase::Event {
                    eng.current_event.as_ref().map(|e| e.name.clone())
                } else {
                    None
                };
                match eng.phase {
                    RunPhase::Map => eng.select_map_node(native),
                    RunPhase::Campfire => eng.execute_campfire_choice_with_target(native, None),
                    RunPhase::Event => eng.execute_event_choice_with_target(native, None),
                    RunPhase::CardReward => eng.pick_card_reward(native),
                    RunPhase::Treasure => eng.execute_treasure_choice(native),
                    RunPhase::BossRelic => eng.execute_boss_relic_choice(native),
                    RunPhase::DeckSelect => eng.execute_deck_select_choice(native),
                    RunPhase::Neow => eng.execute_neow_choice(native),
                    RunPhase::Shop => {
                        let success = eng.execute_shop_action_with_target(native, None);
                        if native == 99 || !success {
                            eng.current_shop = None;
                            eng.phase = RunPhase::Map;
                        }
                    }
                    _ => {}
                }
                if eng.phase == RunPhase::Battle {
                    self.pre_battle_res = Some(capture_pre_battle_res(eng));
                    if let Some(ref b) = eng.active_battle {
                        hp_after = b.player.current_hp;
                        max_hp_after = b.player.max_hp;
                        self.last_room_type = engine_room_type_label(eng);
                        self.last_encounter = if eng.is_boss() {
                            eng.current_act_boss.clone()
                        } else {
                            battle_encounter_label(b)
                        };
                    }
                } else {
                    hp_after = eng.player.current_hp;
                    max_hp_after = eng.player.max_hp;
                    if eng.phase == RunPhase::GameOver {
                        self.last_room_type = engine_room_type_label(eng);
                        self.last_encounter = eng
                            .current_event
                            .as_ref()
                            .map(|e| e.name.clone())
                            .or(pre_macro_enc_name)
                            .unwrap_or_else(|| self.last_room_type.clone());
                    }
                }
            }
        }

        let captured_snapshot = {
            let eng = self.engine.as_ref().unwrap();
            if eng.phase == RunPhase::Battle {
                if !self.battle_snap_taken {
                    self.battle_snap_taken = true;
                    capture_combat_snapshot_from_engine(eng)
                } else {
                    None
                }
            } else {
                self.battle_snap_taken = false;
                None
            }
        };

        self.maybe_capture_macro_ring();
        let captured_run_snapshot = self.maybe_emit_run_snapshot(was_terminal);

        let (run_over, run_won, new_act, new_floor) = {
            let eng = self.engine.as_ref().unwrap();
            let ro = eng.phase == RunPhase::GameOver || eng.phase == RunPhase::Victory;
            let rw = eng.phase == RunPhase::Victory;
            let na = eng.act as i32;
            let nf = eng.current_floor as i32;
            if eng.phase != RunPhase::Battle && !ro {
                let (fr, mmap) = encode_unified_macro_opt_priv(eng, false);
                self.last_dec_type = fr.decision_type;
                self.last_macro_map = mmap;
            } else if eng.phase == RunPhase::Battle {
                self.last_dec_type = DEC_COMBAT;
                self.last_macro_map.clear();
            }
            (ro, rw, na, nf)
        };

        SlotStepResult {
            is_battle_step: in_battle,
            battle_over,
            battle_won,
            run_over,
            run_won,
            new_act,
            new_floor,
            hp_after,
            max_hp_after,
            last_battle_won: self.last_battle_won,
            captured_snapshot,
            captured_run_snapshot,
            captured_res_pair,
            auto_end_turns_skipped: auto_skipped,
        }
    }
}

#[cfg(test)]
mod vec_slot_tests {
    use super::*;

    #[test]
    fn vec_slot_prepopulates_and_refreshes_last_macro_map() {
        let mut slot = VecSlot::new_full_with_config(12345, 0, 0, true);
        assert!(
            !slot.last_macro_map.is_empty(),
            "new_full_with_config must pre-populate last_macro_map"
        );
        let r0 = slot.step_one(0);
        assert!(!r0.run_over);
        assert!(!slot.last_macro_map.is_empty());

        let mut entered_battle = false;
        for _ in 0..10 {
            if slot.engine.as_ref().unwrap().phase == RunPhase::Battle {
                entered_battle = true;
                break;
            }
            slot.step_one(0);
        }
        assert!(entered_battle);
        assert!(slot.last_macro_map.is_empty());

        {
            let b = slot.engine.as_mut().unwrap().active_battle.as_mut().unwrap();
            for m in &mut b.monsters {
                m.current_hp = 0;
                m.alive = false;
            }
            b.check_game_over();
        }
        let r_end = slot.step_one(ACTION_END_TURN);
        assert!(r_end.battle_over && r_end.battle_won);
        assert!(
            !slot.last_macro_map.is_empty(),
            "Exiting battle into macro phase must refresh last_macro_map"
        );
    }

    #[test]
    #[should_panic(expected = "step_one called in macro phase with empty last_macro_map")]
    fn vec_slot_panics_if_macro_map_empty_in_live_macro_phase() {
        let mut slot = VecSlot::new_full_with_config(42, 0, 0, true);
        slot.last_macro_map.clear();
        let _ = slot.step_one(0);
    }

    #[test]
    fn canonical_bucket_maps_all_six_buckets() {
        assert_eq!(canonical_bucket(1, 0), "act1_boss_pre");
        assert_eq!(canonical_bucket(1, 16), "act1_boss_pre");
        assert_eq!(canonical_bucket(2, 17), "act2_mid");
        assert_eq!(canonical_bucket(2, 26), "act2_mid");
        assert_eq!(canonical_bucket(2, 27), "act2_preboss");
        assert_eq!(canonical_bucket(2, 33), "act2_preboss");
        assert_eq!(canonical_bucket(3, 34), "act3_mid");
        assert_eq!(canonical_bucket(3, 43), "act3_mid");
        assert_eq!(canonical_bucket(3, 44), "act3_preboss");
        assert_eq!(canonical_bucket(3, 50), "act3_preboss");
        assert_eq!(canonical_bucket(4, 51), "act4_entry");
        assert_eq!(canonical_bucket(4, 55), "act4_entry");
    }

    #[test]
    fn macro_ring_death_backtrack_and_fork_isolation() {
        let mut slot = VecSlot::new_full_with_config(2026, 0, 0, true);
        assert!(!slot.is_fork);

        // Simulate entering floors 10, 11, 12, 13, 14 in non-battle macro Map phase.
        for f in 10..=14usize {
            let eng = slot.engine.as_mut().unwrap();
            eng.phase = RunPhase::Map;
            eng.active_battle = None;
            eng.act = 1;
            eng.current_floor = f;
            slot.maybe_capture_macro_ring();
        }
        assert_eq!(slot.macro_ring.len(), 4, "macro_ring must keep at most 4 slots");
        let floors: Vec<usize> = slot.macro_ring.iter().map(|&(_, fl, _)| fl).collect();
        assert_eq!(floors, vec![11, 12, 13, 14]);

        // Duplicate capture on the same floor 14 must be ignored.
        slot.maybe_capture_macro_ring();
        assert_eq!(slot.macro_ring.len(), 4);

        // Start a battle on floor 15 (e.g. elite) and force player death.
        {
            let eng = slot.engine.as_mut().unwrap();
            eng.current_floor = 15;
            eng.start_battle(vec!["GremlinNob".to_string()]);
            let b = eng.active_battle.as_mut().unwrap();
            b.player.current_hp = 0;
            b.check_game_over();
        }
        let res = slot.step_one(ACTION_END_TURN);
        assert!(res.run_over && !res.run_won);
        let rsnap = res
            .captured_run_snapshot
            .expect("GameOver at floor 15 must emit death backtrack snapshot");
        assert!(rsnap.is_death_backtrack);
        assert_eq!(rsnap.act, 1);
        assert_eq!(rsnap.floor, 13, "must pick latest ring entry <= F - 2 = 13");
        assert_eq!(rsnap.target_floor, 16);
        assert_eq!(rsnap.bucket, "act1_boss_pre");
        assert!(!rsnap.killer_encounter.is_empty());

        // Forked slots must NOT capture macro_ring or emit death backtrack / milestones.
        let mut fork_slot = VecSlot::new_fork(&rsnap, 99999);
        assert!(fork_slot.is_fork);
        for f in 13..=16usize {
            let eng = fork_slot.engine.as_mut().unwrap();
            eng.phase = RunPhase::Map;
            eng.active_battle = None;
            eng.act = 1;
            eng.current_floor = f;
            fork_slot.maybe_capture_macro_ring();
        }
        assert!(fork_slot.macro_ring.is_empty());
        {
            let eng = fork_slot.engine.as_mut().unwrap();
            eng.current_floor = 16;
            eng.start_battle(vec!["TheGuardian".to_string()]);
            let b = eng.active_battle.as_mut().unwrap();
            b.player.current_hp = 0;
            b.check_game_over();
        }
        let fork_res = fork_slot.step_one(ACTION_END_TURN);
        assert!(fork_res.run_over);
        assert!(
            fork_res.captured_run_snapshot.is_none(),
            "forked slot must never emit death backtrack snapshot"
        );
    }

    #[test]
    fn act4_entry_milestone_emits_at_floor_51() {
        let mut slot = VecSlot::new_full_with_config(777, 0, 0, true);
        {
            let eng = slot.engine.as_mut().unwrap();
            eng.act = 3;
            eng.current_floor = 50;
            eng.player.has_ruby_key = true;
            eng.player.has_emerald_key = true;
            eng.player.has_sapphire_key = true;
            eng.current_act_boss = "TimeEater".to_string();
            // Position on a Boss node so is_boss() returns true
            let boss_idx = eng.map.boss_node_idx;
            eng.current_node_idx = Some(boss_idx);
            eng.start_battle(vec!["TimeEater".to_string()]);
            let b = eng.active_battle.as_mut().unwrap();
            for m in &mut b.monsters {
                m.current_hp = 0;
                m.alive = false;
            }
            b.check_game_over();
        }
        let res = slot.step_one(ACTION_END_TURN);
        assert!(res.battle_over && res.battle_won);
        assert!(!res.run_over);
        assert_eq!(res.new_act, 4);
        assert_eq!(res.new_floor, 51);
        let rsnap = res
            .captured_run_snapshot
            .expect("Entering Act 4 at floor 51 must emit act4_entry milestone");
        assert!(!rsnap.is_death_backtrack);
        assert_eq!(rsnap.act, 4);
        assert_eq!(rsnap.floor, 51);
        assert_eq!(rsnap.target_floor, 56);
        assert_eq!(rsnap.bucket, "act4_entry");
        assert_eq!(rsnap.killer_encounter, "");

        // Stepping Act 4 node 0 (Rest -> floor 52) must NOT re-emit act4_entry.
        let res2 = slot.step_one(0);
        assert!(res2.captured_run_snapshot.is_none());
    }

    #[test]
    fn regular_milestones_emit_once_per_bucket_and_ring_falls_back_to_oldest() {
        let mut slot = VecSlot::new_full_with_config(888, 0, 0, true);
        let cases = [
            (1usize, 15usize, "act1_boss_pre", 17usize),
            (2usize, 24usize, "act2_mid", 28usize),
            (2usize, 30usize, "act2_preboss", 34usize),
            (3usize, 41usize, "act3_mid", 45usize),
            (3usize, 47usize, "act3_preboss", 51usize),
            (4usize, 51usize, "act4_entry", 56usize),
        ];
        for &(act, floor, exp_bucket, exp_target) in &cases {
            {
                let eng = slot.engine.as_mut().unwrap();
                eng.act = act;
                eng.current_floor = floor;
                eng.phase = RunPhase::Map;
                eng.active_battle = None;
            }
            let snap1 = slot
                .maybe_emit_run_snapshot(false)
                .expect("milestone must emit on first macro entry");
            assert_eq!(snap1.bucket, exp_bucket);
            assert_eq!(snap1.target_floor, exp_target);
            assert!(!snap1.is_death_backtrack);
            assert!(
                slot.maybe_emit_run_snapshot(false).is_none(),
                "milestone {exp_bucket} must emit at most once"
            );
        }

        // Death backtrack fallback to oldest entry when no ring snapshot has floor <= F - 2
        let mut fb_slot = VecSlot::new_full_with_config(889, 0, 0, true);
        {
            let eng = fb_slot.engine.as_mut().unwrap();
            eng.act = 2;
            eng.current_floor = 19;
            eng.phase = RunPhase::Map;
            eng.active_battle = None;
        }
        fb_slot.maybe_capture_macro_ring();
        {
            let eng = fb_slot.engine.as_mut().unwrap();
            eng.current_floor = 20;
        }
        fb_slot.maybe_capture_macro_ring();
        {
            let eng = fb_slot.engine.as_mut().unwrap();
            eng.start_battle(vec!["ShellParasite".to_string()]);
            let b = eng.active_battle.as_mut().unwrap();
            b.player.current_hp = 0;
            b.check_game_over();
        }
        let res = fb_slot.step_one(ACTION_END_TURN);
        let snap = res
            .captured_run_snapshot
            .expect("death at F=20 with ring [19, 20] must fall back to oldest (19)");
        assert!(snap.is_death_backtrack);
        assert_eq!(snap.floor, 19);
        assert_eq!(snap.target_floor, 21);
        assert_eq!(snap.bucket, "act2_mid");
    }

    #[test]
    fn canonical_res_ref_emits_for_all_non_final_wins_with_canonical_baseline() {
        let mut s_legacy = VecSlot::new_full_with_config(3001, 0, 5, true);
        let mut s_canon = VecSlot::new_full_with_config(3001, 0, 5, true);
        s_canon.canonical_res_ref = true;

        for slot in [&mut s_legacy, &mut s_canon] {
            let eng = slot.engine.as_mut().unwrap();
            eng.act = 1;
            eng.current_floor = 4;
            eng.gold = 123;
            eng.player.max_hp = 80;
            eng.player.current_hp = 52;
            eng.player.potions = [None; 5];
            eng.start_battle(vec!["JawWorm".to_string()]);
            slot.pre_battle_res = Some(capture_pre_battle_res(eng));
            let b = eng.active_battle.as_mut().unwrap();
            b.player.current_hp = 48;
            for m in &mut b.monsters {
                m.current_hp = 0;
                m.alive = false;
            }
            b.check_game_over();
        }

        let r_leg = s_legacy.step_one(ACTION_END_TURN);
        assert!(r_leg.battle_over && r_leg.battle_won);
        assert!(
            r_leg.captured_res_pair.is_none(),
            "legacy mode must skip pair when no potions, cyclic counters, or gains"
        );

        let r_can = s_canon.step_one(ACTION_END_TURN);
        assert!(r_can.battle_over && r_can.battle_won);
        let (_tw, _tp, act_wire, _ap, base_wire, _bp) = r_can
            .captured_res_pair
            .expect("canonical_res_ref=true must emit pair for all non-final wins");

        let read_gf = |w: &[u8], i: usize| -> f32 {
            let off = 576 + i * 4;
            f32::from_le_bytes(w[off..off + 4].try_into().unwrap())
        };
        assert!((read_gf(&base_wire, 0) - 0.75).abs() < 1e-6);
        assert!((read_gf(&base_wire, 1) - 60.0 / 120.0).abs() < 1e-6);
        assert!((read_gf(&base_wire, 2) - 80.0 / 120.0).abs() < 1e-6);
        assert!((read_gf(&base_wire, 27) - 123.0 / 500.0).abs() < 1e-6);
        assert!(read_gf(&act_wire, 27) > read_gf(&base_wire, 27));
        assert_eq!(&act_wire[5184 + 3 * 48 * 4..5184 + 4 * 48 * 4], &base_wire[5184 + 3 * 48 * 4..5184 + 4 * 48 * 4]);
    }
}
