//! Value-Head Closed-Loop Information-Set Tree Search (IS-Tree Search, Epoch 8 P2).
//!
//! Replaces heuristic rollout + flat policy-prior anchoring with:
//!   - Root Sequential Halving + Common Random Numbers (CRN) determinizations
//!   - Public information-set tree state (`PublicSig`) hiding draw order & Runic Dome intents
//!   - Semantic commutative action deduplication (`ActionSemanticKey`)
//!   - Gumbel MuZero completed-Q (`v_mix` + min-max normalization) internal selection
//!   - KL-regularized root pick (`Q_a + kl_beta * ln(pi_0[a])`) & confidence uncertainty gate
//!   - Closed-loop leaf batching evaluated strictly via public `UnifiedNet` (`use_priv=false`).

use std::collections::HashMap;

use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use smallvec::SmallVec;

use crate::full_run::FullRunEngine;
use crate::game::{Game, ACTION_END_TURN, ACTION_SPACE_SIZE};
use crate::player::PotionId;
use crate::preview::{
    canonical_potion_idx, encode_post_combat_actual_frame, encode_post_combat_ref_frame,
    encode_unified_combat_with_ctx, is_final_boss_combat, CombatRunContext, UNIFIED_WIRE_BYTES,
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

#[inline]
fn fnv_mix_u64(mut h: u64, v: u64) -> u64 {
    for b in v.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
fn fnv_mix_i32(h: u64, v: i32) -> u64 {
    fnv_mix_u64(h, (v as i64) as u64)
}

#[inline]
fn fnv_mix_bool(h: u64, b: bool) -> u64 {
    fnv_mix_u64(h, if b { 1 } else { 0 })
}

/// Configuration for closed-loop IS tree search.
#[derive(Copy, Clone, Debug)]
pub struct IsTreeConfig {
    pub n_sims: usize,
    pub max_root_actions: usize,
    pub c_visit: f32,
    pub c_scale: f32,
    pub kl_beta: f32,
    pub uncertainty_gate: f32,
    pub max_depth: usize,
    /// Wire encoding mode for leaf/root NN queries (`1` = full-run ctx, `0` = practice `[0,1.25]` tactical scale).
    pub leaf_eval_mode: i64,
    /// Auto-advance forced single-choice `ACTION_END_TURN` inside tree simulations before NN leaf eval.
    pub auto_end_turn: bool,
    /// Merge identical `PublicSig` states into a session-global DAG transposition table.
    pub enable_dag: bool,
    /// Wave 1B: scale for relative cross-combat resource delta (potions, Feed max HP, Hand of Greed gold,
    /// Ritual Dagger growth, terminal relic counter tie-breakers). Default `0.0` until Gate W1-B passes.
    pub res_delta_scale: f32,
    /// Retest R3: subtree reuse mode (`1 = legacy_carry` copies non-CRN `(n, w_sum)` stats;
    /// `2 = struct_only` promotes expanded subtree topology + `v_init`/priors while zeroing `(n, w_sum)` so Round-0 SH stays 100% CRN-unbiased).
    pub reuse_mode: u8,
    /// Evaluate `V_res` at won terminal leaves (`sim.is_terminal() && sim.victory`) in `leaf_mode=1` so IS-Tree preserves potion/relic savings without stalling.
    pub pub_res_at_terminal: bool,
    /// Wave B: evaluate won non-final combat leaves via `V_pub(s_post_actual) - V_pub(s_post_ref)`
    /// using the macro public critic instead of the combat tactical value scale.
    pub unified_vpub_terminal: bool,
    /// Route A: optional floor for relative `dv = (V_post - V_ref) / max(V_ref, eps)` when
    /// `unified_vpub_terminal` is active. `0.0` (default) preserves legacy additive `V_post - V_ref`.
    pub vpub_rel_dv_eps: f32,
    /// Temperature applied to root logits before masked softmax (`>= 0.05`, default `1.0`).
    pub gate_temp: f32,
}

impl Default for IsTreeConfig {
    fn default() -> Self {
        Self {
            n_sims: 32,
            max_root_actions: 4,
            c_visit: 50.0,
            c_scale: 1.0,
            kl_beta: 0.02,
            uncertainty_gate: 0.98,
            max_depth: 16,
            leaf_eval_mode: 1,
            auto_end_turn: true,
            enable_dag: false,
            res_delta_scale: 0.0,
            reuse_mode: 1,
            pub_res_at_terminal: false,
            unified_vpub_terminal: false,
            vpub_rel_dv_eps: 0.0,
            gate_temp: 1.0,
        }
    }
}

/// Strictly public information-set signature of a combat state.
/// Never depends on unrevealed draw-pile order or hidden Runic Dome intents.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct PublicSig(pub u64);

/// Compute the deterministic FNV-1a 64-bit hash over public combat information.
pub fn compute_public_sig(game: &Game) -> PublicSig {
    let mut h = FNV_OFFSET;
    let p = &game.player;

    // Player core state and observable buffs/debuffs
    h = fnv_mix_i32(h, p.current_hp);
    h = fnv_mix_i32(h, p.max_hp);
    h = fnv_mix_i32(h, p.block);
    h = fnv_mix_i32(h, p.energy);
    h = fnv_mix_i32(h, game.turn);
    h = fnv_mix_u64(h, p.cards_played_this_turn as u64);
    h = fnv_mix_i32(h, p.strength);
    h = fnv_mix_i32(h, p.dexterity);
    h = fnv_mix_i32(h, p.vulnerable);
    h = fnv_mix_i32(h, p.weak);
    h = fnv_mix_i32(h, p.frail);
    h = fnv_mix_i32(h, p.metallicize);
    h = fnv_mix_i32(h, p.plated_armor);
    h = fnv_mix_i32(h, p.thorns);
    h = fnv_mix_bool(h, p.barricade);
    h = fnv_mix_bool(h, p.corruption);
    h = fnv_mix_i32(h, p.demon_form);
    h = fnv_mix_i32(h, p.feel_no_pain);
    h = fnv_mix_i32(h, p.dark_embrace);
    h = fnv_mix_i32(h, p.juggernaut);
    h = fnv_mix_i32(h, p.rupture);
    h = fnv_mix_i32(h, p.evolve);
    h = fnv_mix_i32(h, p.fire_breathing);
    h = fnv_mix_i32(h, p.combust);
    h = fnv_mix_i32(h, p.brutality);
    h = fnv_mix_i32(h, p.berserk);
    h = fnv_mix_i32(h, p.double_tap);
    h = fnv_mix_i32(h, p.rage);
    h = fnv_mix_i32(h, p.flame_barrier);
    h = fnv_mix_i32(h, p.blur);
    h = fnv_mix_i32(h, p.self_forming_clay_block);
    h = fnv_mix_i32(h, p.energized);
    h = fnv_mix_i32(h, p.artifact);
    h = fnv_mix_i32(h, p.buffer);
    h = fnv_mix_i32(h, p.intangible);
    h = fnv_mix_bool(h, p.no_draw_this_turn);
    h = fnv_mix_i32(h, p.no_block);
    h = fnv_mix_bool(h, p.entangled);
    h = fnv_mix_bool(h, p.hex);
    h = fnv_mix_bool(h, p.confused);
    h = fnv_mix_i32(h, p.draw_reduction);
    h = fnv_mix_u64(h, p.player_facing as u64);
    h = fnv_mix_i32(h, game.time_warp_count);
    // Complete public combat relic & temporary state counters (prevents DAG transposition collisions)
    h = fnv_mix_i32(h, p.flex_loss);
    h = fnv_mix_i32(h, p.dex_loss);
    h = fnv_mix_i32(h, p.vigor);
    h = fnv_mix_i32(h, p.duplication);
    h = fnv_mix_i32(h, p.draw_card_next_turn);
    h = fnv_mix_i32(h, p.rampage_bonus);
    h = fnv_mix_i32(h, p.ritual);
    h = fnv_mix_i32(h, p.regen);
    h = fnv_mix_i32(h, p.constricted);
    h = fnv_mix_i32(h, p.hp_lost_count);
    // Only hash `attacks_played_this_turn` when an attack-counting relic is owned
    // (otherwise it is dead state and diverges from live JNI sync snapshots that omit it).
    let tracks_attacks = p.has_relic("Shuriken")
        || p.has_relic("Kunai")
        || p.has_relic("OrnamentalFan")
        || p.has_relic("Ornamental Fan")
        || p.has_relic("ArtOfWar")
        || p.has_relic("Art of War");
    if tracks_attacks {
        h = fnv_mix_u64(h, p.attacks_played_this_turn as u64);
    }
    h = fnv_mix_u64(h, p.shuffle_count as u64);
    h = fnv_mix_i32(h, p.ritual_dagger_damage);
    h = fnv_mix_bool(h, p.necronomicon_active);
    h = fnv_mix_bool(h, p.red_skull_active);
    h = fnv_mix_i32(h, p.pen_nib_count);
    h = fnv_mix_bool(h, p.pen_nib_active);
    h = fnv_mix_i32(h, p.happy_flower_counter);
    h = fnv_mix_i32(h, p.incense_burner_counter);
    h = fnv_mix_i32(h, p.sundial_counter);
    h = fnv_mix_bool(h, p.akabeko_active);
    h = fnv_mix_i32(h, p.nunchaku_count);
    h = fnv_mix_i32(h, p.ink_bottle_count);
    h = fnv_mix_bool(h, p.centennial_triggered);
    h = fnv_mix_i32(h, p.sadistic_nature);
    if p.panache_damage > 0 {
        h = fnv_mix_u64(h, p.panache_count as u64);
    }
    h = fnv_mix_i32(h, p.panache_damage);
    h = fnv_mix_i32(h, p.mayhem);
    h = fnv_mix_i32(h, p.magnetism);
    h = fnv_mix_u64(h, p.pending_bombs.len() as u64);
    for &(turns, dmg) in &p.pending_bombs {
        h = fnv_mix_u64(h, turns as u64);
        h = fnv_mix_i32(h, dmg);
    }
    if p.has_relic("LetterOpener") || p.has_relic("Letter Opener") {
        h = fnv_mix_u64(h, (p.skills_played_this_turn % 3) as u64);
    }
    if p.has_relic("LizardTail") || p.has_relic("Lizard Tail") {
        h = fnv_mix_bool(h, p.lizard_tail_used);
    }
    if p.has_relic("AncientTeaSet") || p.has_relic("Ancient Tea Set") {
        h = fnv_mix_bool(h, p.ancient_tea_set_ready);
    }
    h = fnv_mix_bool(h, p.vulnerable_just_applied);
    h = fnv_mix_bool(h, p.weak_just_applied);
    h = fnv_mix_bool(h, p.frail_just_applied);
    h = fnv_mix_bool(h, p.draw_reduction_just_applied);
    h = fnv_mix_bool(h, game.pending_select.is_some());
    if let Some(ref ps) = game.pending_select {
        use crate::game::PendingCombatSelectKind;
        h = fnv_mix_u64(h, ps.kind.code() as u64);
        h = fnv_mix_u64(h, ps.candidates.len() as u64);
        h = fnv_mix_u64(h, ps.draw_after as u64);
        h = fnv_mix_u64(h, ps.copy_count as u64);
        h = fnv_mix_bool(h, ps.defer_time_warp);
        h = fnv_mix_u64(h, ps.remaining_picks as u64);
        h = fnv_mix_bool(h, ps.can_stop_early);
        h = fnv_mix_u64(h, ps.discarded_so_far as u64);
        if ps.kind == PendingCombatSelectKind::DiscoveryPick {
            h = fnv_mix_u64(h, ps.offered_cards.len() as u64);
            for c in &ps.offered_cards {
                h = fnv_mix_u64(h, c.id as u16 as u64);
                h = fnv_mix_bool(h, c.upgraded);
                h = fnv_mix_i32(h, p.card_effective_cost(c));
            }
        } else {
            let src_pile: &[crate::card::Card] = match ps.kind {
                PendingCombatSelectKind::PutDiscardOnDrawTop
                | PendingCombatSelectKind::ReturnDiscardToHandZeroCost => &p.discard_pile,
                PendingCombatSelectKind::ExhumeFromExhaust => &p.exhaust_pile,
                _ => &p.hand,
            };
            for &c_idx in &ps.candidates {
                if let Some(c) = src_pile.get(c_idx) {
                    h = fnv_mix_u64(h, c.id as u16 as u64);
                    h = fnv_mix_bool(h, c.upgraded);
                    h = fnv_mix_i32(h, p.card_effective_cost(c));
                } else {
                    h = fnv_mix_i32(h, -1);
                }
            }
        }
    }

    // Ordered hand (slot order matters for card actions & Armaments/etc.)
    h = fnv_mix_u64(h, p.hand.len() as u64);
    for c in &p.hand {
        h = fnv_mix_u64(h, c.id as u16 as u64);
        h = fnv_mix_bool(h, c.upgraded);
        h = fnv_mix_u64(h, c.upgrade_count as u64);
        h = fnv_mix_i32(h, p.card_effective_cost(c));
    }

    // Draw, discard, and exhaust piles hashed strictly as sorted multisets
    let mut pile_buf: SmallVec<[(u16, bool, u8, i32); 32]> = SmallVec::new();
    for pile in [&p.draw_pile, &p.discard_pile] {
        pile_buf.clear();
        for c in pile {
            pile_buf.push((
                c.id as u16,
                c.upgraded,
                c.upgrade_count,
                p.card_effective_cost(c),
            ));
        }
        pile_buf.sort_unstable();
        h = fnv_mix_u64(h, pile_buf.len() as u64);
        for &(cid, upg, upg_cnt, cost) in &pile_buf {
            h = fnv_mix_u64(h, cid as u64);
            h = fnv_mix_bool(h, upg);
            h = fnv_mix_u64(h, upg_cnt as u64);
            h = fnv_mix_i32(h, cost);
        }
    }
    pile_buf.clear();
    for c in &p.exhaust_pile {
        pile_buf.push((
            c.id as u16,
            c.upgraded,
            c.upgrade_count,
            p.card_effective_cost(c),
        ));
    }
    pile_buf.sort_unstable();
    h = fnv_mix_u64(h, pile_buf.len() as u64);
    for &(cid, upg, upg_cnt, cost) in &pile_buf {
        h = fnv_mix_u64(h, cid as u64);
        h = fnv_mix_bool(h, upg);
        h = fnv_mix_u64(h, upg_cnt as u64);
        h = fnv_mix_i32(h, cost);
    }

    // Potion slots
    for pot in &p.potions {
        h = fnv_mix_i32(h, pot.map_or(-1, |pt| canonical_potion_idx(pt) as i32));
    }

    // Monster state; intents included strictly iff !hides_enemy_intents()
    let hide_intent = game.hides_enemy_intents();
    h = fnv_mix_bool(h, hide_intent);
    h = fnv_mix_u64(h, game.monsters.len() as u64);
    for m in &game.monsters {
        h = fnv_mix_bool(h, m.alive);
        h = fnv_mix_bool(h, m.half_dead);
        if m.half_dead {
            h = fnv_mix_i32(h, m.reincarnation_turns);
        }
        if !m.alive {
            continue;
        }
        h = fnv_mix_u64(h, m.get_monster_id() as u64);
        h = fnv_mix_i32(h, m.current_hp);
        h = fnv_mix_i32(h, m.max_hp);
        h = fnv_mix_i32(h, m.block);
        h = fnv_mix_i32(h, m.strength);
        h = fnv_mix_i32(h, m.vulnerable);
        h = fnv_mix_i32(h, m.weak);
        h = fnv_mix_i32(h, m.poison);
        h = fnv_mix_i32(h, m.artifact);
        h = fnv_mix_i32(h, m.thorns);
        h = fnv_mix_i32(h, m.metallicize);
        h = fnv_mix_i32(h, m.plated_armor);
        h = fnv_mix_i32(h, m.ritual);
        h = fnv_mix_i32(h, m.intangible);
        h = fnv_mix_i32(h, m.invincible);
        h = fnv_mix_i32(h, m.flight);
        h = fnv_mix_bool(h, m.curiosity);
        h = fnv_mix_i32(h, m.enrage);
        h = fnv_mix_bool(h, m.barricade);
        // `damage_since_act` only affects TheGuardian's Mode Shift threshold (`monster.rs:851`);
        // Monster::new initializes `guardian_threshold = 30` for all species, so gate strictly on name.
        if m.name == "TheGuardian" {
            h = fnv_mix_i32(h, m.damage_since_act);
            h = fnv_mix_i32(h, m.guardian_threshold);
        }
        h = fnv_mix_i32(h, m.slow);
        h = fnv_mix_i32(h, m.shackled);
        h = fnv_mix_i32(h, m.malleable);
        h = fnv_mix_i32(h, m.curl_up);
        h = fnv_mix_i32(h, m.angry);
        h = fnv_mix_i32(h, m.beat_of_death);
        h = fnv_mix_i32(h, m.explosive);
        h = fnv_mix_i32(h, m.fading);
        h = fnv_mix_i32(h, m.regen);
        h = fnv_mix_bool(h, m.phase2);
        // Under Runic Dome, BronzeOrb mutates `used_stasis` during hidden intent rolling;
        // use `pre_roll.used_stasis` when intents are hidden to prevent Runic Dome leakage.
        let pub_used_stasis = if hide_intent {
            m.pre_roll.map_or(m.used_stasis, |pr| pr.used_stasis)
        } else {
            m.used_stasis
        };
        h = fnv_mix_bool(h, pub_used_stasis);
        if let Some(ref sc) = m.stasis_card {
            h = fnv_mix_i32(h, sc.id as i32);
            h = fnv_mix_bool(h, sc.upgraded);
            h = fnv_mix_i32(h, sc.eff_cost());
        } else {
            h = fnv_mix_i32(h, -1);
        }
        let (pub_last, pub_second) = m.public_move_history(hide_intent);
        h = fnv_mix_i32(h, m.turn);
        h = fnv_mix_i32(h, pub_last as i32);
        h = fnv_mix_i32(h, pub_second as i32);
        if !hide_intent {
            h = fnv_mix_u64(h, m.intent as u64);
            h = fnv_mix_i32(h, m.intent_damage);
            h = fnv_mix_i32(h, m.intent_hits);
            h = fnv_mix_i32(h, m.intent_block);
            h = fnv_mix_i32(h, m.move_idx as i32);
        }
    }

    PublicSig(h)
}

/// Semantically deduplicated action identifier across hand slots and potion slots.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ActionSemanticKey {
    Card {
        card_id: u16,
        upgraded: bool,
        upgrade_count: u8,
        eff_cost: i32,
        target_slot: u8,
    },
    Potion {
        potion_id: u16,
        target_slot: u8,
    },
    EndTurn,
    Raw(u8),
}

pub fn action_semantic_key(game: &Game, action: usize) -> ActionSemanticKey {
    if game.pending_select.is_some() {
        return ActionSemanticKey::Raw(action as u8);
    }
    if action == ACTION_END_TURN {
        return ActionSemanticKey::EndTurn;
    }
    if action < 50 {
        let (hand_idx, target_slot) = if action < 40 {
            (action / 4, (action % 4) as u8)
        } else {
            (action - 40, 99u8)
        };
        if let Some(c) = game.player.hand.get(hand_idx) {
            return ActionSemanticKey::Card {
                card_id: c.id as u16,
                upgraded: c.upgraded,
                upgrade_count: c.upgrade_count,
                eff_cost: game.player.card_effective_cost(c),
                target_slot,
            };
        }
    } else if action < ACTION_END_TURN {
        let pot_idx = (action - 50) / 5;
        let target_slot = ((action - 50) % 5) as u8;
        if let Some(Some(pot)) = game.player.potions.get(pot_idx) {
            return ActionSemanticKey::Potion {
                potion_id: canonical_potion_idx(*pot) as u16,
                target_slot,
            };
        }
    }
    ActionSemanticKey::Raw(action as u8)
}

/// Determinizes hidden state (draw-pile order & Runic Dome intents) using CRN seed.
/// Does NOT gate on `hidden_info_reseed_enabled()` so IS tree search always honest-determinizes.
pub fn determinize_game(root: &Game, seed: u64) -> Game {
    let mut sim = root.clone();
    let mix = seed.max(1);
    let mut det_rng = Xoshiro256PlusPlus::seed_from_u64(mix);
    sim.rng = Xoshiro256PlusPlus::seed_from_u64(mix ^ 0xA076_1D64_78BD_642F);

    let has_frozen_eye =
        sim.player.has_relic("Frozen Eye") || sim.player.has_relic("FrozenEye");
    if !has_frozen_eye && sim.player.draw_pile.len() > 1 {
        // Canonicalize draw_pile order before shuffling so fixed-seed CRN determinization
        // never leaks the real hidden draw_pile permutation.
        crate::card::canonical_sort_cards(&mut sim.player.draw_pile);
        sim.player.draw_pile.shuffle(&mut det_rng);
    }

    if sim.hides_enemy_intents() {
        for m in &mut sim.monsters {
            if m.alive && !m.intent_locked_midturn {
                m.resample_hidden_intent(&mut det_rng);
            }
        }
    }
    sim
}

#[inline]
fn terminal_combat_value(game: &Game) -> f32 {
    if game.victory {
        let hp_frac = (game.player.current_hp.max(0) as f32) / (game.player.max_hp.max(1) as f32);
        1.0 + 0.25 * hp_frac.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Strategic retention value of a single non-revive potion on the `[0, 1.25]` tactical combat value scale
/// (where `0.025` equals 10% Max HP and `1.00` equals survival vs death).
/// Note: `FairyInABottle` is tracked separately without fight-tier discounting so popping Fairy for a
/// 30%–60% revive heal is never net-positive against `terminal_combat_value`.
#[inline]
pub fn potion_strategic_weight(p: PotionId) -> f32 {
    match p {
        PotionId::FairyInABottle => 0.160,
        PotionId::CultistPotion => 0.080,
        PotionId::DuplicationPotion | PotionId::EntropicBrew | PotionId::BloodPotion => 0.070,
        PotionId::FruitJuice | PotionId::SneckoOil | PotionId::LiquidMemories => 0.060,
        PotionId::HeartOfIron | PotionId::EssenceOfSteel | PotionId::RegenPotion => 0.055,
        PotionId::StrengthPotion
        | PotionId::DexterityPotion
        | PotionId::SpeedPotion
        | PotionId::AncientPotion
        | PotionId::LiquidBronze
        | PotionId::PowerPotion => 0.050,
        PotionId::GamblersBrew | PotionId::DistilledChaos | PotionId::SwiftPotion | PotionId::BlessingOfTheForge => 0.045,
        PotionId::FirePotion
        | PotionId::BlockPotion
        | PotionId::EnergyPotion
        | PotionId::ExplosivePotion
        | PotionId::FlexPotion
        | PotionId::SmokeBomb => 0.040,
        PotionId::FearPotion
        | PotionId::WeakPotion
        | PotionId::AttackPotion
        | PotionId::SkillPotion
        | PotionId::ColorlessPotion
        | PotionId::UnknownPotion => 0.035,
        PotionId::ElixirPotion => 0.030,
    }
}

#[inline]
fn potion_bucket_weights(potions: &[Option<PotionId>; 5]) -> (f32, f32, f32) {
    let mut regular = 0.0f32;
    let mut blood = 0.0f32;
    let mut fairy = 0.0f32;
    for pot in potions.iter().flatten() {
        match pot {
            PotionId::FairyInABottle => fairy += 0.160,
            PotionId::BloodPotion => blood += 0.070,
            _ => regular += potion_strategic_weight(*pot),
        }
    }
    (regular, blood, fairy)
}

/// Root resource baseline captured once at session creation (preserved across intra-turn `try_re_root`
/// so all cached and newly evaluated leaves share an identical additive reference frame).
#[derive(Clone, Debug)]
pub struct RootResourceMeta {
    pub is_boss: bool,
    pub is_elite: bool,
    pub is_final_boss: bool,
    pub root_regular_pot_weight: f32,
    pub root_blood_pot_weight: f32,
    pub root_fairy_pot_weight: f32,
    pub root_max_hp: i32,
    pub root_gold_gained: i32,
    pub root_ritual_dagger: i32,
    pub has_pen_nib: bool,
    pub has_incense_burner: bool,
    pub has_happy_flower: bool,
    pub has_nunchaku: bool,
}

impl RootResourceMeta {
    pub fn capture(root_game: &Game, ctx: Option<&CombatRunContext>) -> Self {
        let is_boss = root_game.monsters.iter().any(|m| m.is_boss);
        let is_elite = !is_boss && root_game.monsters.iter().any(|m| m.is_elite);
        let is_final_boss = is_final_boss_combat(root_game, ctx);
        let p = &root_game.player;
        let (root_regular_pot_weight, root_blood_pot_weight, root_fairy_pot_weight) =
            potion_bucket_weights(&p.potions);
        Self {
            is_boss,
            is_elite,
            is_final_boss,
            root_regular_pot_weight,
            root_blood_pot_weight,
            root_fairy_pot_weight,
            root_max_hp: p.max_hp,
            root_gold_gained: p.gold_gained_in_combat,
            root_ritual_dagger: p.ritual_dagger_damage,
            has_pen_nib: p.has_relic("PenNib") || p.has_relic("Pen Nib"),
            has_incense_burner: p.has_relic("IncenseBurner") || p.has_relic("Incense Burner"),
            has_happy_flower: p.has_relic("HappyFlower") || p.has_relic("Happy Flower"),
            has_nunchaku: p.has_relic("Nunchaku"),
        }
    }
}

/// Computes the bounded relative resource delta between `leaf` and `root_meta`.
/// Always `0.0` at the root state; never applied to defeats (losses stay strictly `0.0`).
#[inline]
pub fn compute_resource_delta(
    leaf: &Game,
    root_meta: &RootResourceMeta,
    is_terminal_win: bool,
) -> f32 {
    if root_meta.is_final_boss {
        return 0.0;
    }
    let p = &leaf.player;
    let pot_mult = if root_meta.is_boss {
        0.30f32
    } else if root_meta.is_elite {
        0.55f32
    } else {
        1.00f32
    };
    let (leaf_reg, leaf_blood, leaf_fairy) = potion_bucket_weights(&p.potions);
    // Keep FairyInABottle undiscounted (1.0x) and BloodPotion >= 0.80x so neither popping Fairy
    // for a revive heal nor chugging BloodPotion on a won fight beats its own retention cost.
    let blood_mult = pot_mult.max(0.80);
    let delta_pot = ((leaf_reg - root_meta.root_regular_pot_weight) * pot_mult
        + (leaf_blood - root_meta.root_blood_pot_weight) * blood_mult
        + (leaf_fairy - root_meta.root_fairy_pot_weight))
        .clamp(-0.22, 0.08);

    let d_max_hp = p.max_hp.saturating_sub(root_meta.root_max_hp).max(0) as f32;
    let d_gold = p
        .gold_gained_in_combat
        .saturating_sub(root_meta.root_gold_gained)
        .max(0) as f32;
    let d_dagger = p
        .ritual_dagger_damage
        .saturating_sub(root_meta.root_ritual_dagger)
        .max(0) as f32;
    let delta_growth = (0.012 * d_max_hp + 0.0012 * d_gold + 0.008 * d_dagger).clamp(0.0, 0.12);

    let mut relic_bonus = 0.0f32;
    if is_terminal_win {
        if root_meta.has_pen_nib && p.pen_nib_count == 9 {
            relic_bonus += 0.012;
        }
        if root_meta.has_incense_burner && p.incense_burner_counter == 5 {
            relic_bonus += 0.015;
        }
        if root_meta.has_happy_flower && p.happy_flower_counter == 2 {
            relic_bonus += 0.006;
        }
        if root_meta.has_nunchaku && p.nunchaku_count == 9 {
            relic_bonus += 0.008;
        }
    }
    (delta_pot + delta_growth + relic_bonus).clamp(-0.24, 0.15)
}

fn masked_softmax_probs(logits: &[f32], legal: &[usize]) -> ([f32; ACTION_SPACE_SIZE], usize, f32) {
    masked_softmax_probs_temp(logits, legal, 1.0)
}

fn masked_softmax_probs_temp(
    logits: &[f32],
    legal: &[usize],
    temp: f32,
) -> ([f32; ACTION_SPACE_SIZE], usize, f32) {
    let mut probs = [0.0f32; ACTION_SPACE_SIZE];
    if legal.is_empty() {
        probs[ACTION_END_TURN] = 1.0;
        return (probs, ACTION_END_TURN, 1.0);
    }
    let inv_t = 1.0f32 / (if temp.is_finite() { temp } else { 1.0 }).max(0.05);
    let mut max_l = f32::NEG_INFINITY;
    for &a in legal {
        let l = logits.get(a).copied().unwrap_or(0.0);
        let lf = if l.is_finite() { l * inv_t } else { 0.0 };
        if lf > max_l {
            max_l = lf;
        }
    }
    let mut sum_e = 0.0f32;
    for &a in legal {
        let l = logits.get(a).copied().unwrap_or(0.0);
        let lf = if l.is_finite() { l * inv_t } else { 0.0 };
        let e = (lf - max_l).exp();
        probs[a] = e;
        sum_e += e;
    }
    let mut best_a = legal[0];
    let mut best_p = -1.0f32;
    if sum_e > 1e-12 && sum_e.is_finite() {
        for &a in legal {
            probs[a] /= sum_e;
            if probs[a] > best_p {
                best_p = probs[a];
                best_a = a;
            }
        }
    } else {
        let u = 1.0 / (legal.len() as f32);
        for &a in legal {
            probs[a] = u;
        }
        best_p = u;
    }
    (probs, best_a, best_p)
}

#[derive(Clone, Debug)]
struct ArmStat {
    prior: f32,
    n: u32,
    virtual_n: u32,
    w_sum: f32,
}

impl ArmStat {
    #[inline]
    fn q(&self) -> f32 {
        if self.n > 0 {
            self.w_sum / (self.n as f32)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
struct TreeNode {
    expanded: bool,
    v_init: f32,
    arms: Vec<ArmStat>,
    key_to_arm: HashMap<ActionSemanticKey, usize>,
    children: HashMap<(ActionSemanticKey, PublicSig), usize>,
}

impl TreeNode {
    fn new_unexpanded() -> Self {
        Self {
            expanded: false,
            v_init: 0.5,
            arms: Vec::new(),
            key_to_arm: HashMap::new(),
            children: HashMap::new(),
        }
    }

    fn init_expanded(&mut self, game: &Game, logits: &[f32], v_init: f32) {
        let legal = game.valid_actions();
        let (probs, _, _) = masked_softmax_probs(logits, &legal);
        self.arms.clear();
        self.key_to_arm.clear();
        for &a in &legal {
            let key = action_semantic_key(game, a);
            let p = probs[a].max(0.0);
            if let Some(&idx) = self.key_to_arm.get(&key) {
                self.arms[idx].prior += p;
            } else {
                let idx = self.arms.len();
                self.key_to_arm.insert(key, idx);
                self.arms.push(ArmStat {
                    prior: p,
                    n: 0,
                    virtual_n: 0,
                    w_sum: 0.0,
                });
            }
        }
        let sum_p: f32 = self.arms.iter().map(|arm| arm.prior).sum();
        if sum_p > 1e-8 {
            for arm in &mut self.arms {
                arm.prior /= sum_p;
            }
        } else if !self.arms.is_empty() {
            let u = 1.0 / (self.arms.len() as f32);
            for arm in &mut self.arms {
                arm.prior = u;
            }
        }
        self.v_init = if v_init.is_finite() { v_init } else { 0.5 };
        self.expanded = true;
    }

    fn ensure_arm(&mut self, key: ActionSemanticKey, fallback_prior: f32) -> usize {
        if let Some(&idx) = self.key_to_arm.get(&key) {
            return idx;
        }
        let idx = self.arms.len();
        self.key_to_arm.insert(key, idx);
        self.arms.push(ArmStat {
            prior: fallback_prior.max(1e-4),
            n: 0,
            virtual_n: 0,
            w_sum: 0.0,
        });
        idx
    }

    /// Gumbel MuZero completed-Q deterministic internal selection filtered to legal actions.
    fn select_internal_action(&self, game: &Game, cfg: &IsTreeConfig) -> Option<(usize, ActionSemanticKey)> {
        let valid = game.valid_actions();
        if valid.is_empty() {
            return None;
        }
        // Deduplicate valid actions in current determinization
        let mut legal_candidates: SmallVec<[(usize, ActionSemanticKey); 16]> = SmallVec::new();
        for &a in &valid {
            let k = action_semantic_key(game, a);
            if !legal_candidates.iter().any(|(_, ck)| *ck == k) {
                legal_candidates.push((a, k));
            }
        }
        if legal_candidates.len() == 1 {
            return Some(legal_candidates[0]);
        }

        // Compute v_mix across all stats at this node
        let mut sum_n = 0u32;
        let mut max_n = 0u32;
        let mut sum_n_eff = 0u32;
        let mut sum_pi_vis = 0.0f32;
        let mut sum_pi_q = 0.0f32;
        for arm in &self.arms {
            if arm.n > 0 {
                sum_n += arm.n;
                if arm.n > max_n {
                    max_n = arm.n;
                }
                sum_pi_vis += arm.prior;
                sum_pi_q += arm.prior * arm.q();
            }
            sum_n_eff += arm.n + arm.virtual_n;
        }
        let v_mix = if sum_n > 0 && sum_pi_vis > 1e-8 {
            let emp_v = sum_pi_q / sum_pi_vis;
            (self.v_init + (sum_n as f32) * emp_v) / (1.0 + sum_n as f32)
        } else {
            self.v_init
        };

        // Min-max bounds over visited Qs and v_mix
        let mut q_min = v_mix;
        let mut q_max = v_mix;
        for &(_, k) in &legal_candidates {
            if let Some(&idx) = self.key_to_arm.get(&k) {
                let arm = &self.arms[idx];
                if arm.n > 0 {
                    let qv = arm.q();
                    if qv < q_min { q_min = qv; }
                    if qv > q_max { q_max = qv; }
                }
            }
        }
        let span = (q_max - q_min).max(1e-6);

        // Build improved_pi = softmax(ln(pi) + sigma(completed_q))
        let mut imp_logits: SmallVec<[f32; 16]> = SmallVec::with_capacity(legal_candidates.len());
        let mut max_imp = f32::NEG_INFINITY;
        for &(_, k) in &legal_candidates {
            let (prior, comp_q) = if let Some(&idx) = self.key_to_arm.get(&k) {
                let arm = &self.arms[idx];
                (arm.prior.max(1e-8), if arm.n > 0 { arm.q() } else { v_mix })
            } else {
                (1e-4, v_mix)
            };
            let norm_q = ((comp_q - q_min) / span).clamp(0.0, 1.0);
            let sigma = (cfg.c_visit + max_n as f32) * cfg.c_scale * norm_q;
            let z = prior.ln() + sigma;
            if z > max_imp { max_imp = z; }
            imp_logits.push(z);
        }
        let mut sum_exp = 0.0f32;
        for z in &mut imp_logits {
            *z = (*z - max_imp).exp();
            sum_exp += *z;
        }
        let denom = (1.0 + sum_n_eff as f32).max(1.0);

        let mut best_choice = legal_candidates[0];
        let mut best_score = f32::NEG_INFINITY;
        for (i, &(act, key)) in legal_candidates.iter().enumerate() {
            let imp_p = if sum_exp > 1e-12 { imp_logits[i] / sum_exp } else { 1.0 / (legal_candidates.len() as f32) };
            let n_eff = self
                .key_to_arm
                .get(&key)
                .map_or(0, |&idx| self.arms[idx].n + self.arms[idx].virtual_n);
            let score = imp_p - (n_eff as f32) / denom;
            if score > best_score {
                best_score = score;
                best_choice = (act, key);
            }
        }
        Some(best_choice)
    }
}

#[derive(Clone, Debug)]
struct RootArm {
    rep_action: usize,
    key: ActionSemanticKey,
    prior: f32,
    n: u32,
    w_sum: f32,
    alive: bool,
}

impl RootArm {
    #[inline]
    fn q(&self) -> f32 {
        if self.n > 0 {
            self.w_sum / (self.n as f32)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Debug)]
struct PathStep {
    node_idx: usize,
    arm_idx: usize,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum PendingLeafKind {
    Expand,
    WonTerminal,
    RefBaseline,
}

#[derive(Clone, Debug)]
struct PendingLeaf {
    kind: PendingLeafKind,
    root_arm_idx: usize,
    node_idx: usize,
    path: Vec<PathStep>,
    sim_game: Game,
}

/// Output of `IsTreeSession::finish()`.
#[derive(Clone, Debug)]
pub struct IsTreeResult {
    pub best_action: usize,
    pub root_pi: [f32; ACTION_SPACE_SIZE],
    pub root_q: f32,
    pub sims_executed: usize,
    pub gate_skipped: bool,
}

/// Stateful closed-loop Value-Head Information-Set Tree Search session.
pub struct IsTreeSession {
    pub root_game: Game,
    pub config: IsTreeConfig,
    pub seed: u64,
    combat_ctx: Option<CombatRunContext>,
    root_res_meta: RootResourceMeta,
    v_ref: Option<f32>,
    root_valid: Vec<usize>,
    root_priors: [f32; ACTION_SPACE_SIZE],
    root_value: f32,
    root_arms: Vec<RootArm>,
    root_children: HashMap<(ActionSemanticKey, PublicSig), usize>,
    transpositions: HashMap<PublicSig, usize>,
    nodes: Vec<TreeNode>,
    phase_queue: Vec<(usize, u64)>, // (root_arm_idx, det_seed)
    pending_leaves: Vec<PendingLeaf>,
    sims_scheduled: usize,
    sims_executed: usize,
    round_idx: usize,
    prior_set: bool,
    done: bool,
    gate_skipped: bool,
    gate_action: usize,
}

impl IsTreeSession {
    pub fn new(root_game: Game, config: IsTreeConfig, seed: u64) -> Self {
        Self::new_with_combat_ctx(root_game, None, config, seed)
    }

    pub fn new_with_run_ctx(
        root_game: Game,
        run_ctx: Option<FullRunEngine>,
        config: IsTreeConfig,
        seed: u64,
    ) -> Self {
        let combat_ctx = run_ctx.as_ref().map(CombatRunContext::from_full_run);
        Self::new_with_combat_ctx(root_game, combat_ctx, config, seed)
    }

    pub fn new_with_combat_ctx(
        root_game: Game,
        combat_ctx: Option<CombatRunContext>,
        config: IsTreeConfig,
        seed: u64,
    ) -> Self {
        let root_res_meta = RootResourceMeta::capture(&root_game, combat_ctx.as_ref());
        let root_valid = root_game.valid_actions();
        Self {
            root_game,
            config,
            seed: seed.max(1),
            combat_ctx,
            root_res_meta,
            v_ref: None,
            root_valid,
            root_priors: [0.0; ACTION_SPACE_SIZE],
            root_value: 0.5,
            root_arms: Vec::new(),
            root_children: HashMap::new(),
            transpositions: HashMap::new(),
            nodes: Vec::new(),
            phase_queue: Vec::new(),
            pending_leaves: Vec::new(),
            sims_scheduled: 0,
            sims_executed: 0,
            round_idx: 0,
            prior_set: false,
            done: false,
            gate_skipped: false,
            gate_action: ACTION_END_TURN,
        }
    }

    #[inline]
    pub fn combat_ctx(&self) -> Option<&CombatRunContext> {
        self.combat_ctx.as_ref()
    }

    #[inline]
    pub fn v_ref(&self) -> Option<f32> {
        self.v_ref
    }

    #[inline]
    pub fn is_gate_skipped(&self) -> bool {
        self.gate_skipped
    }

    #[inline]
    fn needs_unified_v_ref(&self) -> bool {
        self.config.unified_vpub_terminal
            && self.config.leaf_eval_mode != 0
            && self.combat_ctx.is_some()
            && !self.root_res_meta.is_final_boss
    }

    #[inline]
    fn uses_won_terminal_nn(&self) -> bool {
        if self.config.unified_vpub_terminal {
            self.needs_unified_v_ref()
        } else {
            self.config.pub_res_at_terminal && self.config.leaf_eval_mode != 0
        }
    }

    #[inline]
    fn scaled_res_delta(&self, sim: &Game, is_terminal_win: bool) -> f32 {
        if self.config.res_delta_scale <= 0.0 || !self.config.res_delta_scale.is_finite() {
            return 0.0;
        }
        let scale = self.config.res_delta_scale.clamp(0.0, 2.5);
        scale * compute_resource_delta(sim, &self.root_res_meta, is_terminal_win)
    }

    #[inline]
    fn terminal_value_for_leaf(&self, sim: &Game) -> f32 {
        if !sim.victory {
            return 0.0;
        }
        if self.config.unified_vpub_terminal {
            if self.root_res_meta.is_final_boss {
                return 1.0;
            }
            let hp_frac = (sim.player.current_hp.max(0) as f32) / (sim.player.max_hp.max(1) as f32);
            return 1.0 + (0.25 * hp_frac.clamp(0.0, 1.0) - 0.15).clamp(-0.45, 0.45);
        }
        terminal_combat_value(sim) + self.scaled_res_delta(sim, true)
    }

    #[inline]
    fn encode_combat_wire(&self, game: &Game) -> Vec<u8> {
        // Never emit OOD `(combat_ctx=None, mode=1)`: force mode=0 whenever combat_ctx is absent or leaf_eval_mode==0.
        let (ctx_opt, enc_mode) = if self.config.leaf_eval_mode == 0 || self.combat_ctx.is_none() {
            (None, 0i64)
        } else {
            (self.combat_ctx.as_ref(), self.config.leaf_eval_mode)
        };
        let frame = encode_unified_combat_with_ctx(game, ctx_opt, None, enc_mode);
        let mut buf = vec![0u8; UNIFIED_WIRE_BYTES];
        frame.write_public_to_bytes(&mut buf);
        buf
    }

    #[inline]
    fn encode_won_terminal_wire(&self, sim: &Game) -> Vec<u8> {
        if self.config.unified_vpub_terminal {
            if let Some(ref ctx) = self.combat_ctx {
                let frame = encode_post_combat_actual_frame(sim, ctx);
                let mut buf = vec![0u8; UNIFIED_WIRE_BYTES];
                frame.write_public_to_bytes(&mut buf);
                return buf;
            }
        }
        self.encode_combat_wire(sim)
    }

    #[inline]
    fn encode_ref_baseline_wire(&self) -> Option<Vec<u8>> {
        let ctx = self.combat_ctx.as_ref()?;
        let frame = encode_post_combat_ref_frame(&self.root_game, ctx, self.root_res_meta.root_max_hp);
        let mut buf = vec![0u8; UNIFIED_WIRE_BYTES];
        frame.write_public_to_bytes(&mut buf);
        Some(buf)
    }

    #[inline]
    fn maybe_fast_forward_end_turn(&self, sim: &mut Game) {
        if !self.config.auto_end_turn {
            return;
        }
        let mut ff = 0u8;
        while ff < 2 && !sim.is_terminal() && sim.pending_select.is_none() {
            let va = sim.valid_actions();
            if va.len() == 1 && va[0] == ACTION_END_TURN {
                sim.apply_action(ACTION_END_TURN);
                ff += 1;
            } else {
                break;
            }
        }
    }

    /// Encodes the root combat state into `UNIFIED_WIRE_BYTES` strictly public wire format.
    pub fn root_public_wire(&self) -> Vec<u8> {
        self.encode_combat_wire(&self.root_game)
    }

    /// Applies root NN policy logits + value, triggers confidence uncertainty gate,
    /// or initializes top-`m` Sequential Halving arms.
    pub fn set_root_prior(&mut self, logits: &[f32], value: f32) -> Result<(), String> {
        if self.prior_set {
            return Err("root prior already set".to_string());
        }
        let (probs, raw_best_a, _) =
            masked_softmax_probs_temp(logits, &self.root_valid, self.config.gate_temp);
        self.root_priors = probs;
        self.root_value = if value.is_finite() { value } else { 0.5 };
        self.prior_set = true;

        // Deduplicate commutative root hand/potion actions while keeping a valid representative action
        let mut key_to_idx: HashMap<ActionSemanticKey, usize> = HashMap::new();
        for &a in &self.root_valid {
            let k = action_semantic_key(&self.root_game, a);
            let p = probs[a].max(0.0);
            if let Some(&idx) = key_to_idx.get(&k) {
                self.root_arms[idx].prior += p;
            } else {
                let idx = self.root_arms.len();
                key_to_idx.insert(k, idx);
                self.root_arms.push(RootArm {
                    rep_action: a,
                    key: k,
                    prior: p,
                    n: 0,
                    w_sum: 0.0,
                    alive: false,
                });
            }
        }

        if self.root_arms.is_empty() {
            self.gate_skipped = true;
            self.gate_action = raw_best_a;
            self.done = true;
            return Ok(());
        }

        // Renormalize collapsed root priors across canonical arms
        let arm_p_sum: f32 = self.root_arms.iter().map(|a| a.prior).sum();
        if arm_p_sum > 1e-8 {
            for a in &mut self.root_arms {
                a.prior /= arm_p_sum;
            }
        } else {
            let u = 1.0 / (self.root_arms.len() as f32);
            for a in &mut self.root_arms {
                a.prior = u;
            }
        }

        let (best_arm_idx, max_arm_p) = self
            .root_arms
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.prior.total_cmp(&y.prior))
            .map(|(i, a)| (i, a.prior))
            .unwrap_or((0, 1.0));

        if self.root_game.is_terminal()
            || self.root_arms.len() <= 1
            || max_arm_p >= self.config.uncertainty_gate
            || self.config.n_sims == 0
        {
            self.gate_skipped = true;
            self.gate_action = self.root_arms[best_arm_idx].rep_action;
            self.done = true;
            return Ok(());
        }

        // Select top m <= max_root_actions arms sorted descending by prior
        let mut order: Vec<usize> = (0..self.root_arms.len()).collect();
        order.sort_by(|&i, &j| {
            self.root_arms[j]
                .prior
                .total_cmp(&self.root_arms[i].prior)
                .then_with(|| self.root_arms[i].rep_action.cmp(&self.root_arms[j].rep_action))
        });
        let m = order.len().min(self.config.max_root_actions.max(2));
        for &idx in &order[..m] {
            self.root_arms[idx].alive = true;
        }

        self.schedule_next_round();
        Ok(())
    }

    fn alive_arm_indices(&self) -> Vec<usize> {
        self.root_arms
            .iter()
            .enumerate()
            .filter(|(_, a)| a.alive)
            .map(|(i, _)| i)
            .collect()
    }

    fn kl_root_score(&self, arm: &RootArm) -> f32 {
        let q = if arm.n > 0 { arm.q() } else { self.root_value };
        q + self.config.kl_beta * (arm.prior.max(1e-8)).ln()
    }

    /// Prunes bottom half when needed and schedules CRN determinizations for the next halving round.
    fn schedule_next_round(&mut self) {
        if self.done {
            return;
        }
        let budget_left = self.config.n_sims.saturating_sub(self.sims_scheduled);
        if budget_left == 0 {
            self.done = true;
            return;
        }

        // If we already finished at least one round, prune bottom half of alive arms
        let mut alive = self.alive_arm_indices();
        if self.round_idx > 0 && alive.len() > 1 {
            alive.sort_by(|&i, &j| {
                self.kl_root_score(&self.root_arms[j])
                    .total_cmp(&self.kl_root_score(&self.root_arms[i]))
                    .then_with(|| self.root_arms[i].rep_action.cmp(&self.root_arms[j].rep_action))
            });
            let keep = (alive.len() + 1) / 2;
            for &drop_idx in &alive[keep..] {
                self.root_arms[drop_idx].alive = false;
            }
            alive.truncate(keep);
        }

        if alive.len() <= 1 && self.round_idx > 0 {
            self.done = true;
            return;
        }

        // Allocate simulations across surviving arms for this halving phase
        let m_init = self
            .root_arms
            .iter()
            .filter(|a| a.alive)
            .count()
            .max(1);
        let rounds_est = ((m_init as f32).log2().ceil() as usize).max(1);
        let target_round_budget = if alive.len() <= 2 {
            budget_left
        } else {
            let per_arm = (self.config.n_sims / (rounds_est * alive.len())).max(1);
            (per_arm * alive.len()).min(budget_left)
        };

        let dets_per_arm = (target_round_budget / alive.len()).max(if budget_left >= alive.len() { 1 } else { 0 });
        if dets_per_arm == 0 {
            // Remaining budget < alive.len(): give top remaining arms 1 final CRN probe
            let crn_seed = self
                .seed
                .wrapping_add(((self.round_idx + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for &arm_idx in alive.iter().take(budget_left) {
                self.phase_queue.push((arm_idx, crn_seed));
                self.sims_scheduled += 1;
            }
            self.round_idx += 1;
            if self.phase_queue.is_empty() {
                self.done = true;
            }
            return;
        }

        // Common Random Numbers: EVERY surviving arm receives identical det_seed list in this round
        let mut crn_seeds = Vec::with_capacity(dets_per_arm);
        for d in 0..dets_per_arm {
            let s = self.seed.wrapping_add(
                ((self.round_idx * 1024 + d + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            );
            crn_seeds.push(s);
        }
        // Push in round-by-seed order so small batches interleave arms cleanly
        for &s in &crn_seeds {
            for &arm_idx in &alive {
                if self.sims_scheduled >= self.config.n_sims {
                    break;
                }
                self.phase_queue.push((arm_idx, s));
                self.sims_scheduled += 1;
            }
        }
        // Reverse so `.pop()` pops earliest arm first in FIFO order
        self.phase_queue.reverse();
        self.round_idx += 1;
    }

    fn backprop_value(&mut self, root_arm_idx: usize, path: &[PathStep], value: f32, release_virtual: bool) {
        self.root_arms[root_arm_idx].n += 1;
        self.root_arms[root_arm_idx].w_sum += value;
        for step in path {
            if let Some(node) = self.nodes.get_mut(step.node_idx) {
                if let Some(arm) = node.arms.get_mut(step.arm_idx) {
                    if release_virtual {
                        arm.virtual_n = arm.virtual_n.saturating_sub(1);
                    }
                    arm.n += 1;
                    arm.w_sum += value;
                }
            }
        }
    }

    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Advances tree simulation to generate up to `max_batch` unexpanded leaf wire frames.
    /// Terminal leaves are resolved and backpropagated immediately without NN queries.
    pub fn next_leaf_batch(&mut self, max_batch: usize) -> Vec<Vec<u8>> {
        if self.done || !self.prior_set || !self.pending_leaves.is_empty() {
            return Vec::new();
        }
        let batch_cap = max_batch.max(1);
        let mut out_wires: Vec<Vec<u8>> = Vec::with_capacity(batch_cap);

        if self.needs_unified_v_ref() && self.v_ref.is_none() && !self.phase_queue.is_empty() {
            if let Some(ref_wire) = self.encode_ref_baseline_wire() {
                out_wires.push(ref_wire);
                self.pending_leaves.push(PendingLeaf {
                    kind: PendingLeafKind::RefBaseline,
                    root_arm_idx: 0,
                    node_idx: 0,
                    path: Vec::new(),
                    sim_game: self.root_game.clone(),
                });
            }
        }

        loop {
            while out_wires.len() < batch_cap {
                let Some((root_arm_idx, det_seed)) = self.phase_queue.pop() else {
                    break;
                };
                let root_act = self.root_arms[root_arm_idx].rep_action;
                let root_key = self.root_arms[root_arm_idx].key;

                let mut sim = determinize_game(&self.root_game, det_seed);
                if !sim.valid_actions().contains(&root_act) {
                    self.backprop_value(root_arm_idx, &[], self.root_value, false);
                    self.sims_executed += 1;
                    continue;
                }
                sim.apply_action(root_act);
                self.maybe_fast_forward_end_turn(&mut sim);

                if sim.is_terminal() {
                    if sim.victory && self.uses_won_terminal_nn() {
                        let wire = self.encode_won_terminal_wire(&sim);
                        out_wires.push(wire);
                        self.pending_leaves.push(PendingLeaf {
                            kind: PendingLeafKind::WonTerminal,
                            root_arm_idx,
                            node_idx: 0,
                            path: Vec::new(),
                            sim_game: sim,
                        });
                        continue;
                    }
                    let v = self.terminal_value_for_leaf(&sim);
                    self.backprop_value(root_arm_idx, &[], v, false);
                    self.sims_executed += 1;
                    continue;
                }

                let first_sig = compute_public_sig(&sim);
                let mut curr_node_idx = if self.config.enable_dag {
                    *self.transpositions.entry(first_sig).or_insert_with(|| {
                        let idx = self.nodes.len();
                        self.nodes.push(TreeNode::new_unexpanded());
                        idx
                    })
                } else {
                    *self
                        .root_children
                        .entry((root_key, first_sig))
                        .or_insert_with(|| {
                            let idx = self.nodes.len();
                            self.nodes.push(TreeNode::new_unexpanded());
                            idx
                        })
                };

                let mut path: Vec<PathStep> = Vec::new();
                let mut depth = 1usize;
                let mut hit_terminal = false;

                while self.nodes[curr_node_idx].expanded && depth < self.config.max_depth {
                    let chosen = self.nodes[curr_node_idx].select_internal_action(&sim, &self.config);
                    let Some((act, a_key)) = chosen else {
                        break;
                    };
                    let arm_idx = self.nodes[curr_node_idx].ensure_arm(a_key, 1e-4);
                    self.nodes[curr_node_idx].arms[arm_idx].virtual_n += 1;
                    path.push(PathStep {
                        node_idx: curr_node_idx,
                        arm_idx,
                    });

                    sim.apply_action(act);
                    self.maybe_fast_forward_end_turn(&mut sim);
                    depth += 1;
                    if sim.is_terminal() {
                        hit_terminal = true;
                        break;
                    }
                    let next_sig = compute_public_sig(&sim);
                    let next_idx = if self.config.enable_dag {
                        if let Some(&c_idx) = self.transpositions.get(&next_sig) {
                            c_idx
                        } else {
                            let new_idx = self.nodes.len();
                            self.nodes.push(TreeNode::new_unexpanded());
                            self.transpositions.insert(next_sig, new_idx);
                            new_idx
                        }
                    } else if let Some(&c_idx) =
                        self.nodes[curr_node_idx].children.get(&(a_key, next_sig))
                    {
                        c_idx
                    } else {
                        let new_idx = self.nodes.len();
                        self.nodes.push(TreeNode::new_unexpanded());
                        self.nodes[curr_node_idx]
                            .children
                            .insert((a_key, next_sig), new_idx);
                        new_idx
                    };
                    curr_node_idx = next_idx;
                    // Guard against cycles in DAG transposition graphs so a single simulation never
                    // revisits an ancestor node and backpropagates duplicate visits/values onto it.
                    if self.config.enable_dag && path.iter().any(|s| s.node_idx == curr_node_idx) {
                        break;
                    }
                }

                if hit_terminal {
                    if sim.victory && self.uses_won_terminal_nn() {
                        let wire = self.encode_won_terminal_wire(&sim);
                        out_wires.push(wire);
                        self.pending_leaves.push(PendingLeaf {
                            kind: PendingLeafKind::WonTerminal,
                            root_arm_idx,
                            node_idx: curr_node_idx,
                            path,
                            sim_game: sim,
                        });
                        continue;
                    }
                    let term_v = self.terminal_value_for_leaf(&sim);
                    self.backprop_value(root_arm_idx, &path, term_v, true);
                    self.sims_executed += 1;
                    continue;
                }

                let wire = self.encode_combat_wire(&sim);
                out_wires.push(wire);
                self.pending_leaves.push(PendingLeaf {
                    kind: PendingLeafKind::Expand,
                    root_arm_idx,
                    node_idx: curr_node_idx,
                    path,
                    sim_game: sim,
                });
            }

            if !out_wires.is_empty() {
                break;
            }
            // No pending NN evaluations and phase queue drained: advance halving round
            if self.phase_queue.is_empty() {
                let prev_sched = self.sims_scheduled;
                self.schedule_next_round();
                if self.done || (self.phase_queue.is_empty() && self.sims_scheduled == prev_sched) {
                    self.done = true;
                    break;
                }
            }
        }
        out_wires
    }

    /// Consumes batched NN evaluations (`logits_flat` of `k * 76`, `values` of `k`),
    /// expands each pending leaf node, and backpropagates values.
    pub fn apply_leaf_eval(&mut self, logits_flat: &[f32], values: &[f32]) -> Result<(), String> {
        self.apply_leaf_eval_ex(logits_flat, values, None)
    }

    pub fn apply_leaf_eval_ex(
        &mut self,
        logits_flat: &[f32],
        values: &[f32],
        res_values: Option<&[f32]>,
    ) -> Result<(), String> {
        let k = self.pending_leaves.len();
        if k == 0 {
            if values.is_empty() {
                return Ok(());
            }
            return Err(format!("unexpected {} leaf evaluations when 0 leaves pending", values.len()));
        }
        if values.len() != k {
            return Err(format!("expected {k} values, got {}", values.len()));
        }
        if let Some(rv) = res_values {
            if rv.len() != k {
                return Err(format!("expected {k} res_values, got {}", rv.len()));
            }
        }
        if logits_flat.len() != k * ACTION_SPACE_SIZE {
            return Err(format!(
                "expected {} logits ({k}*{ACTION_SPACE_SIZE}), got {}",
                k * ACTION_SPACE_SIZE,
                logits_flat.len()
            ));
        }

        let leaves = std::mem::take(&mut self.pending_leaves);
        for (i, leaf) in leaves.into_iter().enumerate() {
            match leaf.kind {
                PendingLeafKind::RefBaseline => {
                    let v_raw = if values[i].is_finite() {
                        values[i]
                    } else {
                        self.root_value
                    };
                    self.v_ref = Some(v_raw);
                }
                PendingLeafKind::WonTerminal => {
                    let term_v = if self.config.unified_vpub_terminal {
                        let v_macro = if values[i].is_finite() {
                            values[i]
                        } else {
                            self.root_value
                        };
                        let v_ref = self.v_ref.unwrap_or(self.root_value);
                        let eps = self.config.vpub_rel_dv_eps;
                        let raw_dv = if eps > 0.0 {
                            (v_macro - v_ref) / v_ref.max(eps)
                        } else {
                            v_macro - v_ref
                        };
                        1.0 + raw_dv.clamp(-0.45, 0.45)
                    } else {
                        let base_term = self.terminal_value_for_leaf(&leaf.sim_game);
                        if let Some(rv_slice) = res_values {
                            let rv_raw = rv_slice.get(i).copied().unwrap_or(0.0);
                            let rv = if rv_raw.is_finite() {
                                rv_raw.clamp(-0.5, 0.5)
                            } else {
                                0.0
                            };
                            base_term + rv
                        } else if values[i].is_finite() {
                            values[i].clamp(base_term - 0.5, base_term + 0.5)
                        } else {
                            base_term
                        }
                    };
                    self.backprop_value(leaf.root_arm_idx, &leaf.path, term_v, !leaf.path.is_empty());
                    self.sims_executed += 1;
                }
                PendingLeafKind::Expand => {
                    let l_slice = &logits_flat[i * ACTION_SPACE_SIZE..(i + 1) * ACTION_SPACE_SIZE];
                    let v_raw = if values[i].is_finite() { values[i] } else { 0.5 };
                    let v = v_raw + self.scaled_res_delta(&leaf.sim_game, false);
                    if let Some(node) = self.nodes.get_mut(leaf.node_idx) {
                        if !node.expanded {
                            node.init_expanded(&leaf.sim_game, l_slice, v);
                        }
                    }
                    self.backprop_value(leaf.root_arm_idx, &leaf.path, v, true);
                    self.sims_executed += 1;
                }
            }
        }

        if self.phase_queue.is_empty() {
            let prev_sched = self.sims_scheduled;
            self.schedule_next_round();
            if self.phase_queue.is_empty() && self.sims_scheduled == prev_sched {
                self.done = true;
            }
        }
        Ok(())
    }

    /// Returns KL-regularized root choice and normalized policy distribution.
    pub fn finish(&self) -> IsTreeResult {
        if self.gate_skipped || self.root_arms.is_empty() {
            return IsTreeResult {
                best_action: self.gate_action,
                root_pi: self.root_priors,
                root_q: self.root_value,
                sims_executed: self.sims_executed,
                gate_skipped: self.gate_skipped,
            };
        }

        let mut best_arm_idx = 0usize;
        let mut best_kl = f32::NEG_INFINITY;
        let mut evaluated_any = false;
        for (i, arm) in self.root_arms.iter().enumerate() {
            if arm.n == 0 {
                continue;
            }
            evaluated_any = true;
            let score = self.kl_root_score(arm);
            if score > best_kl
                || ((score - best_kl).abs() < 1e-7
                    && arm.rep_action < self.root_arms[best_arm_idx].rep_action)
            {
                best_kl = score;
                best_arm_idx = i;
            }
        }

        if !evaluated_any {
            best_arm_idx = self
                .root_arms
                .iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.prior.total_cmp(&y.prior))
                .map(|(i, _)| i)
                .unwrap_or(0);
        }

        let best_arm = &self.root_arms[best_arm_idx];
        let best_action = best_arm.rep_action;
        let root_q = if best_arm.n > 0 {
            best_arm.q()
        } else {
            self.root_value
        };

        // Normalized KL-improved policy across canonical root arms
        let mut root_pi = [0.0f32; ACTION_SPACE_SIZE];
        let beta = self.config.kl_beta.max(1e-4);
        let mut arm_scores = Vec::with_capacity(self.root_arms.len());
        let mut max_s = f32::NEG_INFINITY;
        for arm in &self.root_arms {
            let s = if arm.n > 0 {
                (arm.prior.max(1e-8)).ln() + (arm.q() - root_q) / beta
            } else {
                (arm.prior.max(1e-8)).ln()
            };
            if s > max_s {
                max_s = s;
            }
            arm_scores.push((arm.rep_action, s));
        }
        let mut sum_w = 0.0f32;
        for &(act, s) in &arm_scores {
            let w = (s - max_s).exp();
            root_pi[act] = w;
            sum_w += w;
        }
        if sum_w > 1e-12 && sum_w.is_finite() {
            for &(act, _) in &arm_scores {
                root_pi[act] /= sum_w;
            }
        } else {
            root_pi = self.root_priors;
        }

        IsTreeResult {
            best_action,
            root_pi,
            root_q,
            sims_executed: self.sims_executed,
            gate_skipped: false,
        }
    }

    /// Wave 1C: Intra-turn subtree persistence / re-rooting.
    ///
    /// Attempts to promote the previously expanded child matching `(taken_action, PublicSig(new_root))`
    /// to the new root, carrying over its `(n, w_sum)` arm statistics and descendant `children`
    /// while scheduling `extra_sims` fresh CRN simulations under `new_seed`.
    /// Returns `true` on cache hit (session is ready for `next_leaf_batch`), or `false` on miss
    /// (caller should construct a fresh `IsTreeSession`).
    pub fn try_re_root(
        &mut self,
        taken_action: usize,
        new_root: Game,
        new_logits: &[f32],
        new_root_value: f32,
        extra_sims: usize,
        new_seed: u64,
    ) -> bool {
        if !self.prior_set
            || !self.pending_leaves.is_empty()
            || self.config.enable_dag
            || new_root.is_terminal()
            || new_root.pending_select.is_some()
            || self.root_game.pending_select.is_some()
            || new_root.turn != self.root_game.turn
            || taken_action == ACTION_END_TURN
            || self.nodes.len() > 2048
        {
            return false;
        }

        let taken_key = action_semantic_key(&self.root_game, taken_action);
        let new_sig = compute_public_sig(&new_root);
        let Some(c_idx) = self.root_children.get(&(taken_key, new_sig)).copied() else {
            return false;
        };
        let struct_only = self.config.reuse_mode == 2;
        let has_usable_stats = self.nodes.get(c_idx).map_or(false, |nd| {
            if struct_only {
                nd.expanded && !nd.children.is_empty()
            } else {
                nd.expanded && nd.arms.iter().any(|a| a.n > 0)
            }
        });
        if !has_usable_stats {
            return false;
        }

        let new_valid = new_root.valid_actions();
        let (probs, raw_best_a, _) =
            masked_softmax_probs_temp(new_logits, &new_valid, self.config.gate_temp);

        let mut new_arms: Vec<RootArm> = Vec::new();
        let mut key_to_idx: HashMap<ActionSemanticKey, usize> = HashMap::new();
        for &a in &new_valid {
            let k = action_semantic_key(&new_root, a);
            let p = probs[a].max(0.0);
            if let Some(&idx) = key_to_idx.get(&k) {
                new_arms[idx].prior += p;
            } else {
                let idx = new_arms.len();
                key_to_idx.insert(k, idx);
                new_arms.push(RootArm {
                    rep_action: a,
                    key: k,
                    prior: p,
                    n: 0,
                    w_sum: 0.0,
                    alive: false,
                });
            }
        }
        if new_arms.is_empty() {
            return false;
        }

        // Renormalize collapsed root priors across canonical arms
        let arm_p_sum: f32 = new_arms.iter().map(|a| a.prior).sum();
        if arm_p_sum > 1e-8 {
            for a in &mut new_arms {
                a.prior /= arm_p_sum;
            }
        } else {
            let u = 1.0 / (new_arms.len() as f32);
            for a in &mut new_arms {
                a.prior = u;
            }
        }

        // Carry over empirical `(n, w_sum)` from the matched child node ONLY when `reuse_mode != 2` (`struct_only`).
        if !struct_only {
            let mut carried_visits: u32 = 0;
            {
                let child_node = &self.nodes[c_idx];
                for arm in &mut new_arms {
                    if let Some(&old_idx) = child_node.key_to_arm.get(&arm.key) {
                        let old_arm = &child_node.arms[old_idx];
                        if old_arm.n > 0 {
                            arm.n = old_arm.n;
                            arm.w_sum = old_arm.w_sum;
                            carried_visits = carried_visits.saturating_add(old_arm.n);
                        }
                    }
                }
            }
            if carried_visits == 0 {
                return false;
            }
        }

        // Promote matched child's subtree children map to the new root
        let promoted_children = std::mem::take(&mut self.nodes[c_idx].children);
        if struct_only {
            // Preserve expanded topology, v_init, and priors while clearing stale non-CRN visit/Q stats
            let mut visited = vec![false; self.nodes.len()];
            let mut stack: Vec<usize> = promoted_children.values().copied().collect();
            while let Some(ni) = stack.pop() {
                if ni >= self.nodes.len() || visited[ni] {
                    continue;
                }
                visited[ni] = true;
                let nd = &mut self.nodes[ni];
                for arm in &mut nd.arms {
                    arm.n = 0;
                    arm.virtual_n = 0;
                    arm.w_sum = 0.0;
                }
                for &ch in nd.children.values() {
                    if ch < visited.len() && !visited[ch] {
                        stack.push(ch);
                    }
                }
            }
        }
        let root_val_base = if new_root_value.is_finite() {
            new_root_value
        } else {
            0.5
        };
        let shifted_root_val = root_val_base + self.scaled_res_delta(&new_root, false);

        self.root_game = new_root;
        self.root_valid = new_valid;
        self.root_priors = probs;
        self.root_value = shifted_root_val;
        self.root_arms = new_arms;
        self.root_children = promoted_children;
        self.phase_queue.clear();
        self.pending_leaves.clear();
        self.sims_scheduled = 0;
        self.sims_executed = 0;
        self.round_idx = 0;
        self.config.n_sims = extra_sims;
        self.seed = new_seed.max(1);
        self.done = false;
        self.gate_skipped = false;
        self.gate_action = raw_best_a;

        let (best_prior_idx, max_arm_p) = self
            .root_arms
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.prior.total_cmp(&y.prior))
            .map(|(i, a)| (i, a.prior))
            .unwrap_or((0, 1.0));

        if self.root_arms.len() <= 1 || max_arm_p >= self.config.uncertainty_gate {
            self.gate_skipped = true;
            self.gate_action = self.root_arms[best_prior_idx].rep_action;
            self.done = true;
            return true;
        }
        if self.config.n_sims == 0 {
            // Preserve carried empirical Q stats when zero extra sims are requested
            self.gate_skipped = false;
            self.done = true;
            return true;
        }

        // Rank candidate root arms by KL score (uses carried Q when n > 0, shifted root_value when n == 0)
        let mut order: Vec<usize> = (0..self.root_arms.len()).collect();
        order.sort_by(|&i, &j| {
            self.kl_root_score(&self.root_arms[j])
                .total_cmp(&self.kl_root_score(&self.root_arms[i]))
                .then_with(|| self.root_arms[i].rep_action.cmp(&self.root_arms[j].rep_action))
        });
        let m = order.len().min(self.config.max_root_actions.max(2));
        for &idx in &order[..m] {
            self.root_arms[idx].alive = true;
        }

        self.schedule_next_round();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Card, CardId};
    use crate::monster::Intent;

    #[test]
    fn public_sig_runic_dome_hides_intent() {
        let deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut g_dome = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        g_dome.player.relics.push("Runic Dome".to_string());
        g_dome.monsters[0].intent = Intent::Attack;
        g_dome.monsters[0].intent_damage = 12;
        g_dome.monsters[0].intent_hits = 1;
        g_dome.monsters[0].move_idx = 1;
        let s1 = compute_public_sig(&g_dome);

        g_dome.monsters[0].intent = Intent::Buff;
        g_dome.monsters[0].intent_damage = 0;
        g_dome.monsters[0].intent_block = 6;
        g_dome.monsters[0].move_idx = 2;
        let s2 = compute_public_sig(&g_dome);
        assert_eq!(s1, s2, "Runic Dome must keep PublicSig invariant to hidden intents");

        let mut g_open = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        g_open.monsters[0].intent = Intent::Attack;
        g_open.monsters[0].intent_damage = 12;
        let o1 = compute_public_sig(&g_open);
        g_open.monsters[0].intent = Intent::Buff;
        g_open.monsters[0].intent_damage = 0;
        let o2 = compute_public_sig(&g_open);
        assert_ne!(o1, o2, "Observable intents must change PublicSig without Runic Dome");
    }

    #[test]
    fn public_sig_draw_pile_order_invariance() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 99, vec![]);
        g.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        g.player.draw_pile = vec![
            Card::new(CardId::Bash, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, true),
        ]
        .into();
        let s1 = compute_public_sig(&g);
        g.player.draw_pile.reverse();
        let s2 = compute_public_sig(&g);
        assert_eq!(s1, s2, "PublicSig must treat draw_pile as a multiset independent of order");
    }

    #[test]
    fn uncertainty_gate_skips_search() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 7, vec![]);
        g.player.energy = 3;
        g.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();

        let mut sess = IsTreeSession::new(g, IsTreeConfig::default(), 7);
        let mut logits = vec![-10.0f32; ACTION_SPACE_SIZE];
        logits[0] = 5.0; // softmax ~ 0.999 > 0.90 gate
        sess.set_root_prior(&logits, 0.77).unwrap();
        assert!(sess.is_done());
        assert!(sess.next_leaf_batch(8).is_empty());
        let res = sess.finish();
        assert!(res.gate_skipped);
        assert_eq!(res.sims_executed, 0);
        assert_eq!(res.best_action, 0);
    }

    #[test]
    fn lethal_one_turn_puzzle_solved() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 11, vec![]);
        g.player.energy = 3;
        g.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();
        g.monsters[0].current_hp = 6; // Strike_R (act 0) is exact 1-turn lethal!

        let mut sess = IsTreeSession::new(g, IsTreeConfig::default(), 11);
        // Feed bad prior favoring EndTurn (0.55) / Defend_R (0.35) over Strike_R (0.10), below 0.90 gate
        let mut root_logits = vec![-20.0f32; ACTION_SPACE_SIZE];
        root_logits[ACTION_END_TURN] = 0.55f32.ln();
        root_logits[41] = 0.35f32.ln();
        root_logits[0] = 0.10f32.ln();
        sess.set_root_prior(&root_logits, 0.5).unwrap();
        assert!(!sess.is_done());

        while !sess.is_done() {
            let wires = sess.next_leaf_batch(8);
            if wires.is_empty() {
                break;
            }
            let k = wires.len();
            let flat_logits = vec![0.0f32; k * ACTION_SPACE_SIZE];
            let vals = vec![0.5f32; k];
            sess.apply_leaf_eval(&flat_logits, &vals).unwrap();
        }

        let res = sess.finish();
        assert!(!res.gate_skipped);
        assert_eq!(res.best_action, 0, "IS-Tree must solve lethal Strike_R despite bad prior");
        assert!(res.root_q > 1.0, "winning terminal Q should exceed 1.0, got {}", res.root_q);
    }

    #[test]
    fn sequential_halving_crn_completes_budget() {
        let deck = vec![
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 123, vec![]);
        g.player.energy = 3;
        g.player.hand = vec![
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
        ]
        .into();
        let valid = g.valid_actions();

        let run_once = |seed: u64| -> IsTreeResult {
            let mut sess = IsTreeSession::new(g.clone(), IsTreeConfig::default(), seed);
            let root_wire = sess.root_public_wire();
            assert_eq!(root_wire.len(), UNIFIED_WIRE_BYTES);
            let root_logits = vec![0.0f32; ACTION_SPACE_SIZE];
            sess.set_root_prior(&root_logits, 0.5).unwrap();
            while !sess.is_done() {
                let batch = sess.next_leaf_batch(8);
                if batch.is_empty() {
                    break;
                }
                for w in &batch {
                    assert_eq!(w.len(), UNIFIED_WIRE_BYTES);
                }
                let k = batch.len();
                let mut flat = vec![0.0f32; k * ACTION_SPACE_SIZE];
                for i in 0..k {
                    flat[i * ACTION_SPACE_SIZE] = 0.2;
                }
                let vals = vec![0.52f32; k];
                sess.apply_leaf_eval(&flat, &vals).unwrap();
            }
            sess.finish()
        };

        let r1 = run_once(20261124);
        let r2 = run_once(20261124);
        assert!(r1.sims_executed > 0 && r1.sims_executed <= 32);
        assert!(valid.contains(&r1.best_action));
        let sum_pi: f32 = r1.root_pi.iter().sum();
        assert!((sum_pi - 1.0).abs() < 1e-4, "root_pi sum was {sum_pi}");
        assert_eq!(r1.best_action, r2.best_action);
        assert_eq!(r1.sims_executed, r2.sims_executed);
        assert!((r1.root_q - r2.root_q).abs() < 1e-6);
    }

    #[test]
    fn runic_dome_public_sig_and_markov_forecast_are_invariant_to_hidden_intent() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut g = Game::new(
            deck,
            vec!["JawWorm".to_string()],
            1.0,
            777,
            vec!["RunicDome".to_string()],
        );
        g.turn = 2;
        g.monsters[0].turn = 1;
        g.monsters[0].pre_roll = None;
        g.monsters[0].last_move = 1;
        g.monsters[0].second_last_move = 255;

        let mut rng_a = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(11);
        g.monsters[0].roll_intent(g.player.current_hp, &mut rng_a);
        // Simulate two different hidden current-turn intents after pre_roll capture
        let mut g_b = g.clone();
        g_b.monsters[0].intent = crate::monster::Intent::Buff;
        g_b.monsters[0].intent_damage = 0;
        g_b.monsters[0].intent_block = 6;
        g_b.monsters[0].last_move = 2;
        g_b.monsters[0].move_idx = 2;

        let sig_a = compute_public_sig(&g);
        let sig_b = compute_public_sig(&g_b);
        assert_eq!(sig_a, sig_b, "PublicSig must ignore hidden current-turn intent under Runic Dome");

        let fa = crate::preview::encode_unified_combat(&g, None, 1);
        let fb = crate::preview::encode_unified_combat(&g_b, None, 1);
        assert_eq!(fa.tok_feats[12][28..32], fb.tok_feats[12][28..32]);
        let expected = crate::preview::monster_next_move_probs(&g.monsters[0], g.turn, true);
        assert!((expected[0] - 0.409375).abs() < 1e-6);

        // Changing public executed history MUST change PublicSig and Markov probs
        let mut g_diff_hist = g.clone();
        if let Some(ref mut pr) = g_diff_hist.monsters[0].pre_roll {
            pr.last_move = 2;
            pr.second_last_move = 1;
        }
        assert_ne!(sig_a, compute_public_sig(&g_diff_hist));
        let f_diff = crate::preview::encode_unified_combat(&g_diff_hist, None, 1);
        assert_ne!(fa.tok_feats[12][28..32], f_diff.tok_feats[12][28..32]);
    }

    #[test]
    fn public_sig_distinguishes_pen_nib_and_relic_counters() {
        let deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut g1 = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec!["PenNib".to_string()]);
        g1.player.pen_nib_count = 8;
        g1.player.pen_nib_active = false;
        let mut g2 = g1.clone();
        g2.player.pen_nib_count = 9;
        g2.player.pen_nib_active = true;
        assert_ne!(compute_public_sig(&g1), compute_public_sig(&g2));

        let mut g3 = g1.clone();
        g3.player.nunchaku_count = 9;
        assert_ne!(compute_public_sig(&g1), compute_public_sig(&g3));

        let mut g4 = Game::new(
            vec![Card::new(CardId::Strike_R, false); 5],
            vec!["TheGuardian".to_string()],
            1.0,
            42,
            vec![],
        );
        let sig_g4_0 = compute_public_sig(&g4);
        g4.monsters[0].damage_since_act = 15;
        assert_ne!(sig_g4_0, compute_public_sig(&g4));
    }

    #[test]
    fn dag_merges_commutative_play_orders_and_auto_end_turn_fast_forwards() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 77, vec![]);
        g.player.energy = 2;
        g.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();
        g.monsters[0].current_hp = 50;

        // 1) Auto end turn skips 0-energy forced EndTurn leaf evaluation and reaches turn 2 immediately
        let mut cfg_ff = IsTreeConfig::default();
        cfg_ff.n_sims = 12;
        cfg_ff.auto_end_turn = true;
        cfg_ff.enable_dag = true;
        cfg_ff.leaf_eval_mode = 0;
        let mut sess = IsTreeSession::new(g.clone(), cfg_ff, 1234);
        let root_wire = sess.root_public_wire();
        // mode is at bytes 16388..16392
        let wire_mode = i32::from_le_bytes(root_wire[16388..16392].try_into().unwrap());
        assert_eq!(wire_mode, 0, "leaf_eval_mode=0 must emit mode=0 in wire frame");

        let root_logits = vec![0.0f32; ACTION_SPACE_SIZE];
        sess.set_root_prior(&root_logits, 1.0).unwrap();
        while !sess.is_done() {
            let batch = sess.next_leaf_batch(8);
            if batch.is_empty() {
                break;
            }
            let k = batch.len();
            let flat = vec![0.0f32; k * ACTION_SPACE_SIZE];
            let vals = vec![1.05f32; k];
            sess.apply_leaf_eval(&flat, &vals).unwrap();
        }
        let res = sess.finish();
        assert!(res.sims_executed > 0 && res.sims_executed <= 12);
        assert!(sess.nodes.len() <= sess.transpositions.len() + 1);
        assert!(g.valid_actions().contains(&res.best_action));
    }

    #[test]
    fn runic_dome_bronze_orb_stasis_roll_and_half_dead_and_practice_mode0() {
        let deck = vec![Card::new(CardId::Strike_R, false); 6];
        // 1) Runic Dome must NOT leak BronzeOrb hidden stasis roll through `used_stasis`
        let mut g1 = Game::new(
            deck.clone(),
            vec!["BronzeOrb".to_string()],
            1.0,
            42,
            vec!["RunicDome".to_string()],
        );
        if let Some(ref mut pr) = g1.monsters[0].pre_roll {
            pr.used_stasis = false;
        }
        g1.monsters[0].used_stasis = false;
        let mut g2 = g1.clone();
        g2.monsters[0].used_stasis = true; // simulated hidden stasis roll during intent selection
        assert_eq!(
            compute_public_sig(&g1),
            compute_public_sig(&g2),
            "Runic Dome must hash pre_roll.used_stasis, not post-roll used_stasis"
        );

        // 2) half_dead Darkling must be distinguished from permanently dead Darkling
        let mut d1 = Game::new(deck.clone(), vec!["Darkling".to_string()], 1.0, 99, vec![]);
        d1.monsters[0].alive = false;
        d1.monsters[0].half_dead = false;
        let mut d2 = d1.clone();
        d2.monsters[0].half_dead = true;
        d2.monsters[0].reincarnation_turns = 1;
        let mut d3 = d2.clone();
        d3.monsters[0].reincarnation_turns = 2;
        assert_ne!(compute_public_sig(&d1), compute_public_sig(&d2));
        assert_ne!(compute_public_sig(&d2), compute_public_sig(&d3));

        // 3) IsTreeSession without run_ctx (practice slot) must force wire mode=0 even when leaf_eval_mode=1
        let cfg_m1 = IsTreeConfig::default();
        assert_eq!(cfg_m1.leaf_eval_mode, 1);
        let sess_prac = IsTreeSession::new(g1, cfg_m1, 77);
        let wire = sess_prac.root_public_wire();
        let wire_mode = i32::from_le_bytes(wire[16388..16392].try_into().unwrap());
        assert_eq!(wire_mode, 0, "run_ctx=None must emit mode=0, never OOD (None, 1)");
    }

    #[test]
    fn schedule_next_round_deepens_past_round_zero_with_max_root_4_and_auto_end_turn() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::ShrugItOff, false),
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::Strike_R, false),
        ];
        let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 2026, vec![]);
        g.player.energy = 3;
        g.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::ShrugItOff, false),
        ]
        .into();
        g.monsters[0].current_hp = 80;
        g.monsters[0].max_hp = 80;

        for &n_sims in &[32usize, 64usize] {
            let mut cfg = IsTreeConfig::default();
            cfg.n_sims = n_sims;
            cfg.max_root_actions = 4;
            cfg.auto_end_turn = true;
            cfg.uncertainty_gate = 0.99;

            let mut sess = IsTreeSession::new(g.clone(), cfg, 98765);
            let root_logits = vec![0.0f32; ACTION_SPACE_SIZE];
            sess.set_root_prior(&root_logits, 0.5).unwrap();
            assert!(!sess.is_done());

            let alive_count = sess.root_arms.iter().filter(|a| a.alive).count();
            assert_eq!(alive_count, 4, "max_root_actions=4 must cap alive root arms to 4");

            let mut max_turn_seen = g.turn;
            while !sess.is_done() {
                let batch = sess.next_leaf_batch(8);
                if batch.is_empty() {
                    break;
                }
                for leaf in &sess.pending_leaves {
                    if leaf.sim_game.turn > max_turn_seen {
                        max_turn_seen = leaf.sim_game.turn;
                    }
                }
                let k = batch.len();
                let flat = vec![0.0f32; k * ACTION_SPACE_SIZE];
                let vals = vec![0.55f32; k];
                sess.apply_leaf_eval(&flat, &vals).unwrap();
            }

            let res = sess.finish();
            assert_eq!(
                res.sims_executed, n_sims,
                "n_sims={n_sims} must complete full budget"
            );
            assert!(
                sess.round_idx >= 2,
                "n_sims={n_sims} with max_root_actions=4 must advance past Round 0 (round_idx={})",
                sess.round_idx
            );

            // Compute max tree depth from root_children (depth 1) through node.children
            let mut max_depth = 0usize;
            let mut stack: Vec<(usize, usize)> =
                sess.root_children.values().map(|&idx| (idx, 1usize)).collect();
            while let Some((n_idx, d)) = stack.pop() {
                if d > max_depth {
                    max_depth = d;
                }
                for &child_idx in sess.nodes[n_idx].children.values() {
                    stack.push((child_idx, d + 1));
                }
            }
            assert!(
                max_depth >= 2,
                "n_sims={n_sims}, max_root_actions=4, auto_end_turn=true must deepen to depth >= 2 (got {max_depth})"
            );
            if n_sims >= 64 {
                assert!(
                    max_depth >= 3,
                    "n_sims=64 must deepen to depth >= 3 (got {max_depth})"
                );
            }
            assert!(
                max_turn_seen > g.turn,
                "auto_end_turn=true must fast-forward into turn >= 2 (max_turn_seen={max_turn_seen})"
            );
        }
    }

    #[test]
    fn is_tree_session_output_is_invariant_to_hidden_rng_draw_order_and_dome_intent() {
        let eval_wire_det = |wire: &[u8]| -> (Vec<f32>, f32) {
            let mut h = FNV_OFFSET;
            for &b in wire {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
            let mut logits = vec![0.0f32; ACTION_SPACE_SIZE];
            for (idx, slot) in logits.iter_mut().enumerate() {
                let hi = fnv_mix_u64(h, idx as u64);
                *slot = (((hi % 200) as f32) - 100.0) * 0.015;
            }
            let val = 0.25 + ((h % 1000) as f32) * 0.0008;
            (logits, val)
        };

        let run_session_capture = |game: &Game,
                                   combat_ctx: Option<CombatRunContext>,
                                   leaf_eval_mode: i64,
                                   enable_dag: bool,
                                   pub_res_at_terminal: bool|
         -> (Vec<u8>, Vec<Vec<u8>>, IsTreeResult) {
            let mut cfg = IsTreeConfig::default();
            cfg.n_sims = 24;
            cfg.max_root_actions = 4;
            cfg.uncertainty_gate = 0.99;
            cfg.auto_end_turn = true;
            cfg.leaf_eval_mode = leaf_eval_mode;
            cfg.enable_dag = enable_dag;
            cfg.pub_res_at_terminal = pub_res_at_terminal;

            let mut sess =
                IsTreeSession::new_with_combat_ctx(game.clone(), combat_ctx, cfg, 77777);
            let root_wire = sess.root_public_wire();
            let (root_logits, root_val) = eval_wire_det(&root_wire);
            sess.set_root_prior(&root_logits, root_val).unwrap();
            let mut leaf_wires: Vec<Vec<u8>> = Vec::new();
            while !sess.is_done() {
                let batch = sess.next_leaf_batch(8);
                if batch.is_empty() {
                    break;
                }
                let k = batch.len();
                let mut flat_logits = Vec::with_capacity(k * ACTION_SPACE_SIZE);
                let mut vals = Vec::with_capacity(k);
                for w in batch {
                    let (lg, v) = eval_wire_det(&w);
                    flat_logits.extend_from_slice(&lg);
                    vals.push(v);
                    leaf_wires.push(w);
                }
                sess.apply_leaf_eval(&flat_logits, &vals).unwrap();
            }
            (root_wire, leaf_wires, sess.finish())
        };

        // Case A: Standard combat without Frozen Eye -- scramble rng and draw_pile order
        // (includes SearingBlow+0 vs SearingBlow+3 sharing CardId)
        let draw_cards = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::ShrugItOff, false),
            Card::new(CardId::SwordBoomerang, false),
            Card::new_with_upgrades(CardId::SearingBlow, 3),
            Card::new(CardId::SearingBlow, false),
        ];
        let mut g_a = Game::new(draw_cards.clone(), vec!["JawWorm".to_string()], 1.0, 2026, vec![]);
        g_a.player.energy = 3;
        g_a.player.hand = vec![
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::ShrugItOff, false),
            Card::new(CardId::SwordBoomerang, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();
        g_a.player.draw_pile = draw_cards.clone().into();
        g_a.monsters[0].current_hp = 60;

        let mut g_b = g_a.clone();
        g_b.rng = Xoshiro256PlusPlus::seed_from_u64(0xDEAD_BEEF_CAFE_BABEu64);
        g_b.player.draw_pile.reverse();
        assert_ne!(
            g_a.player.draw_pile.iter().map(|c| c.id).collect::<Vec<_>>(),
            g_b.player.draw_pile.iter().map(|c| c.id).collect::<Vec<_>>()
        );

        let (rw_a, lw_a, res_a) = run_session_capture(&g_a, None, 0, false, false);
        let (rw_b, lw_b, res_b) = run_session_capture(&g_b, None, 0, false, false);
        assert!(res_a.sims_executed > 0 && res_a.sims_executed == res_b.sims_executed);
        assert_eq!(rw_a, rw_b, "root public wire must ignore hidden rng & draw order");
        assert_eq!(lw_a, lw_b, "all leaf wires must ignore hidden rng & draw order");
        assert_eq!(res_a.best_action, res_b.best_action);
        assert_eq!(res_a.root_pi, res_b.root_pi);
        assert_eq!(res_a.root_q, res_b.root_q);

        // Also verify full-run CombatRunContext (mode=1, pub_res_at_terminal=true, enable_dag=true)
        let full_eng = FullRunEngine::new(12345);
        let ctx = CombatRunContext::from_full_run(&full_eng);
        let (dr_a, dl_a, dres_dag_a) = run_session_capture(&g_a, Some(ctx.clone()), 1, true, true);
        let (dr_b, dl_b, dres_dag_b) = run_session_capture(&g_b, Some(ctx), 1, true, true);
        assert!(dres_dag_a.sims_executed > 0 && dres_dag_a.sims_executed == dres_dag_b.sims_executed);
        assert_eq!(dr_a, dr_b);
        assert_eq!(dl_a, dl_b);
        assert_eq!(dres_dag_a.best_action, dres_dag_b.best_action);
        assert_eq!(dres_dag_a.root_pi, dres_dag_b.root_pi);
        assert_eq!(dres_dag_a.root_q, dres_dag_b.root_q);

        // Case B: Runic Dome -- tamper with hidden current intents, rng, draw_pile, and BronzeOrb used_stasis
        let mut dome_a = Game::new(
            draw_cards.clone(),
            vec!["JawWorm".to_string(), "BronzeOrb".to_string()],
            1.0,
            777,
            vec!["RunicDome".to_string()],
        );
        dome_a.turn = 2;
        dome_a.player.energy = 3;
        dome_a.player.hand = vec![
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();
        dome_a.player.draw_pile = draw_cards.clone().into();
        let mut rng_roll = Xoshiro256PlusPlus::seed_from_u64(31415);
        for m in &mut dome_a.monsters {
            m.turn = 1;
            m.pre_roll = None;
            m.last_move = 1;
            m.second_last_move = 255;
            m.roll_intent(dome_a.player.current_hp, &mut rng_roll);
        }

        let mut dome_b = dome_a.clone();
        dome_b.rng = Xoshiro256PlusPlus::seed_from_u64(0x1234_5678_9ABC_DEF0u64);
        dome_b.player.draw_pile.reverse();
        dome_b.monsters[0].intent = crate::monster::Intent::Buff;
        dome_b.monsters[0].intent_damage = 0;
        dome_b.monsters[0].intent_block = 6;
        dome_b.monsters[0].last_move = 2;
        dome_b.monsters[0].move_idx = 2;
        dome_b.monsters[1].intent = crate::monster::Intent::Attack;
        dome_b.monsters[1].intent_damage = 8;
        dome_b.monsters[1].used_stasis = !dome_a.monsters[1].used_stasis;

        let (drw_a, dlw_a, dres_a) = run_session_capture(&dome_a, None, 0, false, false);
        let (drw_b, dlw_b, dres_b) = run_session_capture(&dome_b, None, 0, false, false);
        assert!(dres_a.sims_executed > 0 && dres_a.sims_executed == dres_b.sims_executed);
        assert_eq!(drw_a, drw_b, "Runic Dome root wire must ignore hidden enemy intents");
        assert_eq!(dlw_a, dlw_b, "Runic Dome leaf wires must ignore hidden enemy intents");
        assert_eq!(dres_a.best_action, dres_b.best_action);
        assert_eq!(dres_a.root_pi, dres_b.root_pi);
        assert_eq!(dres_a.root_q, dres_b.root_q);

        // Case C: Frozen Eye positive control -- known draw_pile order MUST be preserved by determinize_game
        let mut frozen = g_a.clone();
        frozen.player.relics.push("FrozenEye".to_string());
        let expected_ids: Vec<_> = frozen.player.draw_pile.iter().map(|c| c.id).collect();
        let det_frozen = determinize_game(&frozen, 999);
        let got_ids: Vec<_> = det_frozen.player.draw_pile.iter().map(|c| c.id).collect();
        assert_eq!(got_ids, expected_ids, "Frozen Eye must preserve known draw_pile order");
    }

    #[test]
    fn won_terminal_relative_dv_matches_multiplicative_bellman_and_floors() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
        ];
        let run_won_terminal = |v_ref_in: f32, v_macro_in: f32, rel_eps: f32| -> f32 {
            let mut g = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 4242, vec![]);
            g.player.energy = 3;
            g.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
            g.monsters[0].current_hp = 6;
            g.monsters[0].max_hp = 40;

            let full_eng = FullRunEngine::new(12345);
            let ctx = CombatRunContext::from_full_run(&full_eng);
            let mut cfg = IsTreeConfig::default();
            cfg.n_sims = 2;
            cfg.max_root_actions = 2;
            cfg.uncertainty_gate = 0.999;
            cfg.leaf_eval_mode = 1;
            cfg.unified_vpub_terminal = true;
            cfg.vpub_rel_dv_eps = rel_eps;

            let mut sess = IsTreeSession::new_with_combat_ctx(g, Some(ctx), cfg, 999);
            let mut root_logits = vec![-20.0f32; ACTION_SPACE_SIZE];
            root_logits[0] = 2.0; // Play Strike_R -> kills JawWorm immediately without triggering uncertainty gate
            root_logits[75] = 0.0;
            sess.set_root_prior(&root_logits, 0.5).unwrap();
            let mut seen_won = false;
            while !sess.is_done() {
                let batch = sess.next_leaf_batch(8);
                if batch.is_empty() {
                    break;
                }
                let k = batch.len();
                let vals: Vec<f32> = sess
                    .pending_leaves
                    .iter()
                    .map(|leaf| match leaf.kind {
                        PendingLeafKind::RefBaseline => v_ref_in,
                        PendingLeafKind::WonTerminal => {
                            seen_won = true;
                            v_macro_in
                        }
                        PendingLeafKind::Expand => 0.5,
                    })
                    .collect();
                let logits_flat = vec![0.0f32; k * ACTION_SPACE_SIZE];
                sess.apply_leaf_eval(&logits_flat, &vals).unwrap();
            }
            assert!(seen_won, "expected Strike_R kill to trigger WonTerminal");
            let arm0 = sess.root_arms.iter().find(|a| a.rep_action == 0).unwrap();
            arm0.w_sum / (arm0.n as f32)
        };

        // eps=0.0 preserves additive difference
        let q_add = run_won_terminal(0.20, 0.25, 0.0);
        assert!((q_add - 1.05).abs() < 1e-5, "got {q_add}");

        // eps=0.20 scales by 1 / max(v_ref, eps) -> (0.25 - 0.20) / 0.20 = +0.25
        let q_rel = run_won_terminal(0.20, 0.25, 0.20);
        assert!((q_rel - 1.25).abs() < 1e-5, "got {q_rel}");

        // v_ref < eps clamps denominator at eps=0.20 -> (0.15 - 0.10) / 0.20 = +0.25
        let q_floor = run_won_terminal(0.10, 0.15, 0.20);
        assert!((q_floor - 1.25).abs() < 1e-5, "got {q_floor}");

        // +/-0.45 clamp holds for large positive or negative relative deltas
        let q_hi = run_won_terminal(0.20, 0.50, 0.20);
        assert!((q_hi - 1.45).abs() < 1e-5, "got {q_hi}");
        let q_lo = run_won_terminal(0.20, 0.00, 0.20);
        assert!((q_lo - 0.55).abs() < 1e-5, "got {q_lo}");
    }
}
