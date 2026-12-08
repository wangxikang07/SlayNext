//! Fast zero-clone factorized neural playout policy (`48 -> 32 -> 1` ReLU MLP).
//!
//! Replaces the single-step `Game::clone()` heuristic `greedy_pick` inside
//! MCTS rollouts and provides fast child priors inside internal PUCT nodes.

use rand::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use smallvec::SmallVec;
use std::cell::Cell;
use std::sync::{Arc, OnceLock, RwLock};

use crate::card::{Card, CardId, CardType};
use crate::game::{Game, ACTION_END_TURN};
use crate::monster::{Intent, Monster};
use crate::player::{PotionId, Stance};
use crate::playout_weights_default::DEFAULT_PLAYOUT_WEIGHTS;

pub const PLAYOUT_LEGACY_FEAT_DIM: usize = 48;
pub const PLAYOUT_LEGACY_HIDDEN: usize = 32;
pub const PLAYOUT_LEGACY_W_COUNT: usize =
    PLAYOUT_LEGACY_FEAT_DIM * PLAYOUT_LEGACY_HIDDEN + PLAYOUT_LEGACY_HIDDEN + PLAYOUT_LEGACY_HIDDEN + 1;

pub const PLAYOUT_FEAT_DIM: usize = 64;
pub const PLAYOUT_HIDDEN: usize = 64;
pub const PLAYOUT_W_COUNT: usize =
    PLAYOUT_FEAT_DIM * PLAYOUT_HIDDEN + PLAYOUT_HIDDEN + PLAYOUT_HIDDEN + 1;

pub const NNUE_CARD_VOCAB: usize = 376;
pub const NNUE_MON_VOCAB: usize = 68;
pub const NNUE_RELIC_BITS: usize = 32;
pub const NNUE_EMB_DIM: usize = 8;
pub const NNUE_IN_DIM: usize = NNUE_EMB_DIM * 3; // 24 (card + monster + relic synergy)
pub const NNUE_HIDDEN: usize = 16;
pub const PLAYOUT_NNUE_W_COUNT: usize =
    NNUE_CARD_VOCAB * NNUE_EMB_DIM
        + NNUE_MON_VOCAB * NNUE_EMB_DIM
        + NNUE_RELIC_BITS * NNUE_EMB_DIM
        + NNUE_HIDDEN * NNUE_IN_DIM
        + NNUE_HIDDEN
        + NNUE_HIDDEN
        + 1; // 4225

pub const LEAF_DENSE_DIM: usize = 32;
pub const LEAF_MON_VOCAB: usize = NNUE_MON_VOCAB;
pub const LEAF_RELIC_BITS: usize = NNUE_RELIC_BITS;
pub const LEAF_EMB_DIM: usize = 8;
pub const LEAF_IN_DIM: usize = LEAF_DENSE_DIM + LEAF_EMB_DIM * 2; // 48
pub const LEAF_H1: usize = 32;
pub const LEAF_H2: usize = 16;
pub const LEAF_VALUE_W_COUNT: usize =
    LEAF_MON_VOCAB * LEAF_EMB_DIM
        + LEAF_RELIC_BITS * LEAF_EMB_DIM
        + LEAF_H1 * LEAF_IN_DIM
        + LEAF_H1
        + LEAF_H2 * LEAF_H1
        + LEAF_H2
        + LEAF_H2
        + 1; // 2913

/// Key combat synergy relics/powers mapped to a zero-alloc 32-bit mask for Mini-NNUE playout.
#[cfg(test)]
const SYNERGY_RELIC_KEYS: [&str; 28] = [
    "SneckoEye", "DeadBranch", "RunicPyramid", "MummifiedHand", "VelvetChoker",
    "Shuriken", "Kunai", "OrnamentalFan", "PaperPhrog", "Torii",
    "TungstenRod", "Brimstone", "PenNib", "Akabeko", "Calipers",
    "CharonsAshes", "MedicalKit", "BlueCandle", "IceCream", "Sozu",
    "Pocketwatch", "IncenseBurner", "SelfFormingClay", "RunicCube",
    "ChemicalX", "Necronomicon", "Sundial", "Nunchaku",
];

/// Compile-time `known_relic_bit` indices aligned 1-to-1 with `SYNERGY_RELIC_KEYS`.
const SYNERGY_RELIC_BITS: [u32; 28] = [
    66,  // SneckoEye
    20,  // DeadBranch
    80,  // RunicPyramid
    41,  // MummifiedHand
    77,  // VelvetChoker
    64,  // Shuriken
    34,  // Kunai
    47,  // OrnamentalFan
    49,  // PaperPhrog
    73,  // Torii
    75,  // TungstenRod
    9,   // Brimstone
    52,  // PenNib
    1,   // Akabeko
    12,  // Calipers
    16,  // CharonsAshes
    38,  // MedicalKit
    8,   // BlueCandle
    30,  // IceCream
    67,  // Sozu
    54,  // Pocketwatch
    31,  // IncenseBurner
    62,  // SelfFormingClay
    60,  // RunicCube
    100, // ChemicalX
    42,  // Necronomicon
    70,  // Sundial
    43,  // Nunchaku
];

#[inline]
pub fn extract_relic_synergy_mask(game: &Game) -> u32 {
    let r_bits = game.player.relics.1;
    let mut mask = 0u32;
    for (bit, &r_bit) in SYNERGY_RELIC_BITS.iter().enumerate() {
        if ((r_bits >> r_bit) & 1) != 0 {
            mask |= 1u32 << bit;
        }
    }
    if game.player.corruption { mask |= 1u32 << 28; }
    if game.player.barricade { mask |= 1u32 << 29; }
    if game.player.feel_no_pain > 0 { mask |= 1u32 << 30; }
    if game.player.dark_embrace > 0 { mask |= 1u32 << 31; }
    mask
}

#[inline]
pub fn extract_primary_monster_id(game: &Game) -> u16 {
    let mut best_hp = -1i32;
    let mut best_id = 0u16;
    for m in &game.monsters {
        if m.alive && m.max_hp > best_hp {
            best_hp = m.max_hp;
            best_id = (m.get_monster_id() as usize).min(NNUE_MON_VOCAB - 1) as u16;
        }
    }
    best_id
}

#[inline]
pub fn extract_action_card_id(game: &Game, action: usize) -> u16 {
    if action == ACTION_END_TURN {
        return (NNUE_CARD_VOCAB - 1) as u16;
    }
    if action >= 50 {
        return (NNUE_CARD_VOCAB - 2) as u16;
    }
    let hand_idx = if action < 40 { action / 4 } else { action - 40 };
    if let Some(c) = game.player.hand.get(hand_idx) {
        (c.id as usize).min(NNUE_CARD_VOCAB - 3) as u16
    } else {
        (NNUE_CARD_VOCAB - 1) as u16
    }
}

#[derive(Clone)]
pub struct PlayoutNnue {
    pub card_emb: [[f32; NNUE_EMB_DIM]; NNUE_CARD_VOCAB],
    pub mon_emb: [[f32; NNUE_EMB_DIM]; NNUE_MON_VOCAB],
    pub relic_proj: [[f32; NNUE_EMB_DIM]; NNUE_RELIC_BITS],
    pub fc1_w: [[f32; NNUE_IN_DIM]; NNUE_HIDDEN],
    pub fc1_b: [f32; NNUE_HIDDEN],
    pub fc2_w: [f32; NNUE_HIDDEN],
    pub fc2_b: f32,
}

impl PlayoutNnue {
    pub fn from_flat(weights: &[f32]) -> Option<Self> {
        if weights.len() != PLAYOUT_NNUE_W_COUNT || weights.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let mut off = 0usize;
        let mut card_emb = [[0.0f32; NNUE_EMB_DIM]; NNUE_CARD_VOCAB];
        for row in card_emb.iter_mut() {
            row.copy_from_slice(&weights[off..off + NNUE_EMB_DIM]);
            off += NNUE_EMB_DIM;
        }
        let mut mon_emb = [[0.0f32; NNUE_EMB_DIM]; NNUE_MON_VOCAB];
        for row in mon_emb.iter_mut() {
            row.copy_from_slice(&weights[off..off + NNUE_EMB_DIM]);
            off += NNUE_EMB_DIM;
        }
        let mut relic_proj = [[0.0f32; NNUE_EMB_DIM]; NNUE_RELIC_BITS];
        for row in relic_proj.iter_mut() {
            row.copy_from_slice(&weights[off..off + NNUE_EMB_DIM]);
            off += NNUE_EMB_DIM;
        }
        let mut fc1_w = [[0.0f32; NNUE_IN_DIM]; NNUE_HIDDEN];
        for row in fc1_w.iter_mut() {
            row.copy_from_slice(&weights[off..off + NNUE_IN_DIM]);
            off += NNUE_IN_DIM;
        }
        let mut fc1_b = [0.0f32; NNUE_HIDDEN];
        fc1_b.copy_from_slice(&weights[off..off + NNUE_HIDDEN]);
        off += NNUE_HIDDEN;
        let mut fc2_w = [0.0f32; NNUE_HIDDEN];
        fc2_w.copy_from_slice(&weights[off..off + NNUE_HIDDEN]);
        off += NNUE_HIDDEN;
        let fc2_b = weights[off];
        Some(Self { card_emb, mon_emb, relic_proj, fc1_w, fc1_b, fc2_w, fc2_b })
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(PLAYOUT_NNUE_W_COUNT);
        for r in &self.card_emb { out.extend_from_slice(r); }
        for r in &self.mon_emb { out.extend_from_slice(r); }
        for r in &self.relic_proj { out.extend_from_slice(r); }
        for r in &self.fc1_w { out.extend_from_slice(r); }
        out.extend_from_slice(&self.fc1_b);
        out.extend_from_slice(&self.fc2_w);
        out.push(self.fc2_b);
        out
    }

    #[inline]
    pub fn precompute_relic_emb(&self, relic_mask: u32) -> [f32; NNUE_EMB_DIM] {
        let mut re = [0.0f32; NNUE_EMB_DIM];
        let mut m = relic_mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            let proj = &self.relic_proj[bit];
            for j in 0..NNUE_EMB_DIM {
                re[j] += proj[j];
            }
            m &= m - 1;
        }
        re
    }

    #[inline]
    pub fn score_with_relic_emb(&self, card_id: u16, mon_id: u16, re: &[f32; NNUE_EMB_DIM]) -> f32 {
        let ce = &self.card_emb[(card_id as usize).min(NNUE_CARD_VOCAB - 1)];
        let me = &self.mon_emb[(mon_id as usize).min(NNUE_MON_VOCAB - 1)];
        let mut inp = [0.0f32; NNUE_IN_DIM];
        inp[0..8].copy_from_slice(ce);
        inp[8..16].copy_from_slice(me);
        inp[16..24].copy_from_slice(re);

        let mut out = self.fc2_b;
        for h in 0..NNUE_HIDDEN {
            let mut z = self.fc1_b[h];
            let row = &self.fc1_w[h];
            for j in 0..NNUE_IN_DIM {
                z += row[j] * inp[j];
            }
            if z > 0.0 {
                out += self.fc2_w[h] * z;
            }
        }
        out
    }

    #[inline]
    pub fn score(&self, card_id: u16, mon_id: u16, relic_mask: u32) -> f32 {
        let re = self.precompute_relic_emb(relic_mask);
        self.score_with_relic_emb(card_id, mon_id, &re)
    }
}

/// Extract 32 strictly observable, Runic-Dome-safe Markovian state features for `LeafValueNnue`.
pub fn extract_leaf_value_dense(game: &Game) -> [f32; LEAF_DENSE_DIM] {
    let mut f = [0.0f32; LEAF_DENSE_DIM];
    let cur_hp = game.player.current_hp.max(0) as f32;
    let max_hp = game.player.max_hp.max(1) as f32;
    let obs_threat = crate::mcts::compute_observable_incoming_threat(game);
    let unblocked = (obs_threat - game.player.block).max(0) as f32;

    f[0] = (cur_hp / max_hp).clamp(0.0, 1.0);
    f[1] = (cur_hp / 100.0).clamp(0.0, 2.0);
    f[2] = (game.player.block.max(0) as f32 / 50.0).clamp(0.0, 3.0);
    f[3] = (game.player.energy.max(0) as f32 / 5.0).clamp(0.0, 2.0);
    f[4] = (game.player.max_energy.max(1) as f32 / 5.0).clamp(0.0, 2.0);
    f[5] = (game.turn.max(0) as f32 / 12.0).clamp(0.0, 2.0);
    f[6] = game.floors_to_boss.clamp(0.0, 1.0);
    f[7] = if game.is_hard_or_boss { 1.0 } else { 0.0 };
    f[8] = if game.floors_to_boss == 0.0 && game.is_hard_or_boss { 1.0 } else { 0.0 };
    f[9] = (obs_threat.max(0) as f32 / max_hp).clamp(0.0, 3.0);
    f[10] = (unblocked / cur_hp.max(1.0)).clamp(0.0, 3.0);
    f[11] = (game.player.strength as f32 / 10.0).clamp(-2.0, 3.0);
    f[12] = (game.player.dexterity as f32 / 10.0).clamp(-2.0, 3.0);
    f[13] = (game.player.demon_form as f32 / 5.0).clamp(0.0, 2.0);
    f[14] = (game.player.feel_no_pain as f32 / 10.0).clamp(0.0, 2.0);
    f[15] = (game.player.dark_embrace as f32 / 3.0).clamp(0.0, 2.0);
    f[16] = (game.player.juggernaut as f32 / 10.0).clamp(0.0, 2.0);
    f[17] = (game.player.metallicize as f32 / 10.0).clamp(0.0, 2.0);
    f[18] = (game.player.vulnerable as f32 / 5.0).clamp(0.0, 2.0);
    f[19] = (game.player.weak as f32 / 5.0).clamp(0.0, 2.0);
    f[20] = (game.player.frail as f32 / 5.0).clamp(0.0, 2.0);
    f[21] = (game.player.hand.len() as f32 / 10.0).clamp(0.0, 1.0);
    f[22] = (game.player.draw_pile.len() as f32 / 30.0).clamp(0.0, 2.0);
    f[23] = (game.player.discard_pile.len() as f32 / 30.0).clamp(0.0, 2.0);
    f[24] = (game.player.exhaust_pile.len() as f32 / 20.0).clamp(0.0, 2.0);
    f[25] = (game.player.potions.iter().filter(|p| p.is_some()).count() as f32 / 5.0).clamp(0.0, 1.0);

    let mut living_count = 0i32;
    let mut total_mon_cur = 0i32;
    let mut total_mon_max = 0i32;
    let mut total_mon_blk = 0i32;
    let mut max_mon_str = 0i32;
    let mut max_mon_vuln = 0i32;
    for m in &game.monsters {
        if m.alive {
            living_count += 1;
            total_mon_cur += m.current_hp.max(0);
            total_mon_max += m.max_hp.max(1);
            total_mon_blk += m.block.max(0);
            if living_count == 1 || m.strength > max_mon_str {
                max_mon_str = m.strength;
            }
            if m.vulnerable > max_mon_vuln {
                max_mon_vuln = m.vulnerable;
            }
        }
    }
    f[26] = (living_count as f32 / 5.0).clamp(0.0, 1.0);
    f[27] = (total_mon_cur as f32 / total_mon_max.max(1) as f32).clamp(0.0, 1.5);
    f[28] = (total_mon_cur as f32 / 200.0).clamp(0.0, 3.0);
    f[29] = (total_mon_blk as f32 / 50.0).clamp(0.0, 2.0);
    f[30] = (max_mon_str as f32 / 10.0).clamp(-2.0, 3.0);
    f[31] = (max_mon_vuln as f32 / 5.0).clamp(0.0, 2.0);
    f
}

/// Pure-Rust ~2.9k-param combat leaf value network: (32 dense + 8 mon + 8 relic = 48) -> 32 -> 16 -> 1.
#[derive(Clone)]
pub struct LeafValueNnue {
    pub mon_emb: [[f32; LEAF_EMB_DIM]; LEAF_MON_VOCAB],
    pub relic_proj: [[f32; LEAF_EMB_DIM]; LEAF_RELIC_BITS],
    pub fc1_w: [[f32; LEAF_IN_DIM]; LEAF_H1],
    pub fc1_b: [f32; LEAF_H1],
    pub fc2_w: [[f32; LEAF_H1]; LEAF_H2],
    pub fc2_b: [f32; LEAF_H2],
    pub fc3_w: [f32; LEAF_H2],
    pub fc3_b: f32,
}

impl LeafValueNnue {
    pub fn from_flat(weights: &[f32]) -> Option<Self> {
        if weights.len() != LEAF_VALUE_W_COUNT || weights.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let mut off = 0usize;
        let mut mon_emb = [[0.0f32; LEAF_EMB_DIM]; LEAF_MON_VOCAB];
        for row in mon_emb.iter_mut() {
            row.copy_from_slice(&weights[off..off + LEAF_EMB_DIM]);
            off += LEAF_EMB_DIM;
        }
        let mut relic_proj = [[0.0f32; LEAF_EMB_DIM]; LEAF_RELIC_BITS];
        for row in relic_proj.iter_mut() {
            row.copy_from_slice(&weights[off..off + LEAF_EMB_DIM]);
            off += LEAF_EMB_DIM;
        }
        let mut fc1_w = [[0.0f32; LEAF_IN_DIM]; LEAF_H1];
        for row in fc1_w.iter_mut() {
            row.copy_from_slice(&weights[off..off + LEAF_IN_DIM]);
            off += LEAF_IN_DIM;
        }
        let mut fc1_b = [0.0f32; LEAF_H1];
        fc1_b.copy_from_slice(&weights[off..off + LEAF_H1]);
        off += LEAF_H1;
        let mut fc2_w = [[0.0f32; LEAF_H1]; LEAF_H2];
        for row in fc2_w.iter_mut() {
            row.copy_from_slice(&weights[off..off + LEAF_H1]);
            off += LEAF_H1;
        }
        let mut fc2_b = [0.0f32; LEAF_H2];
        fc2_b.copy_from_slice(&weights[off..off + LEAF_H2]);
        off += LEAF_H2;
        let mut fc3_w = [0.0f32; LEAF_H2];
        fc3_w.copy_from_slice(&weights[off..off + LEAF_H2]);
        off += LEAF_H2;
        let fc3_b = weights[off];
        Some(Self { mon_emb, relic_proj, fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b })
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(LEAF_VALUE_W_COUNT);
        for r in &self.mon_emb { out.extend_from_slice(r); }
        for r in &self.relic_proj { out.extend_from_slice(r); }
        for r in &self.fc1_w { out.extend_from_slice(r); }
        out.extend_from_slice(&self.fc1_b);
        for r in &self.fc2_w { out.extend_from_slice(r); }
        out.extend_from_slice(&self.fc2_b);
        out.extend_from_slice(&self.fc3_w);
        out.push(self.fc3_b);
        out
    }

    #[inline]
    pub fn evaluate_parts(&self, dense: &[f32; LEAF_DENSE_DIM], mon_id: u16, relic_mask: u32) -> f32 {
        let mut x = [0.0f32; LEAF_IN_DIM];
        x[..LEAF_DENSE_DIM].copy_from_slice(dense);
        let me = &self.mon_emb[(mon_id as usize).min(LEAF_MON_VOCAB - 1)];
        x[LEAF_DENSE_DIM..LEAF_DENSE_DIM + LEAF_EMB_DIM].copy_from_slice(me);
        let mut m = relic_mask;
        while m != 0 {
            let bit = m.trailing_zeros() as usize;
            let proj = &self.relic_proj[bit];
            for j in 0..LEAF_EMB_DIM {
                x[LEAF_DENSE_DIM + LEAF_EMB_DIM + j] += proj[j];
            }
            m &= m - 1;
        }
        let mut h1 = [0.0f32; LEAF_H1];
        for i in 0..LEAF_H1 {
            let mut s = self.fc1_b[i];
            let row = &self.fc1_w[i];
            for j in 0..LEAF_IN_DIM {
                s += row[j] * x[j];
            }
            h1[i] = if s > 0.0 { s } else { 0.0 };
        }
        let mut z = self.fc3_b;
        for i in 0..LEAF_H2 {
            let mut s = self.fc2_b[i];
            let row = &self.fc2_w[i];
            for j in 0..LEAF_H1 {
                s += row[j] * h1[j];
            }
            if s > 0.0 {
                z += self.fc3_w[i] * s;
            }
        }
        0.25 + 1.25 * z.tanh()
    }

    #[inline]
    pub fn evaluate(&self, game: &Game) -> f32 {
        let dense = extract_leaf_value_dense(game);
        let mon_id = extract_primary_monster_id(game);
        let relic_mask = extract_relic_synergy_mask(game);
        self.evaluate_parts(&dense, mon_id, relic_mask)
    }
}

#[derive(Clone)]
pub struct PlayoutMlp {
    pub w1: [[f32; PLAYOUT_FEAT_DIM]; PLAYOUT_HIDDEN],
    pub b1: [f32; PLAYOUT_HIDDEN],
    pub w2: [f32; PLAYOUT_HIDDEN],
    pub b2: f32,
    pub nnue: Option<PlayoutNnue>,
    pub leaf_value: Option<LeafValueNnue>,
}

impl PlayoutMlp {
    pub fn to_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(PLAYOUT_W_COUNT);
        for h in 0..PLAYOUT_HIDDEN {
            out.extend_from_slice(&self.w1[h]);
        }
        out.extend_from_slice(&self.b1);
        out.extend_from_slice(&self.w2);
        out.push(self.b2);
        out
    }

    pub fn from_flat(weights: &[f32]) -> Option<Self> {
        Self::from_flat_all(weights, None, None)
    }

    pub fn from_flat_ex(weights: &[f32], nnue_weights: Option<&[f32]>) -> Option<Self> {
        Self::from_flat_all(weights, nnue_weights, None)
    }

    pub fn from_flat_all(
        weights: &[f32],
        nnue_weights: Option<&[f32]>,
        leaf_value_weights: Option<&[f32]>,
    ) -> Option<Self> {
        if weights.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let nnue = match nnue_weights {
            Some(nw) => Some(PlayoutNnue::from_flat(nw)?),
            None => None,
        };
        let leaf_value = match leaf_value_weights {
            Some(lw) => Some(LeafValueNnue::from_flat(lw)?),
            None => None,
        };
        if weights.len() == PLAYOUT_W_COUNT {
            let mut w1 = [[0.0f32; PLAYOUT_FEAT_DIM]; PLAYOUT_HIDDEN];
            for h in 0..PLAYOUT_HIDDEN {
                let row = &weights[h * PLAYOUT_FEAT_DIM..(h + 1) * PLAYOUT_FEAT_DIM];
                w1[h].copy_from_slice(row);
            }
            let b1_off = PLAYOUT_HIDDEN * PLAYOUT_FEAT_DIM;
            let mut b1 = [0.0f32; PLAYOUT_HIDDEN];
            b1.copy_from_slice(&weights[b1_off..b1_off + PLAYOUT_HIDDEN]);

            let w2_off = b1_off + PLAYOUT_HIDDEN;
            let mut w2 = [0.0f32; PLAYOUT_HIDDEN];
            w2.copy_from_slice(&weights[w2_off..w2_off + PLAYOUT_HIDDEN]);

            let b2 = weights[w2_off + PLAYOUT_HIDDEN];
            return Some(Self { w1, b1, w2, b2, nnue, leaf_value });
        }
        if weights.len() == PLAYOUT_LEGACY_W_COUNT {
            // Exact zero-disruption lift from 48->32->1 (1601) into 64->64->1 (4225).
            let mut w1 = [[0.0f32; PLAYOUT_FEAT_DIM]; PLAYOUT_HIDDEN];
            for h in 0..PLAYOUT_LEGACY_HIDDEN {
                let row = &weights[h * PLAYOUT_LEGACY_FEAT_DIM..(h + 1) * PLAYOUT_LEGACY_FEAT_DIM];
                w1[h][..PLAYOUT_LEGACY_FEAT_DIM].copy_from_slice(row);
            }
            let b1_off = PLAYOUT_LEGACY_HIDDEN * PLAYOUT_LEGACY_FEAT_DIM;
            let mut b1 = [0.0f32; PLAYOUT_HIDDEN];
            b1[..PLAYOUT_LEGACY_HIDDEN].copy_from_slice(&weights[b1_off..b1_off + PLAYOUT_LEGACY_HIDDEN]);

            let w2_off = b1_off + PLAYOUT_LEGACY_HIDDEN;
            let mut w2 = [0.0f32; PLAYOUT_HIDDEN];
            w2[..PLAYOUT_LEGACY_HIDDEN].copy_from_slice(&weights[w2_off..w2_off + PLAYOUT_LEGACY_HIDDEN]);

            let b2 = weights[w2_off + PLAYOUT_LEGACY_HIDDEN];
            return Some(Self { w1, b1, w2, b2, nnue, leaf_value });
        }
        None
    }

    #[inline]
    pub fn score(&self, feats: &[f32; PLAYOUT_FEAT_DIM]) -> f32 {
        let mut out = self.b2;
        for h in 0..PLAYOUT_HIDDEN {
            let mut z = self.b1[h];
            let row = &self.w1[h];
            for j in 0..PLAYOUT_FEAT_DIM {
                z += row[j] * feats[j];
            }
            if z > 0.0 {
                out += self.w2[h] * z;
            }
        }
        out
    }

    #[inline]
    pub fn score_ex(&self, feats: &[f32; PLAYOUT_FEAT_DIM], card_id: u16, mon_id: u16, relic_mask: u32) -> f32 {
        let base = self.score(feats);
        match self.nnue {
            Some(ref n) => base + n.score(card_id, mon_id, relic_mask),
            None => base,
        }
    }

    #[inline]
    pub fn score_ex_with_relic_emb(
        &self,
        feats: &[f32; PLAYOUT_FEAT_DIM],
        card_id: u16,
        mon_id: u16,
        re: &[f32; NNUE_EMB_DIM],
    ) -> f32 {
        let base = self.score(feats);
        match self.nnue {
            Some(ref n) => base + n.score_with_relic_emb(card_id, mon_id, re),
            None => base,
        }
    }
}

static ACTIVE_MLP: OnceLock<RwLock<Arc<PlayoutMlp>>> = OnceLock::new();

fn active_mlp_lock() -> &'static RwLock<Arc<PlayoutMlp>> {
    ACTIVE_MLP.get_or_init(|| {
        if let Ok(path) = std::env::var("STS_PLAYOUT_MLP") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                if let Ok(text) = std::fs::read_to_string(trimmed) {
                    if let Some((dense, nnue, leaf)) = parse_playout_payload_ex(&text) {
                        if let Some(mlp) = PlayoutMlp::from_flat_all(&dense, nnue.as_deref(), leaf.as_deref()) {
                            return RwLock::new(Arc::new(mlp));
                        }
                    }
                }
            }
        }
        let default_mlp =
            PlayoutMlp::from_flat(&DEFAULT_PLAYOUT_WEIGHTS).expect("valid default playout weights");
        RwLock::new(Arc::new(default_mlp))
    })
}

pub fn active_mlp() -> Arc<PlayoutMlp> {
    active_mlp_lock()
        .read()
        .map(|g| Arc::clone(&g))
        .unwrap_or_else(|e| Arc::clone(&e.into_inner()))
}

/// Hot-swap the active playout MLP weights used by MCTS rollouts and internal priors.
pub fn set_active_mlp_weights(weights: &[f32]) -> Result<(), String> {
    set_active_mlp_weights_ex(weights, None)
}

/// Hot-swap dense playout MLP + optional Mini-NNUE residual while preserving active LeafValueNnue.
pub fn set_active_mlp_weights_ex(weights: &[f32], nnue_weights: Option<&[f32]>) -> Result<(), String> {
    let mut mlp = PlayoutMlp::from_flat_ex(weights, nnue_weights)
        .ok_or_else(|| format!("expected {} finite playout weights, got {}", PLAYOUT_W_COUNT, weights.len()))?;
    let mut guard = active_mlp_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    mlp.leaf_value = guard.leaf_value.clone();
    *guard = Arc::new(mlp);
    Ok(())
}

/// Hot-swap dense playout MLP, optional Mini-NNUE residual, and optional LeafValueNnue (`None` resets).
pub fn set_active_mlp_weights_all(
    weights: &[f32],
    nnue_weights: Option<&[f32]>,
    leaf_value_weights: Option<&[f32]>,
) -> Result<(), String> {
    let mlp = PlayoutMlp::from_flat_all(weights, nnue_weights, leaf_value_weights)
        .ok_or_else(|| format!("expected {} finite playout/nnue/leaf weights", PLAYOUT_W_COUNT))?;
    let mut guard = active_mlp_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Arc::new(mlp);
    Ok(())
}

/// Hot-swap only the active `LeafValueNnue` weights (`None` clears it).
pub fn set_active_leaf_value_weights(leaf_weights: Option<&[f32]>) -> Result<(), String> {
    let leaf = match leaf_weights {
        Some(w) => Some(
            LeafValueNnue::from_flat(w)
                .ok_or_else(|| format!("expected {} finite leaf_value weights, got {}", LEAF_VALUE_W_COUNT, w.len()))?,
        ),
        None => None,
    };
    let mut guard = active_mlp_lock()
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let mut cloned = (**guard).clone();
    cloned.leaf_value = leaf;
    *guard = Arc::new(cloned);
    Ok(())
}

/// Serialize the currently active playout MLP dense weights into a flat vector.
pub fn get_active_mlp_weights() -> Vec<f32> {
    active_mlp().to_flat()
}

/// Serialize the currently active Mini-NNUE sparse residual weights, if loaded.
pub fn get_active_nnue_weights() -> Option<Vec<f32>> {
    active_mlp().nnue.as_ref().map(|n| n.to_flat())
}

/// Serialize the currently active LeafValueNnue weights, if loaded.
pub fn get_active_leaf_value_weights() -> Option<Vec<f32>> {
    active_mlp().leaf_value.as_ref().map(|n| n.to_flat())
}

pub fn parse_playout_payload(text: &str) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
    let (dense, nnue, _leaf) = parse_playout_payload_ex(text)?;
    Some((dense, nnue))
}

pub fn parse_playout_payload_ex(text: &str) -> Option<(Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>)> {
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        let val = serde_json::from_str::<serde_json::Value>(trimmed).ok()?;
        let arr = val.get("weights").and_then(|w| w.as_array())?;
        let dense: Vec<f32> = arr
            .iter()
            .map(|x| x.as_f64().map(|f| f as f32).filter(|f| f.is_finite()))
            .collect::<Option<Vec<f32>>>()?;
        if dense.len() != PLAYOUT_W_COUNT && dense.len() != PLAYOUT_LEGACY_W_COUNT {
            return None;
        }
        let nnue = match val.get("nnue_weights") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                let arr2 = v.as_array()?;
                let vec2: Vec<f32> = arr2
                    .iter()
                    .map(|x| x.as_f64().map(|f| f as f32).filter(|f| f.is_finite()))
                    .collect::<Option<Vec<f32>>>()?;
                if vec2.len() != PLAYOUT_NNUE_W_COUNT {
                    return None;
                }
                Some(vec2)
            }
        };
        let leaf = match val.get("leaf_value_weights") {
            None | Some(serde_json::Value::Null) => None,
            Some(v) => {
                let arr3 = v.as_array()?;
                let vec3: Vec<f32> = arr3
                    .iter()
                    .map(|x| x.as_f64().map(|f| f as f32).filter(|f| f.is_finite()))
                    .collect::<Option<Vec<f32>>>()?;
                if vec3.len() != LEAF_VALUE_W_COUNT {
                    return None;
                }
                Some(vec3)
            }
        };
        return Some((dense, nnue, leaf));
    }
    parse_weights_str(trimmed).map(|d| (d, None, None))
}

pub fn parse_weights_str(text: &str) -> Option<Vec<f32>> {
    let trimmed = text.trim();
    if trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(arr) = val.get("weights").and_then(|w| w.as_array()) {
                let vals: Option<Vec<f32>> = arr.iter().map(|x| x.as_f64().map(|f| f as f32)).collect();
                return vals.filter(|v| v.len() == PLAYOUT_W_COUNT || v.len() == PLAYOUT_LEGACY_W_COUNT);
            }
        }
    }
    if trimmed.starts_with('[') && trimmed.ends_with(']') {
        let inner = &trimmed[1..trimmed.len() - 1];
        let vals: Option<Vec<f32>> = inner
            .split(',')
            .map(|s| s.trim().parse::<f32>().ok())
            .collect();
        return vals.filter(|v| v.len() == PLAYOUT_W_COUNT || v.len() == PLAYOUT_LEGACY_W_COUNT);
    }
    let vals: Option<Vec<f32>> = trimmed
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().ok())
        .collect();
    vals.filter(|v| v.len() == PLAYOUT_W_COUNT || v.len() == PLAYOUT_LEGACY_W_COUNT)
}

pub struct PlayoutStateCtx {
    pub intents_hidden: bool,
    pub unblocked_threat: i32,
    pub total_incoming_hits: i32,
    pub cur_hp: i32,
    pub max_hp: i32,
    pub hp_ratio: f32,
    pub energy: i32,
    pub living_count: usize,
    pub living_indices: SmallVec<[usize; 5]>,
    pub total_mon_hp: i32,
    pub is_true_boss: bool,
    pub is_hard_or_boss: bool,
    pub has_retain_block: bool,
    pub can_draw: bool,
    pub turn_norm: f32,
    pub has_time_warp: bool,
    pub has_playable_non_potion: bool,
    pub junk_hand_count: usize,
    status_in_deck_cache: Cell<Option<bool>>,
    pub has_status_in_hand: bool,
    pub has_exhaust_payoff: bool,
    pub has_body_slam_in_hand: bool,
    pub has_curiosity: bool,
    pub is_high_hp_boss_or_elite: bool,
    pub player_total_scaling: i32,
    pub draw_pile_len: usize,
    pub primary_mon_id: u16,
    pub relic_synergy_mask: u32,
}

impl PlayoutStateCtx {
    pub fn from_game(game: &Game, valid: &[usize]) -> Self {
        let intents_hidden = game.hides_enemy_intents();
        let incoming = crate::mcts::compute_observable_incoming_threat(game);
        let unblocked_threat = (incoming - game.player.block).max(0);
        let mut living_indices: SmallVec<[usize; 5]> = SmallVec::new();
        let mut total_mon_hp = 0i32;
        let mut max_mon_max_hp = 0i32;
        let mut total_incoming_hits = 0i32;
        let mut has_time_warp = false;
        let mut has_curiosity = false;
        for (i, m) in game.monsters.iter().enumerate() {
            if m.alive {
                living_indices.push(i);
                total_mon_hp += m.current_hp + m.block;
                if m.max_hp > max_mon_max_hp {
                    max_mon_max_hp = m.max_hp;
                }
                if m.time_warp {
                    has_time_warp = true;
                }
                if m.curiosity {
                    has_curiosity = true;
                }
                if intents_hidden {
                    if !m.half_dead && !m.intent_locked_midturn {
                        total_incoming_hits += if m.is_boss { 2 } else { 1 };
                    }
                } else if is_attacking_intent(m.intent) {
                    total_incoming_hits += m.intent_hits.max(1);
                }
            }
        }
        let max_hp = game.player.max_hp.max(1);
        let cur_hp = game.player.current_hp.max(0);
        let hp_ratio = (cur_hp as f32 / max_hp as f32).clamp(0.0, 1.0);
        let is_true_boss = game.floors_to_boss == 0.0 && game.is_hard_or_boss;
        let is_hard_or_boss = game.is_hard_or_boss || game.monsters.iter().any(|m| m.is_boss || m.is_elite);
        let is_high_hp_boss_or_elite = is_true_boss || max_mon_max_hp >= 180;
        let has_retain_block = game.player.barricade
            || game.player.has_relic("Calipers")
            || game.player.has_relic("calipers");
        let can_draw = !game.player.no_draw_this_turn
            && game.player.hand.len() < 10
            && (!game.player.draw_pile.is_empty() || !game.player.discard_pile.is_empty());
        let has_playable_non_potion = valid.iter().any(|&a| a < 50);
        let player_total_scaling = game.player.strength.max(0)
            + game.player.dexterity.max(0)
            + game.player.demon_form * 2
            + game.player.feel_no_pain
            + game.player.juggernaut
            + if game.player.barricade { 4 } else { 0 }
            + if game.player.corruption { 3 } else { 0 };
        let draw_pile_len = game.player.draw_pile.len();

        let mut junk_hand_count = 0usize;
        let mut has_status_in_hand = false;
        for c in game.player.hand.iter() {
            let t = c.id.card_type();
            if t == CardType::Status {
                has_status_in_hand = true;
                junk_hand_count += 1;
            } else if t == CardType::Curse {
                junk_hand_count += 1;
            } else if matches!(c.id, CardId::Strike_R | CardId::Defend_R) {
                junk_hand_count += 1;
            }
        }
        let status_in_deck_cache = Cell::new(if has_status_in_hand { Some(true) } else { None });
        let has_exhaust_payoff = game.player.feel_no_pain > 0
            || game.player.dark_embrace > 0
            || game.player.has_relic("CharonsAshes")
            || game.player.has_relic("Charon's Ashes")
            || game.player.has_relic("DeadBranch")
            || game.player.has_relic("Dead Branch");
        let has_body_slam_in_hand = game.player.hand.iter().any(|c| c.id == CardId::BodySlam);

        Self {
            intents_hidden,
            unblocked_threat,
            total_incoming_hits,
            cur_hp,
            max_hp,
            hp_ratio,
            energy: game.player.energy,
            living_count: living_indices.len(),
            living_indices,
            total_mon_hp,
            is_true_boss,
            is_hard_or_boss,
            has_retain_block,
            can_draw,
            turn_norm: (game.turn.max(0) as f32 / 10.0).min(1.0),
            has_time_warp,
            has_playable_non_potion,
            junk_hand_count,
            status_in_deck_cache,
            has_status_in_hand,
            has_exhaust_payoff,
            has_body_slam_in_hand,
            has_curiosity,
            is_high_hp_boss_or_elite,
            player_total_scaling,
            draw_pile_len,
            primary_mon_id: extract_primary_monster_id(game),
            relic_synergy_mask: extract_relic_synergy_mask(game),
        }
    }

    #[inline]
    pub fn has_status_or_curse_in_deck(&self, game: &Game) -> bool {
        if let Some(v) = self.status_in_deck_cache.get() {
            return v;
        }
        let v = game
            .player
            .draw_pile
            .iter()
            .chain(game.player.discard_pile.iter())
            .any(|c| c.id.card_type() == CardType::Status);
        self.status_in_deck_cache.set(Some(v));
        v
    }
}

#[inline]
fn is_attacking_intent(intent: Intent) -> bool {
    matches!(
        intent,
        Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
    )
}

#[inline]
fn sim_single_attack_hit(raw_dmg: i32, str_b: i32, m: &Monster, game: &Game) -> i32 {
    if raw_dmg <= 0 {
        return 0;
    }
    let mut d = (raw_dmg + str_b).max(0) as f32;
    if game.player.weak > 0 {
        d *= 0.75f32;
    }
    if game.player.stance == Stance::Wrath {
        d *= 2.0f32;
    } else if game.player.stance == Stance::Divinity {
        d *= 3.0f32;
    }
    if m.vulnerable > 0 {
        let vuln_mult = if game.player.has_relic("PaperPhrog") || game.player.has_relic("Paper Phrog") {
            1.75f32
        } else {
            1.5f32
        };
        d *= vuln_mult;
    }
    if (game.player.has_relic("PenNib") || game.player.has_relic("Pen Nib"))
        && (game.player.pen_nib_active || game.player.pen_nib_power || game.player.pen_nib_count == 9)
    {
        d *= 2.0f32;
    }
    if m.name == "GiantHead" || m.slow > 0 {
        let slow_cnt = (game.player.cards_played_this_turn as i32).max(m.slow);
        let slow_mult = 1.0f32 + (slow_cnt.max(0) as f32 * 0.10f32);
        d *= slow_mult;
    }
    let mut out = d.floor() as i32;
    if m.intangible > 0 {
        out = out.min(1);
    }
    out.max(0)
}

#[inline]
fn estimate_multi_hit_damage(per_hit: i32, hits: i32, m: &Monster) -> (i32, bool) {
    if per_hit <= 0 || hits <= 0 || !m.alive {
        return (0, false);
    }
    let mut rem_block = m.block;
    let mut hp_loss = 0i32;
    let mut curl = m.curl_up;
    let mut flight = m.flight;
    for _ in 0..hits {
        let mut h = per_hit;
        if flight > 0 {
            h /= 2;
        }
        if rem_block >= h {
            rem_block -= h;
        } else {
            let unblocked = h - rem_block;
            rem_block = 0;
            hp_loss += unblocked;
            if curl > 0 {
                rem_block += curl;
                curl = 0;
            }
            if flight > 0 {
                flight -= 1;
            }
        }
        if hp_loss >= m.current_hp {
            return (m.current_hp, true);
        }
    }
    (hp_loss.min(m.current_hp), hp_loss >= m.current_hp)
}

#[inline]
fn estimate_card_block(base_blk: i32, game: &Game) -> i32 {
    if base_blk <= 0 || game.player.no_block > 0 {
        return 0;
    }
    let mut blk = (base_blk + game.player.dexterity).max(0);
    if game.player.frail > 0 {
        blk = (blk as f32 * 0.75) as i32;
    }
    blk.max(0)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn fill_act3_boss_features(
    game: &Game,
    ctx: &PlayoutStateCtx,
    f: &mut [f32; PLAYOUT_FEAT_DIM],
    is_end_turn: bool,
    is_potion: bool,
    is_power: bool,
    total_hp_dmg: i32,
    expected_blk: i32,
    kills: i32,
    is_aoe: bool,
    spent_energy: i32,
) {
    f[48] = if ctx.is_high_hp_boss_or_elite { 1.0 } else { 0.0 };
    f[49] = if ctx.has_curiosity && is_power { 1.0 } else { 0.0 };
    f[50] = if ctx.has_time_warp {
        (game.time_warp_count.max(0) as f32 / 12.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    f[51] = if ctx.has_time_warp && is_end_turn && game.time_warp_count >= 9 {
        ((game.time_warp_count - 8).min(4) as f32) / 4.0
    } else {
        0.0
    };
    let has_draw_gain = f[31] > 0.0;
    let has_scaling_gain = f[33] > 0.0;
    f[52] = if ctx.has_time_warp
        && !is_end_turn
        && game.time_warp_count >= 9
        && total_hp_dmg <= 6
        && expected_blk <= 4
        && !has_scaling_gain
        && kills == 0
    {
        1.0
    } else {
        0.0
    };
    f[53] = (ctx.player_total_scaling as f32 / 12.0).clamp(0.0, 2.5);
    f[54] = if ctx.has_retain_block {
        (game.player.block.max(0) as f32 / 40.0).min(2.5)
    } else {
        0.0
    };
    f[55] = (ctx.draw_pile_len as f32 / 15.0).min(2.0);
    f[56] = (ctx.unblocked_threat as f32 / ctx.cur_hp.max(1) as f32).clamp(0.0, 3.0);
    f[57] = if is_aoe && ctx.living_count >= 2 {
        ((ctx.living_count - 1).min(4) as f32 / 4.0) * (total_hp_dmg as f32 / 25.0).min(2.0)
    } else {
        0.0
    };
    f[58] = if is_potion
        && !ctx.is_true_boss
        && ctx.is_hard_or_boss
        && ctx.unblocked_threat < ctx.cur_hp / 2
        && kills == 0
    {
        1.0
    } else {
        0.0
    };
    f[59] = if expected_blk >= 12 && ctx.unblocked_threat >= 20 {
        (expected_blk.min(ctx.unblocked_threat) as f32 / 30.0).min(2.0)
    } else {
        0.0
    };
    f[60] = if ctx.is_high_hp_boss_or_elite && has_scaling_gain && ctx.unblocked_threat <= 10 && !ctx.has_curiosity {
        1.0
    } else {
        0.0
    };
    f[61] = if ctx.is_high_hp_boss_or_elite && has_draw_gain && ctx.draw_pile_len >= 3 {
        1.0
    } else {
        0.0
    };
    f[62] = if !is_end_turn && !is_potion && spent_energy > 0 {
        (total_hp_dmg as f32 / (spent_energy as f32 * 12.0)).min(2.5)
    } else {
        0.0
    };
    f[63] = if kills > 0 && ctx.is_high_hp_boss_or_elite && ctx.living_count >= 2 {
        1.0
    } else {
        0.0
    };
}

/// Extract the 64-dim action-conditioned playout feature vector for candidate `action`.
pub fn extract_action_features(
    game: &Game,
    ctx: &PlayoutStateCtx,
    action: usize,
) -> [f32; PLAYOUT_FEAT_DIM] {
    let mut f = [0.0f32; PLAYOUT_FEAT_DIM];
    f[44] = if ctx.is_hard_or_boss { 1.0 } else { 0.0 };
    f[45] = ctx.hp_ratio;
    f[46] = ctx.turn_norm;
    f[23] = (ctx.unblocked_threat as f32 / 30.0).min(3.0);

    if action == ACTION_END_TURN {
        f[0] = 1.0;
        if ctx.has_playable_non_potion && ctx.energy > 0 {
            f[41] = 1.0;
        }
        f[42] = (ctx.unblocked_threat as f32 / 30.0).min(3.0);
        if ctx.energy <= 0 {
            f[43] = 1.0;
        }
        if ctx.has_time_warp && game.time_warp_count >= 10 {
            f[30] = 0.5;
        }
        fill_act3_boss_features(game, ctx, &mut f, true, false, false, 0, 0, 0, false, 0);
        return f;
    }

    if action >= 50 && action < ACTION_END_TURN {
        let slot = (action - 50) / 5;
        let rel_t = (action - 50) % 5;
        let tgt_idx = ctx
            .living_indices
            .get(rel_t)
            .copied()
            .or_else(|| ctx.living_indices.first().copied())
            .unwrap_or(0);
        let potion = game.player.potions.get(slot).and_then(|p| *p);

        let mut total_hp_dmg = 0i32;
        let mut kills = 0i32;
        let mut expected_blk = 0i32;
        let mut is_aoe = false;
        let mut potion_useful = false;

        if let Some(pot) = potion {
            match pot {
                PotionId::FirePotion => {
                    potion_useful = true;
                    if let Some(m) = game.monsters.get(tgt_idx) {
                        let hp_after_blk = (20 - m.block).max(0);
                        total_hp_dmg = hp_after_blk.min(m.current_hp);
                        if hp_after_blk >= m.current_hp {
                            kills += 1;
                        }
                        if !ctx.intents_hidden && is_attacking_intent(m.intent) {
                            f[47] = 1.0;
                        }
                        f[19] = m.current_hp as f32 / m.max_hp.max(1) as f32;
                    }
                }
                PotionId::ExplosivePotion => {
                    potion_useful = true;
                    is_aoe = true;
                    for &mi in &ctx.living_indices {
                        let m = &game.monsters[mi];
                        let d = (10 - m.block).max(0);
                        total_hp_dmg += d.min(m.current_hp);
                        if d >= m.current_hp {
                            kills += 1;
                        }
                    }
                }
                PotionId::BlockPotion => {
                    if ctx.unblocked_threat > 0 || ctx.has_retain_block {
                        potion_useful = true;
                        expected_blk = 12;
                    }
                }
                PotionId::EssenceOfSteel => {
                    potion_useful = true;
                    expected_blk = 4;
                    f[33] = 0.65;
                }
                PotionId::FearPotion => {
                    if let Some(m) = game.monsters.get(tgt_idx) {
                        if m.vulnerable == 0 && m.artifact == 0 {
                            potion_useful = true;
                            f[16] = 1.0;
                        }
                        f[19] = m.current_hp as f32 / m.max_hp.max(1) as f32;
                    }
                }
                PotionId::WeakPotion => {
                    if let Some(m) = game.monsters.get(tgt_idx) {
                        if m.weak == 0 && m.artifact == 0 && (ctx.intents_hidden || is_attacking_intent(m.intent)) {
                            potion_useful = true;
                            f[17] = 1.0;
                        }
                    }
                }
                PotionId::StrengthPotion | PotionId::DexterityPotion => {
                    potion_useful = true;
                    f[33] = 0.8;
                }
                PotionId::FlexPotion => {
                    if game.player.hand.iter().any(|c| c.id.card_type() == CardType::Attack) {
                        potion_useful = true;
                        f[33] = 0.45;
                    }
                }
                PotionId::SwiftPotion | PotionId::SneckoOil => {
                    if game.player.hand.len() < 8 {
                        potion_useful = true;
                        f[31] = 0.7;
                    }
                }
                PotionId::BlessingOfTheForge => {
                    if game.player.hand.iter().any(|c| c.can_upgrade()) {
                        potion_useful = true;
                        f[33] = 0.7;
                    }
                }
                PotionId::LiquidMemories => {
                    if !game.player.discard_pile.is_empty() && game.player.hand.len() < 10 {
                        potion_useful = true;
                        f[31] = 0.65;
                    }
                }
                PotionId::SpeedPotion => {
                    // Temporary +5 Dexterity for THIS turn only: never treat as multi-turn scaling.
                    if ctx.unblocked_threat > 0 || ctx.has_retain_block {
                        let block_cards = game.player.hand.iter().any(|c| {
                            matches!(
                                c.id,
                                CardId::Defend_R
                                    | CardId::ShrugItOff
                                    | CardId::IronWave
                                    | CardId::TrueGrit
                                    | CardId::FlameBarrier
                                    | CardId::GhostlyArmor
                                    | CardId::PowerThrough
                                    | CardId::Impervious
                                    | CardId::Sentinel
                                    | CardId::Armaments
                                    | CardId::SecondWind
                            )
                        });
                        if block_cards {
                            potion_useful = true;
                            expected_blk = 5;
                        }
                    }
                }
                PotionId::EnergyPotion => {
                    if game.player.hand.iter().any(|c| {
                        matches!(c.id.card_type(), CardType::Attack | CardType::Skill | CardType::Power)
                    }) {
                        potion_useful = true;
                        f[32] = 1.0;
                    }
                }
                PotionId::BloodPotion => {
                    if ctx.cur_hp < ctx.max_hp {
                        potion_useful = true;
                        f[35] = (1.0 - ctx.hp_ratio) * 1.5;
                    }
                }
                PotionId::CultistPotion => {
                    potion_useful = true;
                    f[33] = 1.2;
                }
                PotionId::HeartOfIron => {
                    potion_useful = true;
                    f[33] = 0.85;
                }
                PotionId::RegenPotion => {
                    if ctx.cur_hp < ctx.max_hp {
                        potion_useful = true;
                        f[35] = (1.0 - ctx.hp_ratio) * 1.4;
                    }
                }
                PotionId::ElixirPotion => {
                    if ctx.junk_hand_count > 0 {
                        potion_useful = true;
                        f[37] = 1.0;
                    }
                }
                PotionId::DuplicationPotion | PotionId::DistilledChaos => {
                    potion_useful = true;
                    f[33] = 0.8;
                }
                PotionId::AncientPotion | PotionId::LiquidBronze => {
                    potion_useful = true;
                    f[33] = 0.6;
                }
                PotionId::AttackPotion | PotionId::SkillPotion | PotionId::PowerPotion | PotionId::ColorlessPotion => {
                    potion_useful = true;
                    f[31] = 0.55;
                }
                PotionId::GamblersBrew => {
                    if ctx.junk_hand_count >= 1 {
                        potion_useful = true;
                        f[31] = 0.55;
                    }
                }
                PotionId::FruitJuice => {
                    potion_useful = true;
                    f[35] = 0.65;
                }
                PotionId::EntropicBrew => {
                    let max_slots = game.player.max_potion_slots();
                    let empty_after_drink = (0..max_slots)
                        .filter(|&s| s == (action - 50) / 5 || game.player.potions[s].is_none())
                        .count();
                    if empty_after_drink > 0 {
                        potion_useful = true;
                        f[31] = 0.6;
                    }
                }
                PotionId::SmokeBomb
                | PotionId::FairyInABottle
                | PotionId::UnknownPotion => {
                    potion_useful = false;
                }
            }
        }

        if !potion_useful {
            // Never drink UnknownPotion / 0-threat BlockPotion / etc.
            f[39] = 2.5;
            return f;
        }

        f[4] = 1.0;
        let kills_all = if kills > 0 && kills as usize >= ctx.living_count { 1.0 } else { 0.0 };
        f[11] = (total_hp_dmg as f32 / 30.0).min(4.0);
        f[12] = kills as f32;
        f[13] = kills_all;
        if is_aoe && ctx.living_count >= 2 {
            f[14] = 1.0;
        }
        f[20] = (expected_blk as f32 / 20.0).min(3.0);
        let tb = expected_blk.min(ctx.unblocked_threat);
        f[21] = (tb as f32 / 20.0).min(3.0);
        if ctx.unblocked_threat >= ctx.cur_hp && (kills_all > 0.5 || tb > 0 && (ctx.unblocked_threat - tb) < ctx.cur_hp) {
            f[24] = 1.0;
        }
        f[34] = f[33] * (ctx.total_mon_hp as f32 / 50.0).min(2.5) * (1.0 - ctx.turn_norm);

        let crisis = ctx.is_true_boss
            || ctx.unblocked_threat >= ctx.cur_hp / 2
            || ctx.hp_ratio < 0.35
            || (ctx.is_hard_or_boss && (ctx.unblocked_threat > 0 || ctx.turn_norm < 0.3));
        if crisis {
            f[40] = 1.0;
        } else if kills_all < 0.5 && ctx.unblocked_threat < (ctx.cur_hp * 2 / 5).max(1) {
            f[39] = 1.0;
        }
        fill_act3_boss_features(
            game,
            ctx,
            &mut f,
            false,
            true,
            false,
            total_hp_dmg,
            expected_blk,
            kills,
            is_aoe,
            0,
        );
        return f;
    }

    // Card play (0..49)
    let (hand_idx, rel_t) = if action < 40 {
        (action / 4, action % 4)
    } else {
        (action - 40, 0)
    };
    let card: &Card = match game.player.hand.get(hand_idx) {
        Some(c) => c,
        None => return f,
    };
    let up = card.upgraded;
    let tgt_idx = ctx
        .living_indices
        .get(rel_t)
        .copied()
        .or_else(|| ctx.living_indices.first().copied())
        .unwrap_or(0);
    let target_m = game.monsters.get(tgt_idx);

    let ctype = card.id.card_type();
    match ctype {
        CardType::Attack => f[1] = 1.0,
        CardType::Skill => f[2] = 1.0,
        CardType::Power => {
            let redundant = (card.id == CardId::Barricade && game.player.barricade)
                || (card.id == CardId::Corruption && game.player.corruption);
            if !redundant {
                f[3] = 1.0;
            }
        }
        CardType::Curse | CardType::Status => {}
    }

    let has_medkit = game.player.has_relic("MedicalKit") || game.player.has_relic("Medical Kit");
    let has_bluecandle = game.player.has_relic("BlueCandle") || game.player.has_relic("Blue Candle");
    let raw_cost = if ctype == CardType::Curse && has_bluecandle {
        0
    } else if ctype == CardType::Status && has_medkit && card.id != CardId::Slimed {
        0
    } else if game.player.corruption && ctype == CardType::Skill {
        0
    } else {
        game.player.card_effective_cost(card)
    };
    let spent_energy = if raw_cost < 0 { ctx.energy.max(0) } else { raw_cost.max(0) };
    f[6] = spent_energy as f32 / 3.0;
    if raw_cost == 0 {
        f[7] = 1.0;
    }
    f[8] = ((ctx.energy - spent_energy).max(0) as f32) / 4.0;

    let exhausts = card.id.exhausts(up)
        || (game.player.corruption && ctype == CardType::Skill)
        || (ctype == CardType::Curse && has_bluecandle)
        || (ctype == CardType::Status && has_medkit);
    if exhausts {
        f[9] = 1.0;
    }
    if matches!(ctype, CardType::Curse | CardType::Status) {
        if spent_energy == 0 && (exhausts || ctx.has_exhaust_payoff) {
            f[5] = 1.0;
        } else {
            // Slimed costs 1 energy for zero combat value unless exhaust synergy makes it worthwhile.
            f[39] = if ctx.has_exhaust_payoff { 0.45 } else { 1.8 };
        }
    }
    if exhausts && card.id == CardId::Sentinel {
        f[10] = 1.0;
        f[32] += 1.0;
    }

    if let Some(m) = target_m {
        f[19] = m.current_hp as f32 / m.max_hp.max(1) as f32;
        if m.vulnerable > 0 {
            f[15] = 1.0;
        }
        if !ctx.intents_hidden && is_attacking_intent(m.intent) {
            f[47] = 1.0;
        }
    }

    let vigor = if ctype == CardType::Attack && game.player.vigor > 0 {
        game.player.vigor
    } else {
        0
    };
    let str_b = game.player.strength + vigor;
    let double_tap_mult = if ctype == CardType::Attack && game.player.double_tap > 0 { 2 } else { 1 };

    let mut total_hp_dmg = 0i32;
    let mut kills = 0i32;
    let mut target_killed = false;
    let mut is_aoe = false;
    let mut expected_blk = 0i32;
    let mut self_hp_cost = 0i32;
    let mut attack_hits_taken_by_thorns = 0i32;

    if exhausts && game.player.feel_no_pain > 0 {
        expected_blk += game.player.feel_no_pain;
    }
    if ctype == CardType::Attack && game.player.rage > 0 {
        expected_blk += game.player.rage;
    }

    // Pain in hand cost + Blue Candle Curse cost
    let pain_in_hand = game.player.hand.iter().filter(|c| c.id == CardId::Pain).count() as i32;
    if pain_in_hand > 0 {
        self_hp_cost += pain_in_hand;
    }
    if ctype == CardType::Curse && has_bluecandle {
        self_hp_cost += 1;
    }

    // Card-specific damage, block, debuffs, scaling, draw, energy
    match card.id {
        CardId::Strike_R => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 9 } else { 6 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Bash => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 10 } else { 8 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                if m.vulnerable == 0 && m.artifact == 0 {
                    f[16] = 1.0;
                }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Defend_R => expected_blk += estimate_card_block(if up { 8 } else { 5 }, game),
        CardId::ShrugItOff => expected_blk += estimate_card_block(if up { 11 } else { 8 }, game),
        CardId::IronWave => {
            expected_blk += estimate_card_block(if up { 7 } else { 5 }, game);
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 7 } else { 5 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::BodySlam => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(game.player.block.max(0) + str_b, 0, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                f[38] = (game.player.block as f32 / 15.0).min(2.0);
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::PommelStrike => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 10 } else { 9 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::TwinStrike => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 7 } else { 5 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, 2 * double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 2;
        }
        CardId::Headbutt => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 12 } else { 9 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::HeavyBlade => {
            if let Some(m) = target_m {
                let mult = if up { 5 } else { 3 };
                let d = sim_single_attack_hit(14, str_b + game.player.strength * (mult - 1), m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                f[38] = (game.player.strength.max(0) as f32 / 4.0).min(2.5);
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Cleave | CardId::Immolate | CardId::Thunderclap => {
            is_aoe = true;
            let base = match card.id {
                CardId::Immolate => if up { 28 } else { 21 },
                CardId::Cleave => if up { 11 } else { 8 },
                _ => if up { 7 } else { 4 },
            };
            for &mi in &ctx.living_indices {
                let m = &game.monsters[mi];
                let d = sim_single_attack_hit(base, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg += hp_l;
                if k { kills += 1; }
                if card.id == CardId::Thunderclap && m.vulnerable == 0 && m.artifact == 0 {
                    f[16] = 1.0;
                }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Whirlwind => {
            is_aoe = true;
            let hits = ctx.energy.max(0) * double_tap_mult;
            let base = if up { 8 } else { 5 };
            for &mi in &ctx.living_indices {
                let m = &game.monsters[mi];
                let d = sim_single_attack_hit(base, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, hits, m);
                total_hp_dmg += hp_l;
                if k { kills += 1; }
            }
            attack_hits_taken_by_thorns = ctx.energy.max(1);
        }
        CardId::Clothesline => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 14 } else { 12 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                if m.weak == 0 && m.artifact == 0 && (ctx.intents_hidden || is_attacking_intent(m.intent)) {
                    f[17] = 1.0;
                }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Uppercut => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(13, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                if m.vulnerable == 0 && m.artifact == 0 { f[16] = 1.0; }
                if m.weak == 0 && m.artifact == 0 && (ctx.intents_hidden || is_attacking_intent(m.intent)) { f[17] = 1.0; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Shockwave => {
            for &mi in &ctx.living_indices {
                let m = &game.monsters[mi];
                if m.vulnerable == 0 && m.artifact == 0 { f[16] = 1.0; }
                if m.weak == 0 && m.artifact == 0 && (ctx.intents_hidden || is_attacking_intent(m.intent)) { f[17] = 1.0; }
            }
        }
        CardId::Anger => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 8 } else { 6 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Carnage => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 28 } else { 20 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Bludgeon => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 42 } else { 32 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Clash => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 18 } else { 14 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::WildStrike | CardId::RecklessCharge => {
            if let Some(m) = target_m {
                let base = if card.id == CardId::WildStrike { if up { 17 } else { 12 } } else { if up { 10 } else { 7 } };
                let d = sim_single_attack_hit(base, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Hemokinesis => {
            self_hp_cost += 2;
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 20 } else { 15 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::BloodForBlood => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 22 } else { 18 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::PerfectedStrike => {
            if let Some(m) = target_m {
                let n_st = game.player.hand.iter().chain(game.player.draw_pile.iter()).chain(game.player.discard_pile.iter())
                    .filter(|c| c.id.is_strike_card())
                    .count() as i32;
                let base = 6 + n_st * if up { 3 } else { 2 };
                let d = sim_single_attack_hit(base, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Pummel => {
            if let Some(m) = target_m {
                let hits = if up { 5 } else { 4 };
                let d = sim_single_attack_hit(2, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, hits * double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            attack_hits_taken_by_thorns = if up { 5 } else { 4 };
        }
        CardId::SwordBoomerang => {
            let hits = if up { 4 } else { 3 } * double_tap_mult;
            let avg_dmg = if !ctx.living_indices.is_empty() {
                let sum_d: i32 = ctx.living_indices.iter().map(|&mi| {
                    sim_single_attack_hit(3, str_b, &game.monsters[mi], game)
                }).sum();
                (sum_d * hits) / (ctx.living_indices.len() as i32)
            } else { 0 };
            total_hp_dmg = avg_dmg.min(ctx.total_mon_hp);
            if ctx.living_count == 1 {
                if let Some(m) = target_m {
                    let d = sim_single_attack_hit(3, str_b, m, game);
                    let (hp_l, k) = estimate_multi_hit_damage(d, hits, m);
                    total_hp_dmg = hp_l;
                    if k { kills += 1; target_killed = true; }
                }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Dropkick => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 8 } else { 5 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                if m.vulnerable > 0 {
                    f[32] += 1.0;
                    f[31] += 0.5;
                }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Rampage | CardId::SearingBlow | CardId::RitualDagger => {
            if let Some(m) = target_m {
                let base = match card.id {
                    CardId::Rampage => 8 + game.rampage_bonus,
                    CardId::SearingBlow => card.searing_blow_damage(),
                    _ => game.player.ritual_dagger_damage,
                };
                let d = sim_single_attack_hit(base, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
                f[38] = 1.0;
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Feed => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 13 } else { 10 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k {
                    kills += 1;
                    target_killed = true;
                    f[36] = 1.0;
                }
            }
            attack_hits_taken_by_thorns = 1;
        }
        CardId::Reaper => {
            is_aoe = true;
            let base = if up { 5 } else { 4 };
            let mut heal_sum = 0i32;
            for &mi in &ctx.living_indices {
                let m = &game.monsters[mi];
                let d = sim_single_attack_hit(base, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg += hp_l;
                heal_sum += hp_l;
                if k { kills += 1; }
            }
            let missing_hp = (ctx.max_hp - ctx.cur_hp).max(0);
            f[35] = ((heal_sum.min(missing_hp) as f32) / 15.0).min(2.0);
            attack_hits_taken_by_thorns = 1;
        }
        CardId::FiendFire => {
            let n_exhaust = game.player.hand.len().saturating_sub(1);
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 10 } else { 7 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, (n_exhaust as i32) * double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            if game.player.feel_no_pain > 0 {
                expected_blk += game.player.feel_no_pain * (n_exhaust as i32);
            }
            f[37] = (n_exhaust as f32 / 5.0).min(1.5);
            attack_hits_taken_by_thorns = 1;
        }
        CardId::SeverSoul => {
            if let Some(m) = target_m {
                let d = sim_single_attack_hit(if up { 22 } else { 16 }, str_b, m, game);
                let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                total_hp_dmg = hp_l;
                if k { kills += 1; target_killed = true; }
            }
            let n_non_atk = game.player.hand.iter().filter(|c| c.id.card_type() != CardType::Attack).count();
            if game.player.feel_no_pain > 0 {
                expected_blk += game.player.feel_no_pain * (n_non_atk as i32);
            }
            f[37] = (ctx.junk_hand_count as f32 / 3.0).min(1.2);
            attack_hits_taken_by_thorns = 1;
        }
        CardId::TrueGrit => {
            expected_blk += estimate_card_block(if up { 9 } else { 7 }, game);
            if ctx.junk_hand_count > 0 || ctx.has_exhaust_payoff {
                f[37] = 0.8;
            }
        }
        CardId::SecondWind => {
            let n_non_atk = game.player.hand.iter().enumerate()
                .filter(|(i, c)| *i != hand_idx && c.id.card_type() != CardType::Attack)
                .count() as i32;
            expected_blk += estimate_card_block(if up { 7 } else { 5 }, game) * n_non_atk;
            if game.player.feel_no_pain > 0 {
                expected_blk += game.player.feel_no_pain * n_non_atk;
            }
            f[37] = (n_non_atk as f32 / 3.0).min(1.5);
        }
        CardId::FlameBarrier => {
            expected_blk += estimate_card_block(if up { 16 } else { 12 }, game);
            f[25] = (ctx.total_incoming_hits as f32 / 3.0).min(2.0);
        }
        CardId::GhostlyArmor => expected_blk += estimate_card_block(if up { 13 } else { 10 }, game),
        CardId::PowerThrough => expected_blk += estimate_card_block(if up { 20 } else { 15 }, game),
        CardId::Impervious => expected_blk += estimate_card_block(if up { 40 } else { 30 }, game),
        CardId::Sentinel => expected_blk += estimate_card_block(if up { 8 } else { 5 }, game),
        CardId::Entrench => expected_blk += game.player.block,
        CardId::PanicButton => expected_blk += estimate_card_block(if up { 40 } else { 30 }, game),
        CardId::GoodInstincts | CardId::Finesse => {
            expected_blk += estimate_card_block(if card.id == CardId::Finesse { if up { 4 } else { 2 } } else { if up { 9 } else { 6 } }, game);
        }
        CardId::Armaments => {
            expected_blk += estimate_card_block(5, game);
            f[33] = 0.35;
        }
        CardId::Rage => {
            let atks_in_hand = game.player.hand.iter().filter(|c| c.id.card_type() == CardType::Attack).count() as i32;
            expected_blk += atks_in_hand * if up { 5 } else { 3 };
            f[33] = (atks_in_hand as f32 / 4.0).min(1.0);
        }
        CardId::Disarm => {
            if let Some(m) = target_m {
                if m.artifact > 0 {
                    f[18] = 0.2;
                    f[33] = 0.2;
                } else {
                    let hits = if !ctx.intents_hidden && is_attacking_intent(m.intent) { m.intent_hits.max(1) } else { 1 };
                    f[18] = (hits as f32 * if up { 3.0 } else { 2.0 }) / 4.0;
                    f[33] = 0.85;
                }
            }
        }
        CardId::Intimidate => {
            f[17] = if ctx.total_incoming_hits > 0 { 0.8 } else { 0.3 };
        }
        CardId::SpotWeakness => {
            f[33] = if ctx.intents_hidden {
                0.55
            } else if target_m.map_or(false, |m| is_attacking_intent(m.intent)) {
                1.1
            } else {
                0.0
            };
        }
        CardId::LimitBreak => {
            f[33] = if game.player.strength > 0 {
                (game.player.strength as f32 / 3.0).min(2.0)
            } else {
                0.0
            };
        }
        CardId::Bloodletting => {
            self_hp_cost += 3;
            f[32] = if up { 1.5 } else { 1.0 };
        }
        CardId::SeeingRed => f[32] = 1.0,
        CardId::Offering => {
            self_hp_cost += 6;
            f[32] = 1.2;
        }
        CardId::Inflame => f[33] = if up { 1.0 } else { 0.75 },
        CardId::Metallicize => f[33] = if up { 0.75 } else { 0.55 },
        CardId::DemonForm => f[33] = if up { 1.6 } else { 1.3 },
        CardId::Corruption => f[33] = if game.player.corruption { 0.0 } else { 1.2 },
        CardId::Barricade => f[33] = if game.player.barricade { 0.0 } else { 0.9 },
        CardId::FeelNoPain => f[33] = 0.9,
        CardId::DarkEmbrace => f[33] = 0.9,
        CardId::Combust => { self_hp_cost += 0; f[33] = 0.75; }
        CardId::Evolve => f[33] = if ctx.has_status_or_curse_in_deck(game) { 1.1 } else { 0.3 },
        CardId::FireBreathing => f[33] = if ctx.has_status_or_curse_in_deck(game) { 1.1 } else { 0.25 },
        CardId::Juggernaut => f[33] = 0.75,
        CardId::Brutality => f[33] = 0.7,
        CardId::Berserk => f[33] = if ctx.unblocked_threat == 0 { 0.85 } else { 0.2 },
        CardId::DoubleTap => f[33] = 0.65,
        CardId::Apotheosis => f[33] = 1.4,
        CardId::BattleTrance | CardId::BurningPact | CardId::Warcry | CardId::Havoc | CardId::Exhume | CardId::MasterOfStrategy | CardId::FlashOfSteel | CardId::DeepBreath => {
            f[31] = 0.85;
            if card.id == CardId::BurningPact && ctx.has_status_in_hand {
                f[37] = 0.9;
            }
        }
        _ => {
            // Reasonable generic fallback for non-Ironclad / Colorless cards
            if ctype == CardType::Attack {
                if let Some(m) = target_m {
                    let d = sim_single_attack_hit(8, str_b, m, game);
                    let (hp_l, k) = estimate_multi_hit_damage(d, double_tap_mult, m);
                    total_hp_dmg = hp_l;
                    if k { kills += 1; target_killed = true; }
                }
                attack_hits_taken_by_thorns = 1;
            } else if ctype == CardType::Skill {
                expected_blk += estimate_card_block(6, game);
            } else if ctype == CardType::Power {
                f[33] = 0.65;
            }
        }
    }

    if card.id.has_draw_effect() && ctx.can_draw && f[31] == 0.0 {
        f[31] = 0.75;
    }
    if exhausts && game.player.dark_embrace > 0 && ctx.can_draw {
        f[31] += 0.6 * game.player.dark_embrace as f32;
    }

    // Thorns & Sharp Hide self-damage exposure
    if ctype == CardType::Attack && attack_hits_taken_by_thorns > 0 {
        let mut thorns_dmg = 0i32;
        if is_aoe {
            for &mi in &ctx.living_indices {
                let m = &game.monsters[mi];
                if m.thorns > 0 {
                    let is_sh = m.name == "TheGuardian" || m.name == "The Guardian";
                    let eff_hits = if is_sh { 1 } else { attack_hits_taken_by_thorns };
                    thorns_dmg += m.thorns * eff_hits;
                }
            }
        } else if let Some(m) = target_m {
            if m.thorns > 0 {
                let is_sh = m.name == "TheGuardian" || m.name == "The Guardian";
                let eff_hits = if is_sh { 1 } else { attack_hits_taken_by_thorns };
                thorns_dmg += m.thorns * eff_hits;
            }
        }
        let unblocked_thorns = (thorns_dmg - (game.player.block + expected_blk)).max(0);
        self_hp_cost += unblocked_thorns;
    }
    let bod_dmg: i32 = ctx.living_indices.iter().map(|&mi| game.monsters[mi].beat_of_death).sum();
    if bod_dmg > 0 {
        let unblocked_bod = (bod_dmg - (game.player.block + expected_blk).max(0)).max(0);
        self_hp_cost += unblocked_bod;
    }
    if game.player.has_relic("TungstenRod") || game.player.has_relic("Tungsten Rod") {
        if self_hp_cost > 0 {
            self_hp_cost -= 1;
        }
    }
    f[27] = (self_hp_cost as f32 / 15.0).min(3.0);
    if self_hp_cost >= ctx.cur_hp {
        f[28] = 1.0;
    }

    // Guardian Mode Shift & Slime Boss split interrupt (cancels big incoming attack!)
    if let Some(m) = target_m {
        if (m.name == "TheGuardian" || m.name == "The Guardian")
            && m.thorns == 0
            && m.guardian_threshold > 0
            && (ctx.intents_hidden || is_attacking_intent(m.intent))
            && total_hp_dmg >= m.guardian_threshold
        {
            f[29] = 1.0;
        } else if (m.name == "SlimeBoss" || m.name == "Slime Boss")
            && m.current_hp > m.max_hp / 2
            && m.current_hp - total_hp_dmg <= m.max_hp / 2
        {
            f[29] = 1.0;
        }
    }

    if ctx.has_time_warp && game.time_warp_count >= 11 && total_hp_dmg == 0 && expected_blk == 0 && f[33] == 0.0 {
        f[30] = -1.0;
    }

    // Prevent exhausting block skills (e.g. under Corruption / Impervious) or polluting with Wounds
    // when there is 0 unblocked threat and no Barricade / Calipers / BodySlam / Juggernaut payoff.
    let pointless_exhaust_block = exhausts
        && expected_blk > 0
        && total_hp_dmg == 0
        && ctx.unblocked_threat == 0
        && !ctx.has_retain_block
        && !ctx.has_body_slam_in_hand
        && game.player.juggernaut == 0
        && card.id != CardId::Sentinel
        && f[16] == 0.0
        && f[17] == 0.0
        && f[33] == 0.0
        && f[37] == 0.0
        && (f[31] == 0.0 || ctx.energy <= 0);
    let pointless_wounds = card.id == CardId::PowerThrough
        && ctx.unblocked_threat == 0
        && !ctx.has_retain_block
        && !ctx.has_body_slam_in_hand
        && game.player.juggernaut == 0
        && !ctx.has_exhaust_payoff;
    if pointless_exhaust_block || pointless_wounds {
        f[7] = 0.0;
        f[39] = f[39].max(1.8);
    }

    // Cap effective HP damage by Invincible on Heart fights.
    if !is_aoe {
        if let Some(m) = target_m {
            if m.invincible_max > 0 {
                let cap = m.invincible.max(0);
                if total_hp_dmg > cap {
                    total_hp_dmg = cap;
                    if total_hp_dmg < m.current_hp {
                        kills = 0;
                        target_killed = false;
                    }
                }
            }
        }
    } else if total_hp_dmg > 0 {
        let mut capped_total = 0i32;
        for &mi in &ctx.living_indices {
            let m = &game.monsters[mi];
            if m.invincible_max > 0 {
                capped_total += total_hp_dmg.min(m.invincible.max(0));
            } else {
                capped_total += total_hp_dmg.min(m.current_hp);
            }
        }
        total_hp_dmg = total_hp_dmg.min(capped_total);
    }

    let kills_all = if kills > 0 && kills as usize >= ctx.living_count { 1.0 } else { 0.0 };
    f[11] = (total_hp_dmg as f32 / 30.0).min(4.0);
    f[12] = kills as f32;
    f[13] = kills_all;
    if is_aoe && ctx.living_count >= 2 {
        f[14] = 1.0;
    }

    f[20] = (expected_blk as f32 / 20.0).min(3.0);
    let threat_blocked = expected_blk.min(ctx.unblocked_threat);
    f[21] = (threat_blocked as f32 / 20.0).min(3.0);
    if !ctx.has_retain_block {
        f[22] = ((expected_blk - ctx.unblocked_threat).max(0) as f32 / 20.0).min(3.0);
    }

    if game.player.juggernaut > 0 && expected_blk > 0 {
        f[26] = 1.0;
    }

    // Prevents lethal: either kills an attacking enemy enough to save us, or blocks below lethal!
    let killer_threat_saved = if target_killed {
        if ctx.intents_hidden {
            ctx.unblocked_threat / (ctx.living_count.max(1) as i32)
        } else if let Some(m) = target_m {
            if is_attacking_intent(m.intent) {
                (m.intent_damage + m.strength).max(0) * m.intent_hits.max(1)
            } else {
                0
            }
        } else {
            0
        }
    } else {
        0
    };
    if ctx.unblocked_threat >= ctx.cur_hp
        && (kills_all > 0.5 || (ctx.unblocked_threat - threat_blocked - killer_threat_saved) < ctx.cur_hp)
    {
        f[24] = 1.0;
    }

    f[34] = f[33] * (ctx.total_mon_hp as f32 / 50.0).min(2.5) * (1.0 - ctx.turn_norm);
    fill_act3_boss_features(
        game,
        ctx,
        &mut f,
        false,
        false,
        ctype == CardType::Power,
        total_hp_dmg,
        expected_blk,
        kills,
        is_aoe,
        spent_energy,
    );
    f
}

/// Returns `(scores, fatal_flags)` aligned with `valid`.
pub fn score_candidates(
    mlp: &PlayoutMlp,
    game: &Game,
    valid: &[usize],
) -> (SmallVec<[f32; 16]>, SmallVec<[bool; 16]>) {
    let ctx = PlayoutStateCtx::from_game(game, valid);
    let re = mlp.nnue.as_ref().map(|n| n.precompute_relic_emb(ctx.relic_synergy_mask));
    let mut scores: SmallVec<[f32; 16]> = SmallVec::with_capacity(valid.len());
    let mut fatal: SmallVec<[bool; 16]> = SmallVec::with_capacity(valid.len());
    for &a in valid {
        let feats = extract_action_features(game, &ctx, a);
        fatal.push(feats[28] > 0.5);
        if let Some(ref relic_emb) = re {
            let cid = extract_action_card_id(game, a);
            scores.push(mlp.score_ex_with_relic_emb(&feats, cid, ctx.primary_mon_id, relic_emb));
        } else {
            scores.push(mlp.score(&feats));
        }
    }
    (scores, fatal)
}

/// Extract `(valid_actions, flattened [K * 64] features)` for the current game state.
pub fn extract_candidates_flat(game: &Game) -> (Vec<usize>, Vec<f32>) {
    let valid = game.valid_actions();
    if valid.is_empty() {
        return (valid, Vec::new());
    }
    let ctx = PlayoutStateCtx::from_game(game, &valid);
    let mut flat = Vec::with_capacity(valid.len() * PLAYOUT_FEAT_DIM);
    for &a in &valid {
        flat.extend_from_slice(&extract_action_features(game, &ctx, a));
    }
    (valid, flat)
}

/// Extract `(valid_actions, flattened [K * 64] features, card_ids, primary_mon_id, relic_mask)` for joint Mini-NNUE training.
pub fn extract_candidates_with_ids(game: &Game) -> (Vec<usize>, Vec<f32>, Vec<u16>, u16, u32) {
    let valid = game.valid_actions();
    if valid.is_empty() {
        return (valid, Vec::new(), Vec::new(), 0, 0);
    }
    let ctx = PlayoutStateCtx::from_game(game, &valid);
    let mut flat = Vec::with_capacity(valid.len() * PLAYOUT_FEAT_DIM);
    let mut card_ids = Vec::with_capacity(valid.len());
    for &a in &valid {
        flat.extend_from_slice(&extract_action_features(game, &ctx, a));
        card_ids.push(extract_action_card_id(game, a));
    }
    (valid, flat, card_ids, ctx.primary_mon_id, ctx.relic_synergy_mask)
}

pub fn pick_action_with(
    mlp: &PlayoutMlp,
    game: &Game,
    valid: &[usize],
    rng: &mut Xoshiro256PlusPlus,
) -> usize {
    if valid.is_empty() {
        return ACTION_END_TURN;
    }
    if valid.len() == 1 {
        return valid[0];
    }
    let (scores, fatal) = score_candidates(mlp, game, valid);
    let has_safe = fatal.iter().any(|&f| !f);

    let mut best_act = valid[0];
    let mut best_score = -f32::INFINITY;
    let mut n_ties = 0u32;
    for (i, &a) in valid.iter().enumerate() {
        if has_safe && fatal[i] && a != ACTION_END_TURN {
            continue;
        }
        let s = scores[i];
        if s > best_score + 1e-4 {
            best_score = s;
            best_act = a;
            n_ties = 1;
        } else if (s - best_score).abs() <= 1e-4 {
            n_ties += 1;
            if (rng.next_u32() % n_ties) == 0 {
                best_act = a;
            }
        }
    }
    best_act
}

pub fn pick_action(game: &Game, valid: &[usize], rng: &mut Xoshiro256PlusPlus) -> usize {
    if valid.is_empty() {
        return ACTION_END_TURN;
    }
    if valid.len() == 1 {
        return valid[0];
    }
    let mlp = active_mlp();
    pick_action_with(&mlp, game, valid, rng)
}

/// Returns softmax prior probabilities aligned with `valid` for PUCT tree nodes,
/// softly floor-blended with uniform exploration (0.15) to avoid hard lockouts.
pub fn action_priors_with(
    mlp: &PlayoutMlp,
    game: &Game,
    valid: &[usize],
    temp: f32,
) -> SmallVec<[f32; 16]> {
    let mut probs: SmallVec<[f32; 16]> = SmallVec::with_capacity(valid.len());
    if valid.is_empty() {
        return probs;
    }
    let n = valid.len() as f32;
    if valid.len() == 1 {
        probs.push(1.0);
        return probs;
    }
    let (scores, fatal) = score_candidates(mlp, game, valid);
    let has_safe = fatal.iter().any(|&f| !f);
    let inv_t = 1.0 / temp.max(0.2);

    let mut max_s = -f32::INFINITY;
    for (i, &s) in scores.iter().enumerate() {
        let eff_s = if has_safe && fatal[i] && valid[i] != ACTION_END_TURN {
            s - 10.0
        } else {
            s
        };
        if eff_s > max_s {
            max_s = eff_s;
        }
    }
    let mut sum = 0.0f32;
    for (i, &s) in scores.iter().enumerate() {
        let eff_s = if has_safe && fatal[i] && valid[i] != ACTION_END_TURN {
            s - 10.0
        } else {
            s
        };
        let e = ((eff_s - max_s) * inv_t).clamp(-20.0, 0.0).exp();
        probs.push(e);
        sum += e;
    }
    let unif = 1.0 / n;
    if sum > 1e-8 {
        for p in probs.iter_mut() {
            *p = 0.85 * (*p / sum) + 0.15 * unif;
        }
    } else {
        for p in probs.iter_mut() {
            *p = unif;
        }
    }
    probs
}

pub fn action_priors(game: &Game, valid: &[usize], temp: f32) -> SmallVec<[f32; 16]> {
    if valid.is_empty() {
        return SmallVec::new();
    }
    if valid.len() == 1 {
        let mut p = SmallVec::with_capacity(1);
        p.push(1.0);
        return p;
    }
    let mlp = active_mlp();
    action_priors_with(&mlp, game, valid, temp)
}

pub struct PlayoutExpertBatch {
    pub cand_feats_flat: Vec<f32>,
    pub group_lens: Vec<usize>,
    pub chosen_indices: Vec<usize>,
    pub target_dists_flat: Vec<f32>,
    pub weights: Vec<f32>,
    pub wins: usize,
    pub total_fights: usize,
}

/// Generates high-compute PUCT MCTS combat trajectories across Act 1-3 normal,
/// elite, and boss encounters (with special emphasis on Act 1 Bosses & Act 2 Slavers/Elites)
/// to train the `48 -> 32 -> 1` factorized neural playout policy via cross-entropy.
pub fn collect_playout_expert_samples(
    n_fights: usize,
    sims_per_ply: usize,
    seed: u64,
    only_wins: bool,
) -> PlayoutExpertBatch {
    use crate::mcts::RustMCTS;

    let scenarios: &[(&[&str], f32, bool, f32)] = &[
        (&["SlimeBoss"], 1.0, true, 0.0),
        (&["SlimeBoss"], 1.0, true, 0.0),
        (&["Hexaghost"], 1.0, true, 0.0),
        (&["TheGuardian"], 1.0, true, 0.0),
        (&["SlaverBlue", "SlaverRed", "Taskmaster"], 1.0, true, 5.0),
        (&["SlaverBlue", "SlaverRed", "Taskmaster"], 1.0, true, 5.0),
        (&["BookOfStabbing"], 1.0, true, 5.0),
        (&["GremlinLeader", "GremlinFat", "GremlinWizard"], 1.0, true, 5.0),
        (&["Lagavulin"], 1.0, true, 4.0),
        (&["GremlinNob"], 1.0, true, 4.0),
        (&["Sentry", "Sentry", "Sentry"], 1.0, true, 4.0),
        (&["Centurion", "Healer"], 1.0, false, 6.0),
        (&["Chosen", "Cultist"], 1.0, false, 6.0),
        (&["Byrd", "Byrd", "Byrd"], 1.0, false, 6.0),
        (&["SnakePlant"], 1.0, false, 6.0),
        (&["BronzeAutomaton"], 1.0, true, 0.0),
        (&["Champ"], 1.0, true, 0.0),
        (&["Collector"], 1.0, true, 0.0),
        (&["Looter", "Mugger"], 1.0, false, 6.0),
        (&["JawWorm"], 1.0, false, 8.0),
    ];

    let card_pool: &[CardId] = &[
        CardId::Strike_R, CardId::Defend_R, CardId::Bash,
        CardId::Cleave, CardId::PommelStrike, CardId::ShrugItOff,
        CardId::IronWave, CardId::TwinStrike, CardId::Clothesline,
        CardId::Headbutt, CardId::TrueGrit, CardId::Anger,
        CardId::Armaments, CardId::Flex, CardId::BattleTrance,
        CardId::FlameBarrier, CardId::Shockwave, CardId::Uppercut,
        CardId::Disarm, CardId::Inflame, CardId::SpotWeakness,
        CardId::Metallicize, CardId::FeelNoPain, CardId::DarkEmbrace,
        CardId::PowerThrough, CardId::GhostlyArmor, CardId::SecondWind,
        CardId::Bloodletting, CardId::BurningPact, CardId::Carnage,
        CardId::Hemokinesis, CardId::Whirlwind, CardId::HeavyBlade,
        CardId::BodySlam, CardId::SwordBoomerang, CardId::PerfectedStrike,
        CardId::DemonForm, CardId::Corruption, CardId::Barricade,
        CardId::Offering, CardId::Impervious, CardId::LimitBreak,
        CardId::Feed, CardId::Reaper, CardId::Bludgeon,
        CardId::FiendFire, CardId::Immolate, CardId::Apotheosis,
        CardId::WildStrike, CardId::Evolve, CardId::FireBreathing,
        CardId::Juggernaut, CardId::Sentinel,
    ];

    let run_one_fight = |f_idx: usize| -> (bool, Vec<(Vec<f32>, usize, usize, Vec<f32>, f32)>) {
        let f_seed = seed.wrapping_add((f_idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(f_seed);
        let sc = &scenarios[f_idx % scenarios.len()];
        let is_act2_plus = (sc.2 && sc.3 != 4.0)
            || matches!(
                sc.0[0],
                "SlaverBlue"
                    | "Centurion"
                    | "Chosen"
                    | "Byrd"
                    | "SnakePlant"
                    | "BronzeAutomaton"
                    | "Champ"
                    | "Collector"
            );

        let mut deck: Vec<Card> = Vec::with_capacity(22);
        let n_strikes = if is_act2_plus { 3 } else { 4 };
        let n_defends = if is_act2_plus { 3 } else { 4 };
        for _ in 0..n_strikes {
            deck.push(Card::new(CardId::Strike_R, (rng.next_u32() % 5) == 0));
        }
        for _ in 0..n_defends {
            deck.push(Card::new(CardId::Defend_R, (rng.next_u32() % 4) == 0));
        }
        deck.push(Card::new(CardId::Bash, (rng.next_u32() % 2) == 0));

        let extra_cards = if is_act2_plus {
            10 + (rng.next_u32() % 7)
        } else {
            4 + (rng.next_u32() % 5)
        };
        for _ in 0..extra_cards {
            let cid = card_pool[(rng.next_u32() as usize) % card_pool.len()];
            let up = (rng.next_u32() % 3) == 0;
            deck.push(Card::new(cid, up));
        }

        let mut relics: Vec<String> = vec!["BurningBlood".to_string()];
        if is_act2_plus && (rng.next_u32() % 2) == 0 {
            let boss_r = [
                "PhilosophersStone",
                "CoffeeDripper",
                "FusionHammer",
                "CursedKey",
                "Sozu",
                "SneckoEye",
                "VelvetChoker",
            ];
            relics.push(boss_r[(rng.next_u32() as usize) % boss_r.len()].to_string());
        }
        let com_r = [
            "Vajra",
            "Anchor",
            "BagOfMarbles",
            "Lantern",
            "Orichalcum",
            "OddlySmoothStone",
            "PenNib",
            "HornCleat",
            "Akabeko",
        ];
        let extra_r = if is_act2_plus { 2 } else { (rng.next_u32() % 2) as usize };
        for _ in 0..extra_r {
            relics.push(com_r[(rng.next_u32() as usize) % com_r.len()].to_string());
        }

        let monster_names: Vec<String> = sc.0.iter().map(|s| (*s).to_string()).collect();
        let mut game = Game::new(deck, monster_names, sc.1, f_seed ^ 0x5555, relics);
        game.is_hard_or_boss = sc.2;
        game.floors_to_boss = sc.3;
        let start_hp = if is_act2_plus {
            (58 + (rng.next_u32() % 23) as i32).min(80)
        } else {
            (50 + (rng.next_u32() % 31) as i32).min(80)
        };
        game.player.max_hp = 80;
        game.player.current_hp = start_hp;
        game.initial_player_hp = start_hp;
        let pot_pool = [
            PotionId::FirePotion,
            PotionId::ExplosivePotion,
            PotionId::BlockPotion,
            PotionId::SpeedPotion,
            PotionId::StrengthPotion,
            PotionId::FearPotion,
            PotionId::WeakPotion,
            PotionId::EnergyPotion,
            PotionId::EssenceOfSteel,
            PotionId::PowerPotion,
            PotionId::GamblersBrew,
            PotionId::UnknownPotion,
        ];
        if (rng.next_u32() % 2) == 0 {
            game.player.potions[0] = Some(pot_pool[(rng.next_u32() as usize) % pot_pool.len()]);
        }
        if is_act2_plus && (rng.next_u32() % 2) == 0 {
            game.player.potions[1] = Some(pot_pool[(rng.next_u32() as usize) % pot_pool.len()]);
        }
        if (rng.next_u32() % 5) == 0 {
            game.player.corruption = true;
        }
        if (rng.next_u32() % 6) == 0 && !game.player.hand.is_empty() {
            game.player.hand.push(Card::new(CardId::Slimed, false));
        }
        game.player.update_red_skull();

        let mcts = RustMCTS::new(sims_per_ply);
        let mut plies: Vec<(Vec<f32>, usize, usize, Vec<f32>, f32)> = Vec::new();
        let mut step = 0usize;
        let mut valid: SmallVec<[usize; 32]> = SmallVec::new();
        while !game.is_terminal() && step < 140 {
            step += 1;
            game.valid_actions_into(&mut valid);
            if valid.is_empty() {
                break;
            }
            if valid.len() == 1 {
                game.apply_action(valid[0]);
                continue;
            }
            let p_seed = f_seed.wrapping_add((step as u64) * 1315423911);
            let (best_act, dist, _q, _) = mcts.search_with_outcome(&game, p_seed, None);
            if let Some(chosen_pos) = valid.iter().position(|&a| a == best_act) {
                let ctx = PlayoutStateCtx::from_game(&game, &valid);
                let mut feats_flat = Vec::with_capacity(valid.len() * PLAYOUT_FEAT_DIM);
                let mut targ_dist = Vec::with_capacity(valid.len());
                let mut sum_d = 0.0f32;
                for &a in &valid {
                    feats_flat.extend_from_slice(&extract_action_features(&game, &ctx, a));
                    let p = dist[a].max(0.0);
                    targ_dist.push(p);
                    sum_d += p;
                }
                if sum_d > 1e-6 {
                    for p in targ_dist.iter_mut() {
                        *p /= sum_d;
                    }
                } else {
                    for (i, p) in targ_dist.iter_mut().enumerate() {
                        *p = if i == chosen_pos { 1.0 } else { 0.0 };
                    }
                }
                plies.push((feats_flat, valid.len(), chosen_pos, targ_dist, 1.0));
            }
            game.apply_action(best_act);
        }

        let won = game.victory && !game.smoked && game.player.current_hp > 0;
        let hp_ret = (game.player.current_hp as f32 / start_hp.max(1) as f32).clamp(0.0, 1.5);
        let sample_w = if won { 0.6 + 0.8 * hp_ret } else { 0.25 };
        for p in plies.iter_mut() {
            p.4 = sample_w;
        }
        (won, plies)
    };

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(n_fights.max(1));
    let chunk = (n_fights + n_threads - 1) / n_threads;

    let mut fight_records: Vec<(bool, Vec<(Vec<f32>, usize, usize, Vec<f32>, f32)>)> = Vec::with_capacity(n_fights);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for t in 0..n_threads {
            let start = t * chunk;
            let end = ((t + 1) * chunk).min(n_fights);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || {
                (start..end).map(run_one_fight).collect::<Vec<_>>()
            }));
        }
        for h in handles {
            fight_records.extend(h.join().unwrap_or_default());
        }
    });

    let mut out = PlayoutExpertBatch {
        cand_feats_flat: Vec::new(),
        group_lens: Vec::new(),
        chosen_indices: Vec::new(),
        target_dists_flat: Vec::new(),
        weights: Vec::new(),
        wins: 0,
        total_fights: fight_records.len(),
    };
    for (won, plies) in fight_records {
        if won {
            out.wins += 1;
        } else if only_wins {
            continue;
        }
        for (feats, glen, chosen, tdist, w) in plies {
            out.cand_feats_flat.extend_from_slice(&feats);
            out.group_lens.push(glen);
            out.chosen_indices.push(chosen);
            out.target_dists_flat.extend_from_slice(&tdist);
            out.weights.push(w);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn playout_mlp_default_prefers_lethal_and_avoids_suicide() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 6;
        game.player.energy = 3;
        game.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();
        let valid = game.valid_actions();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let picked = pick_action(&game, &valid, &mut rng);
        assert_eq!(picked, 0, "default playout must immediately pick lethal Strike");
    }

    #[test]
    fn playout_mlp_default_prefers_demon_form_early_against_boss() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Hexaghost".to_string()], 1.0, 42, vec![]);
        game.is_hard_or_boss = true;
        game.floors_to_boss = 0.0;
        game.monsters[0].intent = Intent::Buff; // Safe turn 1
        game.player.energy = 3;
        game.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::DemonForm, false),
        ]
        .into();
        let valid = game.valid_actions();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let picked = pick_action(&game, &valid, &mut rng);
        assert_eq!(picked, 41, "default playout must deploy Demon Form on safe boss turn");
    }

    #[test]
    fn playout_features_guard_unknown_potion_slimed_and_corruption_zero_threat() {
        // 1) UnknownPotion gets waste penalty f[39] and no f[4]/f[40] bonus
        let deck = vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Defend_R, false)];
        let mut game = Game::new(deck, vec!["SlimeBoss".to_string()], 1.0, 7, vec![]);
        game.is_hard_or_boss = true;
        game.floors_to_boss = 0.0;
        game.monsters[0].intent = Intent::Debuff;
        game.player.potions[0] = Some(PotionId::UnknownPotion);
        game.player.hand = vec![
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Slimed, false),
            Card::new(CardId::Strike_R, false),
        ]
        .into();
        game.player.corruption = true;
        game.player.energy = 1;
        let valid = game.valid_actions();
        let ctx = PlayoutStateCtx::from_game(&game, &valid);

        let f_unk = extract_action_features(&game, &ctx, 50);
        assert_eq!(f_unk[4], 0.0, "UnknownPotion must not get f[4] potion bonus");
        assert!(f_unk[39] >= 2.0, "UnknownPotion must trigger f[39] waste penalty");

        let f_def = extract_action_features(&game, &ctx, 40);
        assert_eq!(f_def[7], 0.0, "0-threat exhausting Defend under Corruption must not get f[7] bonus");
        assert!(f_def[39] >= 1.5, "0-threat exhausting Defend must trigger f[39] waste penalty");

        let f_slime = extract_action_features(&game, &ctx, 41);
        assert_eq!(f_slime[5], 0.0, "1-cost Slimed must not trigger free status cleanup f[5]");
        assert!(f_slime[39] >= 1.5, "1-cost Slimed must trigger f[39] waste penalty");

        // 2) SlimeBoss split interrupt sets f[29] = 1.0 when dropping from >70 to <=70
        game.monsters[0].current_hp = 74;
        game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        let valid2 = game.valid_actions();
        let ctx2 = PlayoutStateCtx::from_game(&game, &valid2);
        let f_strike = extract_action_features(&game, &ctx2, 0);
        assert_eq!(f_strike[29], 1.0, "Crossing SlimeBoss split threshold must trigger f[29]");
    }

    #[test]
    fn active_mlp_weights_roundtrip_and_rejects_bad_length() {
        let _mode_guard = crate::mcts::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let orig = get_active_mlp_weights();
        let orig_nnue = get_active_nnue_weights();
        let orig_leaf = get_active_leaf_value_weights();
        assert!(!orig.is_empty());
        assert!(set_active_mlp_weights(&orig[..orig.len() - 1]).is_err());
        set_active_mlp_weights(&orig).expect("round-trip weights must be accepted");
        let after = get_active_mlp_weights();
        assert_eq!(orig.len(), after.len());
        for (a, b) in orig.iter().zip(after.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        // set_active_mlp_weights_all must clear leaf_value when None is passed (non-sticky),
        // and reject empty/bad-length slices without clobbering active weights.
        let leaf_w = vec![0.01f32; LEAF_VALUE_W_COUNT];
        set_active_mlp_weights_all(&orig, None, Some(&leaf_w)).expect("leaf_w must load");
        assert!(get_active_leaf_value_weights().is_some());
        assert!(set_active_mlp_weights_all(&orig, None, Some(&[])).is_err());
        assert!(set_active_leaf_value_weights(Some(&[])).is_err());
        assert!(get_active_leaf_value_weights().is_some());
        set_active_mlp_weights_all(&orig, None, None).expect("None leaf must clear");
        assert!(get_active_leaf_value_weights().is_none());
        set_active_mlp_weights_all(&orig, orig_nnue.as_deref(), orig_leaf.as_deref())
            .expect("restore original playout weights");
        // Also verify PlayoutMlp::from_flat -> to_flat round-trip locally without racing parallel tests
        let mut custom = orig.clone();
        custom[0] += 0.25;
        let mlp = PlayoutMlp::from_flat(&custom).expect("valid custom flat weights");
        assert!((mlp.to_flat()[0] - custom[0]).abs() < 1e-6);
    }

    #[test]
    fn playout_legacy_1601_upgrades_to_4225_with_exact_zero_disruption() {
        let mut legacy = vec![0.0f32; PLAYOUT_LEGACY_W_COUNT];
        for h in 0..PLAYOUT_LEGACY_HIDDEN {
            for j in 0..PLAYOUT_LEGACY_FEAT_DIM {
                legacy[h * PLAYOUT_LEGACY_FEAT_DIM + j] = ((h * 7 + j) % 11) as f32 * 0.03 - 0.15;
            }
            legacy[PLAYOUT_LEGACY_HIDDEN * PLAYOUT_LEGACY_FEAT_DIM + h] = 0.05 * (h as f32 - 8.0);
            legacy[PLAYOUT_LEGACY_HIDDEN * PLAYOUT_LEGACY_FEAT_DIM + PLAYOUT_LEGACY_HIDDEN + h] =
                if h % 2 == 0 { 0.2 } else { -0.15 };
        }
        legacy[PLAYOUT_LEGACY_W_COUNT - 1] = 0.37;

        let mlp = PlayoutMlp::from_flat(&legacy).expect("legacy 1601 weights must lift to 4225");
        assert_eq!(mlp.to_flat().len(), PLAYOUT_W_COUNT);

        let mut f_base = [0.0f32; PLAYOUT_FEAT_DIM];
        for j in 0..PLAYOUT_LEGACY_FEAT_DIM {
            f_base[j] = ((j * 5) % 9) as f32 * 0.12 - 0.3;
        }
        let mut f_extra = f_base;
        for j in PLAYOUT_LEGACY_FEAT_DIM..PLAYOUT_FEAT_DIM {
            f_extra[j] = 1.75;
        }
        assert!(
            (mlp.score(&f_base) - mlp.score(&f_extra)).abs() < 1e-6,
            "Zero-padded hidden & feature slices must keep legacy 1601 predictions invariant to f[48..63]"
        );

        let json_obj = format!(
            "{{\"version\":3,\"weights\":[{}]}}",
            mlp.to_flat().iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",")
        );
        let parsed = parse_weights_str(&json_obj).expect("parse_weights_str must accept JSON object");
        assert_eq!(parsed.len(), PLAYOUT_W_COUNT);
    }

    #[test]
    fn playout_act3_boss_features_48_to_63_signal_curiosity_and_time_warp() {
        let deck = vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Inflame, false)];
        let mut game = Game::new(deck, vec!["AwakenedOne".to_string()], 1.0, 12, vec![]);
        game.is_hard_or_boss = true;
        game.floors_to_boss = 0.0;
        game.monsters[0].curiosity = true;
        game.monsters[0].max_hp = 300;
        game.monsters[0].current_hp = 300;
        game.player.energy = 3;
        game.player.hand = vec![Card::new(CardId::Inflame, false), Card::new(CardId::Strike_R, false)].into();
        let valid = game.valid_actions();
        let ctx = PlayoutStateCtx::from_game(&game, &valid);
        let f_power = extract_action_features(&game, &ctx, 40);
        assert_eq!(f_power[48], 1.0);
        assert_eq!(f_power[49], 1.0, "Playing Power vs Curiosity must set f[49]=1.0");

        let mut te = Game::new(vec![Card::new(CardId::Strike_R, false)], vec!["TimeEater".to_string()], 1.0, 19, vec![]);
        te.is_hard_or_boss = true;
        te.floors_to_boss = 0.0;
        te.monsters[0].time_warp = true;
        te.monsters[0].max_hp = 456;
        te.monsters[0].current_hp = 456;
        te.time_warp_count = 11;
        let tv = te.valid_actions();
        let tctx = PlayoutStateCtx::from_game(&te, &tv);
        let f_end = extract_action_features(&te, &tctx, ACTION_END_TURN);
        assert!(f_end[50] > 0.9);
        assert!(f_end[51] > 0.7, "TimeWarp EndTurn on clock 11 must signal f[51]");
    }

    #[test]
    fn playout_mini_nnue_zero_init_parity_and_json_roundtrip() {
        let base_w = get_active_mlp_weights();
        let mut nnue_zero = vec![0.0f32; PLAYOUT_NNUE_W_COUNT];
        let mlp_base = PlayoutMlp::from_flat(&base_w).unwrap();
        let mlp_zero = PlayoutMlp::from_flat_ex(&base_w, Some(&nnue_zero)).unwrap();
        let deck = vec![Card::new(CardId::Corruption, false), Card::new(CardId::Defend_R, false)];
        let mut g = Game::new(deck, vec!["TimeEater".to_string()], 1.0, 42, vec!["DeadBranch".to_string()]);
        g.player.corruption = true;
        g.player.hand = vec![Card::new(CardId::Defend_R, false), Card::new(CardId::Strike_R, false)].into();
        let valid = g.valid_actions();
        let (s0, _) = score_candidates(&mlp_base, &g, &valid);
        let (s1, _) = score_candidates(&mlp_zero, &g, &valid);
        for (a, b) in s0.iter().zip(s1.iter()) {
            assert!((a - b).abs() < 1e-6, "zero-init Mini-NNUE must preserve dense score parity");
        }

        // Non-zero Mini-NNUE bias shifts score cleanly and survives JSON payload parsing
        nnue_zero[PLAYOUT_NNUE_W_COUNT - 1] = 0.75;
        let payload = format!(
            "{{\"version\":2,\"weights\":[{}],\"nnue_weights\":[{}]}}",
            base_w.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(","),
            nnue_zero.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(","),
        );
        let (pd, pn) = parse_playout_payload(&payload).expect("payload with nnue_weights must parse");
        assert_eq!(pd.len(), PLAYOUT_W_COUNT);
        assert_eq!(pn.as_ref().unwrap().len(), PLAYOUT_NNUE_W_COUNT);
        let mlp_bias = PlayoutMlp::from_flat_ex(&pd, pn.as_deref()).unwrap();
        let (s2, _) = score_candidates(&mlp_bias, &g, &valid);
        assert!((s2[0] - (s0[0] + 0.75)).abs() < 1e-4);

        let (v_ids, flat, cids, mid, rmask) = extract_candidates_with_ids(&g);
        assert_eq!(v_ids.len(), cids.len());
        assert_eq!(flat.len(), v_ids.len() * PLAYOUT_FEAT_DIM);
        assert!(mid < NNUE_MON_VOCAB as u16);
        assert_ne!(rmask & (1 << 1), 0, "DeadBranch bit must be set");
        assert_ne!(rmask & (1 << 28), 0, "Corruption bit must be set");
    }

    #[test]
    fn chemicalx_and_synergy_bitmask_o1_parity() {
        assert_eq!(crate::player::known_relic_bit("ChemicalX"), Some(100));
        assert_eq!(crate::player::known_relic_bit("Chemical X"), Some(100));
        for (bit, &name) in SYNERGY_RELIC_KEYS.iter().enumerate() {
            assert_eq!(
                crate::player::known_relic_bit(name),
                Some(SYNERGY_RELIC_BITS[bit]),
                "SYNERGY_RELIC_BITS[{bit}] must equal known_relic_bit({name})"
            );
            let mut g = Game::new(vec![Card::new(CardId::Strike_R, false)], vec!["JawWorm".to_string()], 1.0, 7, vec![name.to_string()]);
            let mask = extract_relic_synergy_mask(&g);
            assert_eq!(mask, 1u32 << bit, "bit {bit} ({name}) must be set in O(1) mask");
            g.player.corruption = true;
            assert_ne!(extract_relic_synergy_mask(&g) & (1 << 28), 0);
        }
    }

    #[test]
    fn lazy_status_scan_matches_eager_for_evolve_and_firebreathing() {
        let mut g_clean = Game::new(vec![Card::new(CardId::Strike_R, false)], vec!["JawWorm".to_string()], 1.0, 5, vec![]);
        g_clean.player.energy = 3;
        g_clean.player.hand = vec![Card::new(CardId::Evolve, false), Card::new(CardId::FireBreathing, false)].into();
        g_clean.player.draw_pile = vec![Card::new(CardId::Defend_R, false)].into();
        let v_clean = g_clean.valid_actions();
        let ctx_clean = PlayoutStateCtx::from_game(&g_clean, &v_clean);
        assert!(!ctx_clean.has_status_or_curse_in_deck(&g_clean));
        assert!((extract_action_features(&g_clean, &ctx_clean, 40)[33] - 0.3).abs() < 1e-6);

        let mut g_wound = g_clean.clone();
        g_wound.player.discard_pile.push(Card::new(CardId::Wound, false));
        let v_wound = g_wound.valid_actions();
        let ctx_wound = PlayoutStateCtx::from_game(&g_wound, &v_wound);
        assert!(ctx_wound.has_status_or_curse_in_deck(&g_wound));
        assert!((extract_action_features(&g_wound, &ctx_wound, 40)[33] - 1.1).abs() < 1e-6);
        assert!((extract_action_features(&g_wound, &ctx_wound, 41)[33] - 1.1).abs() < 1e-6);
    }

    #[test]
    fn leaf_value_nnue_zero_init_runic_dome_and_payload_roundtrip() {
        assert_eq!(LEAF_VALUE_W_COUNT, 2913);
        let zero_w = vec![0.0f32; LEAF_VALUE_W_COUNT];
        let leaf0 = LeafValueNnue::from_flat(&zero_w).unwrap();
        let mut g_atk = Game::new(
            vec![Card::new(CardId::Strike_R, false); 5],
            vec!["JawWorm".to_string()],
            1.0,
            13,
            vec!["RunicDome".to_string(), "ChemicalX".to_string()],
        );
        g_atk.monsters[0].intent = Intent::Attack;
        g_atk.monsters[0].intent_damage = 32;
        g_atk.monsters[0].intent_hits = 1;
        let mut g_buf = g_atk.clone();
        g_buf.monsters[0].intent = Intent::Buff;
        g_buf.monsters[0].intent_damage = 0;
        g_buf.monsters[0].intent_hits = 0;

        assert!((leaf0.evaluate(&g_atk) - 0.25).abs() < 1e-6);
        let mut non_zero = vec![0.0f32; LEAF_VALUE_W_COUNT];
        for (i, w) in non_zero.iter_mut().enumerate() {
            *w = ((i % 7) as f32 - 3.0) * 0.05;
        }
        let leaf_nz = LeafValueNnue::from_flat(&non_zero).unwrap();
        assert_eq!(
            leaf_nz.evaluate(&g_atk).to_bits(),
            leaf_nz.evaluate(&g_buf).to_bits(),
            "LeafValueNnue must be bit-identical regardless of hidden enemy intent under RunicDome"
        );
        let v = leaf_nz.evaluate(&g_atk);
        assert!(v > -1.0 && v < 1.5);

        let base_w = get_active_mlp_weights();
        let w_csv = base_w.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(",");
        let payload = format!(
            "{{\"version\":3,\"weights\":[{}],\"leaf_value_weights\":[{}]}}",
            w_csv,
            non_zero.iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(","),
        );
        let (pd, _pn, pl) = parse_playout_payload_ex(&payload).expect("payload with leaf_value_weights must parse");
        assert_eq!(pd.len(), PLAYOUT_W_COUNT);
        assert_eq!(pl.as_ref().unwrap().len(), LEAF_VALUE_W_COUNT);

        // Null leaf_value_weights yields None; wrong-length or malformed must be rejected cleanly.
        let null_leaf = format!("{{\"version\":3,\"weights\":[{}],\"leaf_value_weights\":null}}", w_csv);
        let (_, _, pl_null) = parse_playout_payload_ex(&null_leaf).expect("null leaf_value_weights must parse as None");
        assert!(pl_null.is_none());
        let bad_len_leaf = format!("{{\"version\":3,\"weights\":[{}],\"leaf_value_weights\":[1.0,2.0]}}", w_csv);
        assert!(parse_playout_payload_ex(&bad_len_leaf).is_none());
        let bad_type_leaf = format!("{{\"version\":3,\"weights\":[{}],\"leaf_value_weights\":\"bad\"}}", w_csv);
        assert!(parse_playout_payload_ex(&bad_type_leaf).is_none());
        let bad_len_nnue = format!("{{\"version\":3,\"weights\":[{}],\"nnue_weights\":[1.0]}}", w_csv);
        assert!(parse_playout_payload_ex(&bad_len_nnue).is_none());
    }

    #[test]
    fn epoch16_playout_damage_float_vigor_pennib_and_perfected_strike() {
        let mut g = Game::new(
            vec![],
            vec!["Cultist".to_string()],
            1.0,
            77,
            vec!["Akabeko".to_string(), "PenNib".to_string()],
        );
        g.player.weak = 1;
        g.player.pen_nib_count = 8;
        g.player.pen_nib_power = true;
        g.monsters[0].vulnerable = 1;
        g.monsters[0].current_hp = 200;
        g.player.hand = vec![
            Card::new(CardId::PerfectedStrike, true),
            Card::new(CardId::Strike_R, false),
        ].into();
        let va = g.valid_actions();
        let ctx = PlayoutStateCtx::from_game(&g, &va);
        let f_ps = extract_action_features(&g, &ctx, 0);
        // PerfectedStrike+: base 6 + 3*2 = 12, +8 vigor = 20, *0.75 *1.5 *2 = 45
        assert!((f_ps[11] - 45.0 / 30.0).abs() < 1e-5, "expected 45 dmg norm, got {}", f_ps[11]);
    }
}
