//! Order-deduplicated multi-buy Shop Beam Search for Epoch 8.2+.
//!
//! Enumerates affordable shop purchase bundles up to `max_depth` items (with canonical
//! `(bought_mask, gold_after)` deduplication so `{A, B}` and `{B, A}` collapse unless
//! discounts like `MembershipCard` change remaining gold), executes `LEAVE` (action `99`)
//! on cloned engines, and encodes the resulting public `UnifiedFrameRust` post-shop states
//! so a single batched forward pass scores complete shopping plans.

use std::collections::HashSet;

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

use crate::full_run::{FullRunEngine, RunPhase};
use crate::preview::{encode_unified_macro, UnifiedFrameRust};

#[inline]
fn shop_public_seed(eng: &FullRunEngine) -> u64 {
    let shop = eng.current_shop.as_ref();
    let purge_cost = shop.map_or(0, |s| s.purge_cost);
    let red_len = shop.map_or(0, |s| s.red_cards.len());
    let relic_len = shop.map_or(0, |s| s.relics.len());
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in [
        eng.act as u64,
        eng.current_floor as u64,
        eng.gold as u64,
        purge_cost as u64,
        red_len as u64,
        relic_len as u64,
    ] {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3u64);
        }
    }
    if h == 0 { 1 } else { h }
}

/// Full multi-step shop bundle candidate including the ordered sequence of native actions.
#[derive(Clone, Debug)]
pub struct ShopBundle {
    pub first_act: usize,
    pub action_seq: Vec<usize>,
    pub post_leave_frame: UnifiedFrameRust,
}

/// Enumerates deduplicated `(first_action_id, action_seq, post_leave_public_frame)` candidates
/// for `eng` in `RunPhase::Shop`. Index `0` is always LEAVE (`action_seq = [99]`).
pub fn enumerate_shop_bundles_with_seq(
    eng: &FullRunEngine,
    width: usize,
    max_depth: usize,
) -> Vec<ShopBundle> {
    if eng.phase != RunPhase::Shop || eng.current_shop.is_none() {
        return Vec::new();
    }

    let beam_w = width.clamp(1, 16);
    let depth_lim = max_depth.clamp(1, 6);
    let max_out = (beam_w * 4).max(16).min(32);

    let mut out: Vec<ShopBundle> = Vec::with_capacity(max_out);

    // Wave 3 Audit H1: disable interactive_unified on cloned lookahead engines so PURGE (action 7)
    // immediately removes the lowest-priority card from master_deck instead of stalling in DeckSelect.
    // Also reseed RNG from public shop state so Courier/relic restock lookahead never leaks real future RNG.
    let mut root_eng = eng.clone();
    root_eng.interactive_unified = false;
    let pub_seed = shop_public_seed(eng);
    root_eng.seed = pub_seed;
    root_eng.rng = Xoshiro256PlusPlus::seed_from_u64(pub_seed);

    let mut sim_leave = root_eng.clone();
    sim_leave.execute_shop_action(99);
    let (leave_frame, _) = encode_unified_macro(&sim_leave);
    out.push(ShopBundle {
        first_act: 99usize,
        action_seq: vec![99usize],
        post_leave_frame: leave_frame,
    });

    let mut visited: HashSet<(u16, i32)> = HashSet::new();
    visited.insert((0u16, root_eng.gold));

    let mut frontier: Vec<(FullRunEngine, Vec<usize>, u16, i32)> =
        vec![(root_eng, Vec::new(), 0u16, 0i32)];

    for _depth in 1..=depth_lim {
        if out.len() >= max_out || frontier.is_empty() {
            break;
        }
        let mut next_level: Vec<(FullRunEngine, Vec<usize>, u16, i32)> = Vec::new();

        for (st, seq, mask, spent) in &frontier {
            let valid = st.get_valid_shop_choices();
            for act in valid {
                if act == 99 || act >= 14 {
                    continue;
                }
                if (mask & (1u16 << act)) != 0 {
                    continue;
                }
                let mut nxt = st.clone();
                let gold_before = nxt.gold;
                if !nxt.execute_shop_action(act) {
                    continue;
                }
                let new_mask = mask | (1u16 << act);
                if !visited.insert((new_mask, nxt.gold)) {
                    continue;
                }
                let mut new_seq = seq.clone();
                new_seq.push(act);
                let delta_spent = (gold_before - nxt.gold).max(0);
                next_level.push((nxt, new_seq, new_mask, spent + delta_spent));
            }
        }

        if next_level.is_empty() {
            break;
        }

        // Prioritize bundles containing relics/purge and higher total spend deterministically
        next_level.sort_by(|a, b| {
            let a_bonus = ((a.2 & ((1 << 5) | (1 << 6) | (1 << 7) | (1 << 12))) != 0) as i32;
            let b_bonus = ((b.2 & ((1 << 5) | (1 << 6) | (1 << 7) | (1 << 12))) != 0) as i32;
            b_bonus
                .cmp(&a_bonus)
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.2.cmp(&b.2))
        });

        let emit_lim = if _depth == 1 { next_level.len() } else { beam_w };
        for (st, seq, _, _) in next_level.iter().take(emit_lim) {
            if out.len() >= max_out {
                break;
            }
            let mut after = st.clone();
            after.execute_shop_action(99);
            let (frame, _) = encode_unified_macro(&after);
            let mut full_seq = seq.clone();
            full_seq.push(99usize);
            let first_act = full_seq[0];
            out.push(ShopBundle {
                first_act,
                action_seq: full_seq,
                post_leave_frame: frame,
            });
        }

        next_level.truncate(beam_w);
        frontier = next_level;
    }

    out
}

/// Enumerates `(first_action_id, post_leave_public_frame)` candidates for `eng` in `RunPhase::Shop`.
/// Index `0` is always `(99, post_leave_frame_with_no_purchases)`.
pub fn enumerate_shop_bundles(
    eng: &FullRunEngine,
    width: usize,
    max_depth: usize,
) -> Vec<(usize, UnifiedFrameRust)> {
    enumerate_shop_bundles_with_seq(eng, width, max_depth)
        .into_iter()
        .map(|b| (b.first_act, b.post_leave_frame))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preview::UNIFIED_WIRE_BYTES;
    use crate::shop::Shop;

    #[test]
    fn enumerate_shop_bundles_deduplicates_and_emits_valid_wires() {
        let mut eng = FullRunEngine::new(2026);
        eng.gold = 350;
        eng.phase = RunPhase::Shop;
        let shop = Shop::new(&eng.player, eng.removal_count, &mut eng.rng);
        eng.current_shop = Some(shop);

        let valid = eng.get_valid_shop_choices();
        let bundles = enumerate_shop_bundles(&eng, 6, 4);
        assert!(!bundles.is_empty());
        assert_eq!(bundles[0].0, 99, "LEAVE must be index 0");

        let mut wire = vec![0u8; UNIFIED_WIRE_BYTES];
        for (act, frame) in &bundles {
            assert!(valid.contains(act), "first action {} must be valid", act);
            assert_eq!(frame.write_public_to_bytes(&mut wire), UNIFIED_WIRE_BYTES);
            assert_eq!(frame.mode, 1);
        }

        // Count single buys: every affordable single buy must appear at least once
        let singles_in_bundles: HashSet<usize> = bundles.iter().map(|b| b.0).collect();
        for a in valid {
            assert!(
                singles_in_bundles.contains(&a),
                "depth-1 single buy {a} missing from beam bundles"
            );
        }
    }

    #[test]
    fn enumerate_shop_bundles_does_not_leak_private_rng() {
        let mut eng1 = FullRunEngine::new(2026);
        eng1.grant_relic("TheCourier");
        eng1.gold = 450;
        eng1.phase = RunPhase::Shop;
        let shop = Shop::new(&eng1.player, eng1.removal_count, &mut eng1.rng);
        eng1.current_shop = Some(shop);

        let mut eng2 = eng1.clone();
        eng2.rng = Xoshiro256PlusPlus::seed_from_u64(0xDEAD_BEEF_CAFE_BABEu64);

        let b1 = enumerate_shop_bundles_with_seq(&eng1, 6, 3);
        let b2 = enumerate_shop_bundles_with_seq(&eng2, 6, 3);
        assert_eq!(b1.len(), b2.len());
        for (x, y) in b1.iter().zip(b2.iter()) {
            assert_eq!(x.action_seq, y.action_seq);
            let mut w1 = vec![0u8; UNIFIED_WIRE_BYTES];
            let mut w2 = vec![0u8; UNIFIED_WIRE_BYTES];
            x.post_leave_frame.write_public_to_bytes(&mut w1);
            y.post_leave_frame.write_public_to_bytes(&mut w2);
            assert_eq!(w1, w2, "Shop lookahead must depend solely on public state, never private rng");
        }
    }
}
