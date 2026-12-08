//! Wave 1 Integration Tests:
//!   1. `CombatRunContext::from_full_run` produces 100% bit-exact 16,396-byte wire frames vs `encode_unified_combat`.
//!   2. Boss key aliases ("Automaton", "Collector", "The Heart", "Donu and Deca") map identically to canonical ids.
//!   3. DirectByteBuffer V2 backward compatibility & V3 `CombatRunContext` binary round-trip hydration.
//!   4. Wave 1B `compute_resource_delta`: zero at root, penalizes hallway potion waste, rewards Feed/HandOfGreed/RitualDagger/PenNib=9,
//!      zero on CorruptHeart final boss, and never causes lethal hoarding.
//!   5. Wave 1C `try_re_root`: hits on deterministic play, accumulates visit stats, misses cleanly on turn change or unknown draw.

use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::game::{Game, ACTION_END_TURN, ACTION_SPACE_SIZE};
use sts_rust_engine::is_tree_search::{
    compute_resource_delta, IsTreeConfig, IsTreeSession, RootResourceMeta,
};
use sts_rust_engine::jni_bridge::{
    parse_direct_request_ex, DIRECT_HEADER_BYTES, DIRECT_REQ_MAGIC_V2,
};
use sts_rust_engine::player::PotionId;
use sts_rust_engine::preview::{
    canonical_boss_idx, encode_unified_combat, encode_unified_combat_with_ctx, CombatRunContext,
    KIND_ROUTE_SUMMARY, UNIFIED_ROOM_BASE, UNIFIED_WIRE_BYTES,
};

#[test]
fn combat_run_context_matches_full_run_engine_bit_exact() {
    let mut eng = FullRunEngine::new_with_config(20261128, 5, true);
    eng.act = 2;
    eng.current_floor = 24;
    eng.gold = 312;
    eng.current_act_boss = "BronzeAutomaton".to_string();
    eng.player.has_ruby_key = true;
    eng.player.has_sapphire_key = true;
    eng.master_deck.push(Card::new(CardId::Corruption, true));
    eng.master_deck.push(Card::new(CardId::FeelNoPain, false));
    eng.phase = RunPhase::Battle;

    let mut game = Game::new_with_run_state_and_ascension(
        eng.master_deck.clone(),
        vec!["SnakePlant".to_string()],
        1.0,
        777,
        eng.player.relics.to_vec(),
        58,
        80,
        [Some(PotionId::FirePotion), None, None, None, None],
        3,
        1,
        2,
        0,
        0,
        4,
        1,
        15,
        5,
    );
    game.is_hard_or_boss = false;
    game.floors_to_boss = 0.5;

    let ctx = CombatRunContext::from_full_run(&eng);
    let f_eng = encode_unified_combat(&game, Some(&eng), 1);
    let f_ctx = encode_unified_combat_with_ctx(&game, Some(&ctx), None, 1);

    let mut b_eng = vec![0u8; UNIFIED_WIRE_BYTES];
    let mut b_ctx = vec![0u8; UNIFIED_WIRE_BYTES];
    assert_eq!(f_eng.write_public_to_bytes(&mut b_eng), UNIFIED_WIRE_BYTES);
    assert_eq!(f_ctx.write_public_to_bytes(&mut b_ctx), UNIFIED_WIRE_BYTES);
    assert_eq!(
        b_eng, b_ctx,
        "CombatRunContext public wire frame must be 100% bit-exact with FullRunEngine"
    );
}

#[test]
fn canonical_boss_idx_handles_live_sts_boss_keys() {
    assert_eq!(canonical_boss_idx("The Guardian"), 740);
    assert_eq!(canonical_boss_idx("TheGuardian"), 740);
    assert_eq!(canonical_boss_idx("Hexaghost"), 741);
    assert_eq!(canonical_boss_idx("Slime Boss"), 742);
    assert_eq!(canonical_boss_idx("Champ"), 743);
    assert_eq!(canonical_boss_idx("The Champ"), 743);
    assert_eq!(canonical_boss_idx("Automaton"), 744);
    assert_eq!(canonical_boss_idx("BronzeAutomaton"), 744);
    assert_eq!(canonical_boss_idx("Collector"), 745);
    assert_eq!(canonical_boss_idx("TheCollector"), 745);
    assert_eq!(canonical_boss_idx("Time Eater"), 746);
    assert_eq!(canonical_boss_idx("Awakened One"), 747);
    assert_eq!(canonical_boss_idx("Donu and Deca"), 748);
    assert_eq!(canonical_boss_idx("The Heart"), 749);
    assert_eq!(canonical_boss_idx("CorruptHeart"), 749);
    assert_eq!(canonical_boss_idx("SphericGuardian"), 750);
    assert_eq!(canonical_boss_idx(""), 750);
}

#[test]
fn direct_v3_binary_roundtrip_hydrates_combat_run_context() {
    let mut buf = vec![0u8; DIRECT_HEADER_BYTES];
    let write_str = |b: &mut Vec<u8>, s: &str| {
        let bytes = s.as_bytes();
        b.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        b.extend_from_slice(bytes);
    };
    // Relics (1)
    buf.extend_from_slice(&1u16.to_le_bytes());
    write_str(&mut buf, "Burning Blood");
    buf.extend_from_slice(&(-1i32).to_le_bytes());
    // Potions (1)
    buf.extend_from_slice(&1u16.to_le_bytes());
    write_str(&mut buf, "Block Potion");
    // Powers (0)
    buf.extend_from_slice(&0u16.to_le_bytes());
    // Hand (2)
    buf.extend_from_slice(&2u16.to_le_bytes());
    for cid in ["Strike_R", "Defend_R"] {
        write_str(&mut buf, cid);
        buf.extend_from_slice(&0i32.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
    }
    // Draw, Discard, Exhaust (empty)
    for _ in 0..3 {
        buf.extend_from_slice(&0u16.to_le_bytes());
    }
    // Monsters (1)
    buf.extend_from_slice(&1u16.to_le_bytes());
    write_str(&mut buf, "JawWorm");
    buf.extend_from_slice(&40i32.to_le_bytes());
    buf.extend_from_slice(&44i32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.push(1u8);
    write_str(&mut buf, "ATTACK");
    buf.extend_from_slice(&11i32.to_le_bytes());
    buf.extend_from_slice(&1i32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&1i32.to_le_bytes());
    buf.extend_from_slice(&(-1i32).to_le_bytes());
    buf.extend_from_slice(&(-1i32).to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // m_powers
    // V2 ext: times_damaged=2, stasis=0, misc=0
    buf.extend_from_slice(&2i32.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    // V3 trailer: gold=275, keys=ruby+sapphire (0x05), boss="Automaton", master_deck=2, n_routes=1
    buf.extend_from_slice(&275i32.to_le_bytes());
    buf.push(0x05u8);
    write_str(&mut buf, "Automaton");
    buf.extend_from_slice(&2u16.to_le_bytes());
    write_str(&mut buf, "Bash");
    buf.extend_from_slice(&1i32.to_le_bytes());
    buf.extend_from_slice(&(-99i32).to_le_bytes());
    write_str(&mut buf, "Demon Form");
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&(-99i32).to_le_bytes());
    buf.push(1u8); // n_routes
    buf.extend_from_slice(&KIND_ROUTE_SUMMARY.to_le_bytes());
    buf.extend_from_slice(&(UNIFIED_ROOM_BASE + 1).to_le_bytes());
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&1i32.to_le_bytes());
    for j in 0..24 {
        let fv: f32 = if j == 23 { 1.0 } else { j as f32 * 0.01 };
        buf.extend_from_slice(&fv.to_le_bytes());
    }

    let total_len = buf.len() as u32;
    buf[0..4].copy_from_slice(&DIRECT_REQ_MAGIC_V2.to_le_bytes());
    buf[4..8].copy_from_slice(&total_len.to_le_bytes());
    buf[8] = 3u8; // version 3
    buf[9] = 0x80u8; // FLAG_HAS_V2_EXT
    buf[10..12].copy_from_slice(&5u16.to_le_bytes()); // asc 5
    buf[12..16].copy_from_slice(&32i32.to_le_bytes());
    buf[16..24].copy_from_slice(&1234u64.to_le_bytes());
    buf[24..28].copy_from_slice(&22i32.to_le_bytes()); // floor 22
    buf[28..32].copy_from_slice(&2i32.to_le_bytes()); // act 2
    buf[32..36].copy_from_slice(&1i32.to_le_bytes()); // turn 1
    buf[44..48].copy_from_slice(&65i32.to_le_bytes());
    buf[48..52].copy_from_slice(&80i32.to_le_bytes());
    buf[56..60].copy_from_slice(&3i32.to_le_bytes());
    buf[60..64].copy_from_slice(&3i32.to_le_bytes());

    let (st, _, sims, _, ctx_opt) = parse_direct_request_ex(&buf).expect("V3 parse should succeed");
    assert_eq!(sims, 32);
    assert_eq!(st.act, 2);
    assert_eq!(st.floor, 22);
    assert_eq!(st.ascension_level, 5);
    let ctx = ctx_opt.expect("V3 must produce CombatRunContext");
    assert_eq!(ctx.act, 2);
    assert_eq!(ctx.floor, 22);
    assert_eq!(ctx.gold, 275);
    assert_eq!(ctx.keys, (true, false, true));
    assert_eq!(ctx.boss_name, "Automaton");
    assert_eq!(ctx.master_deck.len(), 2);
    assert_eq!(ctx.route_tok_ints[0][0], KIND_ROUTE_SUMMARY);
    assert_eq!(ctx.route_tok_ints[0][1], UNIFIED_ROOM_BASE + 1);

    let g = Game::from_sync_state(&st, 0);
    let sess = IsTreeSession::new_with_combat_ctx(g, Some(ctx), IsTreeConfig::default(), 42);
    let wire = sess.root_public_wire();
    assert_eq!(wire.len(), UNIFIED_WIRE_BYTES);
    let boss_vid = i32::from_le_bytes(wire[4..8].try_into().unwrap());
    let wire_mode = i32::from_le_bytes(wire[16388..16392].try_into().unwrap());
    assert_eq!(boss_vid, 744, "Automaton must encode as canonical boss id 744");
    assert_eq!(wire_mode, 1, "V3 CombatRunContext must emit mode=1 leaves");
}

#[test]
fn resource_delta_monotone_and_zero_on_heart_and_root() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Feed, false),
        Card::new(CardId::HandOfGreed, false),
    ];
    let mut g = Game::new_with_run_state_and_ascension(
        deck.clone(),
        vec!["JawWorm".to_string()],
        1.0,
        11,
        vec!["PenNib".to_string()],
        70,
        80,
        [Some(PotionId::CultistPotion), Some(PotionId::BlockPotion), None, None, None],
        8,
        0,
        0,
        0,
        0,
        0,
        0,
        15,
        0,
    );
    let meta = RootResourceMeta::capture(&g, None);
    // 1) Root state has exactly 0.0 delta
    assert!((compute_resource_delta(&g, &meta, false)).abs() < 1e-6);

    // 2) Drinking CultistPotion in hallway incurs negative delta, never enough to beat lethal survival (1.0)
    let mut g_used_pot = g.clone();
    g_used_pot.player.potions[0] = None;
    let d_pot = compute_resource_delta(&g_used_pot, &meta, false);
    assert!(d_pot < -0.05 && d_pot > -0.20, "unexpected potion delta: {d_pot}");

    // 3) Feed (+3 Max HP), Hand of Greed (+20 gold), PenNib==9 on terminal win give positive delta
    let mut g_grow = g.clone();
    g_grow.player.max_hp += 3;
    g_grow.player.gold_gained_in_combat += 20;
    g_grow.player.pen_nib_count = 9;
    let d_grow = compute_resource_delta(&g_grow, &meta, true);
    assert!(d_grow > 0.05, "Feed + HandOfGreed + PenNib=9 should be positive: {d_grow}");

    // 4) CorruptHeart final boss must have 0.0 resource penalty so AI spends everything to win
    let mut g_heart = Game::new(deck.clone(), vec!["CorruptHeart".to_string()], 1.0, 22, vec![]);
    g_heart.player.potions[0] = Some(PotionId::FairyInABottle);
    let heart_meta = RootResourceMeta::capture(&g_heart, None);
    assert!(heart_meta.is_final_boss);
    g_heart.player.potions[0] = None;
    assert_eq!(compute_resource_delta(&g_heart, &heart_meta, false), 0.0);

    // 4b) Audit regressions: Act-3 Mind Bloom (Act-1 Boss in Act 3) is NOT final boss;
    //     FairyInABottle penalty on Boss stays >= 0.15 (undiscounted); BloodPotion penalty > 0.050 HP value.
    let mut g_mb = Game::new(deck.clone(), vec!["TheGuardian".to_string()], 1.0, 23, vec![]);
    g_mb.player.potions[0] = Some(PotionId::FairyInABottle);
    g_mb.player.potions[1] = Some(PotionId::BloodPotion);
    let mb_ctx = CombatRunContext {
        act: 3,
        floor: 42,
        gold: 100,
        keys: (false, false, false),
        boss_name: "TimeEater".to_string(),
        ascension_level: 0,
        master_deck: deck.clone(),
        route_tok_ints: [[0; 4]; 7],
        route_tok_feats: [[0.0; 32]; 7],
        removal_count: 0,
        is_flame_elite: false,
        act3_second_boss_pending: false,
    };
    let mb_meta = RootResourceMeta::capture(&g_mb, Some(&mb_ctx));
    assert!(!mb_meta.is_final_boss, "Mind Bloom Act-1 Boss in Act 3 must NOT be is_final_boss");
    let mut g_pop_fairy = g_mb.clone();
    g_pop_fairy.player.potions[0] = None;
    let d_fairy = compute_resource_delta(&g_pop_fairy, &mb_meta, false);
    assert!(d_fairy <= -0.15, "FairyInABottle loss on non-final boss must exceed revive heal: {d_fairy}");
    let mut g_drink_blood = g_mb.clone();
    g_drink_blood.player.potions[1] = None;
    let d_blood = compute_resource_delta(&g_drink_blood, &mb_meta, false);
    assert!(d_blood <= -0.055, "BloodPotion loss must exceed 0.050 HP heal value: {d_blood}");

    // 5) IS-Tree with res_delta_scale=1.0 prefers non-potion lethal Strike over FirePotion lethal in hallway
    g.player.energy = 3;
    g.player.hand = smallvec::smallvec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    g.player.potions = [Some(PotionId::FirePotion), None, None, None, None];
    g.monsters[0].current_hp = 6;
    let mut cfg = IsTreeConfig::default();
    cfg.n_sims = 16;
    cfg.res_delta_scale = 1.0;
    let mut sess = IsTreeSession::new(g, cfg, 77);
    let mut logits = vec![-20.0f32; ACTION_SPACE_SIZE];
    logits[0] = 0.45f32.ln(); // Strike_R lethal
    logits[50] = 0.45f32.ln(); // FirePotion lethal
    logits[ACTION_END_TURN] = 0.10f32.ln();
    sess.set_root_prior(&logits, 0.9).unwrap();
    while !sess.is_done() {
        let batch = sess.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        sess.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vec![0.8f32; k])
            .unwrap();
    }
    let res = sess.finish();
    assert_eq!(
        res.best_action, 0,
        "res_delta_scale=1.0 must prefer Strike_R (0) over wasting FirePotion (50) on equal lethal"
    );
}

#[test]
fn try_re_root_hits_on_deterministic_play_and_misses_on_turn_change() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut g = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 314, vec![]);
    g.player.energy = 3;
    g.player.hand = smallvec::smallvec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ];
    g.monsters[0].current_hp = 50;

    let mut cfg = IsTreeConfig::default();
    cfg.n_sims = 24;
    cfg.max_root_actions = 4;
    cfg.uncertainty_gate = 0.98;
    let mut sess = IsTreeSession::new(g.clone(), cfg, 1001);
    let root_logits = vec![0.0f32; ACTION_SPACE_SIZE];
    sess.set_root_prior(&root_logits, 0.5).unwrap();
    while !sess.is_done() {
        let batch = sess.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        sess.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vec![0.55f32; k])
            .unwrap();
    }
    let res1 = sess.finish();
    assert!(!res1.gate_skipped);
    let taken = if res1.best_action != ACTION_END_TURN {
        res1.best_action
    } else {
        0
    };

    // Deterministic play (Strike_R / Defend_R / Bash have no random draw) -> try_re_root must HIT!
    let mut g_next = g.clone();
    g_next.apply_action(taken);
    assert_eq!(g_next.turn, g.turn);
    let hit = sess.try_re_root(taken, g_next.clone(), &root_logits, 0.55, 24, 2002);
    assert!(hit, "deterministic intra-turn play must hit try_re_root");
    while !sess.is_done() {
        let batch = sess.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        sess.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vec![0.60f32; k])
            .unwrap();
    }
    let res2 = sess.finish();
    assert!(g_next.valid_actions().contains(&res2.best_action));
    assert!(res2.sims_executed > 0);

    // Cross-turn state must MISS cleanly
    let mut g_next_turn = g_next.clone();
    g_next_turn.apply_action(ACTION_END_TURN);
    assert_ne!(g_next_turn.turn, g_next.turn);
    let hit_turn = sess.try_re_root(ACTION_END_TURN, g_next_turn, &root_logits, 0.5, 24, 3003);
    assert!(!hit_turn, "cross-turn transition must miss try_re_root cleanly");

    // Retest R3: reuse_mode == 2 (`struct_only`) promotes expanded depth>=2 subtree while zeroing Round-0 CRN root Q stats
    let mut cfg2 = IsTreeConfig::default();
    cfg2.n_sims = 40;
    cfg2.max_root_actions = 4;
    cfg2.uncertainty_gate = 0.98;
    cfg2.reuse_mode = 2;
    let mut sess2 = IsTreeSession::new(g.clone(), cfg2, 4004);
    sess2.set_root_prior(&root_logits, 0.5).unwrap();
    while !sess2.is_done() {
        let batch = sess2.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        sess2.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vec![0.58f32; k])
            .unwrap();
    }
    let r2_first = sess2.finish();
    let act2 = if r2_first.best_action != ACTION_END_TURN {
        r2_first.best_action
    } else {
        0
    };
    let mut g_step2 = g.clone();
    g_step2.apply_action(act2);
    let hit_struct = sess2.try_re_root(act2, g_step2.clone(), &root_logits, 0.52, 32, 5005);
    assert!(hit_struct, "reuse_mode=2 struct_only must hit on deep deterministic subtree");
    // Root visits start cleanly at 0, so the search loop runs all fresh n_sims=32 rollouts symmetrically
    while !sess2.is_done() {
        let batch = sess2.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        sess2.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vec![0.61f32; k])
            .unwrap();
    }
    let r2_second = sess2.finish();
    assert!(
        r2_second.sims_executed >= 28 && r2_second.sims_executed <= 32,
        "struct_only re-root must run full fresh SH budget (~31/32 sims, got {})",
        r2_second.sims_executed
    );
    assert!(g_step2.valid_actions().contains(&r2_second.best_action));
}
