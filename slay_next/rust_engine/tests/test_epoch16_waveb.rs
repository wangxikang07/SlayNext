//! Wave B Integration Tests:
//!   1. `is_act3_boss_species` & `is_final_boss_combat` (Act 3 Mind Bloom, A20 Boss #1 vs #2, keys, CorruptHeart).
//!   2. V4 `0x53545334` trailer roundtrip in `parse_direct_request_ex` + backward-compat V3 without magic.
//!   3. `s_post_ref` canonical Markov invariance + `s_post_actual` post-combat parity vs `FullRunEngine::resolve_battle_end`
//!      (MeatOnTheBone -> BurningBlood -> FruitJuice, MagicFlower, MarkOfTheBloom, SmokeBomb, FlameElite, HandOfGreed, Act 3->4).
//!   4. `IsTreeSession` with `unified_vpub_terminal=true` (`max_batch=1` & `max_batch=32` same-wave `WonTerminal`,
//!      depth>=2 internal `WonTerminal`, loss=0.0, final boss=1.0, mode=0 fallback, `try_re_root` preserving `v_ref`, `gate_temp`).

use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::full_run::FullRunEngine;
use sts_rust_engine::game::{Game, ACTION_END_TURN, ACTION_SPACE_SIZE};
use sts_rust_engine::is_tree_search::{IsTreeConfig, IsTreeSession, RootResourceMeta};
use sts_rust_engine::jni_bridge::{
    parse_direct_request_ex, DIRECT_HEADER_BYTES, DIRECT_REQ_MAGIC_V2,
};
use sts_rust_engine::player::PotionId;
use sts_rust_engine::preview::{
    act4_entry_route_summary_tokens, encode_post_combat_actual_frame,
    encode_post_combat_macro_proxy, encode_post_combat_ref_frame, encode_unified_macro,
    is_act3_boss_species, is_final_boss_combat, CombatRunContext, PostCombatProxySpec,
    DEC_CARD_REWARD, DEC_MAP, KIND_POTION, UNIFIED_WIRE_BYTES,
};

fn make_ctx(
    act: usize,
    floor: usize,
    gold: i32,
    keys: (bool, bool, bool),
    boss_name: &str,
    ascension_level: u8,
    master_deck: Vec<Card>,
) -> CombatRunContext {
    CombatRunContext {
        act,
        floor,
        gold,
        keys,
        boss_name: boss_name.to_string(),
        ascension_level,
        master_deck,
        route_tok_ints: [[0; 4]; 7],
        route_tok_feats: [[0.0; 32]; 7],
        removal_count: 1,
        is_flame_elite: false,
        act3_second_boss_pending: false,
    }
}

fn wire_dec_type(wire: &[u8]) -> i64 {
    i32::from_le_bytes(wire[16392..16396].try_into().unwrap()) as i64
}

fn wire_gf(wire: &[u8], idx: usize) -> f32 {
    let off = 576 + idx * 4;
    f32::from_le_bytes(wire[off..off + 4].try_into().unwrap())
}

fn wire_tok_int(wire: &[u8], slot: usize, col: usize) -> i32 {
    let off = (slot * 4 + col) * 4;
    i32::from_le_bytes(wire[off..off + 4].try_into().unwrap())
}

fn wire_boss_vid(wire: &[u8]) -> i32 {
    wire_tok_int(wire, 0, 1)
}

fn decode_wire_pool_relics(wire: &[u8]) -> Vec<(i32, f32)> {
    let ids_off = 5184 + 4 * 48 * 4;
    let feats_off = 6144 + 4 * 48 * 4 * 4;
    let mut out = Vec::new();
    for i in 0..48 {
        let id = i32::from_le_bytes(wire[ids_off + i * 4..ids_off + (i + 1) * 4].try_into().unwrap());
        if id > 0 {
            let f0 = f32::from_le_bytes(
                wire[feats_off + i * 16..feats_off + i * 16 + 4].try_into().unwrap(),
            );
            out.push((id, f0));
        }
    }
    out
}

fn build_v3_packet(
    act: i32,
    floor: i32,
    asc: u16,
    boss_name: &str,
    keys_mask: u8,
    master_cards: &[(&str, i32)],
    v4_trailer: Option<(i32, u8, u8, &[(i16, i16)])>,
) -> Vec<u8> {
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
    // Potions (0)
    buf.extend_from_slice(&0u16.to_le_bytes());
    // Powers (0)
    buf.extend_from_slice(&0u16.to_le_bytes());
    // Hand (1)
    buf.extend_from_slice(&1u16.to_le_bytes());
    write_str(&mut buf, "Strike_R");
    buf.extend_from_slice(&0i32.to_le_bytes());
    buf.extend_from_slice(&1i32.to_le_bytes());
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
    buf.extend_from_slice(&0u16.to_le_bytes());

    // V3 trailer
    buf.extend_from_slice(&310i32.to_le_bytes());
    buf.push(keys_mask);
    write_str(&mut buf, boss_name);
    buf.extend_from_slice(&(master_cards.len() as u16).to_le_bytes());
    for &(cid, upg) in master_cards {
        write_str(&mut buf, cid);
        buf.extend_from_slice(&upg.to_le_bytes());
        buf.extend_from_slice(&(-99i32).to_le_bytes());
    }
    buf.push(0u8); // n_routes

    if let Some((rem_cnt, is_flame, second_pending, ext_cards)) = v4_trailer {
        buf.extend_from_slice(&0x5354_5334i32.to_le_bytes());
        buf.extend_from_slice(&rem_cnt.to_le_bytes());
        buf.push(is_flame);
        buf.push(second_pending);
        buf.extend_from_slice(&(ext_cards.len() as u16).to_le_bytes());
        for &(tu, mc) in ext_cards {
            buf.extend_from_slice(&tu.to_le_bytes());
            buf.extend_from_slice(&mc.to_le_bytes());
        }
    }

    let total_len = buf.len() as u32;
    buf[0..4].copy_from_slice(&DIRECT_REQ_MAGIC_V2.to_le_bytes());
    buf[4..8].copy_from_slice(&total_len.to_le_bytes());
    buf[8] = 3u8; // version 3
    buf[9] = 0u8; // flags
    buf[10..12].copy_from_slice(&asc.to_le_bytes());
    buf[12..16].copy_from_slice(&16i32.to_le_bytes());
    buf[16..24].copy_from_slice(&777u64.to_le_bytes());
    buf[24..28].copy_from_slice(&floor.to_le_bytes());
    buf[28..32].copy_from_slice(&act.to_le_bytes());
    buf[32..36].copy_from_slice(&1i32.to_le_bytes());
    buf[44..48].copy_from_slice(&65i32.to_le_bytes());
    buf[48..52].copy_from_slice(&80i32.to_le_bytes());
    buf[56..60].copy_from_slice(&3i32.to_le_bytes());
    buf[60..64].copy_from_slice(&3i32.to_le_bytes());
    buf
}

#[test]
fn is_final_boss_combat_distinguishes_mind_bloom_a20_bosses_and_heart() {
    let deck = vec![Card::new(CardId::Strike_R, false); 5];

    // 1. Act-3 Mind Bloom ("TheGuardian", "Hexaghost", "SlimeBoss") even with TimeEater boss_name -> false
    for mb_boss in ["TheGuardian", "Hexaghost", "SlimeBoss"] {
        let g = Game::new(deck.clone(), vec![mb_boss.to_string()], 1.0, 1, vec![]);
        let ctx = make_ctx(3, 42, 100, (false, false, false), "TimeEater", 10, deck.clone());
        assert!(!is_act3_boss_species(&g.monsters, &ctx.boss_name));
        assert!(!is_final_boss_combat(&g, Some(&ctx)));
        assert!(!RootResourceMeta::capture(&g, Some(&ctx)).is_final_boss);
    }

    // 2. Act-3 Hallway/Elite with TimeEater boss_name -> false
    let g_hall = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 2, vec![]);
    let ctx_hall = make_ctx(3, 45, 100, (false, false, false), "TimeEater", 20, deck.clone());
    assert!(!is_act3_boss_species(&g_hall.monsters, &ctx_hall.boss_name));
    assert!(!is_final_boss_combat(&g_hall, Some(&ctx_hall)));

    // 3. A20 Act-3 Boss #1 (act3_second_boss_pending = true) -> NOT final boss even without keys!
    for b3 in ["TimeEater", "AwakenedOne", "Donu"] {
        let g_b1 = Game::new(deck.clone(), vec![b3.to_string()], 1.0, 3, vec![]);
        let mut ctx_b1 = make_ctx(3, 50, 200, (false, false, false), b3, 20, deck.clone());
        ctx_b1.act3_second_boss_pending = true;
        assert!(is_act3_boss_species(&g_b1.monsters, &ctx_b1.boss_name));
        assert!(
            !is_final_boss_combat(&g_b1, Some(&ctx_b1)),
            "A20 Boss #1 ({b3}) with second_boss_pending=true must NOT be final boss"
        );
        assert!(!RootResourceMeta::capture(&g_b1, Some(&ctx_b1)).is_final_boss);

        // 4. A20 Act-3 Boss #2 (act3_second_boss_pending = false): !all_keys => true, all_keys => false!
        ctx_b1.act3_second_boss_pending = false;
        assert!(
            is_final_boss_combat(&g_b1, Some(&ctx_b1)),
            "A20 Boss #2 ({b3}) without all keys MUST be final boss"
        );
        assert!(RootResourceMeta::capture(&g_b1, Some(&ctx_b1)).is_final_boss);

        ctx_b1.keys = (true, true, true);
        assert!(
            !is_final_boss_combat(&g_b1, Some(&ctx_b1)),
            "A20 Boss #2 ({b3}) with all 3 keys enters Act 4 so NOT final boss"
        );
    }

    // 5. CorruptHeart is always final boss regardless of keys or ctx
    let g_heart = Game::new(deck.clone(), vec!["CorruptHeart".to_string()], 1.0, 4, vec![]);
    let ctx_heart = make_ctx(4, 55, 200, (true, true, true), "CorruptHeart", 20, deck);
    assert!(is_final_boss_combat(&g_heart, None));
    assert!(is_final_boss_combat(&g_heart, Some(&ctx_heart)));
    assert!(RootResourceMeta::capture(&g_heart, Some(&ctx_heart)).is_final_boss);

    // 6. ctx == None fallback preserves asc < 20 check
    let mut g_a10 = Game::new(vec![], vec!["TimeEater".to_string()], 1.0, 5, vec![]);
    g_a10.ascension_level = 10;
    assert!(is_final_boss_combat(&g_a10, None));
    g_a10.ascension_level = 20;
    assert!(!is_final_boss_combat(&g_a10, None));
}

#[test]
fn direct_v4_trailer_roundtrips_and_preserves_v3_compat() {
    let cards = [("Searing Blow", 1), ("Ritual Dagger", 0), ("Bash", 1)];
    // V4 trailer with removal_count=4, is_flame_elite=1, act3_second_boss_pending=1, and extra deck metadata
    let ext = [(4i16, 0i16), (0i16, 31i16), (1i16, 0i16), (9i16, 99i16)]; // extra entry tests bounds safety
    let v4_buf = build_v3_packet(3, 50, 20, "TimeEater", 0x05, &cards, Some((4, 1, 1, &ext)));
    let (_st, _, _, _, ctx_opt) = parse_direct_request_ex(&v4_buf).expect("V4 parse must succeed");
    let ctx = ctx_opt.expect("V4 must produce CombatRunContext");
    assert_eq!(ctx.removal_count, 4);
    assert!(ctx.is_flame_elite);
    assert!(ctx.act3_second_boss_pending);
    assert_eq!(ctx.master_deck.len(), 3);
    assert_eq!(ctx.master_deck[0].id, CardId::SearingBlow);
    assert!(ctx.master_deck[0].upgraded);
    assert_eq!(ctx.master_deck[0].upgrade_count, 4);
    assert_eq!(ctx.master_deck[0].searing_blow_damage(), 34);
    assert_eq!(ctx.master_deck[2].upgrade_count, 1);

    // V3 without 0x53545334 magic defaults cleanly
    let v3_buf = build_v3_packet(2, 24, 10, "Automaton", 0x01, &cards, None);
    let (_st3, _, _, _, ctx3_opt) = parse_direct_request_ex(&v3_buf).expect("V3 without V4 trailer must parse");
    let ctx3 = ctx3_opt.unwrap();
    assert_eq!(ctx3.removal_count, 0);
    assert!(!ctx3.is_flame_elite);
    assert!(!ctx3.act3_second_boss_pending);
    assert_eq!(ctx3.master_deck[0].upgrade_count, 1);

    // Truncated V4 trailer fails explicitly
    let mut trunc = build_v3_packet(3, 50, 20, "TimeEater", 0x05, &cards, Some((2, 1, 0, &[(4, 0)])));
    trunc.truncate(trunc.len() - 4);
    let trunc_len = trunc.len() as u32;
    trunc[4..8].copy_from_slice(&trunc_len.to_le_bytes());
    assert!(parse_direct_request_ex(&trunc).is_err(), "truncated V4 trailer must return Err");
}

#[test]
fn post_combat_ref_invariance_and_actual_full_run_parity() {
    let deck = vec![Card::new(CardId::Strike_R, false); 6];
    let relics = vec![
        "PenNib".to_string(),
        "HappyFlower".to_string(),
        "IncenseBurner".to_string(),
        "Sundial".to_string(),
        "Nunchaku".to_string(),
        "InkBottle".to_string(),
        "BurningBlood".to_string(),
        "MeatOnTheBone".to_string(),
        "MagicFlower".to_string(),
    ];
    let ctx = make_ctx(2, 24, 210, (true, false, false), "Automaton", 10, deck.clone());
    let mut g1 = Game::new(deck.clone(), vec!["SnakePlant".to_string()], 1.0, 55, relics.clone());
    g1.player.max_hp = 80;
    g1.player.current_hp = 63;
    g1.player.potions = [None; 5];
    let f_ref1 = encode_post_combat_ref_frame(&g1, &ctx, 80);

    // Mutate hp, potions, and all 6 cyclic counters violently -> s_post_ref MUST be 100% bit-exact invariant!
    let mut g2 = g1.clone();
    g2.player.current_hp = 3;
    g2.player.potions = [
        Some(PotionId::FairyInABottle),
        Some(PotionId::FruitJuice),
        Some(PotionId::BloodPotion),
        Some(PotionId::FirePotion),
        Some(PotionId::BlockPotion),
    ];
    g2.player.pen_nib_count = 9;
    g2.player.pen_nib_active = true;
    g2.player.pen_nib_power = true;
    g2.player.happy_flower_counter = 2;
    g2.player.incense_burner_counter = 5;
    g2.player.sundial_counter = 2;
    g2.player.nunchaku_count = 9;
    g2.player.ink_bottle_count = 9;
    let f_ref2 = encode_post_combat_ref_frame(&g2, &ctx, 80);

    let mut b1 = vec![0u8; UNIFIED_WIRE_BYTES];
    let mut b2 = vec![0u8; UNIFIED_WIRE_BYTES];
    f_ref1.write_public_to_bytes(&mut b1);
    f_ref2.write_public_to_bytes(&mut b2);
    assert_eq!(b1, b2, "s_post_ref must be completely invariant to hp, potions, and 6 cyclic counters");
    assert!((wire_gf(&b1, 0) - 0.75).abs() < 1e-6);
    assert_eq!(f_ref1.priv_feats, [0.0f32; 48]);
    assert_eq!(f_ref1.cand_mask[0], 1.0);
    for slot in 17..22 {
        assert_eq!(wire_tok_int(&b1, slot, 0), 0, "s_post_ref potion slot {slot} must be empty");
    }
    for &(_, val) in &decode_wire_pool_relics(&b1) {
        assert_eq!(val, 0.0, "s_post_ref must zero all 6 cyclic relic counters");
    }

    // Parity against FullRunEngine::resolve_battle_end:
    // 1) MeatOnTheBone (40 <= 40, +18 w/ MagicFlower -> 58) BEFORE BurningBlood (+9 -> 67) + FruitJuice (+5 max_hp & +5 hp -> 72/85)
    let mut eng = FullRunEngine::new_with_config(20261203, 10, true);
    eng.act = 2;
    eng.current_floor = 24;
    eng.gold = 210;
    eng.removal_count = 1;
    eng.current_act_boss = "BronzeAutomaton".to_string();
    eng.player.max_hp = 80;
    eng.player.current_hp = 40;
    eng.player.relics = relics.clone().into();
    eng.player.potions = [Some(PotionId::FruitJuice), Some(PotionId::FirePotion), None, None, None];
    eng.start_battle(vec!["SnakePlant".to_string()]);
    let mut sim = eng.active_battle.as_ref().unwrap().clone();
    sim.victory = true;
    sim.player.current_hp = 40;
    sim.player.gold_gained_in_combat = 25; // e.g., Hand of Greed+
    let eng_ctx = CombatRunContext::from_full_run(&eng);
    let f_act = encode_post_combat_actual_frame(&sim, &eng_ctx);

    eng.active_battle.as_mut().unwrap().player.gold_gained_in_combat = 25;
    eng.resolve_battle_end(true, 40);
    assert_eq!(eng.player.max_hp, 85);
    assert_eq!(eng.player.current_hp, 72); // 40 -> +18 (Meat*1.5) = 58 -> +9 (Burn*1.5) = 67 -> +5 (FruitJuice) = 72
    let (f_macro, _) = encode_unified_macro(&eng);
    assert_eq!(f_act.decision_type, f_macro.decision_type);
    assert_eq!(f_act.tok_ints[0..29], f_macro.tok_ints[0..29]);
    assert!((f_act.tok_feats[0][0] - f_macro.tok_feats[0][0]).abs() < 1e-6);
    assert!((f_act.tok_feats[0][1] - f_macro.tok_feats[0][1]).abs() < 1e-6);
    assert!((f_act.tok_feats[0][2] - f_macro.tok_feats[0][2]).abs() < 1e-6);
    assert_eq!(f_act.tok_ints[17][0], 0, "FruitJuice must be consumed out of combat");
    assert_eq!(f_act.tok_ints[18][0], KIND_POTION, "FirePotion must remain in slot 1");
    assert!(f_act.tok_feats[0][27] > (210.0 / 500.0)); // includes +25 HandOfGreed gold

    // 2) MarkOfTheBloom blocks MeatOnTheBone, BurningBlood, and FruitJuice HP heal
    let mut sim_bloom = sim.clone();
    sim_bloom.player.relics.push("MarkOfTheBloom".to_string());
    let f_bloom = encode_post_combat_actual_frame(&sim_bloom, &eng_ctx);
    assert_eq!(f_bloom.tok_feats[0][2], 85.0 / 120.0); // FruitJuice max_hp still increases
    assert_eq!(f_bloom.tok_feats[0][1], 40.0 / 120.0); // HP stays strictly 40!

    // 3) SmokeBomb skips MeatOnTheBone & FlameElite emerald key, still heals BurningBlood & drinks FruitJuice, emits DEC_MAP
    let mut sim_smoke = sim.clone();
    sim_smoke.smoked = true;
    let mut ctx_flame = eng_ctx.clone();
    ctx_flame.is_flame_elite = true;
    let f_smoke = encode_post_combat_actual_frame(&sim_smoke, &ctx_flame);
    assert_eq!(f_smoke.decision_type, DEC_MAP);
    assert_eq!(f_smoke.tok_feats[0][30], 0.0, "SmokeBomb must NOT grant flame elite emerald key");
    assert_eq!(f_smoke.tok_feats[0][1], 54.0 / 120.0); // 40 + 9 (BurningBlood*1.5) + 5 (FruitJuice) = 54 (no MeatOnTheBone!)

    // FlameElite without SmokeBomb grants emerald key
    sim_smoke.smoked = false;
    let f_flame = encode_post_combat_actual_frame(&sim_smoke, &ctx_flame);
    assert_eq!(f_flame.tok_feats[0][30], 1.0, "Non-smoked FlameElite win must grant emerald key");

    // 4) Act 3 -> Act 4 transition heal parity vs FullRunEngine::resolve_battle_end
    let mut eng3 = FullRunEngine::new_with_config(20261204, 20, true);
    eng3.act = 3;
    eng3.current_floor = 50;
    eng3.player.has_ruby_key = true;
    eng3.player.has_emerald_key = true;
    eng3.player.has_sapphire_key = true;
    eng3.player.max_hp = 80;
    eng3.player.current_hp = 20;
    eng3.player.relics = Default::default();
    eng3.current_act_boss = "TimeEater".to_string();
    eng3.act3_second_boss_pending = None; // Boss #2 -> enters Act 4!
    let boss_idx = eng3.map.boss_node_idx;
    eng3.current_node_idx = Some(boss_idx);
    eng3.start_battle(vec!["TimeEater".to_string()]);
    let mut sim3 = eng3.active_battle.as_ref().unwrap().clone();
    sim3.victory = true;
    sim3.player.current_hp = 20;
    let ctx3 = CombatRunContext::from_full_run(&eng3);
    let f_a4_actual = encode_post_combat_actual_frame(&sim3, &ctx3);
    let f_a4_ref = encode_post_combat_ref_frame(&eng3.active_battle.as_ref().unwrap(), &ctx3, 80);

    eng3.resolve_battle_end(true, 20);
    assert_eq!(eng3.act, 4);
    assert_eq!(eng3.current_floor, 51);
    assert_eq!(eng3.player.current_hp, 65); // 20 + round(0.75 * 60) = 65
    let (f_a4_macro, _) = encode_unified_macro(&eng3);
    assert_eq!(f_a4_actual.decision_type, DEC_MAP);
    assert_eq!(f_a4_ref.decision_type, DEC_MAP);
    assert_eq!(f_a4_actual.tok_ints[0..29], f_a4_macro.tok_ints[0..29]);
    assert_eq!(f_a4_actual.tok_feats[22..29], f_a4_macro.tok_feats[22..29]);
    assert_eq!(f_a4_actual.tok_feats[22..29], act4_entry_route_summary_tokens().1);
    assert!((f_a4_actual.tok_feats[0][1] - 65.0 / 120.0).abs() < 1e-6);
    assert!((f_a4_ref.tok_feats[0][1] - 60.0 / 120.0).abs() < 1e-6);

    // 5) Shared proxy helper writes priv_feats ONLY when run_ctx is provided
    let (ri, rf) = act4_entry_route_summary_tokens();
    let f_priv = encode_post_combat_macro_proxy(&PostCombatProxySpec {
        decision_type: DEC_MAP,
        act: 4,
        floor: 51,
        gold: eng3.gold,
        removal_count: 0,
        keys: (true, true, true),
        boss_name: "CorruptHeart",
        ascension_level: 20,
        master_deck: &eng3.master_deck,
        player: &eng3.player,
        route_tok_ints: &ri,
        route_tok_feats: &rf,
        run_ctx: Some(&eng3),
    });
    assert_eq!(f_priv.priv_feats[47], 1.0);
}

#[test]
fn is_tree_unified_vpub_terminal_batches_ref_baseline_reroot_and_gate_temp() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ];
    let ctx = make_ctx(1, 5, 120, (false, false, false), "TheGuardian", 10, deck.clone());

    // Setup 1-turn lethal where Strike_R (0) wins keeping FirePotion, FirePotion (50) wins wasting it,
    // and Defend_R (41) stalls non-terminally.
    let mut g = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 17, vec![]);
    g.player.energy = 3;
    g.player.max_hp = 80;
    g.player.current_hp = 50; // distinct from RefBaseline 0.75 * 80 = 60
    g.player.hand = smallvec::smallvec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    g.player.potions[0] = Some(PotionId::FirePotion);
    g.monsters[0].current_hp = 6;
    g.monsters[0].intent_damage = 0;

    // 1. Both max_batch=1 and max_batch=32 must succeed and pick Strike_R (0) via V_pub(actual) - V_pub(ref)
    for &max_batch in &[1usize, 32usize] {
        let mut cfg = IsTreeConfig::default();
        cfg.n_sims = 12;
        cfg.max_root_actions = 4;
        cfg.uncertainty_gate = 0.99;
        cfg.unified_vpub_terminal = true;
        cfg.leaf_eval_mode = 1;

        let mut sess = IsTreeSession::new_with_combat_ctx(g.clone(), Some(ctx.clone()), cfg, 2026);
        let mut logits = vec![-20.0f32; ACTION_SPACE_SIZE];
        logits[0] = 0.30f32.ln();
        logits[50] = 0.55f32.ln(); // prior favors FirePotion, but V_macro must overturn it!
        logits[41] = 0.15f32.ln();
        sess.set_root_prior(&logits, 0.35).unwrap();

        let mut wave_idx = 0usize;
        let mut saw_ref_slot0 = false;
        let mut saw_won_in_first_wave = false;
        while !sess.is_done() {
            let batch = sess.next_leaf_batch(max_batch);
            if batch.is_empty() {
                break;
            }
            if wave_idx == 0 {
                assert_eq!(wire_dec_type(&batch[0]), DEC_CARD_REWARD);
                assert!((wire_gf(&batch[0], 0) - 0.75).abs() < 1e-6);
                saw_ref_slot0 = true;
                if max_batch == 32 && batch.len() > 1 {
                    saw_won_in_first_wave = batch[1..].iter().any(|w| wire_dec_type(w) == DEC_CARD_REWARD);
                }
            } else {
                // RefBaseline must NEVER be emitted twice
                assert!(
                    batch.iter().all(|w| wire_dec_type(w) != DEC_CARD_REWARD || wire_tok_int(w, 17, 0) != 0 || (wire_gf(w, 0) - 0.75).abs() > 1e-6),
                    "unexpected second RefBaseline frame on wave {wave_idx}"
                );
            }
            let k = batch.len();
            let flat_l = vec![0.0f32; k * ACTION_SPACE_SIZE];
            let mut vals = vec![0.0f32; k];
            for (i, w) in batch.iter().enumerate() {
                if wire_dec_type(w) == DEC_CARD_REWARD {
                    // Potion kept => 0.45; potion consumed (RefBaseline or FirePotion leaf) => 0.25
                    vals[i] = if wire_tok_int(w, 17, 0) == KIND_POTION { 0.45 } else { 0.25 };
                } else {
                    vals[i] = 0.35;
                }
            }
            sess.apply_leaf_eval(&flat_l, &vals).unwrap();
            wave_idx += 1;
        }
        assert!(saw_ref_slot0);
        if max_batch == 32 {
            assert!(saw_won_in_first_wave, "max_batch=32 must handle same-wave RefBaseline + WonTerminal");
        }
        let res = sess.finish();
        assert_eq!(res.sims_executed, 12, "RefBaseline must not consume sims_executed (max_batch={max_batch})");
        assert_eq!(res.best_action, 0, "must prefer Strike_R keeping FirePotion over FirePotion lethal");
        // Strike_R terminal value = 1.0 + (0.45 - 0.25) = 1.20
        assert!((res.root_q - 1.20).abs() < 1e-4, "expected root_q=1.20, got {}", res.root_q);
        assert_eq!(sess.v_ref(), Some(0.25));
    }

    // 1b. Clamping bounds [-0.45, +0.45] -> term_v in [0.55, 1.45]
    for &(v_ref_test, v_act_test, exp_q) in &[(0.10f32, 0.95f32, 1.45f32), (0.95f32, 0.10f32, 0.55f32)] {
        let mut cfg_c = IsTreeConfig::default();
        cfg_c.n_sims = 4;
        cfg_c.uncertainty_gate = 0.99;
        cfg_c.unified_vpub_terminal = true;
        let mut g_c = g.clone();
        g_c.player.potions = [None; 5];
        let mut sess_c = IsTreeSession::new_with_combat_ctx(g_c, Some(ctx.clone()), cfg_c, 333);
        let mut lc = vec![-20.0f32; ACTION_SPACE_SIZE];
        lc[0] = 0.0;
        lc[41] = -2.0;
        sess_c.set_root_prior(&lc, 0.5).unwrap();
        while !sess_c.is_done() {
            let batch = sess_c.next_leaf_batch(32);
            if batch.is_empty() { break; }
            let k = batch.len();
            let mut vals = vec![0.3f32; k];
            for (i, w) in batch.iter().enumerate() {
                if wire_dec_type(w) == DEC_CARD_REWARD {
                    vals[i] = if (wire_gf(w, 0) - 0.75).abs() < 1e-6 { v_ref_test } else { v_act_test };
                }
            }
            sess_c.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vals).unwrap();
        }
        let rc = sess_c.finish();
        assert_eq!(rc.best_action, 0);
        assert!((rc.root_q - exp_q).abs() < 1e-4, "clamp expected {exp_q}, got {}", rc.root_q);
    }

    // 2. Clamping [-0.45, +0.45] + loss terminal returns 0.0 without NN query
    let mut g_loss = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 18, vec![]);
    g_loss.player.energy = 0;
    g_loss.player.current_hp = 1;
    g_loss.player.hand = smallvec::smallvec![Card::new(CardId::Defend_R, false)];
    g_loss.monsters[0].current_hp = 40;
    g_loss.monsters[0].intent = sts_rust_engine::monster::Intent::Attack;
    g_loss.monsters[0].intent_damage = 25;
    g_loss.monsters[0].intent_hits = 1;
    let mut cfg_loss = IsTreeConfig::default();
    cfg_loss.n_sims = 4;
    cfg_loss.uncertainty_gate = 0.99;
    cfg_loss.unified_vpub_terminal = true;
    cfg_loss.auto_end_turn = false;
    let mut sess_loss = IsTreeSession::new_with_combat_ctx(g_loss, Some(ctx.clone()), cfg_loss, 99);
    let mut logits_end = vec![-20.0f32; ACTION_SPACE_SIZE];
    logits_end[ACTION_END_TURN] = 0.0;
    sess_loss.set_root_prior(&logits_end, 0.2).unwrap();
    // Single legal action gate-skips cleanly; test forced 2-action loss via Strike_R + EndTurn with 1 HP
    assert!(sess_loss.is_done());

    let mut g_loss2 = g.clone();
    g_loss2.player.potions = [None; 5];
    g_loss2.player.current_hp = 1;
    g_loss2.player.energy = 1;
    g_loss2.player.hand = smallvec::smallvec![Card::new(CardId::Strike_R, false)];
    g_loss2.monsters[0].current_hp = 100;
    g_loss2.monsters[0].intent = sts_rust_engine::monster::Intent::Attack;
    g_loss2.monsters[0].intent_damage = 30;
    g_loss2.monsters[0].intent_hits = 1;
    let mut cfg_loss2 = cfg_loss;
    cfg_loss2.auto_end_turn = true;
    let mut sess_l2 = IsTreeSession::new_with_combat_ctx(g_loss2, Some(ctx.clone()), cfg_loss2, 100);
    let mut l2 = vec![-20.0f32; ACTION_SPACE_SIZE];
    l2[0] = 0.0;
    l2[ACTION_END_TURN] = 0.0;
    sess_l2.set_root_prior(&l2, 0.2).unwrap();
    let b_l2 = sess_l2.next_leaf_batch(8);
    assert_eq!(b_l2.len(), 1, "only RefBaseline should be queued when all branches lose without NN");
    assert_eq!(wire_dec_type(&b_l2[0]), DEC_CARD_REWARD);
    sess_l2.apply_leaf_eval(&vec![0.0f32; ACTION_SPACE_SIZE], &[0.3f32]).unwrap();
    let res_l2 = sess_l2.finish();
    assert_eq!(res_l2.root_q, 0.0, "lost terminal branches must backprop exact 0.0");

    // 3. Final boss (CorruptHeart) returns exact 1.0 with zero NN queries for terminal or RefBaseline
    let mut g_heart = g.clone();
    g_heart.monsters[0].name = "CorruptHeart".into();
    g_heart.monsters[0].is_boss = true;
    g_heart.monsters[0].current_hp = 6;
    let ctx_heart = make_ctx(4, 55, 100, (true, true, true), "CorruptHeart", 20, deck.clone());
    let mut cfg_h = IsTreeConfig::default();
    cfg_h.n_sims = 8;
    cfg_h.uncertainty_gate = 0.99;
    cfg_h.unified_vpub_terminal = true;
    let mut sess_h = IsTreeSession::new_with_combat_ctx(g_heart, Some(ctx_heart), cfg_h, 55);
    let mut lh = vec![-20.0f32; ACTION_SPACE_SIZE];
    lh[0] = 0.0;
    lh[41] = 0.0;
    sess_h.set_root_prior(&lh, 0.5).unwrap();
    let bh = sess_h.next_leaf_batch(32);
    assert!(bh.iter().all(|w| wire_dec_type(w) != DEC_CARD_REWARD && wire_dec_type(w) != DEC_MAP));

    // 4. try_re_root preserves self.v_ref across deterministic intra-turn play
    let mut g_rr = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 314, vec![]);
    g_rr.player.energy = 3;
    g_rr.player.hand = smallvec::smallvec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ];
    g_rr.monsters[0].current_hp = 50;
    let mut cfg_rr = IsTreeConfig::default();
    cfg_rr.n_sims = 16;
    cfg_rr.max_root_actions = 4;
    cfg_rr.uncertainty_gate = 0.99;
    cfg_rr.unified_vpub_terminal = true;
    let mut sess_rr = IsTreeSession::new_with_combat_ctx(g_rr.clone(), Some(ctx.clone()), cfg_rr, 707);
    let l_rr = vec![0.0f32; ACTION_SPACE_SIZE];
    sess_rr.set_root_prior(&l_rr, 0.4).unwrap();
    while !sess_rr.is_done() {
        let batch = sess_rr.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        let mut vals = vec![0.42f32; k];
        for (i, w) in batch.iter().enumerate() {
            if wire_dec_type(w) == DEC_CARD_REWARD {
                vals[i] = 0.37;
            }
        }
        sess_rr.apply_leaf_eval(&vec![0.0f32; k * ACTION_SPACE_SIZE], &vals).unwrap();
    }
    assert_eq!(sess_rr.v_ref(), Some(0.37));
    let _ = sess_rr.finish();

    let mut g_rr_next = g_rr.clone();
    g_rr_next.apply_action(0); // deterministic Strike_R
    assert!(sess_rr.try_re_root(0, g_rr_next, &l_rr, 0.45, 16, 808));
    assert_eq!(sess_rr.v_ref(), Some(0.37), "try_re_root must preserve v_ref");
    let b_after_rr = sess_rr.next_leaf_batch(8);
    assert!(
        b_after_rr.iter().all(|w| wire_dec_type(w) != DEC_CARD_REWARD),
        "re-rooted session must reuse preserved v_ref without re-emitting RefBaseline"
    );

    // 5. gate_temp softens root logits above uncertainty_gate
    let mut cfg_hot = IsTreeConfig::default();
    cfg_hot.uncertainty_gate = 0.90;
    cfg_hot.gate_temp = 1.0;
    let mut l_conf = vec![-20.0f32; ACTION_SPACE_SIZE];
    l_conf[0] = 4.0;
    l_conf[41] = 1.0; // softmax ~ 0.9526 > 0.90 -> gate skips at temp=1.0
    let mut sess_t1 = IsTreeSession::new(g_rr.clone(), cfg_hot, 1);
    sess_t1.set_root_prior(&l_conf, 0.5).unwrap();
    assert!(sess_t1.is_gate_skipped());

    cfg_hot.gate_temp = 4.0; // scaled diff = 0.75 -> softmax ~ 0.679 < 0.90 -> search runs!
    let mut sess_t4 = IsTreeSession::new(g_rr, cfg_hot, 1);
    sess_t4.set_root_prior(&l_conf, 0.5).unwrap();
    assert!(!sess_t4.is_gate_skipped());

    // 6. Verify depth >= 2 internal WonTerminal queues s_post_actual and releases virtual_n cleanly,
    //    and leaf_eval_mode == 0 uses tactical HP heuristic without NN eval
    let mut g_d2 = Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 77, vec![]);
    g_d2.player.energy = 3;
    g_d2.player.max_hp = 80;
    g_d2.player.current_hp = 60;
    g_d2.player.hand = smallvec::smallvec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    g_d2.player.potions[0] = Some(PotionId::FirePotion);
    g_d2.monsters[0].current_hp = 12; // 2 Strikes kill at depth 2 (Strike 0 -> Strike 0)
    let mut cfg_d2 = IsTreeConfig::default();
    cfg_d2.n_sims = 24;
    cfg_d2.max_root_actions = 4;
    cfg_d2.uncertainty_gate = 0.99;
    cfg_d2.unified_vpub_terminal = true;
    let mut sess_d2 = IsTreeSession::new_with_combat_ctx(g_d2.clone(), Some(ctx.clone()), cfg_d2, 919);
    let mut l_d2 = vec![-20.0f32; ACTION_SPACE_SIZE];
    l_d2[0] = 0.0;
    l_d2[42] = 0.0;
    sess_d2.set_root_prior(&l_d2, 0.4).unwrap();
    let mut saw_d2_won_macro = false;
    while !sess_d2.is_done() {
        let batch = sess_d2.next_leaf_batch(8);
        if batch.is_empty() {
            break;
        }
        let k = batch.len();
        let mut flat_l = vec![-20.0f32; k * ACTION_SPACE_SIZE];
        let mut vals = vec![0.4f32; k];
        for (i, w) in batch.iter().enumerate() {
            flat_l[i * ACTION_SPACE_SIZE] = 0.0; // favor Strike_R inside tree
            if wire_dec_type(w) == DEC_CARD_REWARD {
                if wire_tok_int(w, 17, 0) == KIND_POTION {
                    saw_d2_won_macro = true;
                    vals[i] = 0.55;
                } else {
                    vals[i] = 0.30;
                }
            }
        }
        sess_d2.apply_leaf_eval(&flat_l, &vals).unwrap();
    }
    assert!(saw_d2_won_macro, "depth >= 2 WonTerminal must emit s_post_actual macro wire");
    let res_d2 = sess_d2.finish();
    assert_eq!(res_d2.sims_executed, 24);
    assert_eq!(res_d2.best_action, 0);

    cfg_d2.leaf_eval_mode = 0;
    let mut sess_m0 = IsTreeSession::new_with_combat_ctx(g, Some(ctx), cfg_d2, 920);
    let mut lm0 = vec![-20.0f32; ACTION_SPACE_SIZE];
    lm0[0] = 0.0;
    lm0[41] = 0.0;
    sess_m0.set_root_prior(&lm0, 0.5).unwrap();
    let bm0 = sess_m0.next_leaf_batch(32);
    assert!(bm0.iter().all(|w| wire_dec_type(w) != DEC_CARD_REWARD));

    // 7. Verify boss vid helper for Act 3->4 in V4 RefBaseline
    let mut g_a3 = g_d2;
    g_a3.monsters[0].name = "TimeEater".into();
    g_a3.monsters[0].is_boss = true;
    let ctx_a3 = make_ctx(3, 50, 100, (true, true, true), "TimeEater", 20, deck);
    let ref_a4 = encode_post_combat_ref_frame(&g_a3, &ctx_a3, 80);
    let mut buf_a4 = vec![0u8; UNIFIED_WIRE_BYTES];
    ref_a4.write_public_to_bytes(&mut buf_a4);
    assert_eq!(wire_boss_vid(&buf_a4), 749);
    assert_eq!(wire_dec_type(&buf_a4), DEC_MAP);
}

#[test]
fn post_combat_actual_includes_parasite_curse_and_searing_blow_action_key_keeps_upgrade_count() {
    use sts_rust_engine::is_tree_search::{action_semantic_key, ActionSemanticKey};
    use sts_rust_engine::preview::encode_post_combat_actual_frame;

    let mut deck = vec![Card::new(CardId::Strike_R, false); 4];
    let mut sb2 = Card::new(CardId::SearingBlow, true);
    sb2.upgrade_count = 2;
    let mut sb5 = Card::new(CardId::SearingBlow, true);
    sb5.upgrade_count = 5;
    let mut g = Game::new(vec![], vec!["WrithingMass".to_string()], 1.0, 42, vec![]);
    g.player.hand = vec![sb2, sb5].into();
    assert_ne!(action_semantic_key(&g, 0), action_semantic_key(&g, 4));
    match (action_semantic_key(&g, 0), action_semantic_key(&g, 4)) {
        (
            ActionSemanticKey::Card { upgrade_count: u2, .. },
            ActionSemanticKey::Card { upgrade_count: u5, .. },
        ) => {
            assert_eq!(u2, 2);
            assert_eq!(u5, 5);
        }
        other => panic!("expected Card keys, got {other:?}"),
    }

    // WrithingMass Parasite curse appended to pool 3 even if smoked, unless Omamori blocks it
    g.smoked = true;
    g.parasite_added = true;
    deck.push(Card::new(CardId::Defend_R, false));
    let ctx = make_ctx(3, 41, 100, (false, false, false), "TimeEater", 10, deck.clone());
    let f_clean = encode_post_combat_actual_frame(&Game::new(vec![], vec!["JawWorm".into()], 1.0, 1, vec![]), &ctx);
    let f_cursed = encode_post_combat_actual_frame(&g, &ctx);
    assert_eq!(f_cursed.pool_counts[3] as usize, deck.len() + 1);
    assert_ne!(f_cursed.pool_counts[3], f_clean.pool_counts[3]);
}
