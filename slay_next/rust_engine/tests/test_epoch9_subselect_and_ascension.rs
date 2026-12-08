use rand_xoshiro::rand_core::SeedableRng;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::events::{EventId, GameEvent};
use sts_rust_engine::full_run::{
    DeckSelectKind, FullRunEngine, NeowOption, RunPhase, BOSS_RELIC_POOL,
};
use sts_rust_engine::game::{Game, PendingCombatSelectKind, ACTION_SPACE_SIZE};
use sts_rust_engine::is_tree_search::{IsTreeConfig, IsTreeSession};
use sts_rust_engine::map::{DungeonMap, RoomType};
use sts_rust_engine::monster::Monster;
use sts_rust_engine::player::PotionId;
use sts_rust_engine::preview::{
    encode_unified_combat, encode_unified_macro, preview_combat_candidate, DEC_COMBAT,
    DEC_COMBAT_SELECT, DEC_DECK_REMOVE, DEC_DECK_SELECT, DEC_NEOW, UNIFIED_N_CANDS,
};
use sts_rust_engine::shop::Shop;
use sts_rust_engine::SIM_VERSION;

#[test]
fn epoch9_sim_version_and_boss_relic_pool_22() {
    assert_eq!(SIM_VERSION, "epoch16-fidelity-flywheel");
    assert_eq!(BOSS_RELIC_POOL.len(), 22);
    assert!(BOSS_RELIC_POOL.contains(&"EmptyCage"));
    assert!(BOSS_RELIC_POOL.contains(&"SacredBark"));
}

#[test]
fn interactive_combat_select_all_seven_cards_and_is_tree() {
    // 1. TrueGrit+ exhausts chosen hand card
    let mut g = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 11, vec![]);
    g.enable_interactive_combat_select = true;
    g.player.energy = 3;
    g.player.hand = vec![
        Card::new(CardId::TrueGrit, true),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Wound, false),
    ]
    .into();
    g.apply_action(40); // Play TrueGrit+
    let ps = g.pending_select.as_ref().expect("TrueGrit+ must pause");
    assert_eq!(ps.kind, PendingCombatSelectKind::ExhaustFromHand);
    assert_eq!(ps.candidates, vec![0, 1]);
    assert_eq!(g.valid_actions(), vec![0, 1]);
    let uf = encode_unified_combat(&g, None, 1);
    assert_eq!(uf.decision_type, DEC_COMBAT_SELECT);
    assert_eq!(uf.cand_mask[0], 1.0);
    assert_eq!(uf.cand_mask[1], 1.0);
    g.apply_action(1); // Choose Wound at idx 1
    assert!(g.pending_select.is_none());
    assert_eq!(g.player.hand.len(), 1);
    assert_eq!(g.player.hand[0].id, CardId::Strike_R);
    assert_eq!(g.player.exhaust_pile.len(), 1);
    assert_eq!(g.player.exhaust_pile[0].id, CardId::Wound);

    // 2. BurningPact exhausts chosen card first, then draws
    let mut bp = Game::new(
        vec![Card::new(CardId::Bash, false), Card::new(CardId::ShrugItOff, false)],
        vec!["Cultist".to_string()],
        1.0,
        12,
        vec![],
    );
    bp.enable_interactive_combat_select = true;
    bp.player.energy = 3;
    bp.player.draw_pile = vec![Card::new(CardId::Bash, false), Card::new(CardId::ShrugItOff, false)].into();
    bp.player.hand = vec![
        Card::new(CardId::BurningPact, false),
        Card::new(CardId::Dazed, false),
        Card::new(CardId::Strike_R, false),
    ]
    .into();
    bp.apply_action(40);
    let ps = bp.pending_select.as_ref().expect("BurningPact must pause");
    assert_eq!(ps.kind, PendingCombatSelectKind::ExhaustFromHand);
    assert_eq!(ps.draw_after, 2);
    bp.apply_action(0); // Choose Dazed
    assert!(bp.pending_select.is_none());
    assert_eq!(bp.player.exhaust_pile[0].id, CardId::Dazed);
    assert_eq!(bp.player.hand.len(), 3); // Strike_R + 2 drawn cards

    // 3. Unupgraded Armaments upgrades chosen upgradable card in hand
    let mut arm = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 13, vec![]);
    arm.enable_interactive_combat_select = true;
    arm.player.energy = 3;
    arm.player.hand = vec![
        Card::new(CardId::Armaments, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Bash, false),
    ]
    .into();
    arm.apply_action(40);
    let ps = arm.pending_select.as_ref().expect("Armaments must pause");
    assert_eq!(ps.kind, PendingCombatSelectKind::UpgradeInHand);
    assert_eq!(ps.candidates, vec![0, 1]);
    arm.apply_action(1); // Choose Bash
    assert!(arm.pending_select.is_none());
    assert!(!arm.player.hand[0].upgraded);
    assert!(arm.player.hand[1].upgraded);

    // 4. Warcry draws first then puts chosen hand card on draw top
    let mut wc = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 14, vec![]);
    wc.enable_interactive_combat_select = true;
    wc.player.draw_pile = vec![Card::new(CardId::Defend_R, false)].into();
    wc.player.hand = vec![
        Card::new(CardId::Warcry, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Pain, false),
    ]
    .into();
    wc.apply_action(40);
    let ps = wc.pending_select.as_ref().expect("Warcry must pause");
    assert_eq!(ps.kind, PendingCombatSelectKind::PutHandOnDrawTop);
    // Test IsTreeSession over paused Warcry state
    let mut sess = IsTreeSession::new(
        wc.clone(),
        IsTreeConfig {
            n_sims: 8,
            uncertainty_gate: 0.99,
            ..Default::default()
        },
        99,
    );
    let logits = [0.0f32; ACTION_SPACE_SIZE];
    sess.set_root_prior(&logits, 0.5).unwrap();
    loop {
        let wires = sess.next_leaf_batch(8);
        if wires.is_empty() {
            break;
        }
        let k = wires.len();
        sess.apply_leaf_eval(&vec![0.0f32; k * UNIFIED_N_CANDS], &vec![0.5f32; k])
            .unwrap();
    }
    let res = sess.finish();
    assert!(res.best_action < wc.valid_actions().len());
    wc.apply_action(1); // Put Pain onto draw top
    assert_eq!(wc.player.draw_pile.last().unwrap().id, CardId::Pain);

    // 5. Headbutt non-lethal pauses; lethal skips pause
    let mut hb = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 15, vec![]);
    hb.enable_interactive_combat_select = true;
    hb.monsters[0].current_hp = 50;
    hb.player.discard_pile = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::HeavyBlade, true),
    ]
    .into();
    hb.player.hand = vec![Card::new(CardId::Headbutt, false)].into();
    hb.apply_action(0);
    assert_eq!(
        hb.pending_select.as_ref().unwrap().kind,
        PendingCombatSelectKind::PutDiscardOnDrawTop
    );
    hb.apply_action(1); // Choose HeavyBlade+
    assert_eq!(hb.player.draw_pile.last().unwrap().id, CardId::HeavyBlade);

    let mut hb_lethal = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 16, vec![]);
    hb_lethal.enable_interactive_combat_select = true;
    hb_lethal.monsters[0].current_hp = 5;
    hb_lethal.player.discard_pile = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ]
    .into();
    hb_lethal.player.hand = vec![Card::new(CardId::Headbutt, false)].into();
    hb_lethal.apply_action(0);
    assert!(hb_lethal.pending_select.is_none());
    assert!(hb_lethal.victory);

    // 6. Exhume picks chosen exhausted card (excluding other Exhumes)
    let mut ex = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 17, vec![]);
    ex.enable_interactive_combat_select = true;
    ex.player.energy = 3;
    ex.player.exhaust_pile = vec![
        Card::new(CardId::Exhume, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Offering, true),
    ]
    .into();
    ex.player.hand = vec![Card::new(CardId::Exhume, false)].into();
    ex.apply_action(40);
    let ps = ex.pending_select.as_ref().expect("Exhume must pause");
    assert_eq!(ps.kind, PendingCombatSelectKind::ExhumeFromExhaust);
    assert_eq!(ps.candidates, vec![1, 2]);
    ex.apply_action(1); // Choose Offering+
    assert_eq!(ex.player.hand[0].id, CardId::Offering);

    // 7. DualWield+ creates 2 copies of chosen Attack/Power
    let mut dw = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 18, vec![]);
    dw.enable_interactive_combat_select = true;
    dw.player.energy = 3;
    dw.player.hand = vec![
        Card::new(CardId::DualWield, true),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Inflame, true),
    ]
    .into();
    dw.apply_action(40);
    let ps = dw.pending_select.as_ref().expect("DualWield+ must pause");
    assert_eq!(ps.kind, PendingCombatSelectKind::DualWieldCopy);
    assert_eq!(ps.candidates, vec![0, 2]); // Strike_R (idx 0) and Inflame+ (idx 2)
    assert_eq!(ps.copy_count, 2);
    dw.apply_action(1); // Choose Inflame+
    assert_eq!(
        dw.player.hand.iter().filter(|c| c.id == CardId::Inflame).count(),
        3
    );
}

#[test]
fn sacred_bark_scales_combat_and_fairy_revive() {
    let mut g = Game::new(
        vec![],
        vec!["Cultist".to_string()],
        1.0,
        21,
        vec!["SacredBark".to_string()],
    );
    g.monsters[0].current_hp = 50;
    g.monsters[0].max_hp = 50;
    g.player.potions[0] = Some(PotionId::FirePotion);
    g.player.potions[1] = Some(PotionId::BlockPotion);
    g.player.potions[2] = Some(PotionId::StrengthPotion);

    let pv_fire = preview_combat_candidate(&g, 50);
    let pv_blk = preview_combat_candidate(&g, 55);
    assert!((pv_fire[0] - 40.0 / 50.0).abs() < 1e-5);
    assert!((pv_blk[4] - 24.0 / 50.0).abs() < 1e-5);

    g.apply_action(50); // FirePotion -> 40 dmg
    assert_eq!(g.monsters[0].current_hp, 10);
    g.apply_action(55); // BlockPotion -> 24 block
    assert_eq!(g.player.block, 24);
    g.apply_action(60); // StrengthPotion -> +4 str
    assert_eq!(g.player.strength, 4);

    // Fairy in a Bottle with Sacred Bark -> 60% of max HP
    let mut gf = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 22, vec!["SacredBark".to_string()]);
    gf.player.potions[0] = Some(PotionId::FairyInABottle);
    gf.player.current_hp = 5;
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(7);
    gf.player.take_damage_direct(20, &mut rng);
    assert_eq!(gf.player.current_hp, 48); // 60% of 80
}

#[test]
fn interactive_empty_cage_campfire_shop_and_neow() {
    // 1. Floor-0 Neow interactive flow + BossSwap
    let mut eng = FullRunEngine::new_with_config(101, 0, true);
    assert_eq!(eng.phase, RunPhase::Neow);
    assert_eq!(eng.neow_options.len(), 4);
    let nf = encode_unified_macro(&eng).0;
    assert_eq!(nf.decision_type, DEC_NEOW);
    assert_eq!(eng.neow_options[3], NeowOption::BossSwap);
    eng.execute_neow_choice(3); // BossSwap
    assert!(!eng.player.has_relic("BurningBlood"));
    // If EmptyCage or Astrolabe swapped in, DeckSelect runs first; otherwise Map directly
    while eng.phase == RunPhase::DeckSelect {
        let el = eng.deck_select_eligible_positions();
        eng.execute_deck_select_choice(el[0]);
    }
    assert_eq!(eng.phase, RunPhase::Map);

    // 2. EmptyCage via BossRelic opens DeckSelect (2 removals) then advances act
    let mut eng2 = FullRunEngine::new_with_config(102, 0, true);
    eng2.execute_neow_choice(0);
    while eng2.phase == RunPhase::DeckSelect {
        let el = eng2.deck_select_eligible_positions();
        eng2.execute_deck_select_choice(el[0]);
    }
    let init_deck = eng2.master_deck.len();
    eng2.phase = RunPhase::BossRelic;
    eng2.pending_boss_advance = Some(sts_rust_engine::full_run::BossAdvance::NextAct);
    eng2.current_boss_relics = vec!["EmptyCage".to_string(), "Sozu".to_string(), "RunicDome".to_string()];
    eng2.execute_boss_relic_choice(0);
    assert_eq!(eng2.phase, RunPhase::DeckSelect);
    assert_eq!(eng2.pending_deck_select.as_ref().unwrap().kind, DeckSelectKind::Purge);
    assert_eq!(eng2.pending_deck_select.as_ref().unwrap().remaining, 2);
    let df = encode_unified_macro(&eng2).0;
    assert_eq!(df.decision_type, DEC_DECK_REMOVE);
    let el1 = eng2.deck_select_eligible_positions();
    eng2.execute_deck_select_choice(el1[0]);
    assert_eq!(eng2.phase, RunPhase::DeckSelect);
    let el2 = eng2.deck_select_eligible_positions();
    eng2.execute_deck_select_choice(el2[0]);
    assert_eq!(eng2.master_deck.len(), init_deck - 2);
    assert_eq!(eng2.act, 2);
    assert_eq!(eng2.phase, RunPhase::Map);

    // 3. Campfire Smith opens DeckSelect and returns to Map
    eng2.phase = RunPhase::Campfire;
    eng2.execute_campfire_choice(1);
    assert_eq!(eng2.phase, RunPhase::DeckSelect);
    assert_eq!(eng2.pending_deck_select.as_ref().unwrap().kind, DeckSelectKind::Upgrade);
    let u_elig = eng2.deck_select_eligible_positions();
    eng2.execute_deck_select_choice(u_elig[0]);
    assert_eq!(eng2.phase, RunPhase::Map);
    assert!(eng2.master_deck[u_elig[0]].upgraded);

    // 4. Shop Purge opens DeckSelect and returns to Shop
    eng2.gold = 300;
    eng2.current_shop = Some(Shop::new(&eng2.player, 0, &mut eng2.rng));
    eng2.phase = RunPhase::Shop;
    assert!(eng2.execute_shop_action(7));
    assert_eq!(eng2.phase, RunPhase::DeckSelect);
    let p_elig = eng2.deck_select_eligible_positions();
    let pre_shop_len = eng2.master_deck.len();
    eng2.execute_deck_select_choice(p_elig[0]);
    assert_eq!(eng2.phase, RunPhase::Shop);
    assert_eq!(eng2.master_deck.len(), pre_shop_len - 1);
}

#[test]
fn full_a0_to_a20_ascension_scaling_and_feature_bit() {
    // A0 vs A20 unified encoding feature tok_feats[1][16]
    let eng0 = FullRunEngine::new_with_config(300, 0, true);
    let eng20 = FullRunEngine::new_with_config(300, 20, true);
    assert_eq!(encode_unified_macro(&eng0).0.tok_feats[1][16], 0.0);
    assert!((encode_unified_macro(&eng20).0.tok_feats[1][16] - 1.0).abs() < 1e-6);

    // A6/A10/A11/A14 starting invariants
    assert_eq!(eng20.player.max_hp, 75);
    assert_eq!(eng20.player.current_hp, 68);
    assert_eq!(eng20.player.potion_slots, 2);
    assert!(eng20.master_deck.iter().any(|c| c.id == CardId::AscendersBane));
    let mut eng20_belt = eng20.clone();
    eng20_belt.grant_relic("PotionBelt");
    assert_eq!(eng20_belt.player.max_potion_slots(), 4);

    // A1 elite quota > A0 elite quota
    let mut r0 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(55);
    let mut r1 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(55);
    let m0 = DungeonMap::generate_with_ascension(&mut r0, 15, 0);
    let m1 = DungeonMap::generate_with_ascension(&mut r1, 15, 1);
    let e0 = m0.nodes.iter().filter(|n| n.room_type == RoomType::Elite).count();
    let e1 = m1.nodes.iter().filter(|n| n.room_type == RoomType::Elite).count();
    assert!(e1 > e0, "A1 elites ({e1}) must exceed A0 ({e0})");

    // A9 + A19 CorruptHeart (800 HP, Beat of Death 2, Invincible 200)
    let mut mr = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(77);
    let heart0 = Monster::new_with_ascension("CorruptHeart", 1.0, 0, &mut mr);
    let mut mr2 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(77);
    let heart20 = Monster::new_with_ascension("CorruptHeart", 1.0, 20, &mut mr2);
    assert_eq!(heart0.max_hp, 750);
    assert_eq!(heart0.beat_of_death, 1);
    assert_eq!(heart0.invincible, 300);
    assert_eq!(heart20.max_hp, 800);
    assert_eq!(heart20.beat_of_death, 2);
    assert_eq!(heart20.invincible, 200);

    // A2/A17 Cultist gains Ritual (3 at A0, 4 at A2+, 5 at A17+) when Incantation executes;
    // Dark Strike base damage stays 6 across all ascensions (Ritual scaling, not Dark Strike).
    let mut g_c0 = Game::new_with_run_state_and_ascension(
        vec![], vec!["Cultist".to_string()], 1.0, 78, vec![], 80, 80, [None; 5], 0, 0, 0, 0, 0, 0, 0, 15, 0,
    );
    let mut g_c20 = Game::new_with_run_state_and_ascension(
        vec![], vec!["Cultist".to_string()], 1.0, 78, vec![], 80, 80, [None; 5], 0, 0, 0, 0, 0, 0, 0, 15, 20,
    );
    assert_eq!(g_c0.monsters[0].ritual, 0);
    assert_eq!(g_c20.monsters[0].ritual, 0);
    g_c0.run_monster_turn();
    g_c20.run_monster_turn();
    assert_eq!(g_c0.monsters[0].ritual, 3);
    assert_eq!(g_c20.monsters[0].ritual, 5);
    assert_eq!(g_c0.monsters[0].intent_damage, 6);
    assert_eq!(g_c20.monsters[0].intent_damage, 6);

    // A16 shop +10% cost applies to cards/relics/potions, NOT card removal (ShopScreen.java applyDiscount(_, false))
    let mut sr0 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(79);
    let mut sr16 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(79);
    let sh0 = Shop::new_with_ascension(&eng0.player, 0, 0, &mut sr0);
    let sh16 = Shop::new_with_ascension(&eng0.player, 0, 16, &mut sr16);
    assert!(sh16.red_cards[0].price > sh0.red_cards[0].price);
    assert_eq!(sh16.purge_cost, sh0.purge_cost);
    assert_eq!(sh16.purge_cost, 75);

    // A15 event costs
    let ev_ooze = GameEvent::from_id(EventId::ScrapOoze);
    let mut p0 = eng0.player.clone();
    let mut p15 = eng0.player.clone();
    let (mut d0, mut d15) = (eng0.master_deck.clone(), eng0.master_deck.clone());
    let (mut g0, mut g15) = (100, 100);
    let mut er0 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(80);
    let mut er15 = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(80);
    ev_ooze.resolve_choice_with_target_and_ascension(0, &mut p0, &mut d0, &mut g0, &mut er0, None, 0);
    ev_ooze.resolve_choice_with_target_and_ascension(0, &mut p15, &mut d15, &mut g15, &mut er15, None, 15);
    assert_eq!(eng0.player.current_hp - p0.current_hp, 3);
    assert_eq!(eng0.player.current_hp - p15.current_hp, 5);

    // A5 75% inter-act heal & A20 double Act-3 boss
    let mut run5 = FullRunEngine::new_with_config(403, 5, false);
    run5.player.current_hp = 40;
    run5.jump_to_act(2);
    assert_eq!(run5.player.current_hp, 70); // 40 + round(0.75 * 40) = 70

    let mut run20 = FullRunEngine::new_with_config(404, 20, false);
    run20.jump_to_boss(3, Some("TimeEater"));
    assert!(run20.act3_second_boss_pending.is_some());
    let first_name = run20.current_act_boss.clone();
    let second_name = run20.act3_second_boss_pending.clone().unwrap();
    assert_eq!(first_name, "TimeEater");
    assert_ne!(second_name, first_name);
    run20.resolve_battle_end(true, 40);
    // Still in Act 3 fighting the second boss!
    assert_eq!(run20.act, 3);
    assert_eq!(run20.phase, RunPhase::Battle);
    assert_eq!(run20.current_act_boss, second_name);
    assert!(run20.act3_second_boss_pending.is_none());
    run20.resolve_battle_end(true, 30);
    assert_eq!(run20.phase, RunPhase::Victory);

    // Check DEC_COMBAT baseline intact
    let gc = Game::new(vec![Card::new(CardId::Strike_R, false)], vec!["Cultist".to_string()], 1.0, 1, vec![]);
    assert_eq!(encode_unified_combat(&gc, None, 1).decision_type, DEC_COMBAT);
}

#[test]
fn sync_runic_dome_public_special_intent_preserves_hydrated_move_history() {
    use sts_rust_engine::sync::{SyncBattleState, SyncCard, SyncMonster, SyncPlayer};

    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 80,
            max_hp: 80,
            energy: 3,
            max_energy: 3,
            potions: vec![None; 3],
            relics: vec!["Runic Dome".to_string()],
            ..Default::default()
        },
        hand: vec![SyncCard {
            id: "Strike_R".to_string(),
            ..Default::default()
        }],
        monsters: vec![SyncMonster {
            name: "TheGuardian".to_string(),
            hp: 186,
            max_hp: 203,
            block: 6,
            alive: true,
            intent: "SLEEP".to_string(),
            move_id: -1,
            last_move_id: 3,
            second_last_move_id: 2,
            ..Default::default()
        }],
        turn: 2,
        rng_seed: 12345,
        floor: 16,
        act: 1,
        ..Default::default()
    };

    let g = Game::from_sync_state(&state, 0);
    assert_eq!(g.monsters[0].public_move_history(true), (3, 2));
}

#[test]
fn time_warp_defers_until_pending_combat_select_resolves() {
    let mut g = Game::new(vec![], vec!["TimeEater".to_string()], 1.0, 77, vec![]);
    g.enable_interactive_combat_select = true;
    g.monsters[0].time_warp = true;
    g.time_warp_count = 11;
    g.player.energy = 3;
    g.player.hand = vec![
        Card::new(CardId::TrueGrit, true),
        Card::new(CardId::Wound, false),
        Card::new(CardId::Strike_R, false),
    ]
    .into();
    let str_before = g.monsters[0].strength;
    g.apply_action(40); // Play TrueGrit+ as the 12th card -> opens ExhaustFromHand
    assert!(g.pending_select.is_some());
    assert_eq!(g.turn, 1, "turn must NOT end while pending_select is open");
    assert_eq!(g.monsters[0].strength, str_before);

    g.apply_action(0); // Choose Wound (cand 0) -> resolves selection AND then fires Time Warp
    assert!(g.pending_select.is_none());
    assert!(g.player.exhaust_pile.iter().any(|c| c.id == CardId::Wound));
    assert_eq!(g.turn, 2, "turn must advance once selection resolves");
    assert_eq!(g.time_warp_count, 0);
    assert_eq!(g.monsters[0].strength, str_before + 2);
}

#[test]
fn astrolabe_never_retransforms_newly_created_cards() {
    let mut eng = FullRunEngine::new_with_config(303, 0, true);
    eng.execute_neow_choice(0);
    while eng.phase == RunPhase::DeckSelect {
        let el = eng.deck_select_eligible_positions();
        eng.execute_deck_select_choice(el[0]);
    }
    eng.master_deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ];
    eng.phase = RunPhase::BossRelic;
    eng.pending_boss_advance = Some(sts_rust_engine::full_run::BossAdvance::NextAct);
    eng.current_boss_relics = vec!["Astrolabe".to_string(), "Sozu".to_string(), "RunicDome".to_string()];
    eng.execute_boss_relic_choice(0);
    assert_eq!(eng.phase, RunPhase::DeckSelect);
    for expected_rem in [3usize, 2, 1] {
        assert_eq!(eng.master_deck.len(), expected_rem, "newly created cards must be buffered until transform completes");
        eng.execute_deck_select_choice(0);
    }
    assert_eq!(eng.master_deck.len(), 3);
    assert!(eng.master_deck.iter().all(|c| c.upgraded));
    assert_eq!(eng.act, 2);
}

#[test]
fn sync_ascension_20_hydrates_potion_slots_and_heart_invincible_200() {
    use sts_rust_engine::sync::{SyncBattleState, SyncCard, SyncMonster, SyncPlayer};

    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 80,
            max_hp: 80,
            energy: 3,
            max_energy: 3,
            potions: vec![None; 3],
            ..Default::default()
        },
        hand: vec![SyncCard { id: "Strike_R".to_string(), ..Default::default() }],
        monsters: vec![SyncMonster {
            name: "CorruptHeart".to_string(),
            hp: 800,
            max_hp: 800,
            alive: true,
            intent: "DEBUFF".to_string(),
            powers: vec![("Invincible".to_string(), 200)],
            move_id: 3,
            last_move_id: -1,
            second_last_move_id: -1,
            ..Default::default()
        }],
        turn: 1,
        rng_seed: 99,
        floor: 56,
        act: 4,
        ascension_level: 20,
        ..Default::default()
    };
    let g = Game::from_sync_state(&state, 0);
    assert_eq!(g.ascension_level, 20);
    assert_eq!(g.player.max_potion_slots(), 2);
    assert_eq!(g.monsters[0].invincible_max, 200);
    let uf = encode_unified_combat(&g, None, 1);
    assert!((uf.tok_feats[1][16] - 1.0).abs() < 1e-6);
    assert!((uf.tok_feats[12][13] - 1.0).abs() < 1e-6);
}

#[test]
fn lagavulin_and_guardian_move_history_and_dome_resample_preservation() {
    use sts_rust_engine::monster::Intent;

    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(314);
    let mut lag = Monster::new("Lagavulin", 1.0, &mut rng);
    assert_eq!(lag.intent, Intent::Sleep);
    assert_eq!(lag.public_move_history(false).0, 5);
    assert_eq!(lag.move_idx, 0);

    lag.turn = 3;
    lag.roll_intent(80, &mut rng);
    assert_eq!(lag.intent, Intent::Attack);
    assert_eq!(lag.move_idx, 1);
    assert_eq!(lag.public_move_history(false).0, 3);

    lag.turn = 4;
    lag.roll_intent(80, &mut rng);
    assert_eq!(lag.intent, Intent::Attack);
    assert_eq!(lag.public_move_history(false), (3, 3));

    let mut g_lag = Game::new(
        vec![Card::new(CardId::Strike_R, false)],
        vec!["Lagavulin".to_string()],
        1.0,
        42,
        vec![],
    );
    g_lag.monsters[0] = lag.clone();
    g_lag.turn = 4;
    let uf_lag = encode_unified_combat(&g_lag, None, 1);
    assert!((uf_lag.tok_feats[12][30] - 1.0).abs() < 1e-6); // Predicts Siphon Soul (debuff = 1.0)

    lag.turn = 5;
    lag.roll_intent(80, &mut rng);
    assert_eq!(lag.intent, Intent::Debuff);
    assert_eq!(lag.public_move_history(false), (1, 3));

    // TheGuardian: open cycle 6 -> 2, mid-turn Close Up 1 -> defensive Roll 3 -> Twin Slam 4
    let mut guard = Monster::new("TheGuardian", 1.0, &mut rng);
    assert_eq!(guard.public_move_history(false).0, 6);
    let mut g_open = Game::new(vec![], vec!["TheGuardian".to_string()], 1.0, 43, vec![]);
    g_open.monsters[0] = guard.clone();
    g_open.turn = 1;
    let uf_g0 = encode_unified_combat(&g_open, None, 1);
    assert!((uf_g0.tok_feats[12][31] - (32.0 / 50.0)).abs() < 1e-6);

    guard.turn = 1;
    guard.roll_intent(80, &mut rng);
    assert_eq!(guard.public_move_history(false), (2, 6));
    let dealt = guard.take_damage(35);
    assert!(dealt >= 30);
    assert_eq!(guard.move_idx, 2);
    assert_eq!(guard.public_move_history(false), (1, 2));

    guard.turn = 2;
    guard.roll_intent(80, &mut rng);
    assert_eq!(guard.intent, Intent::Attack);
    assert_eq!(guard.public_move_history(false), (3, 1));

    guard.turn = 3;
    guard.roll_intent(80, &mut rng);
    assert_eq!(guard.intent, Intent::AttackBuff);
    assert_eq!(guard.public_move_history(false), (4, 3));

    // Byrd.flight and Transient.strength preserved across Dome resample_hidden_intent
    let mut byrd = Monster::new("Byrd", 1.0, &mut rng);
    let orig_flight = byrd.flight;
    assert!(orig_flight >= 3);
    byrd.take_damage(4);
    assert_eq!(byrd.flight, orig_flight - 1);
    byrd.resample_hidden_intent(&mut rng);
    assert_eq!(byrd.flight, orig_flight - 1);

    let mut transient = Monster::new("Transient", 1.0, &mut rng);
    transient.strength = -3;
    transient.resample_hidden_intent(&mut rng);
    assert_eq!(transient.strength, -3);
}

#[test]
fn interactive_events_deck_select_and_neow_drawbacks() {
    use sts_rust_engine::card::CardType;
    use sts_rust_engine::full_run::NeowDrawback;

    // 1. Interactive Duplicator enters DEC_DECK_SELECT (Duplicate) and duplicates chosen card
    let mut eng = FullRunEngine::new_with_config(202, 0, true);
    eng.execute_neow_choice(0);
    while eng.phase == RunPhase::DeckSelect {
        let el = eng.deck_select_eligible_positions();
        eng.execute_deck_select_choice(el[0]);
    }
    eng.master_deck.push(Card::new(CardId::Offering, true));
    let off_pos = eng.master_deck.len() - 1;
    let pre_len = eng.master_deck.len();
    eng.phase = RunPhase::Event;
    eng.current_event = Some(GameEvent::from_id(EventId::Duplicator));
    eng.execute_event_choice(0);
    assert_eq!(eng.phase, RunPhase::DeckSelect);
    assert_eq!(eng.pending_deck_select.as_ref().unwrap().kind, DeckSelectKind::Duplicate);
    assert_eq!(encode_unified_macro(&eng).0.decision_type, DEC_DECK_SELECT);
    eng.execute_deck_select_choice(off_pos);
    assert_eq!(eng.phase, RunPhase::Map);
    assert_eq!(eng.master_deck.len(), pre_len + 1);
    assert_eq!(eng.master_deck.last().unwrap().id, CardId::Offering);
    assert!(eng.master_deck.last().unwrap().upgraded);

    // 2. Interactive Designer Full Service (choice 2): removes chosen card + upgrades 1 card
    eng.gold = 200;
    eng.phase = RunPhase::Event;
    eng.current_event = Some(GameEvent::from_id(EventId::Designer));
    eng.execute_event_choice(2);
    assert_eq!(eng.gold, 110);
    assert_eq!(eng.phase, RunPhase::DeckSelect);
    let elig = eng.deck_select_eligible_positions();
    let pre_upg_cnt = eng.master_deck.iter().filter(|c| c.upgraded).count();
    let pre_des_len = eng.master_deck.len();
    eng.execute_deck_select_choice(elig[0]);
    assert_eq!(eng.phase, RunPhase::Map);
    assert_eq!(eng.master_deck.len(), pre_des_len - 1);
    assert_eq!(eng.master_deck.iter().filter(|c| c.upgraded).count(), pre_upg_cnt + 1);

    // 3. Interactive TheCleric A15 purge costs 75G and opens DeckSelect
    let mut eng15 = FullRunEngine::new_with_config(203, 15, true);
    eng15.phase = RunPhase::Event;
    eng15.gold = 100;
    eng15.current_event = Some(GameEvent::from_id(EventId::TheCleric));
    eng15.execute_event_choice(1);
    assert_eq!(eng15.gold, 25);
    assert_eq!(eng15.phase, RunPhase::DeckSelect);
    assert_eq!(eng15.pending_deck_select.as_ref().unwrap().kind, DeckSelectKind::Purge);

    // 4. Legacy interactive_unified=false still auto-resolves Duplicator to Map
    let mut legacy = FullRunEngine::new_with_config(204, 0, false);
    let leg_len = legacy.master_deck.len();
    legacy.phase = RunPhase::Event;
    legacy.current_event = Some(GameEvent::from_id(EventId::Duplicator));
    legacy.execute_event_choice(0);
    assert_eq!(legacy.phase, RunPhase::Map);
    assert_eq!(legacy.master_deck.len(), leg_len + 1);

    // 5. Neow option[2] drawbacks & rewards + unified feature encoding
    let mut seen_drawbacks = [false; 4];
    for s in 1..40u64 {
        let mut e = FullRunEngine::new_with_config(s, 0, true);
        assert_eq!(e.neow_options.len(), 4);
        assert_eq!(e.neow_drawbacks.len(), 4);
        assert_eq!(e.neow_drawbacks[0], NeowDrawback::None);
        assert_eq!(e.neow_drawbacks[1], NeowDrawback::None);
        assert_eq!(e.neow_drawbacks[3], NeowDrawback::None);
        let db = e.neow_drawbacks[2];
        assert_ne!(db, NeowDrawback::None);
        let nf = encode_unified_macro(&e).0;
        assert_eq!(nf.tok_ints[31][3], db.code());
        assert_eq!(nf.cand_feats[2][6], 1.0);
        assert_eq!(nf.cand_feats[2][1 + db.code() as usize], 1.0);
        let pre_max = e.player.max_hp;
        let pre_hp = e.player.current_hp;
        let pre_curses = e.master_deck.iter().filter(|c| c.id.card_type() == CardType::Curse).count();
        let opt2 = e.neow_options[2];
        e.execute_neow_choice(2);
        match db {
            NeowDrawback::LoseMaxHp => {
                assert!(e.player.max_hp < pre_max);
                seen_drawbacks[0] = true;
            }
            NeowDrawback::TakeDamage => {
                assert!(e.player.current_hp < pre_hp);
                seen_drawbacks[1] = true;
            }
            NeowDrawback::LoseAllGold => {
                assert_ne!(opt2, NeowOption::TwoFiftyGold);
                assert_eq!(e.gold, 0);
                seen_drawbacks[2] = true;
            }
            NeowDrawback::GainCurse => {
                let post_curses = e.master_deck.iter().filter(|c| c.id.card_type() == CardType::Curse).count();
                assert_eq!(post_curses, pre_curses + 1);
                seen_drawbacks[3] = true;
            }
            NeowDrawback::None => unreachable!(),
        }
        while e.phase == RunPhase::DeckSelect {
            let el = e.deck_select_eligible_positions();
            e.execute_deck_select_choice(el[0]);
        }
        assert_eq!(e.phase, RunPhase::Map);
    }
    assert!(seen_drawbacks.iter().all(|&b| b), "All 4 Neow drawbacks must appear");
}
