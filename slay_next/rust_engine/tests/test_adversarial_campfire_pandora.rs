//! SlayNext Adversarial Stress Testing Suite: Campfire Relics, Pandora's Box & Macro Alignment
//!
//! Author: Challenger 1 (Empirical Challenger)
//! Mission: Adversarial verification of Girya, Peace Pipe, Shovel, Pandora's Box, and Macro Indexing.

use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::campfire::{Campfire, CampfireChoice};
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::game::Game;
use sts_rust_engine::player::Player;
use sts_rust_engine::sync::{hydrate_relic_counters, SyncBattleState, SyncCard, SyncMonster, SyncPlayer};

fn make_player_with_relics(relics: Vec<&str>) -> Player {
    let mut p = Player::new(80, vec![]);
    p.relics = relics.into_iter().map(|s| s.to_string()).collect();
    p
}

// =========================================================================
// 1. CAMPFIRE RELICS: GIRYA ADVERSARIAL STRESS TESTS
// =========================================================================

#[test]
fn test_adversarial_girya_cannot_lift_without_relic() {
    let mut p = Player::new(80, vec![]);
    assert!(!Campfire::can_lift(&p), "Cannot lift when Girya is not in relics");
    assert!(!Campfire::execute_lift(&mut p), "execute_lift must return false without Girya");
    assert_eq!(p.girya_counter, 0, "Counter must remain 0");

    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Campfire;
    let actions = engine.valid_macro_actions();
    assert!(!actions.contains(&3), "valid_macro_actions must NOT include Lift (3) without Girya");
}

#[test]
fn test_adversarial_girya_exact_3_lifts_and_hard_cap() {
    let mut p = make_player_with_relics(vec!["Girya"]);
    assert_eq!(p.girya_counter, 0);

    // Lift 1
    assert!(Campfire::can_lift(&p));
    assert!(Campfire::execute_lift(&mut p));
    assert_eq!(p.girya_counter, 1);

    // Lift 2
    assert!(Campfire::can_lift(&p));
    assert!(Campfire::execute_lift(&mut p));
    assert_eq!(p.girya_counter, 2);

    // Lift 3
    assert!(Campfire::can_lift(&p));
    assert!(Campfire::execute_lift(&mut p));
    assert_eq!(p.girya_counter, 3);

    // 4th to 10th attempts must strictly fail
    for attempt in 4..=10 {
        assert!(!Campfire::can_lift(&p), "can_lift must be false on attempt {}", attempt);
        assert!(!Campfire::execute_lift(&mut p), "execute_lift must return false on attempt {}", attempt);
        assert_eq!(p.girya_counter, 3, "girya_counter must be hard capped at 3");
    }
}

#[test]
fn test_adversarial_girya_combat_strength_step_by_step() {
    for lifts in 0..=3 {
        let mut p = make_player_with_relics(vec!["Girya"]);
        p.girya_counter = lifts;
        p.apply_relics_at_battle_start();
        assert_eq!(
            p.strength, lifts,
            "Player with {} Girya lifts must enter combat with exactly {} strength",
            lifts, lifts
        );
    }
}

#[test]
fn test_adversarial_girya_stacking_with_other_strength_relics() {
    let mut p = make_player_with_relics(vec![
        "Girya",
        "Vajra", // +1 Str
        "DuVuDoll", // +1 Str per curse in draw pile
    ]);
    p.girya_counter = 3;
    // Add 2 curses to draw pile
    p.draw_pile = vec![
        Card::new(CardId::Doubt, false),
        Card::new(CardId::Pain, false),
        Card::new(CardId::Strike_R, false),
    ].into();
    p.apply_relics_at_battle_start();

    // Total strength = 3 (Girya) + 1 (Vajra) + 2 (Du-Vu Doll) = 6
    assert_eq!(p.strength, 6, "Girya must stack additively with Vajra and DuVuDoll");
}

#[test]
fn test_adversarial_girya_snapshot_hydration() {
    // 1. Hydrate via helper function with counter = 2
    let mut p = make_player_with_relics(vec!["Girya"]);
    let counters = vec![("girya".to_string(), 2)];
    hydrate_relic_counters(&mut p, &counters);
    assert_eq!(p.girya_counter, 2, "Hydrated player must have girya_counter=2");
    p.apply_relics_at_battle_start();
    assert_eq!(p.strength, 2, "Hydrated player must apply girya strength in combat");

    // 2. Hydrate via SyncBattleState JSON relic string
    let sync_state = SyncBattleState {
        turn: 1,
        player: SyncPlayer {
            hp: 70,
            max_hp: 80,
            block: 5,
            energy: 3,
            max_energy: 3,
            powers: vec![],
            potions: vec![],
            relics: vec![
                r#"{"id":"Girya","counter":3}"#.to_string(),
            ],
        },
        hand: vec![SyncCard { id: "Strike_R".to_string(), upgraded: false, cost: Some(1), misc: 0, ..Default::default() }],
        draw_pool: vec![],
        discard: vec![],
        exhaust: vec![],
        monsters: vec![SyncMonster {
            name: "Cultist".to_string(),
            hp: 40,
            max_hp: 40,
            block: 0,
            alive: true,
            intent: "ATTACK".to_string(),
            intent_damage: 6,
            intent_hits: 1,
            intent_block: 0,
            intent_slimed: 0,
            powers: vec![],
            move_id: -1,
            last_move_id: -1,
            second_last_move_id: -1,
            stasis_card: None,
        }],
        rng_seed: 42,
        ..Default::default()
    };
    let mut game = Game::from_sync_state(&sync_state, 0);
    assert_eq!(game.player.girya_counter, 3, "Hydrated from sync_state must have girya_counter=3");
    // When battle start relic effects are applied, strength increases by girya_counter
    game.player.apply_relics_at_battle_start();
    assert_eq!(game.player.strength, 3, "Hydrated girya_counter applies 3 strength at battle start");

    // 3. Adversarial malformed counter > 3 must clamp to 3
    let mut p_bad = make_player_with_relics(vec!["Girya"]);
    let bad_counters = vec![("girya".to_string(), 999)];
    hydrate_relic_counters(&mut p_bad, &bad_counters);
    assert_eq!(p_bad.girya_counter, 3, "Malformed counter > 3 must clamp to 3");
}

#[test]
fn test_adversarial_girya_full_run_campfire_flow() {
    let mut engine = FullRunEngine::new(100);
    engine.player.relics.push("Girya".to_string());
    engine.player.current_hp = 80;
    engine.player.max_hp = 80;
    engine.phase = RunPhase::Campfire;

    // At full HP and girya_counter < 3, heuristic macro choice should pick Lift (3)
    let choice1 = engine.get_heuristic_macro_choice();
    assert_eq!(choice1, 3, "Heuristic choice should prioritize Lift (3) when healthy");

    engine.execute_campfire_choice(3);
    assert_eq!(engine.player.girya_counter, 1);

    // 2nd lift
    engine.phase = RunPhase::Campfire;
    engine.execute_campfire_choice(3);
    assert_eq!(engine.player.girya_counter, 2);

    // 3rd lift
    engine.phase = RunPhase::Campfire;
    engine.execute_campfire_choice(3);
    assert_eq!(engine.player.girya_counter, 3);

    // Now capped: valid_macro_actions must NO LONGER contain 3
    engine.phase = RunPhase::Campfire;
    let acts = engine.valid_macro_actions();
    assert!(!acts.contains(&3), "Lift (3) must vanish from valid_macro_actions once capped at 3");
}

// =========================================================================
// 2. CAMPFIRE RELICS: PEACE PIPE & UNPURGEABLE CURSES STRESS TESTS
// =========================================================================

#[test]
fn test_adversarial_peace_pipe_unpurgeable_curses_direct() {
    // The three canonical unpurgeable curses in Slay the Spire
    assert!(!Campfire::is_purgeable(CardId::AscendersBane));
    assert!(!Campfire::is_purgeable(CardId::CurseOfTheBell));
    assert!(!Campfire::is_purgeable(CardId::Necronomicurse));

    // All standard purgeable curses must return true
    let purgeable_curses = [
        CardId::Clumsy,
        CardId::Decay,
        CardId::Doubt,
        CardId::Injury,
        CardId::Normality,
        CardId::Pain,
        CardId::Parasite,
        CardId::Regret,
        CardId::Shame,
        CardId::Writhe,
    ];
    for &cid in &purgeable_curses {
        assert!(Campfire::is_purgeable(cid), "Curse {:?} should be purgeable", cid);
    }

    // Standard attacks/skills/powers must be purgeable
    assert!(Campfire::is_purgeable(CardId::Strike_R));
    assert!(Campfire::is_purgeable(CardId::Defend_R));
    assert!(Campfire::is_purgeable(CardId::Bash));
    assert!(Campfire::is_purgeable(CardId::DemonForm));
}

#[test]
fn test_adversarial_peace_pipe_deck_with_only_unpurgeable_curses() {
    let p = make_player_with_relics(vec!["PeacePipe"]);
    let mut deck = vec![
        Card::new(CardId::AscendersBane, false),
        Card::new(CardId::CurseOfTheBell, false),
        Card::new(CardId::Necronomicurse, false),
    ];

    // can_toke must be false because NO cards are purgeable
    assert!(!Campfire::can_toke(&p, &deck), "can_toke must be false when only unpurgeable curses exist");

    // best_toke_pos must be None
    assert_eq!(Campfire::best_toke_pos(&deck), None, "best_toke_pos must return None");

    // execute_toke must strictly reject removing unpurgeable cards
    assert!(!Campfire::execute_toke(&mut deck, 0), "Refuse to toke AscendersBane");
    assert_eq!(deck.len(), 3);
    assert!(!Campfire::execute_toke(&mut deck, 1), "Refuse to toke CurseOfTheBell");
    assert_eq!(deck.len(), 3);
    assert!(!Campfire::execute_toke(&mut deck, 2), "Refuse to toke Necronomicurse");
    assert_eq!(deck.len(), 3);

    // FullRunEngine valid_macro_actions must NOT contain 4 (Toke)
    let mut engine = FullRunEngine::new(42);
    engine.player = p;
    engine.master_deck = deck;
    engine.phase = RunPhase::Campfire;
    assert!(!engine.valid_macro_actions().contains(&4), "Toke (4) must be omitted from valid actions");
}

#[test]
fn test_adversarial_peace_pipe_toke_priority_order() {
    let p = make_player_with_relics(vec!["PeacePipe"]);
    let mut deck = vec![
        Card::new(CardId::Necronomicurse, false), // Unpurgeable (should never be toke'd)
        Card::new(CardId::Doubt, false),          // Priority 1: Harmful curse
        Card::new(CardId::Strike_R, false),       // Priority 2: Unupgraded Strike
        Card::new(CardId::Defend_R, false),       // Priority 3: Unupgraded Defend
        Card::new(CardId::Strike_R, true),        // Priority 4: Upgraded Strike
        Card::new(CardId::Defend_R, true),        // Priority 5: Upgraded Defend
        Card::new(CardId::Clumsy, false),         // Fallback: Ethereal curse
    ];

    // 1. Toke harmful curse Doubt
    assert_eq!(Campfire::best_toke_pos(&deck), Some(1));
    assert!(Campfire::execute_toke(&mut deck, 1));
    assert_eq!(deck.len(), 6);

    // 2. Toke unupgraded Strike_R (now at pos 1)
    assert_eq!(Campfire::best_toke_pos(&deck), Some(1));
    assert!(Campfire::execute_toke(&mut deck, 1));
    assert_eq!(deck.len(), 5);

    // 3. Toke unupgraded Defend_R (now at pos 1)
    assert_eq!(Campfire::best_toke_pos(&deck), Some(1));
    assert!(Campfire::execute_toke(&mut deck, 1));
    assert_eq!(deck.len(), 4);

    // 4. Toke upgraded Strike_R (now at pos 1)
    assert_eq!(Campfire::best_toke_pos(&deck), Some(1));
    assert!(Campfire::execute_toke(&mut deck, 1));
    assert_eq!(deck.len(), 3);

    // 5. Toke upgraded Defend_R (now at pos 1)
    assert_eq!(Campfire::best_toke_pos(&deck), Some(1));
    assert!(Campfire::execute_toke(&mut deck, 1));
    assert_eq!(deck.len(), 2);

    // 6. Toke Clumsy (at pos 1)
    assert_eq!(Campfire::best_toke_pos(&deck), Some(1));
    assert!(Campfire::execute_toke(&mut deck, 1));
    assert_eq!(deck.len(), 1);
    assert_eq!(deck[0].id, CardId::Necronomicurse);

    // 7. Only Necronomicurse remains: toke must be completely disabled
    assert_eq!(Campfire::best_toke_pos(&deck), None);
    assert!(!Campfire::can_toke(&p, &deck));
}

#[test]
fn test_adversarial_peace_pipe_empty_deck_safety() {
    let p = make_player_with_relics(vec!["PeacePipe"]);
    let mut deck = vec![];
    assert!(!Campfire::can_toke(&p, &deck));
    assert_eq!(Campfire::best_toke_pos(&deck), None);
    assert!(!Campfire::execute_toke(&mut deck, 0));
}

// =========================================================================
// 3. CAMPFIRE RELICS: SHOVEL EXHAUSTION & UNOWNED DIGGING
// =========================================================================

#[test]
fn test_adversarial_shovel_cannot_dig_without_relic() {
    let mut p = Player::new(80, vec![]);
    let pool = ["Vajra", "Anchor"];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    assert!(!Campfire::can_dig(&p));
    assert_eq!(Campfire::execute_dig(&mut p, &pool, &mut rng), None);
}

#[test]
fn test_adversarial_shovel_execute_dig_rolls_unowned() {
    let p = make_player_with_relics(vec!["Shovel", "Vajra"]);
    let pool = ["Vajra", "Anchor", "Torii"];

    // Execute 50 digs across fresh RNG seeds, assert Vajra is NEVER picked
    for seed in 1..=50 {
        let mut sim_p = p.clone();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let dug = Campfire::execute_dig(&mut sim_p, &pool, &mut rng);
        assert!(dug.is_some());
        let dug_name = dug.unwrap();
        assert_ne!(dug_name, "Vajra", "Must never roll already owned relic Vajra");
        assert!(dug_name == "Anchor" || dug_name == "Torii");
        assert!(sim_p.relics.contains(&dug_name));
    }
}

#[test]
fn test_adversarial_shovel_near_exhaustion_exact_relic() {
    let mut p = make_player_with_relics(vec!["Shovel", "Vajra", "Anchor"]);
    let pool = ["Vajra", "Anchor", "Torii"];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);

    // Exactly 1 unowned relic remains ("Torii")
    let dug = Campfire::execute_dig(&mut p, &pool, &mut rng);
    assert_eq!(dug, Some("Torii".to_string()));
    assert_eq!(p.relics.len(), 4);
}

#[test]
fn test_adversarial_shovel_full_exhaustion_fallback_no_panic() {
    // All relics owned
    let mut p = make_player_with_relics(vec!["Shovel", "Vajra", "Anchor", "Torii"]);
    let pool = ["Vajra", "Anchor", "Torii"];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);

    // Digging when all relics in pool are owned must fall back gracefully without panic
    let dug = Campfire::execute_dig(&mut p, &pool, &mut rng);
    assert!(dug.is_some(), "Fallback should return a relic from pool instead of panicking");
    let dug_name = dug.unwrap();
    assert!(pool.contains(&dug_name.as_str()));
}

#[test]
fn test_adversarial_shovel_empty_pool_no_panic() {
    let mut p = make_player_with_relics(vec!["Shovel"]);
    let pool: [&str; 0] = [];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(123);

    let dug = Campfire::execute_dig(&mut p, &pool, &mut rng);
    assert_eq!(dug, None, "Empty pool must return None without panicking");
}

#[test]
fn test_adversarial_full_run_shovel_mass_dig_stress() {
    let mut engine = FullRunEngine::new(42);
    engine.player.relics.push("Shovel".to_string());

    // Dig 100 times in a row through FullRunEngine::execute_campfire_choice(5)
    // TREASURE_RELICS has 53 relics, so 100 digs will completely exhaust the pool
    // and exercise the repeat-fallback loop guard.
    for _ in 0..100 {
        engine.phase = RunPhase::Campfire;
        engine.execute_campfire_choice(5);
        assert_eq!(engine.phase, RunPhase::Map);
    }
    assert!(engine.player.relics.len() > 50, "Player must successfully hold 50+ dug relics without panic");
}

// =========================================================================
// 4. CAMPFIRE MACRO ACTION INDEXING STRICT ALIGNMENT
// =========================================================================

#[test]
fn test_adversarial_campfire_macro_action_indexing_alignment() {
    // Java MacroEncoder.java:331-341:
    // RestOption   -> 0
    // SmithOption  -> 1
    // RecallOption -> 2
    // LiftOption   -> 3
    // TokeOption   -> 4
    // DigOption    -> 5

    assert_eq!(CampfireChoice::Rest as usize, 0);
    assert_eq!(CampfireChoice::Smith as usize, 1);
    assert_eq!(CampfireChoice::Recall as usize, 2);
    assert_eq!(CampfireChoice::Lift as usize, 3);
    assert_eq!(CampfireChoice::Toke as usize, 4);
    assert_eq!(CampfireChoice::Dig as usize, 5);

    let mut engine = FullRunEngine::new(12345);
    engine.player.relics.retain(|r| !r.contains("Coffee") && !r.contains("Fusion"));
    engine.player.relics.push("Girya".to_string());
    engine.player.relics.push("PeacePipe".to_string());
    engine.player.relics.push("Shovel".to_string());
    engine.player.current_hp = 50;
    engine.player.max_hp = 80;
    engine.phase = RunPhase::Campfire;

    let acts = engine.valid_macro_actions();
    // All 5 active options should be available
    assert!(acts.contains(&0), "Rest (0) must be available");
    assert!(acts.contains(&1), "Smith (1) must be available");
    assert!(acts.contains(&3), "Lift (3) must be available");
    assert!(acts.contains(&4), "Toke (4) must be available");
    assert!(acts.contains(&5), "Dig (5) must be available");

    // Hypothetical observation generation must not panic for any of these indices
    let obs0 = engine.get_hypothetical_campfire_obs(0);
    let obs1 = engine.get_hypothetical_campfire_obs(1);
    let obs3 = engine.get_hypothetical_campfire_obs(3);
    let obs4 = engine.get_hypothetical_campfire_obs(4);
    let obs5 = engine.get_hypothetical_campfire_obs(5);

    let expected_dim = sts_rust_engine::game::OBS_DIM;
    assert_eq!(obs0.len(), expected_dim);
    assert_eq!(obs1.len(), expected_dim);
    assert_eq!(obs3.len(), expected_dim);
    assert_eq!(obs4.len(), expected_dim);
    assert_eq!(obs5.len(), expected_dim);
}

// =========================================================================
// 5. PANDORA'S BOX DECK COUNT CONSERVATION & BOUNDARY TESTS
// =========================================================================

#[test]
fn test_adversarial_pandoras_box_zero_basic_cards() {
    let mut engine = FullRunEngine::new(101);
    engine.master_deck = vec![
        Card::new(CardId::Bash, true),
        Card::new(CardId::Carnage, false),
        Card::new(CardId::Uppercut, true),
        Card::new(CardId::DemonForm, false),
        Card::new(CardId::Disarm, false),
        Card::new(CardId::Shockwave, true),
        Card::new(CardId::Doubt, false),
        Card::new(CardId::Regret, false),
    ];
    let before_cards: Vec<CardId> = engine.master_deck.iter().map(|c| c.id).collect();
    let original_len = engine.master_deck.len();

    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), original_len, "Zero basic cards: deck count must remain identical");
    let after_cards: Vec<CardId> = engine.master_deck.iter().map(|c| c.id).collect();
    assert_eq!(before_cards, after_cards, "Deck contents should be unchanged when 0 basic cards present");
}

#[test]
fn test_adversarial_pandoras_box_all_basic_cards() {
    let mut engine = FullRunEngine::new(202);
    engine.master_deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let original_len = engine.master_deck.len();
    assert_eq!(original_len, 10);

    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), original_len, "All basic cards: deck count must remain strictly 10");
    let basic_count = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R || c.id == CardId::Defend_R).count();
    assert_eq!(basic_count, 0, "All 10 basic cards must be transformed");

    // Ensure all rolled cards are valid non-Unknown cards
    for card in &engine.master_deck {
        assert_ne!(card.id, CardId::Unknown, "Rolled card must not be Unknown");
    }
}

#[test]
fn test_adversarial_pandoras_box_upgraded_basic_cards() {
    let mut engine = FullRunEngine::new(303);
    engine.master_deck = vec![
        Card::new(CardId::Strike_R, true),
        Card::new(CardId::Strike_R, true),
        Card::new(CardId::Strike_R, true),
        Card::new(CardId::Defend_R, true),
        Card::new(CardId::Defend_R, true),
    ];
    let original_len = engine.master_deck.len();
    assert_eq!(original_len, 5);

    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), original_len, "Upgraded basic cards: deck count must remain strictly 5");
    let basic_count = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R || c.id == CardId::Defend_R).count();
    assert_eq!(basic_count, 0, "Upgraded Strikes and Defends must also be transformed");
}

#[test]
fn test_adversarial_pandoras_box_massive_mixed_deck() {
    let mut engine = FullRunEngine::new(404);
    let mut deck = Vec::with_capacity(150);

    // 30 unupgraded Strike_R
    for _ in 0..30 { deck.push(Card::new(CardId::Strike_R, false)); }
    // 20 upgraded Strike_R
    for _ in 0..20 { deck.push(Card::new(CardId::Strike_R, true)); }
    // 30 unupgraded Defend_R
    for _ in 0..30 { deck.push(Card::new(CardId::Defend_R, false)); }
    // 20 upgraded Defend_R
    for _ in 0..20 { deck.push(Card::new(CardId::Defend_R, true)); }
    // 50 non-basic cards
    for _ in 0..25 { deck.push(Card::new(CardId::Bash, false)); }
    for _ in 0..25 { deck.push(Card::new(CardId::Carnage, true)); }

    assert_eq!(deck.len(), 150);
    engine.master_deck = deck;

    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), 150, "150-card mixed deck must remain exactly 150 cards");
    let basic_count = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R || c.id == CardId::Defend_R).count();
    assert_eq!(basic_count, 0, "All 100 basic strikes and defends must be removed");
    let bash_count = engine.master_deck.iter().filter(|c| c.id == CardId::Bash).count();
    assert!(bash_count >= 25, "Original 25 Bash cards must be preserved");
    let carnage_count = engine.master_deck.iter().filter(|c| c.id == CardId::Carnage).count();
    assert!(carnage_count >= 25, "Original 25 Carnage cards must be preserved");
}

#[test]
fn test_adversarial_pandoras_box_empty_deck_safety() {
    let mut engine = FullRunEngine::new(505);
    engine.master_deck = vec![];

    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), 0, "Empty deck must remain empty without panic");
}

#[test]
fn test_adversarial_pandoras_box_cursed_key_interaction() {
    let mut engine = FullRunEngine::new(606);
    engine.player.relics.push("CursedKey".to_string());
    engine.master_deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let original_len = engine.master_deck.len();
    assert_eq!(original_len, 2);

    // Grant Pandora's Box while holding CursedKey:
    // 2 basic cards are transformed -> 2 cards
    // CursedKey only curses on non-boss chests, NOT on gaining relics.
    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), original_len, "CursedKey must not curse on boss relic gain");
    assert!(!engine.master_deck.iter().any(|c| c.id == CardId::Regret), "Regret must not be in deck");
    let basic_count = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R || c.id == CardId::Defend_R).count();
    assert_eq!(basic_count, 0, "Basic cards must still be transformed");
}
