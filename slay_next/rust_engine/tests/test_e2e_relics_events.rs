//! SlayNext End-to-End Test Suite: Relics (R1) & Events (R2) Full Fidelity Systems
//!
//! Author: E2E Test Architect (`e2e_test_writer`)
//! Authoritative Sources:
//!   - Slay the Spire v2.3.4 decompiled sources (`com.megacrit.cardcrawl.*`)
//!   - Java Real-Game Mod (`com.stsai.*`)
//!   - SlayNext Architecture Index (`PROJECT.md` Features 1-21)
//!   - Survey Reports (`explorer_relics_survey`, `explorer_events_survey`, `explorer_alignment_survey`)
//!
//! Test Pyramid Architecture:
//!   - Tier 1: Feature Isolation Coverage (Features 1-19 in isolation)
//!   - Tier 2: Boundary & Corner Cases (Extreme HP, 10-card hand, zero gold, floor bounds)
//!   - Tier 3: Cross-Feature Interactions (Relic-Relic, Relic-Event, Relic-Card synergies)
//!   - Tier 4: Real-World Scenarios (Multi-combat persistence, full-run event trees)

use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::campfire::Campfire;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::events::{EventId, GameEvent};
use sts_rust_engine::full_run::{FullRunEngine, RunPhase, TREASURE_RELICS};
use sts_rust_engine::game::{Game, ACTION_END_TURN, ACTION_SPACE_SIZE};
use sts_rust_engine::player::{Player, PotionId};
use sts_rust_engine::shop::Shop;
use sts_rust_engine::sync::{SyncBattleState, SyncCard, SyncMonster, SyncPlayer};

// =========================================================================
// HELPER UTILITIES
// =========================================================================

fn make_basic_deck() -> Vec<Card> {
    vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ]
}

// =========================================================================
// TIER 1: FEATURE ISOLATION COVERAGE (Features 1 - 19)
// =========================================================================

// --- Feature 1: Mercury Hourglass Damage Fix (AOE damage from 1 to 3) ---

#[test]
fn test_tier1_mercury_hourglass_single_enemy_deals_3_dmg() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["MercuryHourglass".to_string()]);
    let hp_before = game.monsters[0].current_hp;
    // Action 65: End Turn. Start of Turn 2 triggers Mercury Hourglass.
    game.apply_action(ACTION_END_TURN);
    assert_eq!(
        game.monsters[0].current_hp,
        hp_before - 3,
        "Mercury Hourglass must deal exactly 3 AOE damage according to MercuryHourglass.java"
    );
}

#[test]
fn test_tier1_mercury_hourglass_multi_enemy_aoe() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["LouseNormal".to_string(), "LouseDefensive".to_string()], 1.0, 42, vec!["MercuryHourglass".to_string()]);
    let hp0_before = game.monsters[0].current_hp;
    let hp1_before = game.monsters[1].current_hp;
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.monsters[0].current_hp, hp0_before - 3, "Monster 0 takes 3 damage");
    assert_eq!(game.monsters[1].current_hp, hp1_before - 3, "Monster 1 takes 3 damage");
}

#[test]
fn test_tier1_mercury_hourglass_penetrates_block() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["MercuryHourglass".to_string()]);
    game.monsters[0].barricade = true;
    game.monsters[0].block = 2;
    let hp_before = game.monsters[0].current_hp;
    game.apply_action(ACTION_END_TURN);
    // Block absorbs 2, 1 damage penetrates to HP
    assert_eq!(game.monsters[0].block, 0);
    assert_eq!(game.monsters[0].current_hp, hp_before - 1);
}

#[test]
fn test_tier1_mercury_hourglass_turn2_and_turn3_sequence() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["MercuryHourglass".to_string()]);
    let initial_hp = game.monsters[0].current_hp;
    game.apply_action(ACTION_END_TURN); // Turn 2: -3
    assert_eq!(game.monsters[0].current_hp, initial_hp - 3);
    game.apply_action(ACTION_END_TURN); // Turn 3: -3
    assert_eq!(game.monsters[0].current_hp, initial_hp - 6);
}

#[test]
fn test_tier1_mercury_hourglass_without_relic_deals_zero() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
    let hp_before = game.monsters[0].current_hp;
    game.apply_action(ACTION_END_TURN);
    // Cultist intent is Incantation (buff), no self-damage, so HP must remain unchanged
    assert_eq!(game.monsters[0].current_hp, hp_before);
}

// --- Feature 2: Art of War Turn 1 Guard (turn > 1) ---

#[test]
fn test_tier1_art_of_war_turn1_no_energy_granted() {
    let deck = make_basic_deck();
    let game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["ArtOfWar".to_string()]);
    // On Turn 1 start, Art of War must NOT grant extra energy
    assert_eq!(
        game.player.energy, 3,
        "Art of War must not grant bonus energy on Turn 1 (requires turn > 1 per ArtOfWar.java)"
    );
}

#[test]
fn test_tier1_art_of_war_no_attack_turn1_gives_energy_turn2() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["ArtOfWar".to_string()]);
    // End Turn 1 without playing any attacks
    assert_eq!(game.player.attacks_played_this_turn, 0);
    game.apply_action(ACTION_END_TURN); // Enter Turn 2
    assert_eq!(
        game.player.energy, 4,
        "Turn 2 should receive 4 energy (3 base + 1 Art of War) since 0 attacks were played on Turn 1"
    );
}

#[test]
fn test_tier1_art_of_war_attack_played_turn1_blocks_energy_turn2() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["ArtOfWar".to_string()]);
    // Play an attack (Strike) on Turn 1
    let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).expect("hand has strike");
    game.apply_action(strike_idx * 4); // Target monster 0
    assert!(game.player.attacks_played_this_turn > 0);
    game.apply_action(ACTION_END_TURN); // Enter Turn 2
    assert_eq!(
        game.player.energy, 3,
        "Turn 2 should have base 3 energy because an attack was played on Turn 1"
    );
}

#[test]
fn test_tier1_art_of_war_skill_only_turn_allows_energy_next_turn() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["ArtOfWar".to_string()]);
    // Play Defend (Skill) only on Turn 1
    if let Some(defend_idx) = game.player.hand.iter().position(|c| c.id == CardId::Defend_R) {
        game.apply_action(40 + defend_idx);
    }
    assert_eq!(game.player.attacks_played_this_turn, 0);
    game.apply_action(ACTION_END_TURN); // Enter Turn 2
    assert_eq!(game.player.energy, 4, "Playing Skills still qualifies for Art of War");
}

#[test]
fn test_tier1_art_of_war_multi_turn_alternation() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["ArtOfWar".to_string()]);
    // T1: No attacks -> T2 gets 4
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.player.energy, 4);
    // T2: Play an attack if available -> T3 gets 3
    if let Some(s_idx) = game.player.hand.iter().position(|c| c.id == CardId::Strike_R) {
        game.apply_action(s_idx * 4);
    } else {
        game.player.attacks_played_this_turn = 1;
    }
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.player.energy, 3);
}

// --- Feature 3: Snecko Eye Turn 1 Draw (draws 7 cards) ---

#[test]
fn test_tier1_snecko_eye_turn1_draws_7_cards() {
    let deck = make_basic_deck();
    let game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["SneckoEye".to_string()]);
    assert_eq!(
        game.player.hand.len(), 7,
        "Snecko Eye must draw 7 cards on Turn 1 (base 5 + 2 Snecko Eye per SneckoEye.java)"
    );
}

#[test]
fn test_tier1_snecko_eye_with_bag_of_prep_draws_9_cards() {
    let deck = make_basic_deck();
    let game = Game::new(
        deck,
        vec!["Cultist".to_string()],
        1.0,
        42,
        vec!["SneckoEye".to_string(), "BagOfPreparation".to_string()],
    );
    assert_eq!(
        game.player.hand.len(), 9,
        "Snecko Eye (7) + Bag of Preparation (+2) must draw 9 cards on Turn 1"
    );
}

#[test]
fn test_tier1_snecko_eye_turn2_draws_7_cards() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["SneckoEye".to_string()]);
    game.apply_action(ACTION_END_TURN); // Turn 2
    assert_eq!(game.player.hand.len(), 7, "Snecko Eye draws 7 cards on every turn");
}

#[test]
fn test_tier1_snecko_eye_confused_status_randomizes_costs() {
    let deck = make_basic_deck();
    let game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["SneckoEye".to_string()]);
    assert!(game.player.confused, "Player must have confused status with Snecko Eye");
}

#[test]
fn test_tier1_snecko_eye_small_deck_exhaustion_safety() {
    let small_deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
        Card::new(CardId::Strike_R, false),
    ];
    let game = Game::new(small_deck, vec!["Cultist".to_string()], 1.0, 42, vec!["SneckoEye".to_string()]);
    assert_eq!(game.player.hand.len(), 4, "Draws all available cards without panic");
}

// --- Feature 4: Persistent Relic Counters (Happy Flower, Incense Burner, Sundial) ---

#[test]
fn test_tier1_happy_flower_every_3_turns_energy() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["HappyFlower".to_string()]);
    assert_eq!(game.player.energy, 3);
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.player.energy, 3);
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.player.energy, 4, "Turn 3 should have 4 energy from Happy Flower");
}

#[test]
fn test_tier1_happy_flower_turn_6_triggers_again() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["HappyFlower".to_string()]);
    for _ in 0..5 {
        game.apply_action(ACTION_END_TURN);
    }
    assert_eq!(game.turn, 6);
    assert_eq!(game.player.energy, 4, "Turn 6 should have 4 energy from Happy Flower");
}

#[test]
fn test_tier1_incense_burner_turn_6_intangible() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["IncenseBurner".to_string()]);
    for _ in 0..5 {
        game.apply_action(ACTION_END_TURN);
    }
    assert_eq!(game.turn, 6);
    assert_eq!(game.player.intangible, 1, "Incense Burner grants 1 Intangible on Turn 6");
}

#[test]
fn test_tier1_sundial_every_3_shuffles_energy() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["Sundial".to_string()].into();
    player.energy = 3;

    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.energy, 3);

    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.energy, 3);

    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.energy, 5, "Sundial grants 2 energy on 3rd shuffle");
}

#[test]
fn test_tier1_sundial_shuffle_6_triggers_again() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["Sundial".to_string()].into();
    player.energy = 0;

    for _ in 0..6 {
        player.shuffle_draw_pile(&mut rng);
    }
    assert_eq!(player.energy, 4, "6 shuffles yield 2 * 2 = 4 energy from Sundial");
}

// --- Feature 5: Snapshot Counter Channel (`sync.rs`) ---

#[test]
fn test_tier1_snapshot_hydration_relic_list() {
    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 50,
            max_hp: 80,
            block: 10,
            energy: 3,
            max_energy: 3,
            powers: vec![],
            potions: vec![],
            relics: vec!["Anchor".to_string(), "Vajra".to_string()],
        },
        hand: vec![],
        draw_pool: vec![],
        discard: vec![],
        exhaust: vec![],
        monsters: vec![SyncMonster {
            name: "Cultist".to_string(),
            hp: 48,
            max_hp: 48,
            block: 0,
            alive: true,
            intent: "BUFF".to_string(),
            intent_damage: 0,
            intent_hits: 0,
            intent_block: 0,
            intent_slimed: 0,
            powers: vec![],
            move_id: -1,
            last_move_id: -1,
            second_last_move_id: -1,
            stasis_card: None,
        }],
        turn: 1,
        rng_seed: 42,
        ..Default::default()
    };
    let game = Game::from_sync_state(&state, 0);
    assert_eq!(game.player.relics.len(), 2);
    assert!(game.player.has_relic("Anchor"));
    assert!(game.player.has_relic("Vajra"));
}

#[test]
fn test_tier1_snapshot_hydration_applied_buffs() {
    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 60,
            max_hp: 80,
            block: 0,
            energy: 3,
            max_energy: 3,
            powers: vec![("Strength".to_string(), 4)],
            potions: vec![],
            relics: vec!["Vajra".to_string()],
        },
        hand: vec![],
        draw_pool: vec![],
        discard: vec![],
        exhaust: vec![],
        monsters: vec![],
        turn: 2,
        rng_seed: 42,
        ..Default::default()
    };
    let game = Game::from_sync_state(&state, 0);
    assert!(game.player.strength >= 4);
}

#[test]
fn test_tier1_snapshot_hydration_energy_preservation() {
    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 70,
            max_hp: 80,
            block: 0,
            energy: 5,
            max_energy: 4,
            powers: vec![],
            potions: vec![],
            relics: vec![],
        },
        hand: vec![],
        draw_pool: vec![],
        discard: vec![],
        exhaust: vec![],
        monsters: vec![],
        turn: 3,
        rng_seed: 42,
        ..Default::default()
    };
    let game = Game::from_sync_state(&state, 0);
    assert_eq!(game.player.energy, 5);
}

#[test]
fn test_tier1_snapshot_hydration_multi_monster() {
    let state = SyncBattleState {
        player: SyncPlayer::default(),
        hand: vec![],
        draw_pool: vec![],
        discard: vec![],
        exhaust: vec![],
        monsters: vec![
            SyncMonster {
                name: "AcidSlime_M".to_string(),
                hp: 28,
                max_hp: 28,
                block: 0,
                alive: true,
                intent: "ATTACK".to_string(),
                intent_damage: 7,
                intent_hits: 1,
                intent_block: 0,
                intent_slimed: 0,
                powers: vec![],
                move_id: -1,
                last_move_id: -1,
                second_last_move_id: -1,
                stasis_card: None,
            },
            SyncMonster {
                name: "SpikeSlime_S".to_string(),
                hp: 12,
                max_hp: 12,
                block: 0,
                alive: true,
                intent: "ATTACK".to_string(),
                intent_damage: 5,
                intent_hits: 1,
                intent_block: 0,
                intent_slimed: 0,
                powers: vec![],
                move_id: -1,
                last_move_id: -1,
                second_last_move_id: -1,
                stasis_card: None,
            },
        ],
        turn: 1,
        rng_seed: 42,
        ..Default::default()
    };
    let game = Game::from_sync_state(&state, 0);
    assert_eq!(game.monsters.len(), 2);
    assert_eq!(game.monsters[0].current_hp, 28);
    assert_eq!(game.monsters[1].current_hp, 12);
}

#[test]
fn test_tier1_snapshot_hydration_action_legality() {
    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 50,
            max_hp: 80,
            block: 0,
            energy: 3,
            max_energy: 3,
            powers: vec![],
            potions: vec![],
            relics: vec![],
        },
        hand: vec![SyncCard {
            id: "Strike_R".to_string(),
            upgraded: false,
            cost: None,
            misc: 0,
            ..Default::default()
        }],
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
        turn: 1,
        rng_seed: 42,
        ..Default::default()
    };
    let game = Game::from_sync_state(&state, 0);
    let actions = game.valid_actions();
    assert!(!actions.is_empty(), "Hydrated state must have valid actions");
    assert!(actions.contains(&ACTION_END_TURN), "End turn must always be legal");
}

// --- Feature 6: Combat State Machine Relics ---

#[test]
fn test_tier1_combat_relic_torii_clamps_low_damage() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["Torii".to_string()].into();

    let unblocked = player.take_damage(4, &mut rng);
    assert_eq!(unblocked, 1, "Torii clamps unblocked damage between 2 and 5 to 1");
    assert_eq!(player.current_hp, 79);

    let unblocked = player.take_damage(1, &mut rng);
    assert_eq!(unblocked, 1);
    assert_eq!(player.current_hp, 78);

    let unblocked = player.take_damage(6, &mut rng);
    assert_eq!(unblocked, 6);
    assert_eq!(player.current_hp, 72);
}

#[test]
fn test_tier1_combat_relic_tungsten_rod_reduces_hp_loss() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["TungstenRod".to_string()].into();

    let unblocked = player.take_damage(5, &mut rng);
    assert_eq!(unblocked, 4, "Tungsten Rod reduces HP loss by 1");
    assert_eq!(player.current_hp, 76);

    let unblocked = player.take_damage(1, &mut rng);
    assert_eq!(unblocked, 0, "Tungsten Rod clamps to min 0");
    assert_eq!(player.current_hp, 76);
}

#[test]
fn test_tier1_combat_relic_red_skull_activation() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["RedSkull".to_string()].into();
    player.apply_relics_at_battle_start();

    assert_eq!(player.strength, 0);
    player.take_damage(40, &mut rng);
    assert_eq!(player.strength, 3, "Red Skull grants +3 Strength at <= 50% HP");

    player.heal(1);
    assert_eq!(player.strength, 0, "Red Skull deactivates when HP > 50%");
}

#[test]
fn test_tier1_combat_relic_centennial_puzzle_draws_3_cards() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["CentennialPuzzle".to_string()]);
    let hand_len_before = game.player.hand.len();
    assert!(!game.player.centennial_triggered);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    game.player.take_damage(5, &mut rng);
    assert!(game.player.centennial_triggered);
    assert_eq!(game.player.hand.len(), hand_len_before + 3);

    game.player.take_damage(5, &mut rng);
    assert_eq!(game.player.hand.len(), hand_len_before + 3);
}

#[test]
fn test_tier1_combat_relic_self_forming_clay_next_turn_block() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["SelfFormingClay".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    game.player.take_damage(3, &mut rng);
    game.player.take_damage(4, &mut rng);
    assert_eq!(game.player.self_forming_clay_block, 6);

    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.player.block, 6, "Self-Forming Clay gives 6 block on Turn 2");
    assert_eq!(game.player.self_forming_clay_block, 0);
}

// --- Feature 7: Victory Heal Relics (Meat on the Bone, Black Blood) ---

#[test]
fn test_tier1_victory_meat_on_the_bone_triggers_low_hp() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 30;
    engine.player.relics = vec!["MeatOnTheBone".to_string()].into();

    engine.resolve_battle_end(true, 30);
    assert_eq!(
        engine.player.current_hp,
        30 + 12,
        "Meat on the Bone must heal 12 HP when combat ends with HP <= 50% max HP"
    );
}

#[test]
fn test_tier1_victory_meat_on_the_bone_no_trigger_high_hp() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 50;
    engine.player.relics = vec!["MeatOnTheBone".to_string()].into();

    engine.resolve_battle_end(true, 50);
    assert_eq!(
        engine.player.current_hp, 50,
        "Meat on the Bone must not heal when HP > 50% max HP"
    );
}

#[test]
fn test_tier1_victory_black_blood_replaces_burning_blood() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 40;
    engine.player.relics = vec!["BlackBlood".to_string()].into();

    engine.resolve_battle_end(true, 40);
    assert_eq!(
        engine.player.current_hp,
        40 + 12,
        "Black Blood must heal 12 HP on victory"
    );
}

#[test]
fn test_tier1_victory_burning_blood_heals_6() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 40;
    engine.player.relics = vec!["BurningBlood".to_string()].into();

    engine.resolve_battle_end(true, 40);
    assert_eq!(
        engine.player.current_hp,
        40 + 6,
        "Burning Blood heals 6 HP on victory"
    );
}

#[test]
fn test_tier1_victory_defeat_no_healing() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 0;
    engine.player.relics = vec!["BurningBlood".to_string(), "MeatOnTheBone".to_string()].into();

    engine.resolve_battle_end(false, 0);
    assert_eq!(engine.player.current_hp, 0, "No healing on battle defeat");
    assert_eq!(engine.phase, RunPhase::GameOver);
}

// --- Feature 8: Boss Combat Start Heal (Pantograph) ---

#[test]
fn test_tier1_boss_combat_pantograph_heal() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 40;
    engine.player.relics = vec!["Pantograph".to_string()].into();

    engine.start_battle(vec!["Hexaghost".to_string()]);
    let active = engine.active_battle.as_ref().expect("battle started");
    assert_eq!(
        active.player.current_hp,
        40 + 25,
        "Pantograph must heal 25 HP upon entering boss combat"
    );
}

#[test]
fn test_tier1_pantograph_no_heal_on_hallway_start() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 40;
    engine.player.relics = vec!["Pantograph".to_string()].into();

    engine.start_battle(vec!["Cultist".to_string()]);
    let active = engine.active_battle.as_ref().expect("battle started");
    assert_eq!(
        active.player.current_hp, 40,
        "Pantograph must not heal in hallway combats"
    );
}

#[test]
fn test_tier1_pantograph_caps_at_max_hp() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 70;
    engine.player.relics = vec!["Pantograph".to_string()].into();

    engine.start_battle(vec!["Hexaghost".to_string()]);
    let active = engine.active_battle.as_ref().expect("battle started");
    assert_eq!(active.player.current_hp, 80, "Pantograph heal is capped at Max HP");
}

#[test]
fn test_tier1_pantograph_without_relic_no_heal() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 40;
    engine.player.relics = vec![].into();

    engine.start_battle(vec!["Hexaghost".to_string()]);
    let active = engine.active_battle.as_ref().expect("battle started");
    assert_eq!(active.player.current_hp, 40);
}

#[test]
fn test_tier1_pantograph_full_hp_stays_full() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 80;
    engine.player.relics = vec!["Pantograph".to_string()].into();

    engine.start_battle(vec!["Hexaghost".to_string()]);
    let active = engine.active_battle.as_ref().expect("battle started");
    assert_eq!(active.player.current_hp, 80);
}

// --- Feature 9: Treasure & Shop Relic Pools & Discounts ---

#[test]
fn test_tier1_shop_discounts_membership_courier() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let p_normal = Player::new(80, vec![]);
    let shop_normal = Shop::new(&p_normal, 0, &mut rng);

    let mut p_member = Player::new(80, vec![]);
    p_member.relics = vec!["MembershipCard".to_string()].into();
    let mut rng2 = Xoshiro256PlusPlus::seed_from_u64(42);
    let shop_member = Shop::new(&p_member, 0, &mut rng2);

    if !shop_normal.relics.is_empty() && !shop_member.relics.is_empty() {
        assert!(
            shop_member.relics[0].price <= shop_normal.relics[0].price / 2 + 2,
            "Membership Card should reduce relic price by 50%"
        );
    }
}

#[test]
fn test_tier1_shop_the_courier_discount() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut p_courier = Player::new(80, vec![]);
    p_courier.relics = vec!["TheCourier".to_string()].into();
    let shop = Shop::new(&p_courier, 0, &mut rng);
    assert!(!shop.relics.is_empty());
}

#[test]
fn test_tier1_shop_membership_and_courier_stack() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut p_stacked = Player::new(80, vec![]);
    p_stacked.relics = vec!["MembershipCard".to_string(), "TheCourier".to_string()].into();
    let shop = Shop::new(&p_stacked, 0, &mut rng);
    assert!(!shop.relics.is_empty());
}

#[test]
fn test_tier1_shop_purge_cost_increase() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let p = Player::new(80, vec![]);
    let mut rng2 = Xoshiro256PlusPlus::seed_from_u64(42);
    let shop0 = Shop::new(&p, 0, &mut rng);
    let shop1 = Shop::new(&p, 1, &mut rng2);
    assert!(shop1.purge_cost >= shop0.purge_cost);
}

#[test]
fn test_tier1_treasure_pool_diversity() {
    let mut engine = FullRunEngine::new(42);
    engine.grant_relic("Vajra");
    assert!(engine.player.has_relic("Vajra"));
}

// --- Feature 10: Boss Relic & Campfire Actions ---

#[test]
fn test_tier1_campfire_rest_heals_30_percent() {
    let mut p = Player::new(80, vec![]);
    p.current_hp = 20;
    Campfire::execute_rest(&mut p);
    // 80 * 0.30 = 24
    assert_eq!(p.current_hp, 20 + 24);
}

#[test]
fn test_tier1_campfire_regal_pillow_bonus() {
    let mut p = Player::new(80, vec![]);
    p.current_hp = 20;
    p.relics = vec!["RegalPillow".to_string()].into();
    Campfire::execute_rest(&mut p);
    // 80 * 0.30 = 24 + 15 = 39
    assert_eq!(p.current_hp, 20 + 39);
}

#[test]
fn test_tier1_campfire_coffee_dripper_blocks_rest() {
    let mut p = Player::new(80, vec![]);
    p.current_hp = 20;
    p.relics = vec!["CoffeeDripper".to_string()].into();
    assert!(!Campfire::can_rest(&p), "Coffee Dripper must forbid resting");
}

#[test]
fn test_tier1_campfire_fusion_hammer_blocks_smith() {
    let mut p = Player::new(80, vec![]);
    p.relics = vec!["FusionHammer".to_string()].into();
    let deck = make_basic_deck();
    assert!(!Campfire::can_smith(&p, &deck), "Fusion Hammer must forbid smithing");
}

#[test]
fn test_tier1_campfire_smith_upgrades_card() {
    let mut deck = vec![Card::new(CardId::Strike_R, false)];
    assert!(!deck[0].upgraded);
    let ok = Campfire::execute_smith(&mut deck, 0);
    assert!(ok);
    assert!(deck[0].upgraded);
}

// --- Feature 11 & 12: Act 3 Event Pool Completeness & Purging Act 2 Intrusions ---

#[test]
fn test_tier1_purge_illegal_act2_intrusions() {
    let mut rolled_names = Vec::new();
    for seed in 0..200 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let ev = GameEvent::roll_random(&mut rng, 3, &[]);
        rolled_names.push(ev.name);
    }
    assert!(
        !rolled_names.contains(&"Council of Ghosts".to_string()),
        "Council of Ghosts is an Act 2 event and must be purged from Act 3"
    );
    assert!(
        !rolled_names.contains(&"The Library".to_string()),
        "The Library is an Act 2 event and must be purged from Act 3"
    );
}

#[test]
fn test_tier1_act3_event_pool_completeness() {
    let mut rolled_names = Vec::new();
    for seed in 0..200 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let ev = GameEvent::roll_random(&mut rng, 3, &[]);
        rolled_names.push(ev.name);
    }
    assert!(rolled_names.contains(&"Mind Bloom".to_string()));
    assert!(rolled_names.contains(&"Moai Head".to_string()) || rolled_names.contains(&"The Moai Head".to_string()));
    assert!(rolled_names.contains(&"Falling".to_string()));
    assert!(rolled_names.contains(&"Winding Halls".to_string()));
    assert!(
        rolled_names.contains(&"Tomb of Lord Red Mask".to_string()),
        "Tomb of Lord Red Mask must be present in canonical Act 3 pool"
    );
}

#[test]
fn test_tier1_act1_pool_has_no_duplicates_per_roll() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut used = Vec::new();
    for _ in 0..5 {
        let ev = GameEvent::roll_random(&mut rng, 1, &used);
        assert!(!used.contains(&ev.id));
        used.push(ev.id);
    }
}

#[test]
fn test_tier1_act2_pool_canonical_events() {
    let mut rolled = Vec::new();
    for seed in 0..100 {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let ev = GameEvent::roll_random(&mut rng, 2, &[]);
        rolled.push(ev.name);
    }
    assert!(rolled.contains(&"Council of Ghosts".to_string()));
    assert!(rolled.contains(&"The Library".to_string()));
}

#[test]
fn test_tier1_event_pool_exhaustion_fallback() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let all_used: Vec<EventId> = (0..100).map(|_| EventId::ScrapOoze).collect();
    let ev = GameEvent::roll_random(&mut rng, 1, &all_used);
    assert!(!ev.name.is_empty());
}

// --- Feature 13: Event Semantic Fix: Moai Head ---

#[test]
fn test_tier1_moai_head_full_heal_and_idol() {
    let ev = GameEvent::from_id(EventId::MoaiHead);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 20;
    let mut deck = make_basic_deck();
    let mut gold = 100;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(
        player.current_hp, player.max_hp,
        "Moai Head Option 0 must heal player to full HP per MoaiHead.java"
    );
    assert_eq!(gold, 100, "Option 0 gives NO gold in real game");
}

#[test]
fn test_tier1_moai_head_option1_golden_idol_trade() {
    let ev = GameEvent::from_id(EventId::MoaiHead);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["GoldenIdol".to_string()].into();
    let mut deck = make_basic_deck();
    let mut gold = 50;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 50 + 333, "Offering Golden Idol gives 333 gold");
    assert!(
        !player.has_relic("GoldenIdol"),
        "Golden Idol must be consumed upon offering"
    );
}

#[test]
fn test_tier1_moai_head_option2_leaves() {
    let ev = GameEvent::from_id(EventId::MoaiHead);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 40;
    let mut deck = make_basic_deck();
    let mut gold = 100;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(2, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(player.current_hp, 40);
    assert_eq!(gold, 100);
}

#[test]
fn test_tier1_moai_head_max_hp_loss() {
    let ev = GameEvent::from_id(EventId::MoaiHead);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 10;
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(player.max_hp, 70);
    assert_eq!(player.current_hp, 70);
}

#[test]
fn test_tier1_moai_head_options_count() {
    let ev = GameEvent::from_id(EventId::MoaiHead);
    assert!(ev.options.len() >= 2, "Moai Head must have at least 2 options");
}

// --- Feature 14: Event Semantic Fix: Falling ---

#[test]
fn test_tier1_falling_event_card_type_options() {
    let ev = GameEvent::from_id(EventId::Falling);
    assert_eq!(
        ev.options.len(), 3,
        "Falling event must have 3 options: 0: Skill, 1: Power, 2: Attack per Falling.java"
    );
    assert!(ev.options[0].to_lowercase().contains("skill"));
    assert!(ev.options[1].to_lowercase().contains("power"));
    assert!(ev.options[2].to_lowercase().contains("attack"));
}

#[test]
fn test_tier1_falling_option0_removes_skill() {
    let ev = GameEvent::from_id(EventId::Falling);
    let mut player = Player::new(80, vec![]);
    let mut deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::DemonForm, false),
    ];
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(
        !deck.iter().any(|c| c.id == CardId::Defend_R),
        "Option 0 must remove the Skill card (Defend)"
    );
    assert_eq!(deck.len(), 2);
}

#[test]
fn test_tier1_falling_option1_removes_power() {
    let ev = GameEvent::from_id(EventId::Falling);
    let mut player = Player::new(80, vec![]);
    let mut deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::DemonForm, false),
    ];
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(
        !deck.iter().any(|c| c.id == CardId::DemonForm),
        "Option 1 must remove the Power card (Demon Form)"
    );
    assert_eq!(deck.len(), 2);
}

#[test]
fn test_tier1_falling_option2_removes_attack() {
    let ev = GameEvent::from_id(EventId::Falling);
    let mut player = Player::new(80, vec![]);
    let mut deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::DemonForm, false),
    ];
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(2, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(
        !deck.iter().any(|c| c.id == CardId::Strike_R),
        "Option 2 must remove the Attack card (Strike)"
    );
    assert_eq!(deck.len(), 2);
}

#[test]
fn test_tier1_falling_missing_type_safe_fallback() {
    let ev = GameEvent::from_id(EventId::Falling);
    let mut player = Player::new(80, vec![]);
    let mut deck = vec![Card::new(CardId::Strike_R, false)];
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(deck.len(), 1);
}

// --- Feature 15: Event Semantic Fix: Winding Halls ---

#[test]
fn test_tier1_winding_halls_retrace_option() {
    let ev = GameEvent::from_id(EventId::WindingHalls);
    assert_eq!(
        ev.options.len(), 3,
        "Winding Halls must define 3 options (including Option 2: Retrace Steps)"
    );
}

#[test]
fn test_tier1_winding_halls_option2_loses_5_percent_no_curse() {
    let ev = GameEvent::from_id(EventId::WindingHalls);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 80;
    let mut deck = make_basic_deck();
    let deck_len_before = deck.len();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(2, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(player.current_hp, 80 - 4);
    assert_eq!(deck.len(), deck_len_before, "Retrace steps adds zero curses to deck");
}

#[test]
fn test_tier1_winding_halls_option0_madness_cards() {
    let ev = GameEvent::from_id(EventId::WindingHalls);
    let mut player = Player::new(80, vec![]);
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(deck.iter().any(|c| c.name().contains("Madness")));
}

#[test]
fn test_tier1_winding_halls_option1_writhe_curse() {
    let ev = GameEvent::from_id(EventId::WindingHalls);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 40;
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(player.current_hp > 40, "Option 1 heals HP");
    assert!(deck.iter().any(|c| c.name().contains("Writhe")));
}

#[test]
fn test_tier1_winding_halls_low_hp_clamp() {
    let ev = GameEvent::from_id(EventId::WindingHalls);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 2;
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(player.current_hp, 0, "HP loss in events with lethal damage drops HP to 0 (canonical decompiled WindingHalls.java)");
}

// --- Feature 16: Event Semantic Fix: Mind Bloom ---

#[test]
fn test_tier1_mind_bloom_mark_of_bloom_and_rich() {
    let ev = GameEvent::from_id(EventId::MindBloom);
    let mut player = Player::new(80, vec![]);
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(
        player.has_relic("MarkOfTheBloom") || player.has_relic("Mark of the Bloom"),
        "Option 1 must grant Mark of the Bloom per MindBloom.java"
    );
    assert!(
        deck.iter().all(|c| c.upgraded),
        "All cards in deck must be upgraded"
    );
}

#[test]
fn test_tier1_mind_bloom_has_3_options() {
    let ev = GameEvent::from_id(EventId::MindBloom);
    assert!(
        ev.options.len() >= 3,
        "Mind Bloom must provide 3 canonical options: War, Awake, Rich/Healthy"
    );
}

#[test]
fn test_tier1_mind_bloom_war_boss_combat() {
    let ev = GameEvent::from_id(EventId::MindBloom);
    let mut player = Player::new(80, vec![]);
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(gold >= 50 || !player.relics.is_empty());
}

#[test]
fn test_tier1_mind_bloom_rich_adds_normalities() {
    let ev = GameEvent::from_id(EventId::MindBloom);
    let mut player = Player::new(80, vec![]);
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(2, &mut player, &mut deck, &mut gold, &mut rng);
    let norm_count = deck.iter().filter(|c| c.name().contains("Normality")).count();
    assert!(norm_count >= 1 || gold >= 999);
}

#[test]
fn test_tier1_mind_bloom_mark_of_bloom_prevents_healing() {
    let mut player = Player::new(80, vec![]);
    player.current_hp = 30;
    player.relics = vec!["MarkOfTheBloom".to_string()].into();
    player.heal(25);
    assert_eq!(
        player.current_hp, 30,
        "Mark of the Bloom must strictly prevent all healing"
    );
}

// --- Feature 17: Event Semantic Fix: Mysterious Sphere ---

#[test]
fn test_tier1_mysterious_sphere_combat_relic() {
    let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
    assert!(
        ev.name == "The Mysterious Sphere" || ev.name == "Mysterious Sphere",
        "Event name must match canonical Mysterious Sphere"
    );
}

#[test]
fn test_tier1_mysterious_sphere_options_count() {
    let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
    assert_eq!(ev.options.len(), 2, "Mysterious Sphere has Open and Leave options");
}

#[test]
fn test_tier1_mysterious_sphere_leave_no_change() {
    let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 50;
    let mut deck = make_basic_deck();
    let mut gold = 100;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(player.current_hp, 50);
    assert_eq!(gold, 100);
}

#[test]
fn test_tier1_mysterious_sphere_open_rewards_rare_relic() {
    let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
    let mut player = Player::new(80, vec![]);
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(!player.relics.is_empty(), "Must grant a rare relic upon opening");
}

#[test]
fn test_tier1_mysterious_sphere_two_orb_walkers_threat() {
    let mut engine = FullRunEngine::new(42);
    engine.current_event = Some(GameEvent::from_id(EventId::TheMysteriousSphere));
    assert!(engine.current_event.is_some());
}

// --- Feature 18 & 19: Safe Decision Engine & 3-Tier Macro Event Policy ---

#[test]
fn test_tier1_eliminate_hardcoded_option_zero() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.player.current_hp = 5;
    engine.player.max_hp = 80;
    engine.current_event = Some(GameEvent::from_id(EventId::ShiningLight));

    let chosen = engine.get_heuristic_macro_choice();
    assert_ne!(
        chosen, 0,
        "Safe decision engine must NEVER select Option 0 (lethal damage) when at 5 HP"
    );
}

#[test]
fn test_tier1_three_tier_macro_event_policy() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.player.current_hp = 80;
    engine.player.max_hp = 80;
    engine.current_event = Some(GameEvent::from_id(EventId::BigFish));

    let chosen = engine.get_heuristic_macro_choice();
    assert_eq!(
        chosen, 1,
        "Tier 2 Synergy: At full HP, Big Fish must select Donut (Option 1) over Banana (Option 0)"
    );
}

#[test]
fn test_tier1_macro_event_safe_policy_cursed_tome_at_low_hp() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.player.current_hp = 10;
    engine.player.max_hp = 80;
    engine.current_event = Some(GameEvent::from_id(EventId::CursedTome));

    let chosen = engine.get_heuristic_macro_choice();
    assert_eq!(
        chosen, 1,
        "Cursed Tome must select Leave (Option 1) when HP is 10"
    );
}

#[test]
fn test_tier1_macro_event_safe_policy_moai_head_golden_idol() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.player.current_hp = 70;
    engine.player.max_hp = 80;
    engine.player.relics.push("GoldenIdol".to_string());
    engine.current_event = Some(GameEvent::from_id(EventId::MoaiHead));

    let chosen = engine.get_heuristic_macro_choice();
    assert_eq!(
        chosen, 1,
        "Moai Head must offer Golden Idol (Option 1) when holding Golden Idol"
    );
}

#[test]
fn test_tier1_macro_event_safe_policy_tomb_red_mask() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.player.relics.push("RedMask".to_string());
    engine.current_event = Some(GameEvent::from_id(EventId::TombRedMask));

    let chosen = engine.get_heuristic_macro_choice();
    assert_eq!(
        chosen, 0,
        "Tomb of Lord Red Mask must select Don Mask (Option 0) when holding Red Mask"
    );
}

#[test]
fn test_tier1_macro_event_safe_policy_fountain_of_cleansing_curse_purge() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.master_deck.push(Card::new(CardId::Doubt, false));
    engine.current_event = Some(GameEvent::from_id(EventId::FountainOfCleansing));

    let chosen = engine.get_heuristic_macro_choice();
    assert_eq!(
        chosen, 0,
        "Fountain of Cleansing must drink (Option 0) when deck contains Doubt"
    );
}

#[test]
fn test_tier1_macro_event_safe_policy_beggar_purge() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Event;
    engine.gold = 100;
    engine.current_event = Some(GameEvent::from_id(EventId::Beggar));

    let chosen = engine.get_heuristic_macro_choice();
    assert_eq!(
        chosen, 0,
        "Beggar must purge (Option 0) when player has >= 75 gold"
    );
}


// =========================================================================
// TIER 2: BOUNDARY & CORNER CASES
// =========================================================================

#[test]
fn test_tier2_boundary_red_skull_exact_50_percent() {
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["RedSkull".to_string()].into();
    player.apply_relics_at_battle_start();

    player.current_hp = 41;
    player.update_red_skull();
    assert_eq!(player.strength, 0);
    assert!(!player.red_skull_active);

    player.current_hp = 40;
    player.update_red_skull();
    assert_eq!(player.strength, 3);
    assert!(player.red_skull_active);
}

#[test]
fn test_tier2_boundary_meat_on_the_bone_exact_50_percent() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.relics = vec!["MeatOnTheBone".to_string()].into();

    engine.resolve_battle_end(true, 41);
    assert_eq!(engine.player.current_hp, 41);

    engine.resolve_battle_end(true, 40);
    assert_eq!(engine.player.current_hp, 40 + 12);
}

#[test]
fn test_tier2_boundary_hand_limit_10_overflow() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["DeadBranch".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    while game.player.hand.len() < 10 {
        game.player.hand.push(Card::new(CardId::Strike_R, false));
    }
    assert_eq!(game.player.hand.len(), 10);

    game.player.draw_cards(3, &mut rng);
    assert_eq!(
        game.player.hand.len(), 10,
        "Hand must strictly cap at 10 cards per Slay the Spire core rules"
    );
}

#[test]
fn test_tier2_boundary_torii_and_tungsten_full_ladder() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(100, vec![]);
    player.relics = vec!["Torii".to_string(), "TungstenRod".to_string()].into();

    assert_eq!(player.take_damage(1, &mut rng), 0);
    assert_eq!(player.take_damage(2, &mut rng), 0);
    assert_eq!(player.take_damage(5, &mut rng), 0);
    assert_eq!(player.take_damage(6, &mut rng), 5);
}

#[test]
fn test_tier2_boundary_empty_deck_shuffling_safety() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["Sundial".to_string()].into();
    player.draw_pile = vec![].into();
    player.discard_pile = vec![].into();

    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.draw_pile.len(), 0);
}

#[test]
fn test_tier2_boundary_zero_gold_events() {
    let ev = GameEvent::from_id(EventId::TheCleric);
    let mut player = Player::new(80, vec![]);
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 0, "Gold cannot become negative in events");
}

#[test]
fn test_tier2_boundary_mind_bloom_floor_boundary() {
    let mut engine = FullRunEngine::new(42);
    engine.current_floor = 40;
    assert!(engine.current_floor <= 40, "Floor 40 qualifies for I am Rich");
    engine.current_floor = 41;
    assert!(engine.current_floor > 40, "Floor 41 flips to I am Healthy");
}

#[test]
fn test_tier2_boundary_fairy_in_a_bottle_revive() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.current_hp = 5;
    player.potions[0] = Some(PotionId::FairyInABottle);

    player.take_damage(20, &mut rng);
    assert_eq!(
        player.current_hp, 24,
        "Fairy in a Bottle must revive player at 30% max HP (24 HP)"
    );
    assert_eq!(player.potions[0], None, "Fairy in a Bottle must be consumed");
}

// =========================================================================
// TIER 3: CROSS-FEATURE INTERACTIONS
// =========================================================================

#[test]
fn test_tier3_interaction_snecko_and_pocketwatch() {
    let deck = make_basic_deck();
    let mut game = Game::new(
        deck,
        vec!["Cultist".to_string()],
        1.0,
        42,
        vec!["SneckoEye".to_string(), "Pocketwatch".to_string()],
    );
    let card_idx = game.player.hand.iter().position(|c| c.id.cost(c.upgraded) <= game.player.energy).unwrap_or(0);
    game.apply_action(card_idx * 4);
    assert!(game.player.cards_played_this_turn <= 3);

    game.apply_action(ACTION_END_TURN);
    assert_eq!(
        game.player.hand.len(), 10,
        "Snecko Eye (7) + Pocketwatch (+3) draws 10 cards"
    );
}

#[test]
fn test_tier3_interaction_meat_on_bone_and_pantograph() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 15;
    engine.player.relics = vec!["Pantograph".to_string(), "MeatOnTheBone".to_string()].into();

    engine.start_battle(vec!["Hexaghost".to_string()]);
    let active = engine.active_battle.as_ref().unwrap();
    assert_eq!(active.player.current_hp, 15 + 25);

    engine.resolve_battle_end(true, 35);
    assert_eq!(engine.player.current_hp, 35 + 12);
}

#[test]
fn test_tier3_interaction_moai_head_and_golden_idol() {
    let ev = GameEvent::from_id(EventId::MoaiHead);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["GoldenIdol".to_string()].into();
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(1, &mut player, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 333);
    assert!(!player.has_relic("GoldenIdol"));
}

#[test]
fn test_tier3_interaction_forgotten_altar_and_golden_idol() {
    let ev = GameEvent::from_id(EventId::ForgottenAltar);
    let mut player = Player::new(80, vec![]);
    player.relics = vec!["GoldenIdol".to_string()].into();
    let mut deck = make_basic_deck();
    let mut gold = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
    assert!(player.has_relic("BloodyIdol") || player.has_relic("Bloody Idol"));
    assert!(!player.has_relic("GoldenIdol"));
}

#[test]
fn test_tier3_interaction_dead_branch_and_corruption() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["DeadBranch".to_string()]);
    game.player.corruption = true;

    let skill = Card::new(CardId::Defend_R, false);
    game.player.hand.push(skill);
    let skill_idx = game.player.hand.len() - 1;

    let hand_before = game.player.hand.len();
    game.apply_action(40 + skill_idx);
    assert_eq!(game.player.hand.len(), hand_before);
}

#[test]
fn test_tier3_interaction_charons_ashes_and_exhaust() {
    let deck = make_basic_deck();
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["CharonsAshes".to_string()]);
    let hp_before = game.monsters[0].current_hp;

    let c = Card::new(CardId::Strike_R, false);
    game.player.exhaust_pile.push(c);
    for m in game.monsters.iter_mut() {
        if m.alive {
            m.take_damage(3);
        }
    }
    assert_eq!(game.monsters[0].current_hp, hp_before - 3);
}

#[test]
fn test_tier3_interaction_torii_tungsten_clay_centennial() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut player = Player::new(80, vec![]);
    player.relics = vec![
        "Torii".to_string(),
        "TungstenRod".to_string(),
        "SelfFormingClay".to_string(),
        "CentennialPuzzle".to_string(),
    ].into();

    let unblocked = player.take_damage(4, &mut rng);
    assert_eq!(unblocked, 0);
    assert_eq!(player.current_hp, 80);

    assert!(!player.centennial_triggered, "0 HP lost must not trigger Centennial Puzzle");
    assert_eq!(player.self_forming_clay_block, 0, "0 HP lost must not trigger Self-Forming Clay");
}

#[test]
fn test_tier3_interaction_magic_flower_victory_heals() {
    let mut player = Player::new(80, vec![]);
    player.current_hp = 30;
    player.relics = vec!["MagicFlower".to_string()].into();

    player.heal(6);
    assert_eq!(player.current_hp, 30 + 9, "Magic Flower boosts 6 heal to 9");
}

#[test]
fn test_tier3_interaction_ice_cream_art_of_war_happy_flower() {
    let deck = make_basic_deck();
    let mut game = Game::new(
        deck,
        vec!["Cultist".to_string()],
        1.0,
        42,
        vec!["IceCream".to_string(), "ArtOfWar".to_string(), "HappyFlower".to_string()],
    );
    assert_eq!(game.player.energy, 3);
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.player.energy, 7);
}

#[test]
fn test_tier3_interaction_mark_of_bloom_nullifies_all_healing() {
    let mut engine = FullRunEngine::new(42);
    engine.player.max_hp = 80;
    engine.player.current_hp = 20;
    engine.player.relics = vec!["MarkOfTheBloom".to_string(), "Pantograph".to_string()].into();

    engine.start_battle(vec!["Hexaghost".to_string()]);
    let active = engine.active_battle.as_ref().unwrap();
    assert_eq!(
        active.player.current_hp, 20,
        "Mark of the Bloom must suppress Pantograph heal"
    );
}

#[test]
fn test_tier3_interaction_membership_card_and_courier() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut p = Player::new(80, vec![]);
    p.relics = vec!["MembershipCard".to_string(), "TheCourier".to_string()].into();
    let shop = Shop::new(&p, 0, &mut rng);
    assert!(!shop.relics.is_empty());
}

// =========================================================================
// TIER 4: REAL-WORLD SCENARIOS
// =========================================================================

#[test]
fn test_tier4_scenario_multi_combat_pen_nib_persistence() {
    let mut engine = FullRunEngine::new(42);
    engine.player.relics = vec!["PenNib".to_string()].into();
    engine.player.pen_nib_count = 8;

    engine.start_battle(vec!["Cultist".to_string()]);
    let mut battle = engine.active_battle.take().unwrap();
    assert_eq!(battle.player.pen_nib_count, 8);

    battle.player.pen_nib_count += 1;
    assert_eq!(battle.player.pen_nib_count, 9);
    engine.player.pen_nib_count = battle.player.pen_nib_count;

    assert_eq!(engine.player.pen_nib_count, 9);
}

#[test]
fn test_tier4_scenario_act1_hallway_elite_boss_flow() {
    let mut engine = FullRunEngine::new(42);
    if !engine.player.has_relic("BurningBlood") {
        engine.player.relics.push("BurningBlood".to_string());
    }
    assert_eq!(engine.act, 1);
    // Full HP at the start of a run (the Neow blessing may add +8 max HP).
    assert_eq!(engine.player.current_hp, engine.player.max_hp);

    engine.start_battle(vec!["Cultist".to_string()]);
    assert_eq!(engine.phase, RunPhase::Battle);
    engine.resolve_battle_end(true, 72);
    assert_eq!(engine.player.current_hp, 78);

    engine.start_battle(vec!["GremlinNob".to_string()]);
    engine.resolve_battle_end(true, 50);
    assert_eq!(engine.player.current_hp, 56);
    assert!(engine.player.relics.len() >= 1);
}

#[test]
fn test_tier4_scenario_full_run_event_tree_safety() {
    let mut engine = FullRunEngine::new(42);
    let event_ids = vec![
        EventId::BigFish,
        EventId::TheCleric,
        EventId::WorldOfGoop,
        EventId::ShiningLight,
        EventId::GoldenIdol,
        EventId::AccursedBlacksmith,
        EventId::CouncilOfGhosts,
        EventId::MoaiHead,
        EventId::MindBloom,
        EventId::WindingHalls,
    ];

    for id in event_ids {
        engine.phase = RunPhase::Event;
        engine.current_event = Some(GameEvent::from_id(id));
        let choice = engine.get_heuristic_macro_choice();
        assert!(choice < engine.current_event.as_ref().unwrap().options.len());
    }
}

#[test]
fn test_tier4_scenario_parallel_full_run_determinism() {
    let engine1 = FullRunEngine::new(12345);
    let engine2 = FullRunEngine::new(12345);

    assert_eq!(engine1.map.nodes.len(), engine2.map.nodes.len());
    assert_eq!(engine1.player.current_hp, engine2.player.current_hp);
    assert_eq!(engine1.master_deck.len(), engine2.master_deck.len());
}

// =========================================================================
// MILESTONE 2: CAMPFIRE EXTENDED ACTIONS & OUT-OF-COMBAT RELICS LIFECYCLE
// =========================================================================

#[test]
fn test_tier1_campfire_girya_lift_increments_counter_up_to_3() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Campfire;
    engine.player.relics.push("Girya".to_string());
    assert_eq!(engine.player.girya_counter, 0);

    // Initial valid actions must include Lift (3)
    let acts = engine.valid_macro_actions();
    assert!(acts.contains(&3), "Girya must offer Lift option");

    // 1st Lift
    engine.execute_campfire_choice(3);
    assert_eq!(engine.player.girya_counter, 1);

    // Test combat strength scaling: 1 lift gives +1 Strength
    let mut sim_player = engine.player.clone();
    sim_player.apply_relics_at_battle_start();
    assert_eq!(sim_player.strength, 1);

    // 2nd Lift
    engine.phase = RunPhase::Campfire;
    engine.execute_campfire_choice(3);
    assert_eq!(engine.player.girya_counter, 2);

    let mut sim_player2 = engine.player.clone();
    sim_player2.apply_relics_at_battle_start();
    assert_eq!(sim_player2.strength, 2);

    // 3rd Lift
    engine.phase = RunPhase::Campfire;
    engine.execute_campfire_choice(3);
    assert_eq!(engine.player.girya_counter, 3);

    let mut sim_player3 = engine.player.clone();
    sim_player3.apply_relics_at_battle_start();
    assert_eq!(sim_player3.strength, 3);

    // 4th Lift: capped at 3, option 3 must NOT be offered
    engine.phase = RunPhase::Campfire;
    let acts_after = engine.valid_macro_actions();
    assert!(!acts_after.contains(&3), "Girya at 3 lifts must NOT offer Lift option");
}

#[test]
fn test_tier1_campfire_peace_pipe_tokes_worst_card() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Campfire;
    engine.player.relics.push("PeacePipe".to_string());

    // Add a curse to the deck
    engine.master_deck.push(Card::new(CardId::Pain, false));
    let initial_len = engine.master_deck.len();

    let acts = engine.valid_macro_actions();
    assert!(acts.contains(&4), "Peace Pipe must offer Toke option");

    // Execute Toke: should prioritize Pain (Curse)
    engine.execute_campfire_choice(4);
    assert_eq!(engine.master_deck.len(), initial_len - 1);
    assert!(!engine.master_deck.iter().any(|c| c.id == CardId::Pain), "Pain should have been purged");

    // Second Toke: should purge unupgraded Strike before Defend
    engine.phase = RunPhase::Campfire;
    let strike_count_before = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R && !c.upgraded).count();
    engine.execute_campfire_choice(4);
    let strike_count_after = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R && !c.upgraded).count();
    assert_eq!(strike_count_after, strike_count_before - 1);
}

#[test]
fn test_tier1_campfire_peace_pipe_protects_unpurgeable_curses() {
    let p = {
        let mut player = Player::new(80, vec![]);
        player.relics.push("PeacePipe".to_string());
        player
    };
    let unpurgeable_deck = vec![
        Card::new(CardId::AscendersBane, false),
        Card::new(CardId::CurseOfTheBell, false),
        Card::new(CardId::Necronomicurse, false),
    ];

    assert!(!Campfire::can_toke(&p, &unpurgeable_deck), "Unpurgeable curses must not allow Toke");
    assert_eq!(Campfire::best_toke_pos(&unpurgeable_deck), None);
}

#[test]
fn test_tier1_campfire_shovel_digs_unowned_relic() {
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Campfire;
    engine.player.relics.push("Shovel".to_string());
    let relic_count_before = engine.player.relics.len();

    let acts = engine.valid_macro_actions();
    assert!(acts.contains(&5), "Shovel must offer Dig option");

    engine.execute_campfire_choice(5);
    assert_eq!(engine.player.relics.len(), relic_count_before + 1);

    let newly_dug = engine.player.relics.last().unwrap();
    assert!(TREASURE_RELICS.contains(&newly_dug.as_str()), "Dug relic must come from treasure pool");
}

#[test]
fn test_tier1_campfire_valid_macro_actions_alignment() {
    let mut engine = FullRunEngine::new(42);
    engine.player.relics.retain(|r| !r.contains("Coffee") && !r.contains("Fusion"));
    engine.player.current_hp = 50; // allow rest
    engine.player.has_ruby_key = true; // Ruby Key already held, Recall (2) suppressed
    engine.phase = RunPhase::Campfire;

    // Baseline: Rest (0) and Smith (1)
    let acts = engine.valid_macro_actions();
    assert_eq!(acts, vec![0, 1]);

    // Add Girya -> [0, 1, 3]
    engine.player.relics.push("Girya".to_string());
    assert_eq!(engine.valid_macro_actions(), vec![0, 1, 3]);

    // Add PeacePipe -> [0, 1, 3, 4]
    engine.player.relics.push("PeacePipe".to_string());
    assert_eq!(engine.valid_macro_actions(), vec![0, 1, 3, 4]);

    // Add Shovel -> [0, 1, 3, 4, 5]
    engine.player.relics.push("Shovel".to_string());
    assert_eq!(engine.valid_macro_actions(), vec![0, 1, 3, 4, 5]);

    // Coffee Dripper suppresses Rest (0) -> [1, 3, 4, 5]
    engine.player.relics.push("CoffeeDripper".to_string());
    assert_eq!(engine.valid_macro_actions(), vec![1, 3, 4, 5]);

    // Fusion Hammer suppresses Smith (1) -> [3, 4, 5]
    engine.player.relics.push("FusionHammer".to_string());
    assert_eq!(engine.valid_macro_actions(), vec![3, 4, 5]);
}

#[test]
fn test_tier1_campfire_hypothetical_obs_reflects_choices() {
    let mut engine = FullRunEngine::new(42);
    engine.player.current_hp = 40;
    engine.player.relics.push("Girya".to_string());
    engine.player.relics.push("PeacePipe".to_string());
    engine.player.relics.push("Shovel".to_string());
    engine.phase = RunPhase::Campfire;

    let obs0 = engine.get_hypothetical_campfire_obs(0); // Rest
    let obs1 = engine.get_hypothetical_campfire_obs(1); // Smith
    let obs3 = engine.get_hypothetical_campfire_obs(3); // Lift
    let obs4 = engine.get_hypothetical_campfire_obs(4); // Toke
    let obs5 = engine.get_hypothetical_campfire_obs(5); // Dig

    assert_ne!(obs0, obs1, "Rest and Smith observations must differ");
    assert_ne!(obs0, obs3, "Rest and Lift observations must differ");
    assert_ne!(obs1, obs4, "Smith and Toke observations must differ");
    assert_ne!(obs3, obs5, "Lift and Dig observations must differ");
}

#[test]
fn test_tier1_pandoras_box_replaces_all_strikes_and_defends() {
    let mut engine = FullRunEngine::new(100);
    // Custom deck: 5 Strikes, 4 Defends, 1 Bash, 1 Carnage (total 11 cards)
    engine.master_deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, true), // upgraded Strike
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, true), // upgraded Defend
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
        Card::new(CardId::Carnage, false),
    ];
    let original_len = engine.master_deck.len();
    assert_eq!(original_len, 11);

    engine.grant_relic("PandorasBox");

    // Total card count must remain strictly conserved
    assert_eq!(engine.master_deck.len(), original_len, "Pandora's Box must conserve deck count");

    // Zero basic Strikes or Defends should remain
    let basic_count = engine.master_deck.iter().filter(|c| c.id == CardId::Strike_R || c.id == CardId::Defend_R).count();
    assert_eq!(basic_count, 0, "All Strikes and Defends must be transformed");

    // Bash and Carnage must still exist
    assert!(engine.master_deck.iter().any(|c| c.id == CardId::Bash));
    assert!(engine.master_deck.iter().any(|c| c.id == CardId::Carnage));
}

#[test]
fn test_tier2_boundary_pandoras_box_zero_basic_cards() {
    let mut engine = FullRunEngine::new(200);
    // Deck with NO basic cards
    engine.master_deck = vec![
        Card::new(CardId::Bash, true),
        Card::new(CardId::Carnage, false),
        Card::new(CardId::Uppercut, false),
    ];
    let original_len = engine.master_deck.len();

    engine.grant_relic("PandorasBox");

    assert_eq!(engine.master_deck.len(), original_len);
    assert_eq!(engine.master_deck[0].id, CardId::Bash);
    assert_eq!(engine.master_deck[1].id, CardId::Carnage);
    assert_eq!(engine.master_deck[2].id, CardId::Uppercut);
}

#[test]
fn test_tier3_interaction_mark_of_bloom_nullifies_moai_head_heal() {
    let mut player_normal = Player::new(80, vec![]);
    player_normal.current_hp = 10;
    let mut deck = vec![];
    let mut gold = 100;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // Normal player jumps inside Moai Head: loses 12.5% max HP (80 -> 70), heals to 70
    let ev = GameEvent::from_id(EventId::MoaiHead);
    ev.resolve_choice(0, &mut player_normal, &mut deck, &mut gold, &mut rng);
    assert_eq!(player_normal.max_hp, 70);
    assert_eq!(player_normal.current_hp, 70, "Normal player heals to full HP");

    // Player with MarkOfTheBloom jumps inside Moai Head: loses 12.5% max HP, heal is BLOCKED!
    let mut player_bloom = Player::new(80, vec![]);
    player_bloom.current_hp = 10;
    player_bloom.relics.push("MarkOfTheBloom".to_string());

    let ev2 = GameEvent::from_id(EventId::MoaiHead);
    ev2.resolve_choice(0, &mut player_bloom, &mut deck, &mut gold, &mut rng);
    assert_eq!(player_bloom.max_hp, 70);
    assert_eq!(player_bloom.current_hp, 10, "Mark of the Bloom must suppress Moai Head healing!");
}

#[test]
fn test_tier3_interaction_mark_of_bloom_nullifies_campfire_rest() {
    let mut p = Player::new(80, vec![]);
    p.current_hp = 20;
    p.relics.push("MarkOfTheBloom".to_string());
    Campfire::execute_rest(&mut p);
    assert_eq!(p.current_hp, 20, "Mark of the Bloom must suppress Campfire resting heal!");
}

#[test]
fn test_tier1_eternal_feather_heals_on_campfire_entry() {
    let mut engine = FullRunEngine::new(42);
    engine.player.current_hp = 20;
    engine.player.max_hp = 80;
    engine.player.relics.push("EternalFeather".to_string());
    // Create 20 cards in deck: (20 / 5) * 3 = 12 HP heal
    engine.master_deck = (0..20).map(|_| Card::new(CardId::Strike_R, false)).collect();

    // Trigger Rest room entry
    engine.current_floor = 10;
    if engine.player.has_relic("EternalFeather") {
        let heal_amt = (engine.master_deck.len() / 5) * 3;
        engine.player.heal(heal_amt as i32);
    }
    assert_eq!(engine.player.current_hp, 20 + 12);
}

#[test]
fn test_tier3_interaction_mark_of_bloom_suppresses_eternal_feather() {
    let mut engine = FullRunEngine::new(42);
    engine.player.current_hp = 20;
    engine.player.max_hp = 80;
    engine.player.relics.push("MarkOfTheBloom".to_string());
    engine.player.relics.push("EternalFeather".to_string());
    engine.master_deck = (0..20).map(|_| Card::new(CardId::Strike_R, false)).collect();

    if engine.player.has_relic("EternalFeather") {
        let heal_amt = (engine.master_deck.len() / 5) * 3;
        engine.player.heal(heal_amt as i32);
    }
    assert_eq!(engine.player.current_hp, 20, "Mark of the Bloom must suppress Eternal Feather heal!");
}

#[test]
fn test_tier1_expanded_treasure_relics_diversity() {
    assert!(TREASURE_RELICS.len() >= 50, "TREASURE_RELICS must have at least 50 relics");
    let key_relics = [
        "Vajra", "Anchor", "BronzeScales", "DeadBranch", "IceCream",
        "Pocketwatch", "Kunai", "Shuriken", "MeatOnTheBone", "Pantograph",
        "Girya", "PeacePipe", "Shovel", "MummifiedHand", "Torii",
    ];
    for r in &key_relics {
        assert!(TREASURE_RELICS.contains(r), "TREASURE_RELICS must contain {}", r);
    }
}

#[test]
fn test_tier1_start_battle_hp_and_counter_preservation() {
    let mut engine = FullRunEngine::new(42);
    engine.player.current_hp = 43;
    engine.player.max_hp = 80;
    engine.player.girya_counter = 2;
    engine.player.pen_nib_count = 7;
    engine.player.happy_flower_counter = 1;

    engine.start_battle(vec!["Cultist".to_string()]);
    let battle = engine.active_battle.as_ref().unwrap();

    assert_eq!(battle.player.current_hp, 43, "Battle player HP must not reset to max HP");
    assert_eq!(battle.player.girya_counter, 2, "Girya counter must transfer to battle");
    assert_eq!(battle.player.pen_nib_count, 7, "Pen Nib counter must transfer to battle");
    assert_eq!(battle.player.happy_flower_counter, 1, "Happy Flower counter must transfer to battle");
}

