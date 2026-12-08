//! Adversarial Stress-Test Harness for Milestone M1 (Act 2 & Act 3 Monsters).
//! Author: challenger_m1_1
//! Tests 5 core challenge dimensions:
//! 1. Gremlin Leader: Repeated minion slaughter & summon limit (<= 4 monsters, slot recycling, no panic).
//! 2. Darklings: Asynchronous kill & revive (50% HP), simultaneous lethal, underflow check on half-dead.
//! 3. Transient: 100 damage shifting strength reduction, zero damage dealt, Turn 5 fade escape victory.
//! 4. Bronze Automaton & Orbs: Stasis with empty & full hands, return to discard on full hand, Hyperbeam (45 dmg) & Stun.
//! 5. The Champ: Limit Break cleanse of heavy debuffs (Vulnerable, Weak, Poison, Negative Str), Execute multi-hit with Strength.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::game::{Game, ACTION_END_TURN};
use sts_rust_engine::monster::{AUTO_HYPER_BEAM, AUTO_STUNNED, CHAMP_ANGER, CHAMP_EXECUTE, Intent, Monster};

// =========================================================================
// 1. Gremlin Leader Stress Tests
// =========================================================================

#[test]
fn test_adversarial_gremlin_leader_repeated_minion_slaughter_stress() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let encounter = vec![
        "GremlinLeader".to_string(),
        "GremlinFat".to_string(),
        "GremlinWarrior".to_string(),
    ];
    let mut game = Game::new(deck, encounter, 1.0, 12345, vec![]);

    assert_eq!(game.monsters.len(), 3);
    assert_eq!(game.monsters[0].name, "GremlinLeader");

    // Repeat 50 cycles of minion slaughter and summon
    for cycle in 0..50 {
        // Player slaughters all alive minions (index >= 1)
        for i in 1..game.monsters.len() {
            if game.monsters[i].alive {
                game.monsters[i].alive = false;
                game.monsters[i].current_hp = 0;
            }
        }

        // Leader should detect 0 alive minions and roll Summon (75% probability in move table)
        // We force roll_intent or let natural turn roll it
        let alive_minions = game.monsters.iter()
            .filter(|o| o.alive && o.name.starts_with("Gremlin") && o.name != "GremlinLeader")
            .count();
        assert_eq!(alive_minions, 0, "All minions must be dead at cycle {}", cycle);

        game.monsters[0].num_alive_minions = 0;
        // In monster.rs: with 0 minions, roll_intent rolls Summon (move_idx 10 / Intent::Unknown) with 75% chance
        // We ensure it summons by setting move_idx = 10 if not rolled
        game.monsters[0].move_idx = 10;
        game.monsters[0].intent = Intent::Unknown;

        // Run monster turn: Leader executes summon
        game.run_monster_turn();

        // INVARIANT 1: Total monsters vector length must NEVER exceed 4
        assert!(
            game.monsters.len() <= 4,
            "Monsters length exceeded 4 at cycle {}: len = {}",
            cycle,
            game.monsters.len()
        );

        // INVARIANT 2: Alive minions must not exceed 2
        let post_alive_minions = game.monsters.iter()
            .filter(|o| o.alive && o.name.starts_with("Gremlin") && o.name != "GremlinLeader")
            .count();
        assert!(
            post_alive_minions <= 2,
            "Alive minions exceeded 2 at cycle {}: count = {}",
            cycle,
            post_alive_minions
        );

        // INVARIANT 3: Valid actions generation must not panic
        let actions = game.valid_actions();
        assert!(!actions.is_empty(), "Valid actions must contain at least EndTurn");

        // INVARIANT 4: State encoding must execute without out-of-bounds error
        let mut obs = [0.0f32; sts_rust_engine::game::OBS_DIM];
        game.encode_state(&mut obs);
        assert_eq!(obs[256 + 1], 1.0, "Leader must still be alive");
    }
}

#[test]
fn test_adversarial_gremlin_leader_two_minions_never_summons() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
    let mut leader = Monster::new("GremlinLeader", 1.0, &mut rng);

    // With 2 minions alive, roll_intent 100 times: Summon (move_idx 10) must NEVER be selected
    for _ in 0..100 {
        leader.roll_intent_with_minions(80, 2, &mut rng);
        assert_ne!(
            leader.move_idx, 10,
            "Gremlin Leader must never summon when 2 minions are already alive"
        );
        assert_ne!(
            leader.intent,
            Intent::Unknown,
            "Gremlin Leader intent must not be Unknown (Summon) with 2 minions"
        );
    }
}

#[test]
fn test_adversarial_gremlin_leader_death_escapes_minions() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let encounter = vec![
        "GremlinLeader".to_string(),
        "GremlinFat".to_string(),
        "GremlinWarrior".to_string(),
    ];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Kill GremlinLeader -> GremlinLeader.die() issues EscapeAction on surviving gremlins
    game.monsters[0].alive = false;
    game.monsters[0].current_hp = 0;
    game.check_game_over();

    assert!(!game.monsters[1].alive, "GremlinFat escapes when GremlinLeader dies");
    assert!(!game.monsters[2].alive, "GremlinWarrior escapes when GremlinLeader dies");
    assert!(game.victory, "Victory is awarded after GremlinLeader dies and minions flee");
}

#[test]
fn test_adversarial_gremlin_leader_encourage_block_not_doubled() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let encounter = vec![
        "GremlinLeader".to_string(),
        "GremlinFat".to_string(),
        "GremlinWarrior".to_string(),
    ];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Force Encourage intent
    game.monsters[0].intent = Intent::AttackDefend;
    game.monsters[0].move_idx = 3;
    game.monsters[0].intent_block = 6;

    game.monsters[0].block = 0;
    game.monsters[1].block = 0;
    game.monsters[2].block = 0;

    game.run_monster_turn();

    // Gremlin Leader must receive 0 block (GremlinLeader.java line 110: if (m == this) continue)
    assert_eq!(
        game.monsters[0].block, 0,
        "Gremlin Leader must receive 0 block on Encourage (GremlinLeader.java: if (m == this) continue)"
    );
    // Minions should receive exactly 6 block
    assert_eq!(game.monsters[1].block, 6, "GremlinFat must receive 6 block from Encourage");
    assert_eq!(game.monsters[2].block, 6, "GremlinWarrior must receive 6 block from Encourage");
}

// =========================================================================
// 2. Darklings Stress Tests
// =========================================================================

#[test]
fn test_adversarial_darklings_asynchronous_kill_revive_and_simultaneous_lethal() {
    let deck = vec![Card::new(CardId::Strike_R, false); 20];
    let encounter = vec![
        "Darkling".to_string(),
        "Darkling".to_string(),
        "Darkling".to_string(),
    ];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    let d0_max_hp = game.monsters[0].max_hp;
    let d1_max_hp = game.monsters[1].max_hp;

    // Step 1: Kill Darkling 0 and Darkling 1
    game.monsters[0].take_damage(500);
    game.monsters[1].take_damage(500);

    assert!(!game.monsters[0].alive);
    assert!(game.monsters[0].half_dead);
    assert_eq!(game.monsters[0].reincarnation_turns, 2);

    assert!(!game.monsters[1].alive);
    assert!(game.monsters[1].half_dead);
    assert_eq!(game.monsters[1].reincarnation_turns, 2);

    assert!(game.monsters[2].alive);

    game.check_game_over();
    assert!(!game.victory, "Victory must NOT trigger when 1 Darkling remains alive");

    // Step 2: Underflow test on half-dead Darkling
    // Attempting to deal damage to a half-dead Darkling
    let dmg_taken = game.monsters[0].take_damage(100);
    assert_eq!(dmg_taken, 0, "Half-dead Darkling must absorb 0 damage");
    assert_eq!(game.monsters[0].current_hp, 0, "HP must not underflow or change");

    // Step 3: End round without killing Darkling 2 -> Reincarnation takes 2 monster turns
    // Turn 1: Decrements reincarnation counter from 2 to 1 (stays half-dead)
    game.run_monster_turn();
    assert!(!game.monsters[0].alive, "Darkling 0 must still be half-dead after 1 turn");
    assert!(game.monsters[0].half_dead);
    assert!(!game.monsters[1].alive, "Darkling 1 must still be half-dead after 1 turn");
    assert!(game.monsters[1].half_dead);

    // Turn 2: Reincarnation triggers!
    game.run_monster_turn();
    assert!(game.monsters[0].alive, "Darkling 0 must revive after 2 turns");
    assert!(!game.monsters[0].half_dead);
    assert_eq!(game.monsters[0].current_hp, d0_max_hp / 2, "Darkling 0 must revive at exactly 50% HP");

    assert!(game.monsters[1].alive, "Darkling 1 must revive after 2 turns");
    assert!(!game.monsters[1].half_dead);
    assert_eq!(game.monsters[1].current_hp, d1_max_hp / 2, "Darkling 1 must revive at exactly 50% HP");

    // Step 4: Now kill all 3 Darklings in the same turn
    game.monsters[0].take_damage(500);
    game.monsters[1].take_damage(500);
    game.monsters[2].take_damage(500);

    game.check_game_over();
    assert!(game.victory, "Victory MUST trigger when all Darklings are killed simultaneously");
    assert!(!game.monsters[0].half_dead);
    assert!(!game.monsters[1].half_dead);
    assert!(!game.monsters[2].half_dead);
}

#[test]
fn test_adversarial_darklings_multiple_consecutive_revivals() {
    let deck = vec![Card::new(CardId::Strike_R, false); 20];
    let encounter = vec![
        "Darkling".to_string(),
        "Darkling".to_string(),
        "Darkling".to_string(),
    ];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);
    let d0_max_hp = game.monsters[0].max_hp;

    // Cycle 1: Kill Darkling 0
    game.monsters[0].take_damage(500);
    assert!(!game.monsters[0].alive);
    assert!(game.monsters[0].half_dead);

    // 2 turns to revive
    game.run_monster_turn();
    assert!(!game.monsters[0].alive);
    game.run_monster_turn();
    assert!(game.monsters[0].alive);
    assert_eq!(game.monsters[0].current_hp, d0_max_hp / 2);

    // Cycle 2: Kill Darkling 0 AGAIN
    game.monsters[0].take_damage(500);
    assert!(!game.monsters[0].alive);
    assert!(game.monsters[0].half_dead);

    // 2 turns to revive
    game.run_monster_turn();
    assert!(!game.monsters[0].alive);
    game.run_monster_turn();
    assert!(game.monsters[0].alive);
    assert_eq!(game.monsters[0].current_hp, d0_max_hp / 2);

    // Cycle 3: Kill all 3 Darklings simultaneously
    game.monsters[0].take_damage(500);
    game.monsters[1].take_damage(500);
    game.monsters[2].take_damage(500);
    game.check_game_over();

    assert!(game.victory, "Must achieve victory on simultaneous kill after multiple revivals");
}

#[test]
fn test_adversarial_transient_multi_hit_shifting() {
    let deck = vec![Card::new(CardId::TwinStrike, false); 10];
    let mut game = Game::new(deck, vec!["Transient".to_string()], 1.0, 42, vec![]);

    // TwinStrike deals 5x2 = 10 damage total
    let card = Card::new(CardId::TwinStrike, false);
    game.execute_card(card, 0, 0);

    // Unblocked damage is 5 + 5 = 10. Strength must drop by 10.
    assert_eq!(game.monsters[0].strength, -10, "Multi-hit attacks must reduce Shifting strength per hit");
}

// =========================================================================
// 3. Transient Stress Tests
// =========================================================================

#[test]
fn test_adversarial_transient_100_damage_shifting_and_zero_damage() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let mut game = Game::new(deck, vec!["Transient".to_string()], 1.0, 42, vec![]);

    let player_initial_hp = game.player.current_hp;
    assert_eq!(game.monsters[0].intent_damage, 30);
    assert_eq!(game.monsters[0].strength, 0);

    // Deal 100 unblocked damage to Transient
    let dmg_dealt = game.monsters[0].take_damage(100);
    assert_eq!(dmg_dealt, 100);
    assert_eq!(game.monsters[0].strength, -100, "Transient strength must drop by exact unblocked damage");

    // Monster turn: Transient attacks with 30 + (-100) = -70 damage
    game.run_monster_turn();

    // Player should take 0 damage
    assert_eq!(
        game.player.current_hp, player_initial_hp,
        "Player must take 0 damage when Transient strength is reduced below zero"
    );

    // Turn 1 start: Transient strength resets to 0, intent scales to 40 (30 + 1 * 10)
    assert_eq!(game.monsters[0].strength, 0, "Transient temporary strength drop must reset at start of turn");
    assert_eq!(game.monsters[0].intent_damage, 40, "Turn 1 Transient damage must scale to 40");
}

#[test]
fn test_adversarial_transient_turn_5_fade_clean_victory() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let mut game = Game::new(deck, vec!["Transient".to_string()], 1.0, 42, vec![]);

    // Give player huge block so player survives turns 1-4 without dying
    game.player.max_hp = 500;
    game.player.current_hp = 500;

    // Simulate 4 turns of combat
    for turn_idx in 0..4 {
        assert_eq!(game.monsters[0].turn, turn_idx as i32);
        assert!(game.monsters[0].alive);
        assert!(!game.victory);

        // Turn end
        game.end_player_turn();
        game.check_game_over();
    }

    // Now on turn 4 (Round 5, 0-indexed turn == 4):
    assert_eq!(game.monsters[0].turn, 4);
    assert!(game.monsters[0].alive);

    // End player turn: monster turn runs, Transient reaches turn >= 4 and fades away!
    game.end_player_turn();
    game.check_game_over();

    assert!(!game.monsters[0].alive, "Transient must fade away on Turn 5");
    assert_eq!(game.monsters[0].current_hp, 0);
    assert!(game.victory, "Combat must be won after Transient fades");
    assert!(game.is_terminal());
}

// =========================================================================
// 4. Bronze Automaton & Bronze Orbs Stress Tests
// =========================================================================

#[test]
fn test_adversarial_bronze_orb_stasis_empty_deck_and_hand_no_crash() {
    let deck = vec![];
    let mut game = Game::new(deck, vec!["BronzeOrb".to_string()], 1.0, 42, vec![]);
    game.player.hand.clear();
    game.player.draw_pile.clear();
    game.player.discard_pile.clear();

    // Orb prepares Stasis on turn 1
    game.monsters[0].turn = 1;
    game.monsters[0].move_idx = 2; // Stasis move
    game.monsters[0].intent = Intent::Debuff;

    // Run monster turn: Stasis attempts to steal when player has 0 cards
    game.run_monster_turn();

    // Must not crash, and stasis_card must remain None
    assert!(game.monsters[0].stasis_card.is_none(), "No card should be stolen from empty deck/hand");
}

#[test]
fn test_adversarial_bronze_orb_death_returns_card_to_discard_when_hand_is_full() {
    let deck = vec![Card::new(CardId::Strike_R, false); 5];
    let mut game = Game::new(deck, vec!["BronzeOrb".to_string()], 1.0, 42, vec![]);

    // Manually give Orb a stolen DemonForm
    let rare_card = Card::new(CardId::DemonForm, false);
    game.monsters[0].stasis_card = Some(rare_card);

    // Fill player hand to maximum 10 cards
    game.player.hand = vec![Card::new(CardId::Defend_R, false); 10].into();
    assert_eq!(game.player.hand.len(), 10);
    game.player.discard_pile.clear();

    // Kill Bronze Orb
    game.monsters[0].alive = false;
    game.monsters[0].current_hp = 0;
    game.check_game_over();

    // Stolen card must NOT overflow hand; must be redirected to discard pile!
    assert!(game.monsters[0].stasis_card.is_none(), "Stasis card must be taken");
    assert_eq!(game.player.hand.len(), 10, "Hand size must remain at 10");
    assert_eq!(game.player.discard_pile.len(), 1, "Discard pile must receive returned card");
    assert_eq!(game.player.discard_pile[0].id, CardId::DemonForm);
}

#[test]
fn test_adversarial_bronze_automaton_hyperbeam_45_dmg_and_stun_cadence() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut ba = Monster::new("BronzeAutomaton", 1.0, &mut rng);

    // Turn 0: startup (the orbs' Stasis turn, no damage)
    ba.turn = 0;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent, Intent::Unknown, "the startup turn is not an attack");
    assert_eq!(ba.intent_damage, 0);

    // Turn 1: Flail (7x2)
    ba.turn = 1;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent_damage, 7);
    assert_eq!(ba.intent_hits, 2);

    // Turn 2: Boost (+3 Str, +9 Block)
    ba.turn = 2;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent, Intent::Buff);
    assert_eq!(ba.intent_block, 9);

    // Turn 3: Flail (7x2) again
    ba.turn = 3;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent_damage, 7);
    assert_eq!(ba.intent_hits, 2);

    // Turn 4: the second Boost
    ba.turn = 4;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent, Intent::Buff);

    // Turn 5 (Round 6, 1-based): HYPERBEAM (45 dmg) — the 5th own turn after startup
    ba.turn = 5;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent, Intent::Attack);
    assert_eq!(ba.intent_damage, 45, "Hyperbeam must deal 45 base damage");
    assert_eq!(ba.move_idx, AUTO_HYPER_BEAM);

    // Turn 6 (Round 7, 1-based): STUN after Hyperbeam
    ba.turn = 6;
    ba.roll_intent(80, &mut rng);
    assert_eq!(ba.intent, Intent::Stun, "Turn after Hyperbeam must be STUN");
    assert_eq!(ba.intent_damage, 0);
    assert_eq!(ba.move_idx, AUTO_STUNNED);

    // Turn 7 (Round 8, 1-based): Flail or Boost (NOT Stun!)
    ba.turn = 7;
    ba.roll_intent(80, &mut rng);
    assert_ne!(ba.intent, Intent::Stun, "Turn 7 must NOT be Stun");
    assert!(
        ba.intent == Intent::Attack || ba.intent == Intent::Buff,
        "Turn 7 must be Attack or Buff, got {:?}",
        ba.intent
    );
}

#[test]
fn test_adversarial_bronze_automaton_round_by_round_multi_turn() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let mut game = Game::new(deck, vec!["BronzeAutomaton".to_string()], 1.0, 42, vec![]);
    game.player.max_hp = 500;
    game.player.current_hp = 500;

    let mut intents = Vec::new();
    let get_auto = |g: &Game| {
        let m = g.monsters.iter().find(|m| m.name == "BronzeAutomaton").unwrap();
        (m.turn, m.intent, m.move_idx)
    };

    // Round 1 (turn 0)
    intents.push(get_auto(&game));
    game.end_player_turn(); // monster turn executes, spawns orbs: [BronzeOrb, BronzeAutomaton, BronzeOrb]
    assert_eq!(game.monsters.len(), 3);
    assert_eq!(game.monsters[0].name, "BronzeOrb");
    assert_eq!(game.monsters[1].name, "BronzeAutomaton");
    assert_eq!(game.monsters[2].name, "BronzeOrb");

    // Round 2 (turn 1)
    intents.push(get_auto(&game));
    game.end_player_turn();

    // Round 3 (turn 2)
    intents.push(get_auto(&game));
    game.end_player_turn();

    // Round 4 (turn 3)
    intents.push(get_auto(&game));
    game.end_player_turn();

    // Round 5 (turn 4)
    intents.push(get_auto(&game));
    game.end_player_turn();

    // Round 6 (turn 5)
    intents.push(get_auto(&game));
    game.end_player_turn();

    // Round 7 (turn 6)
    intents.push(get_auto(&game));

    for (turn, intent, move_idx) in &intents {
        println!("Turn {}: intent={:?}, move_idx={}", turn, intent, move_idx);
    }

    // Real cycle (BronzeAutomaton.java): R1 startup, R2 Flail, R3 Boost,
    // R4 Flail, R5 Boost, R6 HYPERBEAM (move_idx 2), R7 Stun (move_idx 3).
    assert_eq!(intents[5].1, Intent::Attack, "Round 6 (turn 5) must be Hyperbeam Attack");
    assert_eq!(intents[5].2, AUTO_HYPER_BEAM);
    assert_eq!(intents[5].0, 5);

    // Verify Round 7 is Stun (move_idx 3, intent Stun)
    assert_eq!(intents[6].1, Intent::Stun, "Round 7 (turn 6) must be Stun");
    assert_eq!(intents[6].2, AUTO_STUNNED);

    // Verify Round 2 (turn 1) recovered as Flail (NOT Stun)
    assert_ne!(intents[1].1, Intent::Stun, "Round 2 (turn 1) must NOT be Stun");
    assert!(
        intents[1].1 == Intent::Attack || intents[1].1 == Intent::Buff,
        "Round 2 (turn 1) must be Attack or Buff, got {:?}",
        intents[1].1
    );
}

// =========================================================================
// 5. The Champ Stress Tests
// =========================================================================

#[test]
fn test_adversarial_the_champ_limit_break_cleanses_heavy_debuffs_and_negative_str() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut champ = Monster::new("Champ", 1.0, &mut rng);
    assert_eq!(champ.max_hp, 420);
    assert_eq!(champ.current_hp, 420);

    // Inflict heavy debuffs
    champ.vulnerable = 20;
    champ.weak = 20;
    champ.poison = 100;
    champ.strength = -15; // heavily disarmed

    // Take damage crossing <= 50% HP (threshold = 210)
    // 420 - 220 = 200 HP <= 210
    champ.take_damage(220);

    // Real game parity (Champ.java): player damage does NOT trigger mid-turn interrupt.
    // Champ stays in phase 1 with debuffs intact until monster turn end (roll_intent).
    assert!(!champ.phase2, "Champ must NOT enter Phase 2 mid-turn during player damage");
    assert_eq!(champ.vulnerable, 20);
    assert_eq!(champ.weak, 20);
    assert_eq!(champ.poison, 100);
    assert_eq!(champ.strength, -15);

    // End of monster turn: roll_intent transitions to Phase 2 Limit Break (Move 7, Intent::Buff):
    champ.roll_intent(80, &mut rng);
    assert!(champ.phase2, "Champ must enter Phase 2 on turn end roll_intent");
    assert_eq!(champ.intent, Intent::Buff, "Limit break intent must be Buff");
    assert_eq!(champ.intent_damage, 0);
    // Champ.java parity: getMove() does not cleanse debuffs; debuffs remain until takeTurn(7)
    assert_eq!(champ.vulnerable, 20);
    assert_eq!(champ.weak, 20);
    assert_eq!(champ.poison, 100);
    assert_eq!(champ.strength, -15);

    // When takeTurn executes on monster turn (game.rs:run_monster_turn), debuffs are cleansed:
    let deck = vec![Card::new(CardId::Defend_R, false); 5];
    let mut game = Game::new(deck, vec!["Champ".to_string()], 1.0, 42, vec![]);
    game.monsters[0] = champ;
    game.run_monster_turn();
    assert_eq!(game.monsters[0].vulnerable, 0, "Vulnerable must be cleansed to 0 upon takeTurn");
    assert_eq!(game.monsters[0].weak, 0, "Weak must be cleansed to 0 upon takeTurn");
    assert_eq!(game.monsters[0].poison, 0, "Poison must be cleansed to 0 upon takeTurn");
    assert_eq!(game.monsters[0].strength, 6, "Negative strength must be reset to 0 then +6 gained");
}

#[test]
fn test_adversarial_the_champ_execute_deals_double_hit_with_strength() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let mut game = Game::new(deck, vec!["Champ".to_string()], 1.0, 42, vec![]);

    // Trigger Phase 2 Limit Break
    game.monsters[0].current_hp = 200;
    game.monsters[0].phase2 = true;
    game.monsters[0].strength = 6;
    game.monsters[0].move_idx = 7; // ANGER (Champ.java move id 7) just executed

    // Next turn intent should be Execute (Champ.java move id 3, 10x2)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    game.monsters[0].roll_intent(80, &mut rng);

    assert_eq!(game.monsters[0].intent, Intent::Attack);
    assert_eq!(game.monsters[0].intent_damage, 10);
    assert_eq!(game.monsters[0].intent_hits, 2);
    assert_eq!(game.monsters[0].move_idx, CHAMP_EXECUTE);

    // Player takes execute damage: 2 hits, each hit dealing (10 + 6) = 16 dmg
    let p_hp_before = game.player.current_hp;
    game.player.block = 0;

    game.run_monster_turn();

    let total_dmg_taken = p_hp_before - game.player.current_hp;
    assert_eq!(
        total_dmg_taken, 32,
        "Execute must deal exactly 2 hits of (10 + Strength) damage = 16 * 2 = 32"
    );
}

#[test]
fn test_adversarial_champ_midturn_limit_break_with_multi_hit_card() {
    let deck = vec![Card::new(CardId::TwinStrike, false); 10];
    let mut game = Game::new(deck, vec!["Champ".to_string()], 1.0, 42, vec![]);

    // Set Champ HP to 215 (just above 210 threshold)
    game.monsters[0].current_hp = 215;
    game.monsters[0].vulnerable = 5;
    game.monsters[0].weak = 5;
    game.monsters[0].poison = 30;

    // Player plays Twin Strike (deals 5x2 unblocked damage, with Vulnerable 5 * 1.5 = 7 per hit)
    // Hit 1 deals 7 damage -> HP drops to 208 <= 210.
    // Real Slay the Spire parity: Champ does NOT interrupt mid-action (Champ.java has no mid-turn interrupt).
    let card = Card::new(CardId::TwinStrike, false);
    game.execute_card(card, 0, 0);

    assert!(!game.monsters[0].phase2, "Limit break must NOT trigger mid-action (unlike The Guardian)");
    assert_eq!(game.monsters[0].vulnerable, 5, "Vulnerable remains active throughout player turn");
    assert_ne!(game.monsters[0].intent, Intent::Buff,
        "Champ keeps its telegraphed phase-1 move (no Anger interrupt mid-action)");

    // When turn ends, Champ finishes current move then rolls Limit Break:
    game.apply_action(ACTION_END_TURN);
    assert!(game.monsters[0].phase2, "Limit break triggers after monster turn");
    assert_eq!(game.monsters[0].intent, Intent::Buff);
    assert_eq!(game.monsters[0].move_idx, CHAMP_ANGER);

    // On next turn, Champ executes Limit Break (Anger): cleanses and gains +6 Strength
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.monsters[0].strength, 6);
    assert_eq!(game.monsters[0].vulnerable, 0);
    assert_eq!(game.monsters[0].intent, Intent::Attack); // Rolls Execute next
}

#[test]
fn test_adversarial_centurion_protect_shields_mystic_not_self() {
    let deck = vec![Card::new(CardId::Defend_R, false); 10];
    let encounter = vec!["Centurion".to_string(), "Mystic".to_string()];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Both monsters alive: Centurion Defends (Protect)
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 15;
    game.monsters[1].intent = Intent::Buff;
    game.monsters[1].intent_block = 0;

    game.run_monster_turn();

    // Centurion.java parity: GainBlockRandomMonsterAction shields Mystic (15 block), NOT Centurion (0 block)
    assert_eq!(game.monsters[0].block, 0, "Centurion must NOT gain block for itself when protecting ally");
    assert_eq!(game.monsters[1].block, 15, "Mystic must receive 15 block from Centurion");

    // Now Mystic dies
    game.monsters[1].alive = false;
    game.monsters[0].block = 0;
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 15;

    game.run_monster_turn();

    // Centurion alone: GainBlockRandomMonsterAction targets self when no valid allies exist
    assert_eq!(game.monsters[0].block, 15, "Centurion alone must gain 15 block for itself");
}

#[test]
fn test_adversarial_gremlin_leader_encourage_and_stab_fidelity() {
    let deck = vec![Card::new(CardId::Defend_R, false); 10];
    let encounter = vec![
        "GremlinLeader".to_string(),
        "GremlinFat".to_string(),
        "GremlinWarrior".to_string(),
    ];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Encourage move (Move 3)
    game.monsters[0].intent = Intent::AttackDefend;
    game.monsters[0].intent_block = 6;
    game.monsters[1].block = 0;
    game.monsters[2].block = 0;

    game.run_monster_turn();

    // GremlinLeader.java parity: Encourage grants +6 block to minions ONLY, NOT to Gremlin Leader
    assert_eq!(game.monsters[0].block, 0, "Gremlin Leader must NOT gain block from Encourage");
    assert_eq!(game.monsters[1].block, 6, "GremlinFat must receive 6 block from Encourage");
    assert_eq!(game.monsters[2].block, 6, "GremlinWarrior must receive 6 block from Encourage");

    // Stab move: GremlinLeader.java parity STAB_DMG = 6, STAB_AMT = 3 (18 dmg)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
    let mut leader = Monster::new("GremlinLeader", 1.0, &mut rng);
    // Force Stab roll with 0 minions
    let mut rolled_stab = false;
    for seed in 0..100 {
        let mut test_rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        leader.roll_intent_with_minions(80, 0, &mut test_rng);
        if leader.intent == Intent::Attack {
            assert_eq!(leader.intent_damage, 6, "Stab damage must be 6 (STAB_DMG = 6 in GremlinLeader.java)");
            assert_eq!(leader.intent_hits, 3, "Stab hits must be 3");
            rolled_stab = true;
            break;
        }
    }
    assert!(rolled_stab, "Leader must roll Stab in at least one sample");
}

#[test]
fn test_adversarial_byrd_record_move_sync() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut byrd = Monster::new("Byrd", 1.0, &mut rng);

    // fidelity25: `Monster::new` now draws the turn-0 telegraph from the caller's
    // game RNG — exactly like the real game's battle-start RollMoveAction — so the
    // FIRST telegraphed move (Peck = 1 or Caw = 6) is produced by the constructor
    // call above rather than by this roll. What this test still owns is the
    // invariant itself: move_idx and last_move never drift apart, at battle start
    // or across any number of subsequent rolls.
    assert_eq!(byrd.move_idx, byrd.last_move, "move_idx must equal last_move");
    assert!(
        byrd.last_move == 1 || byrd.last_move == 6,
        "Byrd's first telegraphed move must be Peck (1x5) or Caw (+1 Str), got {}",
        byrd.last_move
    );

    // Roll 20 further turns and verify move_idx always stays in sync
    for _ in 0..20 {
        byrd.roll_intent(80, &mut rng);
        assert_eq!(byrd.move_idx, byrd.last_move, "move_idx and last_move must stay synchronized");
    }
}
