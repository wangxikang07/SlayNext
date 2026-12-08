//! Adversarial Empirical Invariant Test Suite for Milestone M2.
//! Author: challenger_m2_2
//! Validates:
//! 1. Three Keys & Campfire Invariants:
//!    - Campfire Recall option: if player already has ruby key, is can_recall false?
//!    - Coffee Dripper relic: if held, can_rest is false, but can_recall is true.
//!    - Run completion check: If player defeats Act 3 boss with only 2 keys, does the run terminate cleanly as victory (no Act 4)? If all 3 keys are held, does it transition to Act 4 with floor 52-56?
//! 2. Corrupt Heart Invariants:
//!    - Heart turn rotation:
//!      - Turn 1: Debuff (Vulnerable, Frail, Weak, 5 Dazed/Wound/etc).
//!      - Turn 2/3: Alternates between Blood Shots (2x15) and Echo (45).
//!      - Turn 4: Buff (+2 Str, remove negative Str, +1 Beat of Death).
//!      - Verify scaling: does strength keep stacking every 3 turns after?
//! 3. Spire Shield & Spear Surrounded Invariants:
//!    - 110 & 160 HP, Artifact 2, Facing direction tracking, +50% backstab, surrounded removal on death.

use sts_rust_engine::campfire::Campfire;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::game::{Game, ACTION_END_TURN};
use sts_rust_engine::monster::Intent;
use sts_rust_engine::player::Player;

// =========================================================================
// 1. Three Keys & Campfire Invariants
// =========================================================================

#[test]
fn test_invariant_campfire_recall_when_ruby_key_held() {
    let mut player = Player::new(80, vec![]);
    assert!(!player.has_ruby_key);
    assert!(Campfire::can_recall(&player), "can_recall must be true when ruby key is not held");

    // Execute recall: acquires ruby key
    assert!(Campfire::execute_recall(&mut player), "First recall must succeed");
    assert!(player.has_ruby_key, "Player must have ruby key");

    // INVARIANT: can_recall must be FALSE when ruby key is already held
    assert!(!Campfire::can_recall(&player), "can_recall must be false when ruby key is held");

    // INVARIANT: execute_recall must return FALSE and not corrupt state
    assert!(!Campfire::execute_recall(&mut player), "Subsequent execute_recall must fail");
    assert!(player.has_ruby_key);
}

#[test]
fn test_invariant_coffee_dripper_campfire_interactions() {
    let mut player = Player::new(80, vec![]);
    player.current_hp = 50;

    // Normal player
    assert!(Campfire::can_rest(&player));
    assert!(Campfire::can_recall(&player));

    // Player with Coffee Dripper
    player.relics.push("CoffeeDripper".to_string());

    // INVARIANT: can_rest is FALSE, but can_recall is TRUE
    assert!(!Campfire::can_rest(&player), "Coffee Dripper must disable resting");
    assert!(Campfire::can_recall(&player), "Coffee Dripper must NOT disable recall");

    // Full run macro actions integration
    let mut engine = FullRunEngine::new(42);
    engine.phase = RunPhase::Campfire;
    engine.player.relics.push("CoffeeDripper".to_string());

    let actions = engine.valid_macro_actions();
    assert!(!actions.contains(&0), "Macro actions must NOT include Rest (0) with Coffee Dripper");
    assert!(actions.contains(&2), "Macro actions MUST include Recall (2) when ruby key missing");

    // Acquire ruby key: Recall option must disappear
    engine.player.has_ruby_key = true;
    let actions_after = engine.valid_macro_actions();
    assert!(!actions_after.contains(&0), "Rest still disabled");
    assert!(!actions_after.contains(&2), "Recall must disappear once ruby key is held");
}

#[test]
fn test_invariant_act3_boss_victory_two_keys_terminates_victory_no_act4() {
    // Permutations of 2 keys:
    let two_key_combos = [
        ("Emerald + Ruby", true, true, false),
        ("Ruby + Sapphire", false, true, true),
        ("Emerald + Sapphire", true, false, true),
    ];

    for (desc, emerald, ruby, sapphire) in two_key_combos {
        let mut engine = FullRunEngine::new(777);
        engine.act = 3;
        let boss_idx = engine.map.boss_node_idx;
        engine.current_node_idx = Some(boss_idx);
        engine.map.nodes[boss_idx].room_type = sts_rust_engine::map::RoomType::Boss;

        engine.player.has_emerald_key = emerald;
        engine.player.has_ruby_key = ruby;
        engine.player.has_sapphire_key = sapphire;

        // Simulate defeating Act 3 boss and skipping card reward
        engine.resolve_battle_end(true, 60);
        engine.pick_card_reward(10);

        // INVARIANT: Run terminates cleanly as Victory at Act 3, NO Act 4 transition!
        assert_eq!(
            engine.phase,
            RunPhase::Victory,
            "{} must cleanly terminate in Victory",
            desc
        );
        assert_eq!(
            engine.act,
            3,
            "{} must remain at Act 3 (no Act 4 transition)",
            desc
        );
    }
}

#[test]
fn test_invariant_act3_boss_victory_three_keys_transitions_to_act4_properly() {
    let mut engine = FullRunEngine::new(888);
    engine.act = 3;
    let boss_idx = engine.map.boss_node_idx;
    engine.current_node_idx = Some(boss_idx);
    engine.map.nodes[boss_idx].room_type = sts_rust_engine::map::RoomType::Boss;

    engine.player.has_emerald_key = true;
    engine.player.has_ruby_key = true;
    engine.player.has_sapphire_key = true;
    engine.player.current_hp = 25;
    engine.player.max_hp = 80;

    // Defeat Act 3 boss: Epoch 7 transitions directly to Act 4 Map (no CardReward / BossRelic)
    engine.resolve_battle_end(true, 25);

    // INVARIANT: Transitions to Act 4!
    assert_eq!(engine.act, 4, "Act must be 4");
    assert_eq!(engine.current_floor, 51, "Floor must be 51");
    assert_eq!(engine.current_act_boss, "CorruptHeart", "Boss must be CorruptHeart");
    assert_eq!(engine.phase, RunPhase::Map, "Phase must be Map");
    assert_eq!(
        engine.player.current_hp, engine.player.max_hp,
        "Player must be healed to full max HP"
    );

    // INVARIANT: Act 4 floors 52 to 56 progression
    // Room 0: Rest (Floor 52)
    engine.select_map_node(0);
    assert_eq!(engine.current_floor, 52);
    assert_eq!(engine.phase, RunPhase::Campfire);
    engine.execute_campfire_choice(1); // Smith

    // Room 1: Shop (Floor 53)
    engine.select_map_node(1);
    assert_eq!(engine.current_floor, 53);
    assert_eq!(engine.phase, RunPhase::Shop);
    engine.execute_shop_action(99); // Leave

    // Room 2: Elite (Floor 54) - Spire Shield & Spear
    engine.select_map_node(2);
    assert_eq!(engine.current_floor, 54);
    assert_eq!(engine.phase, RunPhase::Battle);
    let battle = engine.active_battle.as_ref().unwrap();
    assert_eq!(battle.monsters.len(), 2);
    assert_eq!(battle.monsters[0].name, "SpireShield");
    assert_eq!(battle.monsters[1].name, "SpireSpear");
    engine.resolve_battle_end(true, 75);
    engine.pick_card_reward(10);

    // Room 3: Boss (Floor 55) - Corrupt Heart
    engine.select_map_node(3);
    assert_eq!(engine.current_floor, 55);
    assert_eq!(engine.phase, RunPhase::Battle);
    let boss_battle = engine.active_battle.as_ref().unwrap();
    assert_eq!(boss_battle.monsters.len(), 1);
    assert_eq!(boss_battle.monsters[0].name, "CorruptHeart");
    engine.resolve_battle_end(true, 40);
    engine.pick_card_reward(10);

    // INVARIANT: Defeating Corrupt Heart triggers final Victory at Act 4
    assert_eq!(engine.phase, RunPhase::Victory);
    assert_eq!(engine.act, 4);
    assert!(engine.current_floor >= 55 && engine.current_floor <= 56);
}

// =========================================================================
// 2. Corrupt Heart Turn Rotation & Scaling Invariants
// =========================================================================

#[test]
fn test_invariant_corrupt_heart_turn_rotation_and_scaling() {
    let deck = vec![Card::new(CardId::Defend_R, false); 30];
    let mut game = Game::new(deck, vec!["CorruptHeart".to_string()], 1.0, 42, vec![]);
    game.player.current_hp = 5000;
    game.player.max_hp = 5000;

    // INVARIANT 1: Initial Heart stats
    assert_eq!(game.monsters[0].name, "CorruptHeart");
    assert_eq!(game.monsters[0].max_hp, 750);
    assert_eq!(game.monsters[0].current_hp, 750);
    assert_eq!(game.monsters[0].beat_of_death, 1);
    assert_eq!(game.monsters[0].invincible, 300);
    // Epoch `fidelity37-act4-heart-epoch3`: the heart spawns WITHOUT Artifact
    // (Artifact 2 arrives with its first buff, CorruptHeart.java:122-126).
    assert_eq!(game.monsters[0].artifact, 0);

    // INVARIANT 2: Turn 1 is Debuff (Debilitate), move byte 3 like the real game
    assert_eq!(game.monsters[0].turn, 0);
    assert_eq!(game.monsters[0].intent, Intent::Debuff);
    assert_eq!(game.monsters[0].move_idx, 3);

    let total_cards_before = game.player.draw_pile.len() + game.player.hand.len() + game.player.discard_pile.len();
    game.apply_action(ACTION_END_TURN); // End Turn 1 -> Debilitate executes, pushes 5 cards, starts Turn 2 by drawing 5 cards

    assert_eq!(game.player.vulnerable, 2, "Debilitate applies 2 Vulnerable");
    assert_eq!(game.player.weak, 2, "Debilitate applies 2 Weak");
    assert_eq!(game.player.frail, 2, "Debilitate applies 2 Frail");

    let total_cards_after = game.player.draw_pile.len() + game.player.hand.len() + game.player.discard_pile.len();
    assert_eq!(
        total_cards_after,
        total_cards_before + 5,
        "Debilitate adds exactly 5 status cards to deck"
    );
    let all_ids: Vec<CardId> = game
        .player
        .hand
        .iter()
        .chain(game.player.draw_pile.iter())
        .chain(game.player.discard_pile.iter())
        .map(|c| c.id)
        .collect();
    assert!(all_ids.contains(&CardId::Dazed));
    assert!(all_ids.contains(&CardId::Slimed));
    assert!(all_ids.contains(&CardId::Wound));
    assert!(all_ids.contains(&CardId::Burn));
    assert!(all_ids.contains(&CardId::Void));

    // INVARIANT 3+4: the two attack turns of the first cycle contain exactly one
    // Blood Shots (2x12 at A0) and one Echo (40 at A0), in a RANDOMIZED order
    // (CorruptHeart.java getMove: randomBoolean first, then "the other").
    assert_eq!(game.monsters[0].turn, 1);
    assert_eq!(game.monsters[0].intent, Intent::Attack);
    let t2 = (game.monsters[0].intent_damage, game.monsters[0].intent_hits);
    let t2_move = game.monsters[0].move_idx;
    game.apply_action(ACTION_END_TURN); // Blood Shots or Echo executes

    assert_eq!(game.monsters[0].turn, 2);
    assert_eq!(game.monsters[0].intent, Intent::Attack);
    let t3 = (game.monsters[0].intent_damage, game.monsters[0].intent_hits);
    let t3_move = game.monsters[0].move_idx;
    let mut pair = [t2, t3];
    pair.sort();
    assert_eq!(pair, [(2, 12), (40, 1)], "one Blood Shots (2x12) + one Echo (40) per cycle");
    assert_eq!(t2_move, if t2 == (2, 12) { 1 } else { 2 });
    assert_eq!(t3_move, if t3 == (2, 12) { 1 } else { 2 });

    game.apply_action(ACTION_END_TURN); // the other attack executes

    // INVARIANT 5: Turn 4 is Buff (move byte 4)
    assert_eq!(game.monsters[0].turn, 3);
    assert_eq!(game.monsters[0].intent, Intent::Buff);
    assert_eq!(game.monsters[0].move_idx, 4);

    // Apply negative strength before buff execution to test cleanse
    game.monsters[0].strength = -6;
    let artifact_before = game.monsters[0].artifact;

    game.apply_action(ACTION_END_TURN); // End Turn 4 -> Buff executes

    // Invariant: negative strength cleansed, +2 Strength granted -> strength = +2.
    // Epoch `fidelity37-act4-heart-epoch3`: the FIRST buff is Artifact 2 only; Beat of
    // Death +1 is the SECOND buff (CorruptHeart.java:122-130).
    assert_eq!(game.monsters[0].strength, 2, "first buff cleanses negative strength and gives +2 Str");
    assert_eq!(game.monsters[0].beat_of_death, 1, "first buff must NOT raise Beat of Death");
    assert_eq!(game.monsters[0].artifact, artifact_before + 2, "first buff gives +2 Artifact");

    // INVARIANT 6+7: the next two turns are the other attack then the buff, both with
    // +2 Strength already applied (the raw stats are unchanged, Strength is folded in
    // at damage time).
    assert_eq!(game.monsters[0].turn, 4);
    assert_eq!(game.monsters[0].intent, Intent::Attack);
    let t5 = (game.monsters[0].intent_damage, game.monsters[0].intent_hits);
    game.apply_action(ACTION_END_TURN);

    assert_eq!(game.monsters[0].turn, 5);
    assert_eq!(game.monsters[0].intent, Intent::Attack);
    let t6 = (game.monsters[0].intent_damage, game.monsters[0].intent_hits);
    let mut pair = [t5, t6];
    pair.sort();
    assert_eq!(pair, [(2, 12), (40, 1)]);
    game.apply_action(ACTION_END_TURN);

    // INVARIANT 8: the SECOND buff (turn 7 overall) is Beat of Death +1 and +2 Str
    assert_eq!(game.monsters[0].turn, 6);
    assert_eq!(game.monsters[0].intent, Intent::Buff);
    let bod_before_second = game.monsters[0].beat_of_death;
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.monsters[0].strength, 4, "second buff stacks Strength to +4");
    assert_eq!(game.monsters[0].beat_of_death, bod_before_second + 1,
               "second buff grants Beat of Death +1");

    // INVARIANT 9: the next cycle is the two attacks (2x12 / 40) in either order
    assert_eq!(game.monsters[0].turn, 7);
    assert_eq!(game.monsters[0].intent, Intent::Attack);
    let t8 = (game.monsters[0].intent_damage, game.monsters[0].intent_hits);
    game.apply_action(ACTION_END_TURN);

    assert_eq!(game.monsters[0].turn, 8);
    assert_eq!(game.monsters[0].intent, Intent::Attack);
    let t9 = (game.monsters[0].intent_damage, game.monsters[0].intent_hits);
    let mut pair2 = [t8, t9];
    pair2.sort();
    assert_eq!(pair2, [(2, 12), (40, 1)]);
    game.apply_action(ACTION_END_TURN);

    // INVARIANT 10: the THIRD buff grants Painful Stabs (and the usual +2 Strength)
    assert_eq!(game.monsters[0].turn, 9);
    assert_eq!(game.monsters[0].intent, Intent::Buff);
    let bod_before_third = game.monsters[0].beat_of_death;
    game.apply_action(ACTION_END_TURN);
    assert_eq!(game.monsters[0].strength, 6, "third buff stacks Strength to +6");
    assert!(game.monsters[0].painful_stabs, "third buff grants Painful Stabs");
    assert_eq!(game.monsters[0].beat_of_death, bod_before_third,
               "third buff does not touch Beat of Death");
}

// =========================================================================
// 3. Spire Shield & Spear Surrounded Invariants
// =========================================================================

#[test]
fn test_invariant_spire_shield_and_spear_surrounded_and_death() {
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let mut game = Game::new(
        deck,
        vec!["SpireShield".to_string(), "SpireSpear".to_string()],
        1.0,
        42,
        vec![],
    );

    assert_eq!(game.monsters[0].name, "SpireShield");
    assert_eq!(game.monsters[0].max_hp, 110);
    assert_eq!(game.monsters[0].artifact, 1);

    assert_eq!(game.monsters[1].name, "SpireSpear");
    assert_eq!(game.monsters[1].max_hp, 160);
    assert_eq!(game.monsters[1].artifact, 1);

    // Initial player facing is 1 (facing Spear, native Ironclad default)
    assert_eq!(game.player.player_facing, 1);

    // Target monster 0 (Shield): player facing flips to 0
    game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
    game.player.energy = 3;
    game.apply_action(0); // Play card 0 on monster 0
    assert_eq!(game.player.player_facing, 0);

    // Spear (monster 1) is behind player. Spear deals 10 damage + 50% backstab = 15 damage
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 10;
    game.monsters[1].intent_hits = 1;
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 0;

    let hp_before = game.player.current_hp;
    game.apply_action(ACTION_END_TURN);
    let damage_taken = hp_before - game.player.current_hp;
    assert_eq!(damage_taken, 15, "Backstab from behind deals +50% damage (10 -> 15)");

    // Kill monster 0 (Shield): Surrounded condition breaks!
    game.monsters[0].alive = false;
    game.monsters[0].current_hp = 0;

    // Spear attacks for 20 damage: player facing is 0 (Shield), but Shield is dead.
    game.player.player_facing = 0;
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 20;
    game.monsters[1].intent_hits = 1;

    let hp_before2 = game.player.current_hp;
    game.apply_action(ACTION_END_TURN);
    let damage_taken2 = hp_before2 - game.player.current_hp;
    assert_eq!(damage_taken2, 20, "When 1 enemy is dead, Surrounded bonus is NOT applied");
}
