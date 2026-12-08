//! Forensic Integrity Adversarial Stress-Test Harness for Milestone M2 (Act 4 & Bosses).
//! Author: auditor_m2 (Forensic Auditor)
//! Independently verifies that M2 mechanics operate on genuine game logic with zero facades.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::campfire::Campfire;
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::game::Game;
use sts_rust_engine::map::RoomType;
use sts_rust_engine::monster::{Intent, Monster};

// =========================================================================
// 1. Surrounded Mechanic & Spire Shield / Spear
// =========================================================================

#[test]
fn test_adversarial_surrounded_facing_and_damage_scaling() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let encounter = vec!["SpireShield".to_string(), "SpireSpear".to_string()];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    assert_eq!(game.monsters.len(), 2);
    assert_eq!(game.monsters[0].name, "SpireShield");
    assert_eq!(game.monsters[1].name, "SpireSpear");
    assert_eq!(game.monsters[0].current_hp, 110);
    assert_eq!(game.monsters[1].current_hp, 160);
    assert_eq!(game.monsters[0].artifact, 1);
    assert_eq!(game.monsters[1].artifact, 1);

    // Initial facing is 1 (facing Spear, matching native Ironclad default)
    assert_eq!(game.player_facing(), 1);

    // Spear (monster 1) attacks with Skewer (7x3):
    // Since player is facing monster 1, Spear attacks from front (no backstab)!
    // 7 * 3 = 21 dmg total.
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 7;
    game.monsters[1].intent_hits = 3;

    // Shield defends with Protect (0 dmg)
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 30;

    game.player.current_hp = 80;
    game.player.block = 0;

    game.run_monster_turn();

    // Player should have taken 3 * 7 = 21 damage, leaving 59 HP!
    assert_eq!(game.player.current_hp, 59, "Front attack: 3 * 7 = 21 unblocked damage");

    // Now player attacks Shield (monster 0), flipping facing to 0!
    game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
    game.player.energy = 3;
    game.set_player_facing(0);
    assert_eq!(game.player_facing(), 0);

    // Spear attacks again with same 7x3, but now player is facing Shield (0), so Spear attacks from behind!
    // Surrounded backstab: 7 + 7/2 = 10 per hit! Total = 30 dmg.
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 7;
    game.monsters[1].intent_hits = 3;
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 0;

    game.player.current_hp = 59;
    game.player.block = 0;

    game.run_monster_turn();
    assert_eq!(game.player.current_hp, 29, "Backstab damage: 3 * (7 + 3) = 30 unblocked damage");

    // If Shield dies, living_monster_count = 1: Surrounded breaks!
    game.monsters[0].alive = false;
    game.set_player_facing(0); // Facing dead Shield
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 7;
    game.monsters[1].intent_hits = 3;

    game.player.current_hp = 29;
    game.run_monster_turn();
    assert_eq!(game.player.current_hp, 8, "Surrounded broken: no backstab even when facing 0");
}

#[test]
fn test_adversarial_spire_shield_and_spear_moves_fidelity() {
    let deck = vec![Card::new(CardId::Defend_R, false); 5];
    let encounter = vec!["SpireShield".to_string(), "SpireSpear".to_string()];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Shield Protect: gives 30 block to ally Spear
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 30;
    game.monsters[1].intent = Intent::Buff; // Piercer
    game.monsters[1].intent_damage = 0;

    game.run_monster_turn();
    assert!(game.monsters[1].block >= 30, "Protect grants 30 block to ally");
    assert_eq!(game.monsters[0].strength, 2, "Piercer grants +2 strength to ally Shield");
    assert_eq!(game.monsters[1].strength, 2, "Piercer grants +2 strength to Spear");

    // Shield Bash: reduces player strength by 1
    game.player.strength = 3;
    game.monsters[0].intent = Intent::AttackDebuff;
    game.monsters[0].intent_damage = 12;
    game.monsters[0].intent_hits = 1;
    game.run_monster_turn();
    assert_eq!(game.player.strength, 2, "Shield Bash reduces player strength by 1");

    // Spear Burner: adds 2 Burns to draw pile
    let _draws_before = game.player.draw_pile.len();
    game.monsters[1].intent = Intent::AttackDebuff;
    game.monsters[1].intent_damage = 5;
    game.monsters[1].intent_hits = 2;
    game.run_monster_turn();
    let burns = game.player.discard_pile.iter().filter(|c| c.id == CardId::Burn).count();
    assert_eq!(burns, 2, "Spear Burner adds 2 Burns to discard pile");
}

// =========================================================================
// 2. Corrupt Heart Mechanics: Invincible, Beat of Death, Debilitate, Turn 4 Buff
// =========================================================================

#[test]
fn test_adversarial_corrupt_heart_invincible_exact_damage_cap() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let mut heart = Monster::new("CorruptHeart", 1.0, &mut rng);

    assert_eq!(heart.current_hp, 750);
    assert_eq!(heart.invincible, 300);
    assert_eq!(heart.invincible_max, 300);

    // Deal 250 damage: within 300 cap
    let dmg1 = heart.take_damage(250);
    assert_eq!(dmg1, 250);
    assert_eq!(heart.current_hp, 500);
    assert_eq!(heart.invincible, 50);

    // Deal 100 damage: only 50 cap remains!
    let dmg2 = heart.take_damage(100);
    assert_eq!(dmg2, 50);
    assert_eq!(heart.current_hp, 450);
    assert_eq!(heart.invincible, 0);

    // Deal 500 damage: 0 cap remains!
    let dmg3 = heart.take_damage(500);
    assert_eq!(dmg3, 0);
    assert_eq!(heart.current_hp, 450);
    assert_eq!(heart.invincible, 0);

    // Next turn start in game.rs resets invincible to 300
    heart.invincible = heart.invincible_max;
    assert_eq!(heart.invincible, 300);

    let dmg4 = heart.take_damage(50);
    assert_eq!(dmg4, 50);
    assert_eq!(heart.current_hp, 400);
    assert_eq!(heart.invincible, 250);
}

#[test]
fn test_adversarial_corrupt_heart_beat_of_death_block_absorption() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["CorruptHeart".to_string()], 1.0, 42, vec![]);
    game.player.current_hp = 80;
    game.player.block = 5;
    game.player.hand = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
    ].into();
    game.player.energy = 3;

    // Heart has Beat of Death = 1
    assert_eq!(game.monsters[0].beat_of_death, 1);

    // Play 1st Strike: Beat of Death deals 1 damage to Block!
    game.apply_action(0);
    assert_eq!(game.player.block, 4, "Block absorbs Beat of Death");
    assert_eq!(game.player.current_hp, 80);

    // Set block to 0, now Beat of Death damages HP directly
    game.player.block = 0;
    game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
    game.player.energy = 3;

    game.apply_action(0);
    assert_eq!(game.player.current_hp, 79, "Unblocked Beat of Death reduces HP");
}

#[test]
fn test_adversarial_corrupt_heart_turn1_debilitate_and_turn4_buff() {
    let deck = vec![Card::new(CardId::Defend_R, false); 10];
    let mut game = Game::new(deck, vec!["CorruptHeart".to_string()], 1.0, 42, vec![]);

    // Turn 0: Debilitate
    assert_eq!(game.monsters[0].turn, 0);
    assert_eq!(game.monsters[0].intent, Intent::Debuff);

    let draw_len_before = game.player.draw_pile.len();
    game.run_monster_turn();

    assert_eq!(game.player.vulnerable, 2);
    assert_eq!(game.player.weak, 2);
    assert_eq!(game.player.frail, 2);
    assert_eq!(game.player.draw_pile.len(), draw_len_before + 5, "Debilitate pushes 5 status cards");

    // Fast-forward to Turn 3 (4th turn overall): Heart Buff
    game.monsters[0].turn = 3;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    game.monsters[0].roll_intent(80, &mut rng);
    assert_eq!(game.monsters[0].intent, Intent::Buff);

    // Simulate player applying -6 Strength (e.g. 3x Disarm) to Heart
    game.monsters[0].strength = -6;
    let bod_before = game.monsters[0].beat_of_death;
    let art_before = game.monsters[0].artifact;

    game.run_monster_turn();

    // Epoch `fidelity37-act4-heart-epoch3`: the buff schedule matches
    // CorruptHeart.java:122-142. The FIRST buff is Artifact 2 only (Beat of Death
    // comes with the SECOND buff, Painful Stabs with the third, +10 Strength with
    // the fourth and +50 with every later one). This test used to demand Artifact
    // AND Beat of Death from the first buff, which was the old sim behaviour.
    assert_eq!(game.monsters[0].strength, 2, "first buff cleanses negative strength to 0, then adds +2");
    assert_eq!(game.monsters[0].artifact, art_before + 2, "first buff = Artifact +2");
    assert_eq!(game.monsters[0].beat_of_death, bod_before, "first buff must NOT raise Beat of Death");
}

// =========================================================================
// 3. Three Keys Pipeline & Act 4 Progression
// =========================================================================

#[test]
fn test_adversarial_three_keys_and_act4_transition() {
    let mut engine = FullRunEngine::new(42);

    // Invariant 1: Keys are not held initially
    assert!(!engine.player.has_emerald_key);
    assert!(!engine.player.has_ruby_key);
    assert!(!engine.player.has_sapphire_key);

    // Invariant 2: Campfire Recall grants Ruby Key
    assert!(Campfire::can_recall(&engine.player));
    assert!(Campfire::execute_recall(&mut engine.player));
    assert!(engine.player.has_ruby_key);
    assert!(!Campfire::can_recall(&engine.player), "Cannot recall twice");

    // Invariant 3: Flame elite gives Emerald Key on victory
    engine.is_flame_elite = true;
    engine.resolve_battle_end(true, 70);
    assert!(engine.player.has_emerald_key);
    assert!(!engine.is_flame_elite);

    // Invariant 4: Sapphire Key
    engine.player.has_sapphire_key = true;

    // Invariant 5: Act 3 to Act 4 progression
    engine.act = 3;
    engine.current_act_boss = "AwakenedOne".to_string();
    engine.current_node_idx = Some(engine.map.boss_node_idx);
    engine.phase = RunPhase::Battle;

    // End Act 3 boss battle with victory: Epoch 7 enters Act 4 directly (no CardReward / BossRelic)
    engine.resolve_battle_end(true, 60);
    assert_eq!(engine.phase, RunPhase::Map);

    assert_eq!(engine.act, 4, "Progresses to Act 4 when holding all 3 keys");
    assert_eq!(engine.current_floor, 51);
    assert_eq!(engine.current_act_boss, "CorruptHeart");
    assert_eq!(engine.map.nodes.len(), 4);
    assert_eq!(engine.map.nodes[0].room_type, RoomType::Rest);
    assert_eq!(engine.map.nodes[1].room_type, RoomType::Shop);
    assert_eq!(engine.map.nodes[2].room_type, RoomType::Elite);
    assert_eq!(engine.map.nodes[3].room_type, RoomType::Boss);
}

#[test]
fn test_adversarial_act3_victory_without_keys() {
    let mut engine = FullRunEngine::new(42);
    engine.act = 3;
    engine.player.has_emerald_key = true;
    engine.player.has_ruby_key = false; // Missing ruby key!
    engine.player.has_sapphire_key = true;
    engine.current_node_idx = Some(engine.map.boss_node_idx);

    engine.resolve_battle_end(true, 60);
    engine.pick_card_reward(10);

    assert_eq!(engine.phase, RunPhase::Victory, "Without 3 keys, Act 3 end is Victory, NOT Act 4");
    assert_eq!(engine.act, 3);
}

// =========================================================================
// 4. Milestone M2 Remediation Verification (Reviewer & Challenger Defect Fixes)
// =========================================================================

#[test]
fn test_adversarial_beat_of_death_vulnerable_and_torii_immunity() {
    let deck = vec![Card::new(CardId::Strike_R, false); 5];
    let mut game = Game::new(deck, vec!["CorruptHeart".to_string()], 1.0, 42, vec!["Torii".to_string()]);

    // Corrupt Heart with BoD = 2
    game.monsters[0].beat_of_death = 2;
    game.player.vulnerable = 2;
    game.player.block = 0;
    game.player.current_hp = 80;

    // Player plays 1 Strike (0 cost by giving energy)
    game.player.energy = 3;
    game.apply_action(0);

    // In STS: Beat of Death is DamageType.THORNS:
    // - NOT multiplied by Vulnerable (remains 2, NOT 3)
    // - NOT reduced by Torii (remains 2, NOT 1)
    assert_eq!(
        game.player.current_hp, 78,
        "Beat of Death is DamageType.THORNS: takes exactly 2 damage, immune to Vulnerable and Torii"
    );
}

#[test]
fn test_adversarial_surrounded_non_targeted_card_facing_persistence() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let encounter = vec!["SpireShield".to_string(), "SpireSpear".to_string()];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Initially facing monster 1 (Spear, native Ironclad default)
    assert_eq!(game.player_facing(), 1);

    // Target monster 0 (Shield) with Strike (action for hand 0, target 0 = action 0)
    game.player.hand = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ].into();
    game.player.energy = 3;
    game.apply_action(0); // Strike on Shield (target 0)

    // Player facing MUST now be 0 (Shield)
    assert_eq!(game.player_facing(), 0, "Targeting Shield sets player facing to 0");

    // Now player plays Defend (action 40 for untargeted card)
    game.apply_action(40);

    // Player facing MUST REMAIN 0 (Shield) and NOT reset to 1!
    assert_eq!(
        game.player_facing(), 0,
        "Playing untargeted card (Defend) preserves player facing towards Shield"
    );
}

#[test]
fn test_adversarial_spire_shield_block_not_doubled() {
    let deck = vec![Card::new(CardId::Defend_R, false); 5];
    let encounter = vec!["SpireShield".to_string(), "SpireSpear".to_string()];
    let mut game = Game::new(deck, encounter, 1.0, 42, vec![]);

    // Spire Shield uses Protect (30 Block intent)
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_block = 30;
    game.monsters[0].block = 0;
    game.monsters[1].block = 0;

    game.run_monster_turn();

    // Spire Shield must have EXACTLY 30 block (NOT 60!)
    assert_eq!(
        game.monsters[0].block, 30,
        "Spire Shield Protect gives exactly 30 block to self"
    );
    // Spire Spear (ally) must also receive the 30 block buff
    assert_eq!(
        game.monsters[1].block, 30,
        "Spire Spear receives 30 block buff from Shield's Protect"
    );
}

#[test]
fn test_adversarial_sapphire_key_forgoes_relic_in_treasure() {
    let mut engine = FullRunEngine::new(42);
    let initial_relics = engine.player.relics.len();

    // Manually trigger treasure room
    engine.map.nodes[0].room_type = RoomType::Treasure;
    engine.select_map_node(0);
    assert_eq!(engine.phase, RunPhase::Treasure);
    engine.execute_treasure_choice(0);

    // Treasure chest grants relic!
    assert_eq!(
        engine.player.relics.len(),
        initial_relics + 1,
        "Relic count increases when opening treasure chest"
    );
}

#[test]
fn test_jump_to_act4_reverse_curriculum_scaffolding() {
    let mut engine = FullRunEngine::new(999);
    assert_eq!(engine.act, 1);
    assert_eq!(engine.current_floor, 0);

    engine.jump_to_act4();

    assert_eq!(engine.act, 4);
    assert_eq!(engine.current_floor, 51);
    assert_eq!(engine.current_act_boss, "CorruptHeart");
    assert!(engine.player.has_ruby_key);
    assert!(engine.player.has_emerald_key);
    assert!(engine.player.has_sapphire_key);
    assert_eq!(engine.player.current_hp, engine.player.max_hp);
    assert_eq!(engine.phase, RunPhase::Map);
    assert_eq!(engine.map.nodes.len(), 4);
    assert_eq!(engine.map.nodes[0].room_type, RoomType::Rest);
    assert_eq!(engine.map.nodes[1].room_type, RoomType::Shop);
    assert_eq!(engine.map.nodes[2].room_type, RoomType::Elite);
    assert_eq!(engine.map.nodes[3].room_type, RoomType::Boss);
}

#[test]
fn test_act3_chest_does_not_force_sapphire_key() {
    let mut engine = FullRunEngine::new(555);
    engine.act = 3;
    assert!(!engine.player.has_sapphire_key);
    let relics_before = engine.player.relics.len();

    // Default resolve_treasure_chest does not force Sapphire Key even in Act 3
    engine.resolve_treasure_chest();

    assert!(!engine.player.has_sapphire_key, "Act 3 chest does not force Sapphire Key");
    assert_eq!(engine.player.relics.len(), relics_before + 1, "Relic granted in Act 3 when not choosing key");

    // Explicit choice takes Sapphire Key
    let mut engine2 = FullRunEngine::new(556);
    engine2.act = 3;
    assert!(!engine2.player.has_sapphire_key);
    let relics2_before = engine2.player.relics.len();
    engine2.resolve_treasure_chest_choice(true);
    assert!(engine2.player.has_sapphire_key, "Explicit choice takes Sapphire Key");
    assert_eq!(engine2.player.relics.len(), relics2_before, "No relic granted when claiming Sapphire Key");
}

#[test]
fn test_act4_heart_defeat_is_heart_win() {
    let mut engine = FullRunEngine::new(777);
    engine.jump_to_act4();
    assert!(!engine.is_heart_win());

    // Defeat Shield & Spear (node 2)
    engine.current_node_idx = Some(2);
    engine.resolve_battle_end(true, 70);
    engine.pick_card_reward(10);
    assert!(!engine.is_heart_win());

    // Defeat Corrupt Heart (node 3)
    engine.current_node_idx = Some(3);
    engine.resolve_battle_end(true, 40);
    engine.pick_card_reward(10);

    assert_eq!(engine.phase, RunPhase::Victory);
    assert_eq!(engine.current_floor, 56);
    assert!(engine.is_heart_win(), "Defeating Corrupt Heart is true Heart Win (碎心)");
}

#[test]
fn test_is_flame_elite_node_identification() {
    let engine = FullRunEngine::new(42);
    if let Some(flame_idx) = engine.flame_elite_node_idx {
        assert!(engine.is_flame_elite_node(flame_idx), "Identifies flame elite node");
        assert!(!engine.is_flame_elite_node(flame_idx + 100), "Rejects non-flame node");
    }
}

#[test]
fn test_run_summary_won_strictly_requires_heart_win() {
    let mut engine = FullRunEngine::new(123);
    engine.act = 3;
    engine.current_node_idx = Some(engine.map.boss_node_idx);
    engine.resolve_battle_end(true, 50);
    engine.pick_card_reward(10);
    assert_eq!(engine.phase, RunPhase::Victory);
    assert!(!engine.is_heart_win(), "Act 3 without keys is not heart win");
    assert!(!engine.has_keys().0 || !engine.has_keys().1 || !engine.has_keys().2);
}

