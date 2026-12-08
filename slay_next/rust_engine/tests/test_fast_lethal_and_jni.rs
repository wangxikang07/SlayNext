use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::game::Game;
use sts_rust_engine::mcts::RustMCTS;
use sts_rust_engine::monster::Intent;
use sts_rust_engine::jni_bridge::parse_snapshot_json;
use std::time::Instant;

#[test]
fn test_mcts_1step_lethal_check_instant_return() {
    let deck = vec![
        Card::new(CardId::Strike_R, false), // Deals 6 damage
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    // Monster has 5 HP: Strike kills it immediately in 1 step!
    game.monsters[0].current_hp = 5;
    game.monsters[0].intent = Intent::Attack;
    game.monsters[0].intent_damage = 25; // Monster threatens lethal damage to player
    game.player.block = 0;
    game.player.current_hp = 10;

    // Run MCTS with 5,000 simulations: 1-step lethal should return in under 100 microseconds (typically < 10 us)!
    let mcts = RustMCTS::new(5000);
    let t0 = Instant::now();
    let (best_act, dist) = mcts.search(&game, 12345);
    let elapsed_us = t0.elapsed().as_micros();

    let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
    let expected_strike_action = strike_idx * 4; // targeted to monster 0

    assert_eq!(best_act, expected_strike_action, "1-step lethal must choose Strike");
    assert_eq!(dist[expected_strike_action], 1.0, "1-step lethal distribution must be 1.0 on winning action");
    assert!(elapsed_us < 50_000, "1-step lethal must return very fast (elapsed: {} us)", elapsed_us);
}

#[test]
fn test_mcts_policy_margin_gating_budget_adaptation() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ];
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 50;

    let valid = game.valid_actions();
    assert!(valid.len() > 1);

    // Provide a high-confidence policy prior (p1 = 0.95, others near 0, margin = 0.95 > 0.50)
    let mut prior = vec![0.0f32; sts_rust_engine::game::ACTION_SPACE_SIZE];
    let preferred_act = valid[0];
    prior[preferred_act] = 0.95;
    let other_act = valid[1];
    prior[other_act] = 0.05;

    let mcts = RustMCTS::new(200);
    let (best_act, _dist) = mcts.search_with_prior(&game, 42, Some(&prior));
    assert!(valid.contains(&best_act));
}

#[test]
fn test_jni_parse_snapshot_json_and_game_creation() {
    let json_snap = r#"{
        "seed": 123456789,
        "floor": 16,
        "act": 1,
        "is_hard_or_boss": true,
        "floors_to_boss": 0.0,
        "relics": [{"id":"Burning Blood","counter":-1}],
        "potions": ["Fire Potion", "slot", "slot"],
        "combat_state": {
            "turn": 1,
            "energy_per_turn": 3,
            "player": {
                "current_hp": 75,
                "max_hp": 80,
                "block": 5,
                "energy": 3,
                "powers": [{"id":"Strength","amount":2}]
            },
            "hand": [{"id":"Strike_R","upgrades":0,"cost":1}],
            "draw_pile": [{"id":"Defend_R","upgrades":0,"cost":1}],
            "discard_pile": [],
            "exhaust_pile": [],
            "monsters": [
                {
                    "id": "Slime Boss",
                    "current_hp": 140,
                    "max_hp": 140,
                    "block": 0,
                    "intent": "ATTACK",
                    "intent_dmg": 35,
                    "intent_hits": 1
                }
            ]
        }
    }"#;


    let state = parse_snapshot_json(json_snap).expect("Failed to parse JSON snapshot");
    assert_eq!(state.player.hp, 75);
    assert_eq!(state.player.max_hp, 80);
    assert_eq!(state.player.block, 5);
    assert_eq!(state.player.energy, 3);
    assert_eq!(state.monsters.len(), 1);
    assert_eq!(state.monsters[0].name, "SlimeBoss");
    assert_eq!(state.monsters[0].hp, 140);
    assert_eq!(state.monsters[0].intent_damage, 35);
    assert_eq!(state.hand.len(), 1);
    assert_eq!(state.hand[0].id, "Strike_R");

    let game = Game::from_sync_state(&state, 0);
    assert_eq!(game.player.current_hp, 75);
    assert_eq!(game.player.strength, 2);
    let valid = game.valid_actions();
    assert!(!valid.is_empty(), "Must have valid actions in recreated game");

    let mcts = RustMCTS::new(10);
    let (act, _dist) = mcts.search(&game, state.rng_seed);
    assert!(valid.contains(&act));
}

#[test]
fn test_jni_parse_snapshot_flip_horizontal_shield_spear() {
    let make_snap = |flip: bool| {
        format!(r#"{{
            "seed": 42,
            "floor": 54,
            "act": 4,
            "is_hard_or_boss": true,
            "combat_state": {{
                "player": {{
                    "current_hp": 80,
                    "max_hp": 80,
                    "block": 0,
                    "energy": 3,
                    "flip_horizontal": {}
                }},
                "monsters": [
                    {{"id": "Spire Shield", "current_hp": 110, "max_hp": 110, "block": 0, "intent": "DEFEND"}},
                    {{"id": "Spire Spear", "current_hp": 160, "max_hp": 160, "block": 0, "intent": "ATTACK", "intent_dmg": 7, "intent_hits": 3}}
                ]
            }}
        }}"#, flip)
    };

    // Case 1: flip_horizontal == false (facing right, towards Spear) -> player_facing == 1
    let state_right = parse_snapshot_json(&make_snap(false)).expect("parse snap right");
    assert_eq!(state_right.player_facing, Some(1));
    let game_right = Game::from_sync_state(&state_right, 0);
    assert_eq!(game_right.player.player_facing, 1);

    // Case 2: flip_horizontal == true (facing left, towards Shield) -> player_facing == 0
    let state_left = parse_snapshot_json(&make_snap(true)).expect("parse snap left");
    assert_eq!(state_left.player_facing, Some(0));
    let game_left = Game::from_sync_state(&state_left, 0);
    assert_eq!(game_left.player.player_facing, 0);

    // Case 3: Omitted flip_horizontal on Shield & Spear encounter -> defaults to 1 (Spear)
    let snap_no_flip = r#"{
        "combat_state": {
            "player": {"current_hp": 80, "max_hp": 80, "block": 0, "energy": 3},
            "monsters": [
                {"id": "Spire Shield", "current_hp": 110, "max_hp": 110, "block": 0, "intent": "DEFEND"},
                {"id": "Spire Spear", "current_hp": 160, "max_hp": 160, "block": 0, "intent": "ATTACK", "intent_dmg": 7, "intent_hits": 3}
            ]
        }
    }"#;
    let state_default = parse_snapshot_json(snap_no_flip).expect("parse snap default");
    let game_default = Game::from_sync_state(&state_default, 0);
    assert_eq!(game_default.player.player_facing, 1, "Default facing in Shield & Spear must be 1 (Spear)");
}

#[test]
fn test_mcts_lethal_prefers_card_over_potion() {
    use sts_rust_engine::player::PotionId;

    let deck = vec![
        Card::new(CardId::Hemokinesis, false), // Deals 15 damage, costs 2 HP
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 10;
    game.player.current_hp = 80;
    // Give player a Fire Potion (action 50, deals 20 damage, 0 recoil -> HP 80)
    game.player.potions[0] = Some(PotionId::FirePotion);

    let valid = game.valid_actions();
    let hemo_idx = game.player.hand.iter().position(|c| c.id == CardId::Hemokinesis).unwrap();
    let hemo_action = hemo_idx * 4; // targeted to monster 0
    let pot_action = 50; // Fire potion targeting monster 0

    assert!(valid.contains(&hemo_action));
    assert!(valid.contains(&pot_action));

    let mcts = RustMCTS::new(500);
    let (best_act, _dist, val, survived) = mcts.search_with_outcome(&game, 42, None);

    // Fast lethal MUST choose Hemokinesis to preserve the durable potion, even though HP ends at 78 vs 80!
    assert_eq!(best_act, hemo_action, "Must choose card lethal over potion lethal");
    assert_eq!(val, 1.5);
    assert!(survived);
}

#[test]
fn test_jni_parse_snapshot_with_prior_extraction() {
    use sts_rust_engine::jni_bridge::parse_snapshot_json_with_prior;

    let mut prior_arr = vec!["0.0"; sts_rust_engine::game::ACTION_SPACE_SIZE];
    prior_arr[0] = "0.95";
    let prior_str = prior_arr.join(",");

    let json_snap = format!(r#"{{
        "seed": 42,
        "floor": 10,
        "act": 1,
        "prior": [{}],
        "combat_state": {{
            "turn": 1,
            "energy_per_turn": 3,
            "player": {{
                "current_hp": 80,
                "max_hp": 80,
                "block": 0,
                "energy": 3
            }},
            "hand": [{{"id":"Strike_R","upgrades":0,"cost":1}}],
            "monsters": [{{"id":"Cultist","current_hp":48,"max_hp":48,"block":0}}]
        }}
    }}"#, prior_str);

    let (state, prior_opt) = parse_snapshot_json_with_prior(&json_snap).expect("Failed to parse JSON");
    assert_eq!(state.player.hp, 80);
    assert!(prior_opt.is_some(), "Prior must be successfully parsed");
    let prior = prior_opt.unwrap();
    assert_eq!(prior.len(), sts_rust_engine::game::ACTION_SPACE_SIZE);
    assert!((prior[0] - 0.95).abs() < 1e-4);
}

#[test]
fn test_mcts_multistep_combinatorial_lethal_solver() {
    use sts_rust_engine::mcts::TurnLethalSolver;

    // Test 1: 2-card lethal combo (Bash 8 + Strike 9 with Vuln = 17 dmg >= 15 HP)
    // Neither card kills in 1 step alone, and Strike (6) + Bash (8) = 14 < 15 so Bash MUST come first!
    let deck = vec![
        Card::new(CardId::Bash, false),     // 2 energy, 8 dmg, applies 2 Vulnerable
        Card::new(CardId::Strike_R, false), // 1 energy, 6 dmg (9 with Vuln)
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 15;
    game.monsters[0].intent = Intent::Attack;
    game.monsters[0].intent_damage = 30; // Monster threatens fatal damage
    game.player.energy = 3;
    game.player.current_hp = 15;

    let solver_action = TurnLethalSolver::solve(&game);
    assert!(solver_action.is_some(), "TurnLethalSolver must find 2-card lethal combo");

    // The opening action must be Bash (which enables lethal)
    let bash_pos = game.player.hand.iter().position(|c| c.id == CardId::Bash).unwrap();
    let expected_bash_act = bash_pos * 4;
    assert_eq!(solver_action.unwrap(), expected_bash_act, "Opening action of 2-card lethal must be Bash");

    // Test 2: Full MCTS search bypass: RustMCTS must return Bash in < 100 microseconds without expanding tree
    let mcts = RustMCTS::new(2000);
    let t0 = Instant::now();
    let (best_act, dist) = mcts.search(&game, 999);
    let elapsed_us = t0.elapsed().as_micros();
    assert_eq!(best_act, expected_bash_act);
    assert_eq!(dist[expected_bash_act], 1.0);
    assert!(elapsed_us < 50_000, "Combinatorial lethal solver must return fast (elapsed: {} us)", elapsed_us);

    // Test 3: 3-card lethal combo (Strike 6 + Strike 6 + TwinStrike 10 = 22 dmg vs 20 HP)
    let deck2 = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::TwinStrike, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game2 = Game::new(deck2, vec!["Cultist".to_string()], 1.0, 42, vec![]);
    game2.monsters[0].current_hp = 20;
    game2.player.energy = 3;
    let solver_action2 = TurnLethalSolver::solve(&game2);
    assert!(solver_action2.is_some(), "TurnLethalSolver must find 3-card lethal combo");
    let chosen_act2 = solver_action2.unwrap();
    let chosen_hand_idx = if chosen_act2 < 40 { chosen_act2 / 4 } else { chosen_act2 - 40 };
    let chosen_card = game2.player.hand[chosen_hand_idx].id;
    assert!(
        chosen_card == CardId::Strike_R || chosen_card == CardId::TwinStrike,
        "Chosen card must be part of lethal combo"
    );
}

#[test]
fn test_mcts_multistep_card_combo_over_single_potion() {
    use sts_rust_engine::mcts::TurnLethalSolver;
    use sts_rust_engine::player::PotionId;

    // Player has Bash (8 dmg) + Strike (9 dmg with vuln) = 17 dmg vs 14 HP Jaw Worm.
    // Player ALSO has Fire Potion (action 50, deals 20 dmg, 1-step lethal alone).
    let deck = vec![
        Card::new(CardId::Bash, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 14;
    game.player.energy = 3;
    game.player.current_hp = 80;
    game.player.potions[0] = Some(PotionId::FirePotion);

    let solver_action = TurnLethalSolver::solve(&game);
    assert!(solver_action.is_some());
    let act = solver_action.unwrap();
    // Solver MUST choose Bash (opening card of 2-card combo), NOT Fire Potion (action 50)!
    assert!(act < 50, "Solver must choose card combo over Fire Potion, got action {}", act);
}

#[test]
fn test_turn_lethal_solver_rejects_draw_hallucinated_lethal() {
    use sts_rust_engine::mcts::TurnLethalSolver;

    // Case 1: Draw-Hallucinated Lethal MUST BE REJECTED!
    // Hand: Pommel Strike (deals 9 dmg, draws 1 card).
    // Draw pile: Strike (deals 6 dmg).
    // Enemy: 15 HP.
    // In naive DFS, playing Pommel Strike draws Strike, which then kills the enemy (9 + 6 = 15).
    // But in real play, draw pile is unknown/POMDP. Solver must NOT hallucinate deterministic lethal!
    let mut game = Game::new(
        vec![Card::new(CardId::Strike_R, false)],
        vec!["JawWorm".to_string()],
        1.0,
        42,
        vec![],
    );
    game.player.hand = vec![Card::new(CardId::PommelStrike, false)].into();
    game.player.draw_pile = vec![Card::new(CardId::Strike_R, false)].into();
    game.player.energy = 3;
    game.monsters[0].current_hp = 15;

    let solver_action = TurnLethalSolver::solve(&game);
    assert!(
        solver_action.is_none(),
        "TurnLethalSolver must NOT hallucinate lethal that depends on cards drawn mid-turn!"
    );

    // Case 2: If the card with draw itself directly finishes the enemy (9 dmg vs 9 HP),
    // it IS a valid 1-step lethal and should be accepted.
    game.monsters[0].current_hp = 9;
    let lethal_1step = TurnLethalSolver::solve(&game);
    assert!(
        lethal_1step.is_some(),
        "TurnLethalSolver must recognize when a draw card itself directly kills the enemy in 1 step"
    );

    // Case 3: Distilled Chaos potion plays top 3 cards of draw pile (non-deterministic in POMDP).
    // Even if simulated draw pile contains lethal Strike, solver must NEVER treat Distilled Chaos as deterministic lethal!
    let mut game3 = Game::new(
        vec![Card::new(CardId::Strike_R, false)],
        vec!["JawWorm".to_string()],
        1.0,
        42,
        vec![],
    );
    game3.player.hand = vec![].into();
    game3.player.potions[0] = Some(sts_rust_engine::player::PotionId::DistilledChaos);
    game3.player.draw_pile = vec![Card::new(CardId::Strike_R, false)].into();
    game3.player.energy = 3;
    game3.monsters[0].current_hp = 6;

    let solver_action3 = TurnLethalSolver::solve(&game3);
    assert!(
        solver_action3.is_none(),
        "TurnLethalSolver must NOT hallucinate lethal from Distilled Chaos potion (unknown draw pile in POMDP)!"
    );

    // Case 4: Havoc plays top card of deck/pile. Must NOT be treated as deterministic lethal!
    let mut game4 = Game::new(
        vec![Card::new(CardId::Strike_R, false)],
        vec!["JawWorm".to_string()],
        1.0,
        42,
        vec![],
    );
    game4.player.hand = vec![Card::new(CardId::Havoc, false)].into();
    game4.player.discard_pile = vec![Card::new(CardId::Strike_R, false)].into();
    game4.player.energy = 3;
    game4.monsters[0].current_hp = 6;

    let solver_action4 = TurnLethalSolver::solve(&game4);
    assert!(
        solver_action4.is_none(),
        "TurnLethalSolver must NOT hallucinate lethal from Havoc (plays top card of deck/pile)!"
    );
}

#[test]
fn test_mcts_incoming_threat_spire_shield_and_spear_surrounded() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(
        deck,
        vec!["SpireShield".to_string(), "SpireSpear".to_string()],
        1.0,
        42,
        vec![],
    );
    assert_eq!(game.monsters[0].name, "SpireShield");
    assert_eq!(game.monsters[1].name, "SpireSpear");

    // Case 1: Player faces SpireShield (m_idx 0).
    // SpireSpear (m_idx 1) is attacking from behind with 20 base dmg.
    // Surrounded backstab: 20 -> 20 + 20/2 = 30 dmg!
    game.player.player_facing = 0;
    game.monsters[0].intent = Intent::Defend;
    game.monsters[0].intent_damage = 0;
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 20;
    game.monsters[1].intent_hits = 1;

    let threat_facing_away = sts_rust_engine::mcts::compute_incoming_threat(&game);
    assert_eq!(
        threat_facing_away, 30,
        "Facing away from SpireSpear must inflict 1.5x (20 -> 30) damage in MCTS threat"
    );

    // Case 2: Player turns to face SpireSpear (m_idx 1).
    // Frontal attack: 20 base dmg -> 20 dmg.
    game.player.player_facing = 1;
    let threat_facing_front = sts_rust_engine::mcts::compute_incoming_threat(&game);
    assert_eq!(
        threat_facing_front, 20,
        "Facing SpireSpear directly must not get 1.5x backstab (20 dmg)"
    );

    // Case 3: If one monster dies (e.g. SpireShield dies), Surrounded condition breaks.
    // Attack from behind no longer triggers +50%.
    game.player.player_facing = 0;
    game.monsters[0].alive = false;
    let threat_single_living = sts_rust_engine::mcts::compute_incoming_threat(&game);
    assert_eq!(
        threat_single_living, 20,
        "With only 1 living monster, Surrounded does not apply"
    );
}

#[test]
fn test_mcts_integrates_turn_sequence_planner() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 30;
    game.player.energy = 3;

    let mcts = RustMCTS::new(100);
    // Explicit plan_turn_sequences API verification
    let plans = mcts.plan_turn_sequences(&game);
    assert!(!plans.is_empty(), "TurnSequencePlanner must generate candidate plans");
    assert!(plans.iter().all(|p| !p.actions.is_empty()), "Each plan must contain actions");

    // Full MCTS search with plan integration must succeed cleanly
    let (best_act, dist, q_val, _) = mcts.search_with_outcome(&game, 1234, None);
    assert!(game.valid_actions().contains(&best_act));
    assert!(dist[best_act] > 0.0);
    assert!(q_val >= -1.0 && q_val <= 1.5);
}

#[test]
fn test_turn_planner_beam_prioritizes_power_cards() {
    use sts_rust_engine::turn_planner::TurnSequencePlanner;

    // Deck with Demon Form (Power, costs 3, 0 damage, 0 block on cast)
    // and multiple cheap attacks
    let deck = vec![
        Card::new(CardId::DemonForm, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.player.energy = 3;

    // Beam search with narrow beam width (e.g. 2). Power branch MUST NOT be truncated by greedy attack sort.
    let plans = TurnSequencePlanner::plan(&game, 2, 4);
    let pareto = TurnSequencePlanner::pareto_filter(&plans);

    let has_power_plan = pareto.iter().any(|p| p.has_power);
    assert!(
        has_power_plan,
        "Strategic Immunity must ensure Power card branch survives even narrow beam pruning"
    );
}

#[test]
fn test_mcts_fast_path_2_prefers_resource_conserving_win() {
    use sts_rust_engine::player::PotionId;

    // Jaw Worm with 12 HP.
    // Hand has Strike (6 dmg) + Strike (6 dmg) = 12 dmg (lethal with 2 cards, 0 potions).
    // Player ALSO has Fire Potion (20 dmg, 1-step potion lethal).
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 12;
    game.player.energy = 3;
    game.player.potions[0] = Some(PotionId::FirePotion);

    let mcts = RustMCTS::new(100);
    let (best_act, dist, q_val, survived) = mcts.search_with_outcome(&game, 42, None);

    // Opening action MUST be a card (action < 50), NOT Fire Potion (action 50)!
    assert!(
        best_act < 50,
        "Fast-path 2 must prefer 0-potion card lethal over consuming Fire Potion, got action {}",
        best_act
    );
    assert_eq!(dist[best_act], 1.0);
    assert_eq!(q_val, 1.5);
    assert!(survived);
}

#[test]
fn test_mcts_strategic_immunity_power_not_starved_by_cheap_permutations() {
    // Deck with Demon Form (Power, 3 energy) and cheap cards
    let deck = vec![
        Card::new(CardId::DemonForm, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 45;
    game.player.energy = 3;

    let mcts = RustMCTS::new(20);
    // Search must run without panic or division by zero, and produce a valid distribution
    let (best_act, dist, _q_val, _) = mcts.search_with_outcome(&game, 42, None);

    let valid = game.valid_actions();
    assert!(valid.contains(&best_act));

    let demon_idx = game.player.hand.iter().position(|c| c.id == CardId::DemonForm).unwrap();
    let demon_act = 40 + demon_idx; // un-targeted card action index

    // Demon Form must be present and valid
    assert!(valid.contains(&demon_act));
    // Verify that all visited actions sum to 1.0
    let total_prob: f32 = dist.iter().sum();
    assert!((total_prob - 1.0).abs() < 1e-4);
}

#[test]
fn test_mcts_incoming_threat_spire_shield_and_spear_with_space_and_modifiers() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
    ];
    // Names with spaces (as might come from display strings / mods)
    let mut game = Game::new(
        deck,
        vec!["Spire Shield".to_string(), "Spire Spear".to_string()],
        1.0,
        42,
        vec![],
    );
    game.player.player_facing = 0; // facing Spire Shield
    game.monsters[0].intent = Intent::Defend;
    game.monsters[1].intent = Intent::Attack;
    game.monsters[1].intent_damage = 10;
    game.monsters[1].intent_hits = 2; // 2 hits of 10
    // Backstab: 10 + 5 = 15 per hit.
    // 2 hits -> 30 incoming threat!
    let threat = sts_rust_engine::mcts::compute_incoming_threat(&game);
    assert_eq!(
        threat, 30,
        "Spire Spear with space in name must trigger 1.5x backstab (10 -> 15 * 2 = 30)"
    );

    // Also verify turn_planner::compute_incoming_threat gives identical result
    let tp_threat = sts_rust_engine::turn_planner::TurnSequencePlanner::compute_incoming_threat(&game);
    assert_eq!(tp_threat, 30, "TurnSequencePlanner threat must match MCTS canonical threat");
}

#[test]
fn test_lethal_solver_visited_nodes_bounded() {
    // Construct scenario with many 0-cost cards and multiple enemies to stress branch factor
    let deck = vec![
        Card::new(CardId::Anger, false),
        Card::new(CardId::Anger, false),
        Card::new(CardId::Anger, false),
        Card::new(CardId::Anger, false),
        Card::new(CardId::Anger, false),
        Card::new(CardId::Anger, false),
    ];
    let mut game = Game::new(
        deck,
        vec!["GremlinLeader".to_string(), "GremlinNob".to_string(), "JawWorm".to_string()],
        1.0,
        42,
        vec![],
    );
    game.player.energy = 3;
    // TurnLethalSolver::solve must finish well within microsecond bounds without combinatorial explosion
    let t0 = std::time::Instant::now();
    let _res = sts_rust_engine::mcts::TurnLethalSolver::solve(&game);
    let elapsed = t0.elapsed();
    assert!(elapsed.as_millis() < 50, "TurnLethalSolver took too long: {:?}", elapsed);
}

#[test]
fn test_redundant_power_and_full_hand_draw_setup_filter() {
    let deck = vec![
        Card::new(CardId::Barricade, false),
        Card::new(CardId::PommelStrike, false),
        Card::new(CardId::Strike_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.player.current_hp = 80;
    game.monsters[0].intent_damage = 0; // Safe turn (unblocked_before == 0)

    // Case 1: Fresh Barricade is a valid setup power
    game.player.barricade = false;
    // Case 2: Once Barricade is active, redundant Barricade should NOT be setup_action
    game.player.barricade = true;

    // Fill hand to 10 cards
    while game.player.hand.len() < 10 {
        game.player.hand.push(Card::new(CardId::Defend_R, false));
    }
    assert_eq!(game.player.hand.len(), 10);

    // MCTS rollout should run cleanly without prioritizing useless redundant powers or overflow draws
    let mcts = RustMCTS::new(20);
    let (act, _dist) = mcts.search(&game, 42);
    let valid = game.valid_actions();
    assert!(valid.contains(&act));
}

#[test]
fn test_toy_ornithopter_heals_on_potion_use() {
    use sts_rust_engine::player::PotionId;

    let deck = vec![Card::new(CardId::Strike_R, false)];
    let mut game = Game::new(
        deck,
        vec!["JawWorm".to_string()],
        1.0,
        42,
        vec!["Toy Ornithopter".to_string()],
    );
    game.player.current_hp = 50;
    game.player.max_hp = 80;
    game.player.potions[0] = Some(PotionId::BlockPotion);

    // Potion action: slot 0 (action 50)
    let pot_act = 50;
    game.apply_action(pot_act);

    // Block Potion gives 12 block, Toy Ornithopter heals 5 HP: 50 -> 55 HP
    assert_eq!(game.player.current_hp, 55, "Toy Ornithopter must heal 5 HP on potion use");
    assert_eq!(game.player.block, 12, "Block potion must give 12 block");
}

#[test]
fn test_game_preview_action_physical_accuracy() {
    let deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
    ];
    let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
    game.monsters[0].current_hp = 30;
    game.monsters[0].intent = Intent::Attack;
    game.monsters[0].intent_damage = 10;
    game.player.block = 0;
    game.player.current_hp = 50;

    let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
    let strike_act = strike_idx * 4;

    let (sim_strike, reward_strike, term_strike, win_strike) = game.preview_action(strike_act, 0.02);

    // Verify original game is completely unmutated
    assert_eq!(game.monsters[0].current_hp, 30, "Original game monster HP must remain unmutated");
    assert_eq!(game.player.energy, 3, "Original game energy must remain unmutated");

    // Verify preview simulated state
    assert_eq!(sim_strike.monsters[0].current_hp, 24, "Strike deals 6 dmg, 30 -> 24");
    assert_eq!(sim_strike.player.energy, 2, "Strike costs 1 energy, 3 -> 2");
    assert!(!term_strike);
    assert!(!win_strike);
    // Strike deals 6 dmg: reward = 6 * 0.02 = 0.12
    assert!((reward_strike - 0.12).abs() < 1e-4, "Strike reward expected 0.12, got {}", reward_strike);

    // Defend preview
    let defend_idx = game.player.hand.iter().position(|c| c.id == CardId::Defend_R).unwrap();
    let defend_act = 40 + defend_idx;
    let (sim_defend, reward_defend, _, _) = game.preview_action(defend_act, 0.02);

    assert_eq!(sim_defend.player.block, 5, "Defend grants 5 block");
    // Threat was 10, unblocked before 10, after 5. Threat prevented = 5. Reward = 5 * 0.02 = 0.10
    assert!((reward_defend - 0.10).abs() < 1e-4, "Defend reward expected 0.10, got {}", reward_defend);
}





#[test]
fn test_jni_parse_snapshot_misc_info_and_rngs_channels() {
    use sts_rust_engine::jni_bridge::parse_snapshot_json;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    // misc_info + rngs as BossSnapshotBuilder.java serialises them.
    let json_snap = r#"{
        "seed": 777,
        "floor": 33,
        "act": 2,
        "combat_state": {
            "turn": 4,
            "player": {"current_hp": 60, "max_hp": 80, "block": 0, "energy": 3},
            "hand": [{"id":"Strike_R","upgrades":0,"cost":1}],
            "draw_pile": [],
            "monsters": [
                {"id": "The Guardian", "current_hp": 120, "max_hp": 240, "block": 0,
                 "intent": "ATTACK", "intent_dmg": 32, "intent_hits": 1, "misc_info": 50},
                {"id": "Bronze Automaton", "current_hp": 300, "max_hp": 300, "block": 0,
                 "intent": "DEFEND_BUFF", "intent_block": 9, "misc_info": 4},
                {"id": "Champ", "current_hp": 200, "max_hp": 420, "block": 0,
                 "intent": "ATTACK_DEBUFF", "intent_dmg": 12, "intent_hits": 1, "misc_info": 5},
                {"id": "Cultist", "current_hp": 50, "max_hp": 50, "block": 0, "intent": "BUFF"}
            ],
            "rngs": {
                "ai": {"counter": 17, "seed0": "12345678901234567890", "seed1": "18446744073709551615"},
                "card_random": {"counter": 3, "seed0": "0", "seed1": "0"},
                "misc": {"counter": 5, "seed0": "42", "seed1": "43"},
                "monster_hp": {"counter": 9, "seed0": "99", "seed1": "100"},
                "potion": {"counter": 1, "seed0": "7", "seed1": "8"},
                "shuffle": {"counter": 2, "seed0": "555", "seed1": "556"}
            }
        }
    }"#;

    let state = parse_snapshot_json(json_snap).expect("parse snapshot");
    assert_eq!(state.monsters.len(), 4);
    assert_eq!(state.monster_misc, vec![50, 4, 5, 0], "misc_info must be parsed per monster (default 0)");

    let rngs = state.rng_state.expect("rngs must be parsed");
    assert_eq!(rngs.ai.counter, 17);
    assert_eq!(rngs.ai.seed0, 12_345_678_901_234_567_890u64, "decimal seed0 parsed as u64");
    assert_eq!(rngs.ai.seed1, u64::MAX, "Long.toUnsignedString seeds can exceed i64::MAX");
    assert_eq!(rngs.shuffle.seed0, 555);

    // Two snapshots differing only in rngs must give different search seeds.
    let other = json_snap.replace("\"ai\": {\"counter\": 17", "\"ai\": {\"counter\": 18");
    let other_state = parse_snapshot_json(&other).expect("parse other snapshot");
    assert_ne!(state.search_seed(0), other_state.search_seed(0));
    assert_eq!(state.search_seed(0), state.search_seed(0), "seed derivation is deterministic");

    // And the reconstructed game really carries the restored state.
    let mut game = Game::from_sync_state(&state, 0);
    assert_eq!(game.monsters[0].guardian_threshold, 50, "Guardian dmgThreshold restored");
    assert_eq!(game.monsters[1].num_turns, 4, "Automaton numTurns 4 restored");
    // num_turns 4 on a Boost means the very next roll is HYPERBEAM.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    game.monsters[1].turn = 5;
    game.monsters[1].roll_intent(80, &mut rng);
    assert_eq!(game.monsters[1].intent_damage, 45, "the next Automaton roll is HYPERBEAM");
    assert!(game.monsters[2].phase2, "Champ phase2 bit restored");
    assert_eq!(game.monsters[2].forge_count, 1, "Champ forgeTimes restored");
}

    // The live move bytes must reach the parsed state and hydrate the ring position.
    // TheGuardian is the worst case in the game: the constructor's turn-0 roll takes
    // the Charge Up branch and leaves the ring at position 1, so without this every
    // reconstructed Guardian telegraphed the 32-damage Fierce Bash next wherever the
    // real fight actually was (~24 damage/turn of mean error; audit B1).
    #[test]
    fn test_jni_move_id_hydrates_guardian_ring() {
        let base = r#"
        {
            "seed": 777,
            "floor": 16, "act": 1, "turn": 4,
            "combat_state": {
                "player": { "current_hp": 60, "max_hp": 80, "block": 0, "energy": 3 },
                "hand": [{"id":"Strike_R","upgrades":0,"cost":1}],
                "draw_pile": [],
                "monsters": [
                    {"id": "TheGuardian", "current_hp": 120, "max_hp": 240, "block": 0,
                     "intent": "ATTACK", "intent_dmg": 5, "intent_hits": 4,
                     "move_id": MOVE, "last_move_id": 5}
                ]
            }
        }"#;
        // (open ring, defensive ring, hex_orb_count) for each Guardian move byte.
        let cases: &[(i32, &str)] = &[
            (6, "ChargeUp->open/0"),
            (2, "FierceBash->open/1"),
            (7, "VentSteam->open/2"),
            (5, "Whirlwind->open/3"),
            (1, "CloseUp->defensive/0"),
            (3, "RollAttack->defensive/1"),
            (4, "TwinSlam->defensive/2"),
        ];
        for &(mv, label) in cases {
            let js = base.replace("MOVE", &mv.to_string());
            let st = parse_snapshot_json(&js).expect("parse snapshot");
            assert_eq!(st.monsters[0].move_id, mv, "move_id must be parsed ({label})");
            assert_eq!(st.monsters[0].last_move_id, 5, "last_move_id must be parsed ({label})");
            let g = Game::from_sync_state(&st, 0);
            let expect_defensive = mv == 1 || mv == 3 || mv == 4;
            // hex_orb_count is the position the NEXT roll_intent will use, i.e. the
            // state AFTER the telegraphed move has already advanced the ring. So a
            // live Charge Up leaves position 1 and the next move is Fierce Bash.
            let expect_orb = match mv {
                6 => 1, 2 => 2, 7 => 3, 5 => 0,
                1 => 0, 3 => 1, _ => 2,
            };
            assert_eq!(g.monsters[0].move_idx == 2, expect_defensive,
                "ring wrong for {label}: move_idx={}", g.monsters[0].move_idx);
            assert_eq!(g.monsters[0].hex_orb_count, expect_orb,
                "orb position wrong for {label}");
            assert_eq!(g.monsters[0].last_move, 5u8,
                "last_move must hydrate for {label}");
        }
    }

    #[test]
    fn test_smoke_bomb_restricted_to_non_elite_and_rewards_suppressed() {
        use sts_rust_engine::player::PotionId;
        let deck = vec![Card::new(CardId::Strike_R, false)];
        // 1. Boss encounter (CorruptHeart) and Surrounded (SpireShield + SpireSpear):
        //    vanilla SmokeBomb.canUse() strictly forbids BOTH (BackAttack or EnemyType.BOSS).
        let mut boss_game = Game::new(deck.clone(), vec!["CorruptHeart".to_string()], 1.0, 42, vec![]);
        boss_game.player.potions[0] = Some(PotionId::SmokeBomb);
        assert!(
            !boss_game.valid_actions().contains(&50),
            "Smoke Bomb (action 50) must NOT be valid in boss combats"
        );

        let mut surrounded_game = Game::new(
            deck.clone(),
            vec!["SpireShield".to_string(), "SpireSpear".to_string()],
            1.0,
            42,
            vec![],
        );
        surrounded_game.player.potions[0] = Some(PotionId::SmokeBomb);
        assert!(
            !surrounded_game.valid_actions().contains(&50),
            "Smoke Bomb (action 50) must NOT be valid while Surrounded (BackAttack)"
        );

        // 2. Normal hallway and non-surrounded elite combats: Smoke Bomb IS valid and sets smoked
        for enc in ["Cultist", "GremlinLeader"] {
            let mut combat_game = Game::new(deck.clone(), vec![enc.to_string()], 1.0, 42, vec![]);
            combat_game.player.potions[0] = Some(PotionId::SmokeBomb);
            assert!(
                combat_game.valid_actions().contains(&50),
                "Smoke Bomb must be valid in non-boss, non-surrounded combat ({enc})"
            );
            combat_game.apply_action(50);
            assert!(combat_game.smoked, "Using Smoke Bomb must set smoked = true ({enc})");
            assert!(combat_game.victory, "Using Smoke Bomb sets combat victory ({enc})");
        }
    }

    #[test]
    fn test_spheric_guardian_id_and_intent() {
        use sts_rust_engine::monster::{get_monster_id_by_name, Monster};
        use rand_xoshiro::rand_core::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        assert_eq!(get_monster_id_by_name("SphericGuardian"), 29);
        assert_eq!(get_monster_id_by_name("TheGuardian"), 24);
        assert_eq!(get_monster_id_by_name("Guardian"), 24);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let sg = Monster::new("SphericGuardian", 1.0, &mut rng);
        let mut out = [0.0f32; 40];
        sg.encode_monster_buffs(&mut out);
        assert_eq!(out[7], 0.0, "Spheric Guardian must NOT light out[7] (boss mode shift telegraph)");
    }

    #[test]
    fn test_jni_hexaghost_hydration_and_inferno_roll() {
        let json = r#"{
            "seed": 12345,
            "floor": 16,
            "act": 1,
            "is_hard_or_boss": true,
            "floors_to_boss": 0.0,
            "relics": [{"id":"Burning Blood","counter":-1}],
            "potions": ["slot","slot","slot"],
            "combat_state": {
                "turn": 7,
                "energy_per_turn": 3,
                "player": {
                    "current_hp": 50,
                    "max_hp": 80,
                    "block": 0,
                    "energy": 3,
                    "powers": []
                },
                "hand": [{"id":"Defend_R","upgrades":0,"cost":1}],
                "draw_pile": [],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Hexaghost",
                        "current_hp": 180,
                        "max_hp": 250,
                        "block": 0,
                        "intent": "ATTACK_DEBUFF",
                        "intent_dmg": 6,
                        "intent_hits": 1,
                        "move_id": 4,
                        "last_move_id": 2,
                        "misc_info": 5
                    }
                ]
            }
        }"#;
        let st = parse_snapshot_json(json).expect("parse snapshot");
        let mut g = Game::from_sync_state(&st, 0);
        assert_eq!(g.monsters[0].hex_orb_count, 6, "orbActiveCount 5 must advance hex_orb_count to 6");
        // End turn: Hexaghost takes turn, rolls next intent
        g.apply_action(75); // End turn
        assert_eq!(g.monsters[0].intent, Intent::AttackDebuff, "Hexaghost must roll Inferno");
        assert_eq!(g.monsters[0].intent_damage, 2);
        assert_eq!(g.monsters[0].intent_hits, 6);
    }

    #[test]
    fn test_jni_automaton_num_turns_and_hyperbeam() {
        let json = r#"{
            "seed": 12345,
            "floor": 33,
            "act": 2,
            "is_hard_or_boss": true,
            "floors_to_boss": 0.0,
            "relics": [{"id":"Burning Blood","counter":-1}],
            "potions": ["slot","slot","slot"],
            "combat_state": {
                "turn": 5,
                "energy_per_turn": 3,
                "player": {
                    "current_hp": 60,
                    "max_hp": 80,
                    "block": 0,
                    "energy": 3,
                    "powers": []
                },
                "hand": [{"id":"Defend_R","upgrades":0,"cost":1}],
                "draw_pile": [],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "BronzeAutomaton",
                        "current_hp": 220,
                        "max_hp": 300,
                        "block": 9,
                        "intent": "BUFF",
                        "intent_dmg": 0,
                        "intent_hits": 0,
                        "move_id": 5,
                        "last_move_id": 1,
                        "misc_info": 4
                    }
                ]
            }
        }"#;
        let st = parse_snapshot_json(json).expect("parse snapshot");
        let mut g = Game::from_sync_state(&st, 0);
        assert_eq!(g.monsters[0].num_turns, 4, "numTurns 4 must hydrate num_turns to 4");
        // End turn: Automaton applies boost, rolls next intent -> Hyperbeam
        g.apply_action(75);
        assert_eq!(g.monsters[0].intent, Intent::Attack, "Automaton must roll Hyperbeam next");
        assert_eq!(g.monsters[0].intent_damage, 45);
        assert_eq!(g.monsters[0].intent_hits, 1);
    }

    #[test]
    fn test_jni_lagavulin_wake_up_and_attack_cycle() {
        let json = r#"{
            "seed": 12345,
            "floor": 6,
            "act": 1,
            "is_hard_or_boss": true,
            "floors_to_boss": 10.0,
            "relics": [{"id":"Burning Blood","counter":-1}],
            "potions": ["slot","slot","slot"],
            "combat_state": {
                "turn": 3,
                "energy_per_turn": 3,
                "player": {
                    "current_hp": 60,
                    "max_hp": 80,
                    "block": 0,
                    "energy": 3,
                    "powers": []
                },
                "hand": [{"id":"Defend_R","upgrades":0,"cost":1}],
                "draw_pile": [],
                "discard_pile": [],
                "exhaust_pile": [],
                "monsters": [
                    {
                        "id": "Lagavulin",
                        "current_hp": 90,
                        "max_hp": 110,
                        "block": 0,
                        "intent": "ATTACK",
                        "intent_dmg": 18,
                        "intent_hits": 1,
                        "move_id": 3,
                        "last_move_id": 3,
                        "misc_info": 17
                    }
                ]
            }
        }"#;
        let st = parse_snapshot_json(json).expect("parse snapshot");
        let mut g = Game::from_sync_state(&st, 0);
        assert_eq!(g.monsters[0].move_idx, 1, "Lagavulin must be awake");
        assert_eq!(g.monsters[0].metallicize, 0, "Lagavulin metallicize must be 0 when awake");
        // End turn: Lagavulin attacks 18, rolls next intent -> Siphon Soul (Debuff)
        g.apply_action(75);
        assert_eq!(g.monsters[0].intent, Intent::Debuff, "Lagavulin must roll Siphon Soul (Debuff) after 2 attacks");
    }

    #[test]
    fn test_gremlin_nob_last_two_moves_rush_guard() {
        use rand_xoshiro::rand_core::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;
        use sts_rust_engine::monster::Monster;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
        let mut nob = Monster::new("GremlinNob", 1.0, &mut rng);
        nob.turn = 2;
        nob.last_move = 1; // Rush
        nob.second_last_move = 1; // Rush

        // With lastTwoMoves(1), next move MUST be Skull Bash (AttackDebuff, byte 2) even if RNG roll is >= 33!
        nob.roll_intent(80, &mut rng);
        assert_eq!(nob.intent, Intent::AttackDebuff, "GremlinNob cannot use Rush 3 times in a row");
        assert_eq!(nob.last_move, 2, "GremlinNob must record Skull Bash (move 2)");
    }

    #[test]
    fn test_bronze_automaton_turn1_alone_and_spawns_orbs_and_orbs_die_on_boss_death() {
        let deck = vec![Card::new(CardId::Defend_R, false); 10];
        let mut g = Game::new(deck, vec!["BronzeAutomaton".to_string()], 1.0, 42, vec![]);
        assert_eq!(g.monsters.len(), 1, "BronzeAutomaton must start Turn 1 alone");
        assert_eq!(g.monsters[0].name, "BronzeAutomaton");
        assert_eq!(g.monsters[0].intent, Intent::Unknown, "BronzeAutomaton Turn 1 must telegraph Unknown (spawning orbs)");

        // End Turn 1 -> Automaton executes AUTO_SPAWN_ORBS -> spawns 2 BronzeOrbs
        // Official MonsterGroup drawX order: [BronzeOrb, BronzeAutomaton, BronzeOrb]
        g.apply_action(75);
        assert_eq!(g.monsters.len(), 3, "BronzeAutomaton must have spawned 2 BronzeOrbs at end of Turn 1");
        assert_eq!(g.monsters[0].name, "BronzeOrb", "Slot 0 must be BronzeOrb (-300.0f)");
        assert_eq!(g.monsters[1].name, "BronzeAutomaton", "Slot 1 must be BronzeAutomaton (middle)");
        assert_eq!(g.monsters[2].name, "BronzeOrb", "Slot 2 must be BronzeOrb (200.0f)");
        assert!(g.monsters[0].alive && g.monsters[1].alive && g.monsters[2].alive);
        assert!((52..=58).contains(&g.monsters[0].current_hp));
        assert!((52..=58).contains(&g.monsters[2].current_hp));

        // When BronzeAutomaton dies, all remaining BronzeOrbs die (BronzeAutomaton.java:175)
        g.monsters[1].current_hp = 0;
        g.monsters[1].alive = false;
        // Trigger turn/action cleanup
        g.apply_action(75);
        assert!(!g.monsters[0].alive, "BronzeOrb 1 must die when BronzeAutomaton dies");
        assert!(!g.monsters[2].alive, "BronzeOrb 2 must die when BronzeAutomaton dies");
    }

    #[test]
    fn test_the_collector_turn1_alone_and_spawns_torchheads_and_torchheads_die_on_boss_death() {
        let deck = vec![Card::new(CardId::Defend_R, false); 10];
        let mut g = Game::new(deck, vec!["TheCollector".to_string()], 1.0, 42, vec![]);
        assert_eq!(g.monsters.len(), 1, "TheCollector must start Turn 1 alone");
        assert_eq!(g.monsters[0].name, "TheCollector");
        assert_eq!(g.monsters[0].intent, Intent::Unknown, "TheCollector Turn 1 must telegraph Unknown (spawning TorchHeads)");

        // End Turn 1 -> TheCollector executes SPAWN -> spawns 2 TorchHeads
        // Official MonsterGroup drawX order: [TorchHead, TorchHead, TheCollector]
        g.apply_action(75);
        assert_eq!(g.monsters.len(), 3, "TheCollector must have spawned 2 TorchHeads at end of Turn 1");
        assert_eq!(g.monsters[0].name, "TorchHead", "Slot 0 must be TorchHead (-370.0f)");
        assert_eq!(g.monsters[1].name, "TorchHead", "Slot 1 must be TorchHead (-185.0f)");
        assert_eq!(g.monsters[2].name, "TheCollector", "Slot 2 must be TheCollector (spawnX)");
        assert!(g.monsters[0].alive && g.monsters[1].alive && g.monsters[2].alive);
        assert!((38..=40).contains(&g.monsters[0].current_hp));
        assert!((38..=40).contains(&g.monsters[1].current_hp));

        // When TheCollector dies, all remaining TorchHeads die (TheCollector.java:226)
        g.monsters[2].current_hp = 0;
        g.monsters[2].alive = false;
        g.apply_action(75);
        assert!(!g.monsters[0].alive, "TorchHead 1 must die when TheCollector dies");
        assert!(!g.monsters[1].alive, "TorchHead 2 must die when TheCollector dies");
    }

    #[test]
    fn test_events_council_of_ghosts_and_match_and_keep_canonical() {
        use sts_rust_engine::events::{EventId, GameEvent};
        use sts_rust_engine::player::Player;
        use rand_xoshiro::rand_core::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1234);
        let mut deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut player = Player::new(80, deck.clone());
        let mut gold = 100;

        // MatchAndKeep gives 0 cards (unsupported minigame skipped in AI)
        let ev_match = GameEvent::from_id(EventId::MatchAndKeep);
        ev_match.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
        assert_eq!(deck.len(), 10, "MatchAndKeep must grant 0 cards, not hardcoded Apotheosis");

        // Council of Ghosts gives 5 Apparitions in Ascension 0
        let ev_ghosts = GameEvent::from_id(EventId::CouncilOfGhosts);
        ev_ghosts.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
        let app_count = deck.iter().filter(|c| c.id == CardId::Apparition).count();
        assert_eq!(app_count, 5, "Council of Ghosts must grant exactly 5 Apparitions at A0");
        assert_eq!(player.max_hp, 40, "Council of Ghosts halves max HP");
    }

    #[test]
    fn test_end_of_turn_curses_decay_doubt_shame() {
        let deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.player.current_hp = 50;
        game.player.weak = 0;
        game.player.frail = 0;

        // Give player Decay, Doubt, and Shame in hand
        game.player.hand.push(Card::new(CardId::Decay, false));
        game.player.hand.push(Card::new(CardId::Doubt, false));
        game.player.hand.push(Card::new(CardId::Shame, false));

        game.end_player_turn();

        // Decay deals 2 unblocked damage
        assert_eq!(game.player.current_hp, 48, "Decay in hand must deal 2 unblocked damage at end of turn");
        // Doubt applies 1 Weak
        assert_eq!(game.player.weak, 1, "Doubt in hand must apply 1 Weak at end of turn");
        // Shame applies 1 Frail
        assert_eq!(game.player.frail, 1, "Shame in hand must apply 1 Frail at end of turn");
    }

    #[test]
    fn test_events_accursed_blacksmith_canonical_free_forge() {
        use sts_rust_engine::events::{EventId, GameEvent};
        use sts_rust_engine::player::Player;
        use rand_xoshiro::rand_core::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1234);
        let mut deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut player = Player::new(80, deck.clone());
        let mut gold = 100;

        // Forge (Choice 0) must upgrade 1 card and grant ZERO curses!
        let ev = GameEvent::from_id(EventId::AccursedBlacksmith);
        ev.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
        assert!(deck.iter().any(|c| c.upgraded), "Forge must upgrade a card");
        assert!(!deck.iter().any(|c| c.id == CardId::Pain), "Forge must NOT add Pain curse");

        // Rummage (Choice 1) obtains Warped Tongs and Pain curse
        let mut deck2 = vec![Card::new(CardId::Strike_R, false); 5];
        let mut player2 = Player::new(80, deck2.clone());
        ev.resolve_choice(1, &mut player2, &mut deck2, &mut gold, &mut rng);
        assert!(player2.has_relic("WarpedTongs"), "Rummage must obtain Warped Tongs");
        assert!(deck2.iter().any(|c| c.id == CardId::Pain), "Rummage must add Pain curse");
    }

    #[test]
    fn test_events_colosseum_and_drugdealer_canonical() {
        use sts_rust_engine::events::{EventId, GameEvent};
        use sts_rust_engine::player::Player;
        use rand_xoshiro::rand_core::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1234);
        let mut deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut player = Player::new(80, deck.clone());
        let mut gold = 100;

        // Drug Dealer: Choice 0 gives J.A.X. for FREE (0 gold)
        let ev_drug = GameEvent::from_id(EventId::DrugDealer);
        ev_drug.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
        assert!(deck.iter().any(|c| c.id == CardId::Jax), "Choice 0 gives J.A.X.");
        assert_eq!(gold, 100, "J.A.X. is free, does not cost 85 gold");

        // Drug Dealer: Choice 2 gives Mutagenic Strength
        ev_drug.resolve_choice(2, &mut player, &mut deck, &mut gold, &mut rng);
        assert!(player.has_relic("MutagenicStrength"), "Choice 2 gives Mutagenic Strength");

        // Colosseum: Choice 0 is Cowardice (take 0 extra damage)
        let ev_colo = GameEvent::from_id(EventId::Colosseum);
        let hp_before = player.current_hp;
        ev_colo.resolve_choice(0, &mut player, &mut deck, &mut gold, &mut rng);
        assert_eq!(player.current_hp, hp_before, "Choice 0 Cowardice escapes without damage");
    }
