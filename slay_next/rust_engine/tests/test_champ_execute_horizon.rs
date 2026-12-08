use sts_rust_engine::game::Game;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::monster::Intent;
use sts_rust_engine::mcts::compute_incoming_threat;

#[test]
fn test_champ_execute_threat_horizon() {
    let mut game = Game::new(
        vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ],
        vec!["Champ".to_string()],
        1.0,
        12345,
        vec![],
    );

    // Set Champ to Phase 2 Buff turn (Limit Break / Anger)
    game.monsters[0].current_hp = 190;
    game.monsters[0].max_hp = 420;
    game.monsters[0].phase2 = true;
    game.monsters[0].intent = Intent::Buff;
    game.monsters[0].intent_damage = 0;
    game.monsters[0].intent_hits = 0;
    game.monsters[0].strength = 0;

    // Incoming threat should anticipate the impending Execute (at least (10 + 6) * 2 = 32 damage)
    let threat = compute_incoming_threat(&game);
    assert!(threat >= 32, "Champ in Phase 2 Buff turn must report impending Execute threat >= 32, got {}", threat);
}
