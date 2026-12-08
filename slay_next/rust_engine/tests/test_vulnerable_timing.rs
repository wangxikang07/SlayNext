use sts_rust_engine::game::Game;
use sts_rust_engine::card::{Card, CardId};

#[test]
fn test_player_vulnerable_persists_through_monster_attack() {
    let mut game = Game::new(
        vec![Card::new(CardId::Strike_R, false); 5],
        vec!["Cultist".to_string()],
        1.0,
        12345,
        vec![],
    );
    // Give player 1 turn of Vulnerable
    game.player.vulnerable = 1;
    game.player.block = 0;
    let initial_hp = game.player.current_hp;

    // Cultist attacks for 6 damage on turn 1
    game.monsters[0].intent = sts_rust_engine::monster::Intent::Attack;
    game.monsters[0].intent_damage = 6;
    game.monsters[0].intent_hits = 1;

    // Player ends turn (Action 75 in 76-dim action space)
    game.apply_action(75);

    // In real Slay the Spire, Vulnerable multiplies attack damage by 1.5 (6 * 1.5 = 9 damage)
    // then decrements at end of round.
    let damage_taken = initial_hp - game.player.current_hp;
    assert_eq!(damage_taken, 9, "Cultist with 6 damage against 1 Vulnerable player must deal 9 damage (1.5x)");
    assert_eq!(game.player.vulnerable, 0, "Vulnerable must decrement to 0 after round ends");
}
