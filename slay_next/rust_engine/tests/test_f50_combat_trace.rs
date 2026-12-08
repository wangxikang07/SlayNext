use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::game::Game;
use sts_rust_engine::mcts::RustMCTS;

#[test]
fn test_trace_f50_deca_donu() {
    let deck_raw = vec![
        "Anger+", "Anger+", "Bash+", "BloodforBlood+", "Carnage+", "Cleave",
        "Defend_R", "Defend_R", "Defend_R", "Defend_R",
        "FlameBarrier", "FlameBarrier", "FlameBarrier", "FlameBarrier+",
        "Havoc", "Havoc+", "Inflame+", "LimitBreak+", "Parasite", "PerfectedStrike+",
        "Reaper+", "RecklessCharge+", "ShrugItOff", "SpotWeakness",
        "Strike_R", "Strike_R", "Strike_R", "Strike_R", "Strike_R",
        "SwiftStrike+", "SwiftStrike+", "Thunderclap+", "Thunderclap+", "Thunderclap+",
        "Uppercut+", "Whirlwind+"
    ];

    let mut deck = Vec::new();
    for name in deck_raw {
        let upgraded = name.ends_with('+');
        let clean = name.trim_end_matches('+');
        deck.push(Card::new(CardId::from_str(clean), upgraded));
    }

    let relics = vec![
        "BurningBlood".to_string(), "MoltenEgg2".to_string(), "MummifiedHand".to_string(),
        "Anchor".to_string(), "FusionHammer".to_string(), "Boot".to_string(),
        "IncenseBurner".to_string(), "Sundial".to_string(), "CentennialPuzzle".to_string(),
        "Cauldron".to_string(), "Sozu".to_string(), "Sling".to_string(),
        "JuzuBracelet".to_string(), "HappyFlower".to_string(), "WarPaint".to_string(),
        "OrangePellets".to_string()
    ];

    let monster_names = vec!["Deca".to_string(), "Donu".to_string()];
    let mut game = Game::new(deck, monster_names, 1.0, 42, relics);

    println!("\n=== Starting Combat vs Deca & Donu ===");
    let mcts = RustMCTS::new(100);

    for step in 0..100 {
        if game.is_terminal() {
            println!("Terminal reached at step {}: victory={}, player_hp={}", step, game.victory, game.player.current_hp);
            break;
        }

        let hand_strs: Vec<String> = game.player.hand.iter().map(|c| format!("{:?}{}", c.id, if c.upgraded { "+" } else { "" })).collect();
        let m_info: Vec<String> = game.monsters.iter().filter(|m| m.alive).map(|m| {
            format!("{}: HP {}/{}, block {}, intent {:?} ({}x{})", m.name, m.current_hp, m.max_hp, m.block, m.intent, m.intent_damage, m.intent_hits)
        }).collect();

        let (action, _dist) = mcts.search(&game, 42 + step as u64);

        let act_desc = if action == 75 {
            "EndTurn".to_string()
        } else if action < 50 {
            let card_idx = action / 5;
            let target_idx = action % 5;
            if card_idx < game.player.hand.len() {
                format!("Play {:?} on monster {}", game.player.hand[card_idx].id, target_idx)
            } else {
                format!("Play card_idx {} on monster {}", card_idx, target_idx)
            }
        } else {
            format!("Potion action {}", action)
        };

        println!(
            "Step {:2} | HP: {}/{} Block: {} Energy: {} | Hand: {:?} | Monsters: {:?} | Chosen: [{}] {}",
            step, game.player.current_hp, game.player.max_hp, game.player.block, game.player.energy,
            hand_strs, m_info, action, act_desc
        );

        game.apply_action(action);
    }
}
