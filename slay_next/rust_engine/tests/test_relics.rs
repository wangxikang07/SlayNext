use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::game::Game;
use sts_rust_engine::player::Player;
use sts_rust_engine::sync::{hydrate_relic_counters, parse_relic_list, SyncBattleState, SyncCard, SyncMonster, SyncPlayer};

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

fn make_game(relics: Vec<String>) -> Game {
    Game::new(make_basic_deck(), vec!["Cultist".to_string()], 1.0, 42, relics)
}

fn make_test_player(relics: Vec<String>) -> Player {
    let mut p = Player::new(80, vec![]);
    p.relics = relics.into();
    p
}

// ---------------------------------------------------------------------------
// 1. Mercury Hourglass: Deals 3 AOE damage (not 1) at turn start
// ---------------------------------------------------------------------------
#[test]
fn test_mercury_hourglass_deals_3_aoe_damage() {
    let mut game = make_game(vec!["Mercury Hourglass".to_string()]);
    let initial_hp = game.monsters[0].current_hp;
    // Turn 1 ends -> Turn 2 starts -> Mercury Hourglass deals 3 damage to all monsters
    game.end_player_turn();
    assert_eq!(game.monsters[0].current_hp, initial_hp - 3);
}

// ---------------------------------------------------------------------------
// 2. Art of War: turn > 1 guard, grants +1 energy on non-attack turns
// ---------------------------------------------------------------------------
#[test]
fn test_art_of_war_turn_guard_and_energy() {
    let mut game = make_game(vec!["Art of War".to_string()]);
    // Turn 1: Should start with standard energy (3), no Art of War bonus on turn 1
    assert_eq!(game.player.energy, 3);

    // End turn 1 without playing any attacks
    game.end_player_turn();

    // Turn 2: Should receive +1 energy from Art of War (3 + 1 = 4)
    assert_eq!(game.player.energy, 4);

    // Play an attack on Turn 2 (action = hand_idx * 4 + target_idx)
    let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
    game.apply_action(strike_idx * 4 + 0);

    // End turn 2
    game.end_player_turn();

    // Turn 3: Should NOT receive Art of War bonus because an attack was played on Turn 2
    assert_eq!(game.player.energy, 3);
}

// ---------------------------------------------------------------------------
// 3. Snecko Eye: Game::new draws 7 cards and player is confused
// ---------------------------------------------------------------------------
#[test]
fn test_snecko_eye_draws_7_cards_and_confuses() {
    let game = make_game(vec!["Snecko Eye".to_string()]);
    assert_eq!(game.player.hand.len(), 7);
    assert!(game.player.confused);
}

// ---------------------------------------------------------------------------
// 4. Persistent Counters: Happy Flower, Incense Burner, Sundial
// ---------------------------------------------------------------------------
#[test]
fn test_happy_flower_persistent_counter() {
    let mut game = make_game(vec!["Happy Flower".to_string()]);
    // Turn 1: Counter starts at 1
    assert_eq!(game.player.happy_flower_counter, 1);
    assert_eq!(game.player.energy, 3);

    // End Turn 1 -> Turn 2 starts: Counter becomes 2
    game.end_player_turn();
    assert_eq!(game.player.happy_flower_counter, 2);
    assert_eq!(game.player.energy, 3);

    // End Turn 2 -> Turn 3 starts: Counter reaches 3, resets to 0, grants +1 energy
    game.end_player_turn();
    assert_eq!(game.player.happy_flower_counter, 0);
    // Base 3 energy + 1 from Happy Flower
    assert_eq!(game.player.energy, 4);

    // End Turn 3 -> Turn 4 starts: Counter becomes 1
    game.end_player_turn();
    assert_eq!(game.player.happy_flower_counter, 1);
}

#[test]
fn test_incense_burner_persistent_counter() {
    let mut game = make_game(vec!["Incense Burner".to_string()]);
    // Turn 1: Counter starts at 1
    assert_eq!(game.player.incense_burner_counter, 1);
    assert_eq!(game.player.intangible, 0);

    // Advance 4 turns -> Turns 2, 3, 4, 5
    for expected in 2..=5 {
        game.end_player_turn();
        assert_eq!(game.player.incense_burner_counter, expected);
        assert_eq!(game.player.intangible, 0);
    }

    // End Turn 5 -> Turn 6 starts: Counter reaches 6, resets to 0, grants 1 intangible
    game.end_player_turn();
    assert_eq!(game.player.incense_burner_counter, 0);
    assert_eq!(game.player.intangible, 1);
}

#[test]
fn test_sundial_persistent_counter() {
    let mut player = make_test_player(vec!["Sundial".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    assert_eq!(player.sundial_counter, 0);

    // Reshuffle 1
    player.discard_pile.push(Card::new(CardId::Strike_R, false));
    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.sundial_counter, 1);
    assert_eq!(player.energy, 3);

    // Reshuffle 2
    player.discard_pile.push(Card::new(CardId::Strike_R, false));
    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.sundial_counter, 2);
    assert_eq!(player.energy, 3);

    // Reshuffle 3 -> triggers +2 energy, resets to 0
    player.discard_pile.push(Card::new(CardId::Strike_R, false));
    player.shuffle_draw_pile(&mut rng);
    assert_eq!(player.sundial_counter, 0);
    assert_eq!(player.energy, 5);
}

// ---------------------------------------------------------------------------
// 5. Snapshot Counter Channel Hydration (sync.rs)
// ---------------------------------------------------------------------------
#[test]
fn test_snapshot_counter_channel_hydration() {
    let raw_relics = vec![
        r#"{"id":"Pen Nib","counter":8}"#.to_string(),
        r#"{"id":"Happy Flower","counter":2}"#.to_string(),
        r#"{"id":"Incense Burner","counter":5}"#.to_string(),
        r#"{"id":"Sundial","counter":2}"#.to_string(),
        r#"{"id":"Centennial Puzzle","counter":-2}"#.to_string(),
        "Burning Blood".to_string(),
    ];

    let (clean_names, counters) = parse_relic_list(&raw_relics);
    assert!(clean_names.contains(&"Pen Nib".to_string()));
    assert!(clean_names.contains(&"Happy Flower".to_string()));
    assert!(clean_names.contains(&"Incense Burner".to_string()));
    assert!(clean_names.contains(&"Sundial".to_string()));
    assert!(clean_names.contains(&"Centennial Puzzle".to_string()));
    assert!(clean_names.contains(&"Burning Blood".to_string()));

    let mut player = make_test_player(clean_names);
    hydrate_relic_counters(&mut player, &counters);

    assert_eq!(player.pen_nib_count, 8);
    assert_eq!(player.happy_flower_counter, 2);
    assert_eq!(player.incense_burner_counter, 5);
    assert_eq!(player.sundial_counter, 2);
    assert!(player.centennial_triggered);
}

#[test]
fn test_game_from_sync_state_with_relic_counters() {
    let sync_state = SyncBattleState {
        player: SyncPlayer {
            hp: 70,
            max_hp: 80,
            block: 5,
            energy: 3,
            max_energy: 3,
            powers: vec![],
            potions: vec![],
            relics: vec![
                r#"{"id":"Happy Flower","counter":2}"#.to_string(),
                r#"{"id":"Incense Burner","counter":5}"#.to_string(),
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
        turn: 2,
        rng_seed: 12345,
        ..Default::default()
    };

    let game = Game::from_sync_state(&sync_state, 0);
    assert_eq!(game.player.happy_flower_counter, 2);
    assert_eq!(game.player.incense_burner_counter, 5);
    assert!(game.player.has_relic("Happy Flower"));
    assert!(game.player.has_relic("Incense Burner"));
}

// ---------------------------------------------------------------------------
// 6. Combat State Machines for 13 Relics
// ---------------------------------------------------------------------------

#[test]
fn test_runic_cube_draws_on_damage_and_hp_loss() {
    let mut player = make_test_player(vec!["Runic Cube".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    player.draw_pile.push(Card::new(CardId::Strike_R, false));
    player.draw_pile.push(Card::new(CardId::Defend_R, false));

    // Taking unblocked damage draws 1 card immediately
    player.take_damage(5, &mut rng);
    assert_eq!(player.hand.len(), 1);

    // Losing HP from card queues 1 pending draw
    player.lose_hp_from_card(2);
    assert_eq!(player.pending_draw, 1);
    let pending = player.pending_draw;
    player.pending_draw = 0;
    player.draw_cards(pending, &mut rng);
    assert_eq!(player.hand.len(), 2);
}

#[test]
fn test_mark_of_pain_energy_and_wounds() {
    let game = make_game(vec!["Mark of Pain".to_string()]);
    // Grants +1 energy (starts battle with 4 energy)
    assert_eq!(game.player.energy, 4);
    assert_eq!(game.player.max_energy, 4);

    // Adds 2 Wounds into draw pile / hand
    let wounds = game.player.draw_pile.iter().filter(|c| c.id == CardId::Wound).count()
        + game.player.hand.iter().filter(|c| c.id == CardId::Wound).count();
    assert_eq!(wounds, 2);
}

#[test]
fn test_stone_calendar_turn_7_burst() {
    let mut game = make_game(vec!["Stone Calendar".to_string()]);
    let cultist_hp = game.monsters[0].current_hp;

    // Advance through turns 1 to 6
    for _ in 1..7 {
        game.end_player_turn();
    }
    assert_eq!(game.turn, 7);
    // Before Turn 7 ends, Stone Calendar has not fired
    assert_eq!(game.monsters[0].current_hp, cultist_hp);

    // End Turn 7: Stone Calendar fires 52 AOE damage!
    game.end_player_turn();
    assert_eq!(game.monsters[0].current_hp, cultist_hp - 52);
}

#[test]
fn test_akabeko_first_attack_bonus() {
    let mut game = make_game(vec!["Akabeko".to_string()]);
    assert!(!game.player.akabeko_active);
    assert_eq!(game.player.vigor, 8);

    let cultist_hp = game.monsters[0].current_hp;
    // Play Strike: 6 base dmg + 8 from Akabeko Vigor = 14 damage
    let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
    game.apply_action(strike_idx * 4 + 0);

    assert_eq!(game.monsters[0].current_hp, cultist_hp - 14);
    assert_eq!(game.player.vigor, 0);

    // Put a second Strike into hand and play it: should only deal base 6 damage
    game.player.hand.push(Card::new(CardId::Strike_R, false));
    let strike_idx2 = game.player.hand.len() - 1;
    game.apply_action(strike_idx2 * 4 + 0);
    assert_eq!(game.monsters[0].current_hp, cultist_hp - 14 - 6);
}

#[test]
fn test_centennial_puzzle_draws_3_cards_once() {
    let mut player = make_test_player(vec!["Centennial Puzzle".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    for _ in 0..6 {
        player.draw_pile.push(Card::new(CardId::Strike_R, false));
    }

    assert!(!player.centennial_triggered);

    // First unblocked damage draws 3 cards
    player.take_damage(5, &mut rng);
    assert_eq!(player.hand.len(), 3);
    assert!(player.centennial_triggered);

    // Second unblocked damage does NOT draw cards
    player.take_damage(5, &mut rng);
    assert_eq!(player.hand.len(), 3);
}

#[test]
fn test_charons_ashes_deals_3_aoe_damage_on_exhaust() {
    let mut game = make_game(vec!["Charon's Ashes".to_string()]);
    let cultist_hp = game.monsters[0].current_hp;

    // Put True Grit into hand
    game.player.hand.push(Card::new(CardId::TrueGrit, true));
    let true_grit_idx = game.player.hand.len() - 1;
    // True Grit is a non-targeted skill: action = 40 + hand_idx
    game.apply_action(40 + true_grit_idx);

    // True Grit exhausts 1 card from hand (it does NOT exhaust itself in vanilla STS),
    // triggering Charon's Ashes once (3 AOE damage)
    assert_eq!(game.monsters[0].current_hp, cultist_hp - 3);
}

#[test]
fn test_red_skull_strength_threshold() {
    let mut player = make_test_player(vec!["Red Skull".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // At full HP (80/80), Red Skull inactive
    player.apply_relics_at_battle_start();
    assert_eq!(player.strength, 0);

    // Take damage down to 40 (<= 50% max HP)
    player.take_damage(40, &mut rng);
    assert_eq!(player.current_hp, 40);
    assert_eq!(player.strength, 3);

    // Heal to 45 (> 50% max HP) -> strength removed
    player.heal(5);
    assert_eq!(player.strength, 0);

    // Drop back to 35 -> strength reapplied
    player.take_damage(10, &mut rng);
    assert_eq!(player.strength, 3);
}

#[test]
fn test_magic_flower_increases_healing_by_50_percent() {
    let mut player = make_test_player(vec!["Magic Flower".to_string()]);
    player.current_hp = 40;

    // Heal 10 HP -> with Magic Flower heals 10 * 3 / 2 = 15 HP
    player.heal(10);
    assert_eq!(player.current_hp, 55);
}

#[test]
fn test_self_forming_clay_accumulates_block_next_turn() {
    let mut game = make_game(vec!["Self-Forming Clay".to_string()]);

    // Take 2 unblocked hits in turn 1
    game.player.take_damage(5, &mut game.rng);
    game.player.take_damage(5, &mut game.rng);
    assert_eq!(game.player.self_forming_clay_block, 6);

    // Turn 1 ends -> Turn 2 starts: block is applied
    game.end_player_turn();
    assert_eq!(game.player.block, 6);
    assert_eq!(game.player.self_forming_clay_block, 0);
}

#[test]
fn test_torii_reduces_small_attack_damage() {
    let mut player = make_test_player(vec!["Torii".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // Unblocked attack damage of 5 is reduced to 1
    let unblocked = player.take_damage(5, &mut rng);
    assert_eq!(unblocked, 1);
    assert_eq!(player.current_hp, 79);

    // Attack damage > 5 (e.g. 6) is NOT reduced by Torii
    let unblocked2 = player.take_damage(6, &mut rng);
    assert_eq!(unblocked2, 6);
    assert_eq!(player.current_hp, 73);
}

#[test]
fn test_tungsten_rod_reduces_hp_loss_by_1() {
    let mut player = make_test_player(vec!["Tungsten Rod".to_string()]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // Attack damage of 6 reduced by 1 to 5
    let unblocked = player.take_damage(6, &mut rng);
    assert_eq!(unblocked, 5);
    assert_eq!(player.current_hp, 75);

    // Card HP loss of 2 reduced by 1 to 1
    player.lose_hp_from_card(2);
    assert_eq!(player.current_hp, 74);
}

#[test]
fn test_calipers_retains_block_minus_15() {
    let mut game = make_game(vec!["Calipers".to_string()]);
    game.player.block = 35;

    // Cultist on turn 1 buffs Ritual and does 0 damage to player
    game.end_player_turn();

    // Instead of losing all block, retains 35 - 15 = 20 block
    assert_eq!(game.player.block, 20);
}

#[test]
fn test_pocketwatch_draws_3_cards_if_few_cards_played() {
    let mut game = make_game(vec!["Pocketwatch".to_string()]);
    // Turn 1 starts with 5 cards
    assert_eq!(game.player.hand.len(), 5);

    // Play only 1 card (<= 3 cards)
    let strike_idx = game.player.hand.iter().position(|c| c.id == CardId::Strike_R).unwrap();
    game.apply_action(strike_idx * 5 + 0);

    // End turn 1 -> Turn 2 starts
    game.end_player_turn();

    // Turn 2 should draw 5 base + 3 Pocketwatch = 8 cards
    assert_eq!(game.player.hand.len(), 8);
}
