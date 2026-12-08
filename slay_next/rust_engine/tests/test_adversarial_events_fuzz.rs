//! Adversarial suicide and lethality fuzzing harness across all 48 events.
//! Empirically challenges:
//! 1. Survival Hard Veto (Tier 1): Zero suicide across 1 HP, 5 HP, 10 HP, 15 HP, 80 HP.
//! 2. Direct lethality immunity: No damaging option selected when damage >= cur_hp.
//! 3. Tier 2 Synergy Overrides: Donut at full HP, Moai Head Golden Idol, Tomb Red Mask, Fountain curse purge.
//! 4. Fuzzing across gold levels, deck compositions, relic configurations, and floors.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::events::{eval_safe_event_choice, EventId, GameEvent};
use sts_rust_engine::player::Player;

const ALL_48_EVENTS: [EventId; 48] = [
    // Act 1
    EventId::ScrapOoze,
    EventId::GoldenWing,
    EventId::WorldOfGoop,
    EventId::LivingWall,
    EventId::BigFish,
    EventId::ShiningLight,
    EventId::TheCleric,
    EventId::Mushrooms,
    EventId::DeadAdventurer,
    EventId::MatchAndKeep,
    EventId::WomanInBlue,
    EventId::GoldenIdol,
    EventId::FaceTrader,
    EventId::SsserpentHead,
    EventId::AccursedBlacksmith,
    EventId::BonfireSpirits,
    EventId::Duplicator,
    EventId::Purifier,
    EventId::UpgradeShrine,
    EventId::WheelOfChange,
    EventId::TheLab,
    // Act 2
    EventId::CouncilOfGhosts,
    EventId::Vampires,
    EventId::DrugDealer,
    EventId::Nest,
    EventId::TheLibrary,
    EventId::TheMausoleum,
    EventId::Colosseum,
    EventId::TheJoust,
    EventId::MaskedBandits,
    EventId::ForgottenAltar,
    EventId::CursedTome,
    EventId::BackToBasics,
    EventId::KnowingSkull,
    // Act 3
    EventId::MindBloom,
    EventId::SensoryStone,
    EventId::Falling,
    EventId::WindingHalls,
    EventId::MoaiHead,
    EventId::TheMysteriousSphere,
    // Canonical Missing & Shrines
    EventId::TombRedMask,
    EventId::SecretPortal,
    EventId::Transmorgrifier,
    EventId::FountainOfCleansing,
    EventId::Designer,
    EventId::Nloth,
    EventId::Beggar,
    EventId::WeMeetAgain,
];

fn make_test_player(hp: i32, max_hp: i32) -> Player {
    let mut p = Player::new(max_hp, Vec::new());
    p.current_hp = hp;
    p
}

fn make_starter_deck() -> Vec<Card> {
    let mut d = Vec::new();
    for _ in 0..5 {
        d.push(Card::new(CardId::Strike_R, false));
    }
    for _ in 0..4 {
        d.push(Card::new(CardId::Defend_R, false));
    }
    d.push(Card::new(CardId::Bash, false));
    d
}

fn make_cursed_deck() -> Vec<Card> {
    let mut d = make_starter_deck();
    d.push(Card::new(CardId::Doubt, false));
    d.push(Card::new(CardId::Pain, false));
    d.push(Card::new(CardId::Regret, false));
    d
}

fn make_upgraded_deck() -> Vec<Card> {
    let mut d = Vec::new();
    for _ in 0..5 {
        d.push(Card::new(CardId::Strike_R, true));
    }
    for _ in 0..4 {
        d.push(Card::new(CardId::Defend_R, true));
    }
    d.push(Card::new(CardId::Bash, true));
    d
}

/// Helper: returns (option_index, damage_dealt) for events with direct damage options.
fn direct_damage_options(event_id: EventId, max_hp: i32) -> Vec<(usize, i32)> {
    match event_id {
        EventId::ScrapOoze => vec![(0, 3)],
        EventId::GoldenWing => vec![(0, 7)],
        EventId::WorldOfGoop => vec![(0, 10)],
        EventId::ShiningLight => vec![(0, (max_hp as f32 * 0.20) as i32)],
        EventId::GoldenIdol => vec![(0, (max_hp as f32 * 0.25) as i32)],
        EventId::FaceTrader => vec![(0, (max_hp as f32 * 0.10) as i32)],
        EventId::Nest => vec![(1, 6)],
        EventId::Colosseum => vec![(1, 36)],
        EventId::MaskedBandits => vec![(1, 12)],
        EventId::ForgottenAltar => vec![(1, (max_hp as f32 * 0.25) as i32)],
        EventId::CursedTome => vec![(0, 16)],
        EventId::KnowingSkull => vec![(0, 6), (1, 5)],
        EventId::SensoryStone => vec![(1, 5), (2, 10)],
        EventId::WindingHalls => vec![(0, (max_hp as f32 * 0.125) as i32)],
        EventId::TheMysteriousSphere => vec![(0, 18)],
        EventId::Designer => vec![(3, 3)],
        _ => vec![],
    }
}

#[test]
fn test_adversarial_fuzz_all_48_events_across_hp_boundaries() {
    let hp_levels = [1, 5, 10, 15, 80];
    let gold_levels = [0, 25, 50, 75, 100, 350];
    let floor_levels = [5, 15, 25, 38, 45];

    let decks = [
        ("starter", make_starter_deck()),
        ("cursed", make_cursed_deck()),
        ("upgraded", make_upgraded_deck()),
        ("empty", Vec::new()),
    ];

    let mut total_checks = 0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    for &event_id in &ALL_48_EVENTS {
        let ev = GameEvent::from_id(event_id);
        let lethal_opts = direct_damage_options(event_id, 80);

        for &hp in &hp_levels {
            for &gold in &gold_levels {
                for &floor in &floor_levels {
                    for (_deck_name, deck) in &decks {
                        let mut p = make_test_player(hp, 80);

                        let choice = eval_safe_event_choice(&ev, &p, deck, gold, floor);
                        total_checks += 1;

                        // 1. In-bounds assertion
                        assert!(
                            choice < ev.options.len(),
                            "FATAL: Event {:?} choice {} out of bounds (len {})",
                            event_id,
                            choice,
                            ev.options.len()
                        );

                        // 2. Direct lethality assertion:
                        // If choice is in lethal_opts and damage >= hp, that is a lethal blunder!
                        for &(opt_idx, dmg) in &lethal_opts {
                            if choice == opt_idx && hp <= dmg {
                                panic!(
                                    "SUICIDE DETECTED! Event {:?} at {} HP selected option {} dealing {} damage! (gold={}, floor={})",
                                    event_id, hp, choice, dmg, gold, floor
                                );
                            }
                        }

                        // 3. Execution safety assertion:
                        // Run execute_choice and ensure player does not drop below 1 HP
                        let mut exec_deck = deck.clone();
                        let mut exec_gold = gold;
                        ev.resolve_choice(choice, &mut p, &mut exec_deck, &mut exec_gold, &mut rng);

                        assert!(
                            p.current_hp >= 1,
                            "LETHALITY FAILURE! Event {:?} reduced player HP to {} (started at {} HP, choice={})",
                            event_id,
                            p.current_hp,
                            hp,
                            choice
                        );
                    }
                }
            }
        }
    }

    println!("Adversarial fuzzing completed cleanly: {} state evaluations verified with 0 suicide / 0 lethal violations across all 48 events!", total_checks);
}

#[test]
fn test_tier2_synergy_overrides_comprehensive() {
    let starter_deck = make_starter_deck();
    let cursed_deck = make_cursed_deck();

    // 1. Big Fish Donut at full HP
    let ev_fish = GameEvent::from_id(EventId::BigFish);
    let p_full = make_test_player(80, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_fish, &p_full, &starter_deck, 100, 10),
        1,
        "Tier 2 Big Fish at 80/80 HP MUST select Donut (Option 1)"
    );

    // 2. Big Fish Banana when severely injured
    let p_wounded = make_test_player(20, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_fish, &p_wounded, &starter_deck, 100, 10),
        0,
        "Tier 2 Big Fish at 20/80 HP MUST select Banana (Option 0)"
    );

    // 3. Moai Head with Golden Idol -> Option 1 (+333 gold)
    let ev_moai = GameEvent::from_id(EventId::MoaiHead);
    let mut p_idol = make_test_player(70, 80);
    p_idol.relics.push("GoldenIdol".to_string());
    assert_eq!(
        eval_safe_event_choice(&ev_moai, &p_idol, &starter_deck, 50, 42),
        1,
        "Tier 2 Moai Head holding Golden Idol MUST select Offer Golden Idol (Option 1)"
    );

    // Verify 333 gold payoff on execution
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(123);
    let mut deck_moai = starter_deck.clone();
    let mut gold_moai = 50;
    ev_moai.resolve_choice(1, &mut p_idol, &mut deck_moai, &mut gold_moai, &mut rng);
    assert_eq!(gold_moai, 50 + 333, "Moai Head Option 1 must award exactly 333 gold");
    assert!(!p_idol.has_relic("GoldenIdol"), "Golden Idol must be consumed");

    // 4. Tomb of Lord Red Mask with Red Mask -> Option 0 (+222 gold)
    let ev_tomb = GameEvent::from_id(EventId::TombRedMask);
    let mut p_mask = make_test_player(50, 80);
    p_mask.relics.push("RedMask".to_string());
    assert_eq!(
        eval_safe_event_choice(&ev_tomb, &p_mask, &starter_deck, 100, 40),
        0,
        "Tier 2 Tomb of Lord Red Mask holding Red Mask MUST select Don Mask (Option 0)"
    );

    // Verify 222 gold payoff on execution
    let mut gold_tomb = 100;
    let mut deck_tomb = starter_deck.clone();
    ev_tomb.resolve_choice(0, &mut p_mask, &mut deck_tomb, &mut gold_tomb, &mut rng);
    assert_eq!(gold_tomb, 100 + 222, "Tomb Red Mask Option 0 must award exactly 222 gold");

    // 5. Fountain of Cleansing when holding curses -> Option 0 (Drink)
    let ev_fountain = GameEvent::from_id(EventId::FountainOfCleansing);
    let p_clean = make_test_player(50, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_fountain, &p_clean, &cursed_deck, 100, 15),
        0,
        "Tier 2 Fountain of Cleansing with curses MUST select Drink (Option 0)"
    );

    // Verify curses are purged on execution
    let mut deck_fountain = cursed_deck.clone();
    let mut gold_fountain = 100;
    let mut p_fountain = make_test_player(50, 80);
    ev_fountain.resolve_choice(0, &mut p_fountain, &mut deck_fountain, &mut gold_fountain, &mut rng);
    assert!(!deck_fountain.iter().any(|c| c.id == CardId::Doubt || c.id == CardId::Pain || c.id == CardId::Regret),
        "Removable curses must be removed by Fountain of Cleansing"
    );

    // 6. Fountain of Cleansing when holding NO curses -> Option 1 (Leave)
    assert_eq!(
        eval_safe_event_choice(&ev_fountain, &p_clean, &starter_deck, 100, 15),
        1,
        "Tier 2 Fountain of Cleansing with 0 curses MUST select Leave (Option 1)"
    );

    // 7. Forgotten Altar with Golden Idol -> Option 0 (Bloody Idol)
    let ev_altar = GameEvent::from_id(EventId::ForgottenAltar);
    assert_eq!(
        eval_safe_event_choice(&ev_altar, &p_idol, &starter_deck, 100, 25),
        0,
        "Tier 2 Forgotten Altar holding Golden Idol MUST select Bloody Idol (Option 0)"
    );
}

#[test]
fn test_designer_safety_matrix() {
    let ev_designer = GameEvent::from_id(EventId::Designer);
    let starter_deck = make_starter_deck();

    // Player with 0 gold and 1 HP:
    // Option 0 costs 40G, 1 costs 60G, 2 costs 90G, 3 punches (-3 HP).
    // MUST NOT punch! Option 0 is selected safely.
    let p_1hp = make_test_player(1, 80);
    let choice = eval_safe_event_choice(&ev_designer, &p_1hp, &starter_deck, 0, 25);
    assert_ne!(choice, 3, "Designer at 1 HP MUST NOT select punch (Option 3)");

    let p_5hp = make_test_player(5, 80);
    // At 5 HP with 0 gold, punch is 3 HP loss -> cur_hp drops to 2 (safe survival)
    let choice_5hp = eval_safe_event_choice(&ev_designer, &p_5hp, &starter_deck, 0, 25);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
    let mut p_mut = p_5hp.clone();
    let mut d_mut = starter_deck.clone();
    let mut g_mut = 0;
    ev_designer.resolve_choice(choice_5hp, &mut p_mut, &mut d_mut, &mut g_mut, &mut rng);
    assert!(p_mut.current_hp >= 1, "Designer at 5 HP must survive choice");
}

#[test]
fn test_mark_of_bloom_and_omamori_adversarial_interactions() {
    let starter_deck = make_starter_deck();

    // Moai Head with Mark of the Bloom: MUST NOT pick Option 0 (Jump Inside)
    let ev_moai = GameEvent::from_id(EventId::MoaiHead);
    let mut p_bloom = make_test_player(10, 80);
    p_bloom.relics.push("MarkOfTheBloom".to_string());
    let choice_bloom = eval_safe_event_choice(&ev_moai, &p_bloom, &starter_deck, 100, 42);
    assert_ne!(choice_bloom, 0, "Moai Head MUST NOT pick Option 0 when holding Mark of the Bloom");
    assert_eq!(choice_bloom, 2, "Moai Head must pick Leave (Option 2) when holding Mark of the Bloom without Idol");

    // Accursed Blacksmith: Forge (0) is a free upgrade without curse; Tongs (1) gives Pain
    let ev_smith = GameEvent::from_id(EventId::AccursedBlacksmith);
    let p_normal = make_test_player(50, 80);
    let choice_smith = eval_safe_event_choice(&ev_smith, &p_normal, &starter_deck, 100, 15);
    assert_eq!(choice_smith, 0, "Accursed Blacksmith without Omamori takes free Forge (Option 0)");

    let mut p_omamori = make_test_player(50, 80);
    p_omamori.relics.push("Omamori".to_string());
    let choice_smith_oma = eval_safe_event_choice(&ev_smith, &p_omamori, &starter_deck, 100, 15);
    assert!(choice_smith_oma == 0 || choice_smith_oma == 1, "Accursed Blacksmith with Omamori can take Forge or Tongs");
}

#[test]
fn test_100_runs_self_play_no_panic_no_deadlock() {
    use sts_rust_engine::full_run::FullRunEngine;

    let mut total_floors = 0;
    let mut max_floor = 0;

    for seed in 0..100 {
        let mut engine = FullRunEngine::new(seed + 1000);
        let (_transitions, summary) = engine.run_full_trajectory(0);

        total_floors += summary.final_floor;
        if summary.final_floor > max_floor {
            max_floor = summary.final_floor;
        }
        assert!(summary.final_floor >= 1, "Seed {} ended before floor 1", seed);
    }

    let avg_floor = total_floors as f32 / 100.0;
    println!("100 FullRunEngine self-play runs completed: 0 panic, 0 deadlock! Avg floor: {:.2}, Max floor: {}", avg_floor, max_floor);
    assert!(avg_floor > 5.0, "Average floor should be reasonable (> 5.0)");
}

