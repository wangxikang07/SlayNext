use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId, CardType};
use sts_rust_engine::events::{eval_safe_event_choice, event_outcome, EventId, GameEvent};
use sts_rust_engine::player::{Player, PotionId};

fn make_test_player(hp: i32, max_hp: i32) -> Player {
    let mut p = Player::new(max_hp, Vec::new());
    p.current_hp = hp;
    p
}

fn make_starter_deck() -> Vec<Card> {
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

const ALL_48_EVENTS: [EventId; 48] = [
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
    EventId::MindBloom,
    EventId::SensoryStone,
    EventId::Falling,
    EventId::WindingHalls,
    EventId::MoaiHead,
    EventId::TheMysteriousSphere,
    EventId::TombRedMask,
    EventId::SecretPortal,
    EventId::Transmorgrifier,
    EventId::FountainOfCleansing,
    EventId::Designer,
    EventId::Nloth,
    EventId::Beggar,
    EventId::WeMeetAgain,
];

#[test]
fn test_act3_pool_removes_act2_intrusions_and_adds_canonical_events() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
    let mut observed_ids = std::collections::HashSet::new();

    // Roll 2000 times from Act 3 to sample the pool thoroughly
    for _ in 0..2000 {
        let ev = GameEvent::roll_random(&mut rng, 3, &[]);
        observed_ids.insert(ev.id);
    }

    // 1. Council of Ghosts and The Library MUST NOT appear in Act 3 pool
    assert!(
        !observed_ids.contains(&EventId::CouncilOfGhosts),
        "Council of Ghosts illegally appeared in Act 3 pool!"
    );
    assert!(
        !observed_ids.contains(&EventId::TheLibrary),
        "The Library illegally appeared in Act 3 pool!"
    );

    // 2. Canonical Act 3 events MUST be present
    assert!(
        observed_ids.contains(&EventId::TombRedMask),
        "Tomb of Lord Red Mask missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::SecretPortal),
        "Secret Portal missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::Transmorgrifier),
        "Transmorgrifier missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::FountainOfCleansing),
        "Fountain of Cleansing missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::Falling),
        "Falling missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::MindBloom),
        "Mind Bloom missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::MoaiHead),
        "Moai Head missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::TheMysteriousSphere),
        "Mysterious Sphere missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::SensoryStone),
        "Sensory Stone missing from Act 3 pool!"
    );
    assert!(
        observed_ids.contains(&EventId::WindingHalls),
        "Winding Halls missing from Act 3 pool!"
    );
}

#[test]
fn test_act1_and_act2_pool_integrity() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(54321);
    let mut act1_ids = std::collections::HashSet::new();
    let mut act2_ids = std::collections::HashSet::new();

    for _ in 0..2000 {
        act1_ids.insert(GameEvent::roll_random(&mut rng, 1, &[]).id);
        act2_ids.insert(GameEvent::roll_random(&mut rng, 2, &[]).id);
    }

    // Act 1 must have its core events and shrines
    assert!(act1_ids.contains(&EventId::BigFish));
    assert!(act1_ids.contains(&EventId::GoldenIdol));
    assert!(act1_ids.contains(&EventId::Transmorgrifier));
    assert!(act1_ids.contains(&EventId::FountainOfCleansing));
    assert!(act1_ids.contains(&EventId::WeMeetAgain));

    // Act 2 must contain its standard events
    assert!(act2_ids.contains(&EventId::CouncilOfGhosts));
    assert!(act2_ids.contains(&EventId::TheLibrary));
    assert!(act2_ids.contains(&EventId::Beggar));
    assert!(act2_ids.contains(&EventId::Designer));
    assert!(act2_ids.contains(&EventId::Nloth));
}

#[test]
fn test_semantic_fix_moai_head() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::MoaiHead);
    assert_eq!(ev.options.len(), 3);

    // Option 0: Jump Inside -> Lose 12.5% max HP, HEAL TO FULL HP!
    let mut p = make_test_player(20, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.max_hp, 70, "80 - 12.5% (10) = 70 max HP");
    assert_eq!(p.current_hp, 70, "Must heal to full max HP (70)!");
    assert_eq!(gold, 100, "Option 0 must NOT grant gold!");

    // Option 1: Offer Golden Idol (holding idol) -> Consumes Golden Idol, gains 333 gold
    let mut p2 = make_test_player(50, 80);
    p2.relics.push("GoldenIdol".to_string());
    let mut deck2 = make_starter_deck();
    let mut gold2 = 50;
    ev.resolve_choice(1, &mut p2, &mut deck2, &mut gold2, &mut rng);
    assert_eq!(gold2, 383, "50 + 333 = 383 gold");
    assert!(
        !p2.has_relic("GoldenIdol"),
        "Golden Idol must be consumed by Moai Head!"
    );
    assert_eq!(p2.max_hp, 80, "Max HP should not change on Option 1");

    // Option 1: Offer Golden Idol (without idol) -> No gold, no panic
    let mut p3 = make_test_player(50, 80);
    let mut deck3 = make_starter_deck();
    let mut gold3 = 50;
    ev.resolve_choice(1, &mut p3, &mut deck3, &mut gold3, &mut rng);
    assert_eq!(gold3, 50, "Without idol, gold must remain unchanged");

    // Option 2: Leave -> No-op
    let mut p4 = make_test_player(50, 80);
    let mut deck4 = make_starter_deck();
    let mut gold4 = 50;
    ev.resolve_choice(2, &mut p4, &mut deck4, &mut gold4, &mut rng);
    assert_eq!(p4.current_hp, 50);
    assert_eq!(p4.max_hp, 80);
    assert_eq!(gold4, 50);
}

#[test]
fn test_semantic_fix_falling() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::Falling);
    assert_eq!(ev.options.len(), 3);
    assert!(ev.options[0].to_lowercase().contains("skill"));
    assert!(ev.options[1].to_lowercase().contains("power"));
    assert!(ev.options[2].to_lowercase().contains("attack"));

    // Deck with 1 Skill, 1 Power, 1 Attack
    let base_deck = vec![
        Card::new(CardId::Defend_R, false), // Skill
        Card::new(CardId::Inflame, false),  // Power
        Card::new(CardId::Strike_R, false), // Attack
    ];

    // Choice 0: Land on Skill -> Removes Defend_R
    let mut p = make_test_player(70, 80);
    let mut deck = base_deck.clone();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(deck.len(), 2);
    assert!(deck.iter().all(|c| c.id.card_type() != CardType::Skill));
    assert!(deck.iter().any(|c| c.id == CardId::Inflame));
    assert!(deck.iter().any(|c| c.id == CardId::Strike_R));

    // Choice 1: Land on Power -> Removes Inflame
    let mut deck = base_deck.clone();
    ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(deck.len(), 2);
    assert!(deck.iter().all(|c| c.id.card_type() != CardType::Power));
    assert!(deck.iter().any(|c| c.id == CardId::Defend_R));
    assert!(deck.iter().any(|c| c.id == CardId::Strike_R));

    // Choice 2: Land on Attack -> Removes Strike_R
    let mut deck = base_deck.clone();
    ev.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(deck.len(), 2);
    assert!(deck.iter().all(|c| c.id.card_type() != CardType::Attack));
    assert!(deck.iter().any(|c| c.id == CardId::Defend_R));
    assert!(deck.iter().any(|c| c.id == CardId::Inflame));

    // Missing card type: If deck has no Power, Choice 1 gracefully does nothing
    let mut deck_no_power = vec![Card::new(CardId::Strike_R, false)];
    ev.resolve_choice(1, &mut p, &mut deck_no_power, &mut gold, &mut rng);
    assert_eq!(deck_no_power.len(), 1, "Gracefully does nothing if type absent");
}

#[test]
fn test_semantic_fix_winding_halls() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::WindingHalls);
    assert_eq!(ev.options.len(), 3);
    assert!(ev.options[2].to_lowercase().contains("retrace"));

    // Option 0: Embrace Madness -> Lose 12.5% max HP damage, gain 2 Madness. Max HP unchanged!
    let mut p = make_test_player(60, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.max_hp, 80, "Option 0 must NOT reduce max HP!");
    assert_eq!(p.current_hp, 50, "60 - (80 * 0.125 = 10) = 50 HP");
    assert_eq!(
        deck.iter().filter(|c| c.id == CardId::Madness).count(),
        2,
        "Option 0 must add 2 Madness cards"
    );

    // Option 1: Focus -> Heal 25% max HP, gain 1 Writhe curse
    let mut p = make_test_player(40, 80);
    let mut deck = make_starter_deck();
    ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.current_hp, 60, "40 + (80 * 0.25 = 20) = 60 HP");
    assert_eq!(
        deck.iter().filter(|c| c.id == CardId::Writhe).count(),
        1,
        "Option 1 must add Writhe curse"
    );

    // Option 2: Retrace Steps -> Lose 5% max HP, ZERO curses added!
    let mut p = make_test_player(80, 80);
    let mut deck = make_starter_deck();
    ev.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.max_hp, 76, "80 - (80 * 0.05 = 4) = 76 max HP");
    assert_eq!(p.current_hp, 76, "Current HP capped at new max HP 76");
    assert_eq!(
        deck.iter().filter(|c| c.id.card_type() == CardType::Curse).count(),
        0,
        "Option 2 (Retrace Steps) must add ZERO curses!"
    );
    assert_eq!(deck.len(), 10, "Deck size unchanged on Retrace Steps");
}

#[test]
fn test_semantic_fix_mind_bloom() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // 1. Option 0: I am War -> Pear relic + 50 Gold
    let ev = GameEvent::from_id(EventId::MindBloom);
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert!(p.has_relic("Pear"));
    assert_eq!(gold, 150);

    // 2. Option 1: I am Awake -> Upgrades all cards, gains Mark of the Bloom (NO Normalities!)
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
    assert!(
        p.has_relic("MarkOfTheBloom"),
        "Option 1 must grant Mark of the Bloom!"
    );
    assert!(
        deck.iter().all(|c| c.upgraded),
        "All cards in deck must be upgraded!"
    );
    assert_eq!(
        deck.iter().filter(|c| c.id == CardId::Normality).count(),
        0,
        "Option 1 must NOT grant Normality curses!"
    );

    // 3. Option 2 on floor <= 40 ("I am Rich"): +999 Gold, 2 Normalities
    let ev_rich = GameEvent::from_id(EventId::MindBloom).with_floor(38);
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev_rich.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 1099, "100 + 999 = 1099 Gold on floor <= 40");
    assert_eq!(
        deck.iter().filter(|c| c.id == CardId::Normality).count(),
        2,
        "Floor <= 40 gives 2 Normalities"
    );

    // 4. Option 2 on floor > 40 ("I am Healthy"): Full Heal, 1 Doubt (NO 999 Gold, NO Normalities)
    let ev_healthy = GameEvent::from_id(EventId::MindBloom).with_floor(45);
    assert!(ev_healthy.options[2].contains("Healthy"));
    let mut p = make_test_player(20, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev_healthy.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.current_hp, 80, "Floor > 40 must heal to full HP!");
    assert_eq!(gold, 100, "Floor > 40 must NOT give 999 Gold!");
    assert_eq!(
        deck.iter().filter(|c| c.id == CardId::Doubt).count(),
        1,
        "Floor > 40 must give Doubt curse"
    );
    assert_eq!(
        deck.iter().filter(|c| c.id == CardId::Normality).count(),
        0,
        "Floor > 40 must NOT give Normality"
    );
}

#[test]
fn test_semantic_fix_mysterious_sphere() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
    assert_eq!(ev.options.len(), 2);

    // Option 0: Fight 2 Orb Walkers -> -18 HP, +50 Gold, Rare Relic (Du-VuDoll).
    // MUST NOT insert arbitrary cards like Whirlwind+ / Inflame+ into deck!
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    let initial_deck_len = deck.len();
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.current_hp, 32, "50 - 18 = 32 HP");
    assert_eq!(gold, 150, "100 + 50 = 150 Gold");
    assert!(!p.relics.is_empty() && sts_rust_engine::full_run::RARE_RELICS.contains(&p.relics.last().unwrap().as_str()), "Must drop a Rare Relic");
    assert_eq!(
        deck.len(),
        initial_deck_len,
        "No artificial cards should be added to deck!"
    );

    // Option 1: Leave -> No-op
    let mut p2 = make_test_player(50, 80);
    let mut deck2 = make_starter_deck();
    let mut gold2 = 100;
    ev.resolve_choice(1, &mut p2, &mut deck2, &mut gold2, &mut rng);
    assert_eq!(p2.current_hp, 50);
    assert_eq!(gold2, 100);
}

#[test]
fn test_tomb_of_lord_red_mask() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::TombRedMask);
    assert_eq!(ev.options.len(), 3);

    // Case 1: Player has Red Mask -> Option 0 gives 222 Gold
    let mut p = make_test_player(50, 80);
    p.relics.push("RedMask".to_string());
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 322, "100 + 222 = 322 Gold");

    // Case 2: Player lacks Red Mask -> Option 0 does nothing (disabled button in game)
    let mut p2 = make_test_player(50, 80);
    let mut deck2 = make_starter_deck();
    let mut gold2 = 100;
    ev.resolve_choice(0, &mut p2, &mut deck2, &mut gold2, &mut rng);
    assert_eq!(gold2, 100, "Without Red Mask, Option 0 cannot grant gold");

    // Case 3: Option 1 -> Offer All Gold: player loses all gold, receives Red Mask
    let mut p3 = make_test_player(50, 80);
    let mut deck3 = make_starter_deck();
    let mut gold3 = 450;
    ev.resolve_choice(1, &mut p3, &mut deck3, &mut gold3, &mut rng);
    assert_eq!(gold3, 0, "Option 1 wipes out all player gold!");
    assert!(p3.has_relic("RedMask"), "Player receives Red Mask");
}

#[test]
fn test_fountain_of_cleansing() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::FountainOfCleansing);

    let mut p = make_test_player(50, 80);
    let mut deck = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Doubt, false),         // Removable
        Card::new(CardId::Shame, false),         // Removable
        Card::new(CardId::Writhe, false),        // Removable
        Card::new(CardId::AscendersBane, false), // Unremovable
        Card::new(CardId::Necronomicurse, false),// Unremovable
    ];
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);

    assert!(deck.iter().any(|c| c.id == CardId::Strike_R));
    assert!(deck.iter().any(|c| c.id == CardId::AscendersBane));
    assert!(deck.iter().any(|c| c.id == CardId::Necronomicurse));
    assert!(!deck.iter().any(|c| c.id == CardId::Doubt));
    assert!(!deck.iter().any(|c| c.id == CardId::Shame));
    assert!(!deck.iter().any(|c| c.id == CardId::Writhe));
}

#[test]
fn test_transmorgrifier() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::Transmorgrifier);

    let mut p = make_test_player(50, 80);
    let mut deck = vec![Card::new(CardId::Strike_R, false)];
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(deck.len(), 1);
    assert_ne!(deck[0].id, CardId::Strike_R, "Strike was transformed into another card");
}

#[test]
fn test_designer_in_spire() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::Designer);
    assert_eq!(ev.options.len(), 4);

    // Option 0: Adjustments (-40G, upgrade 1 card)
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 60);
    assert_eq!(deck.iter().filter(|c| c.upgraded).count(), 1);

    // Option 1: Clean Up (-60G, remove 1 card)
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 40);
    assert_eq!(deck.len(), 9);

    // Option 2: Full Service (-90G, remove 1 card and upgrade 1 card)
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 10);
    assert_eq!(deck.len(), 9);
    assert_eq!(deck.iter().filter(|c| c.upgraded).count(), 1);

    // Option 3: Punch (-3 HP)
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(3, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(p.current_hp, 47);
}

#[test]
fn test_nloth_and_beggar() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // N'loth: Option 0 trades relic for NlothsGift
    let ev_nloth = GameEvent::from_id(EventId::Nloth);
    let mut p = make_test_player(50, 80);
    p.relics.push("Vajra".to_string());
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev_nloth.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert!(!p.has_relic("Vajra"));
    assert!(p.has_relic("NlothsGift"));

    // Beggar: Option 0 spends 75G to remove a card
    let ev_beggar = GameEvent::from_id(EventId::Beggar);
    let mut p = make_test_player(50, 80);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev_beggar.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert_eq!(gold, 25);
    assert_eq!(deck.len(), 9);
}

#[test]
fn test_we_meet_again() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let ev = GameEvent::from_id(EventId::WeMeetAgain);

    // Option 0: Give Potion -> Gain Relic
    let mut p = make_test_player(50, 80);
    p.potions[0] = Some(PotionId::FirePotion);
    let mut deck = make_starter_deck();
    let mut gold = 100;
    ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
    assert!(p.potions[0].is_none(), "Potion was given");
    assert!(!p.relics.is_empty(), "Relic was awarded");

    // Option 1: Give 50G -> Gain Relic
    let mut p2 = make_test_player(50, 80);
    let mut deck2 = make_starter_deck();
    let mut gold2 = 100;
    ev.resolve_choice(1, &mut p2, &mut deck2, &mut gold2, &mut rng);
    assert_eq!(gold2, 50);
    assert!(!p2.relics.is_empty(), "Relic was awarded");
}

#[test]
fn test_all_48_events_exhaustive_execution_no_panic() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);

    for &event_id in &ALL_48_EVENTS {
        let ev = GameEvent::from_id(event_id);
        assert!(!ev.name.is_empty(), "Event name must not be empty: {:?}", event_id);
        assert!(!ev.options.is_empty(), "Options must not be empty: {:?}", event_id);

        // Test every valid choice
        for choice in 0..ev.options.len() {
            let mut player = make_test_player(50, 80);
            player.relics.push("GoldenIdol".to_string());
            player.relics.push("RedMask".to_string());
            player.relics.push("Vajra".to_string());
            player.potions[0] = Some(PotionId::BlockPotion);
            let mut deck = make_starter_deck();
            deck.push(Card::new(CardId::Inflame, false)); // Power
            deck.push(Card::new(CardId::Doubt, false));   // Curse
            let mut gold = 200;

            ev.resolve_choice(choice, &mut player, &mut deck, &mut gold, &mut rng);

            // Invariants: HP > 0 (or bounded), max_hp >= 1, gold >= 0
            assert!(player.current_hp >= 1, "Player died in event {:?}", event_id);
            assert!(player.max_hp >= 1, "Player max_hp < 1 in event {:?}", event_id);
            assert!(gold >= 0, "Player gold negative in event {:?}", event_id);
        }

        // Test out-of-bounds choice (e.g. 99) executes without panic
        let mut player = make_test_player(50, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev.resolve_choice(99, &mut player, &mut deck, &mut gold, &mut rng);
    }
}

#[test]
fn test_event_outcome_parity_harness_for_all_events() {
    let deck_names = vec![
        "Strike_R".to_string(),
        "Defend_R".to_string(),
        "Bash".to_string(),
    ];

    for &event_id in &ALL_48_EVENTS {
        let ev = GameEvent::from_id(event_id);
        for choice in 0..ev.options.len() {
            let res = event_outcome(&ev.name, choice, 50, 80, 100, &deck_names, 42);
            assert!(
                res.is_some(),
                "event_outcome returned None for event '{}', choice {}",
                ev.name,
                choice
            );
            let (hp, max_hp, gold, deck_out, _) = res.unwrap();
            assert!(hp >= 1);
            assert!(max_hp >= 1);
            assert!(gold >= 0);
            assert!(!deck_out.is_empty());
        }
    }
}

#[test]
fn test_hard_veto_prevents_suicide_across_lethal_events() {
    let starter_deck = make_starter_deck();

    // 1. Shining Light at 5 HP (deals 20% max HP = 16 damage) -> MUST NOT pick option 0
    let ev = GameEvent::from_id(EventId::ShiningLight);
    let p = make_test_player(5, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 10);
    assert_ne!(choice, 0, "Shining Light must veto Option 0 at 5 HP to prevent suicide");
    assert_eq!(choice, 1, "Shining Light must choose Leave (Option 1)");

    // 2. Cursed Tome at 10 HP (deals 16 damage) -> MUST NOT pick option 0
    let ev = GameEvent::from_id(EventId::CursedTome);
    let p = make_test_player(10, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 25);
    assert_ne!(choice, 0, "Cursed Tome must veto Option 0 at 10 HP to prevent suicide");
    assert_eq!(choice, 1, "Cursed Tome must choose Leave (Option 1)");

    // 3. Scrap Ooze at 3 HP (deals 3 damage) -> MUST NOT pick option 0
    let ev = GameEvent::from_id(EventId::ScrapOoze);
    let p = make_test_player(3, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 5);
    assert_ne!(choice, 0, "Scrap Ooze must veto Option 0 at 3 HP to prevent suicide");
    assert_eq!(choice, 1, "Scrap Ooze must choose Leave (Option 1)");

    // 4. World of Goop at 8 HP (deals 10 damage) -> MUST NOT pick option 0
    let ev = GameEvent::from_id(EventId::WorldOfGoop);
    let p = make_test_player(8, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 5);
    assert_ne!(choice, 0, "World of Goop must veto Option 0 at 8 HP to prevent suicide");
    assert_eq!(choice, 1, "World of Goop must choose Leave (Option 1)");

    // 5. Golden Idol at 10 HP (deals 25% max HP = 20 damage) -> MUST NOT pick option 0
    let ev = GameEvent::from_id(EventId::GoldenIdol);
    let p = make_test_player(10, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 8);
    assert_ne!(choice, 0, "Golden Idol must veto Option 0 at 10 HP to prevent suicide");
    assert_eq!(choice, 1, "Golden Idol must choose Leave (Option 1)");

    // 6. Colosseum at 12 HP (deals 36 damage) -> MUST NOT pick option 1 (Fight)
    let ev = GameEvent::from_id(EventId::Colosseum);
    let p = make_test_player(12, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 24);
    assert_ne!(choice, 1, "Colosseum must veto Option 1 (Fight) at 12 HP");
    assert_eq!(choice, 0, "Colosseum must choose Cowardice (Option 0)");

    // 7. The Mysterious Sphere at 15 HP (deals 18 damage) -> MUST NOT pick option 0
    let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
    let p = make_test_player(15, 80);
    let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 42);
    assert_ne!(choice, 0, "Mysterious Sphere must veto Option 0 at 15 HP");
    assert_eq!(choice, 1, "Mysterious Sphere must choose Leave (Option 1)");
}

#[test]
fn test_synergy_overrides_fire_correctly() {
    let starter_deck = make_starter_deck();

    // 1. Big Fish: full HP -> Donut (Option 1); wounded HP -> Banana (Option 0)
    let ev_fish = GameEvent::from_id(EventId::BigFish);
    let p_full = make_test_player(80, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_fish, &p_full, &starter_deck, 100, 10),
        1,
        "Full HP Big Fish must select Donut"
    );
    let p_low = make_test_player(30, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_fish, &p_low, &starter_deck, 100, 10),
        0,
        "Wounded Big Fish must select Banana"
    );

    // 2. Moai Head: with Golden Idol -> Option 1 (+333G); wounded without Idol -> Option 0 (Heal); healthy without Idol -> Option 2 (Leave)
    let ev_moai = GameEvent::from_id(EventId::MoaiHead);
    let mut p_idol = make_test_player(70, 80);
    p_idol.relics.push("GoldenIdol".to_string());
    assert_eq!(
        eval_safe_event_choice(&ev_moai, &p_idol, &starter_deck, 100, 42),
        1,
        "Moai Head holding Golden Idol must offer idol for 333 gold"
    );
    let p_wounded = make_test_player(20, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_moai, &p_wounded, &starter_deck, 100, 42),
        0,
        "Moai Head badly wounded must Jump Inside (full heal)"
    );
    let p_healthy = make_test_player(75, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_moai, &p_healthy, &starter_deck, 100, 42),
        2,
        "Moai Head healthy without idol must leave"
    );

    // 3. Tomb of Lord Red Mask: holding Red Mask -> Option 0 (+222G)
    let ev_mask = GameEvent::from_id(EventId::TombRedMask);
    let mut p_mask = make_test_player(50, 80);
    p_mask.relics.push("RedMask".to_string());
    assert_eq!(
        eval_safe_event_choice(&ev_mask, &p_mask, &starter_deck, 100, 40),
        0,
        "Tomb Red Mask holding Red Mask must don mask for +222 gold"
    );

    // 4. Fountain of Cleansing: with curses -> Option 0; without curses -> Option 1
    let ev_fountain = GameEvent::from_id(EventId::FountainOfCleansing);
    let mut cursed_deck = make_starter_deck();
    cursed_deck.push(Card::new(CardId::Doubt, false));
    let p_clean = make_test_player(50, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_fountain, &p_clean, &cursed_deck, 100, 15),
        0,
        "Fountain must drink when deck has removable curse"
    );
    assert_eq!(
        eval_safe_event_choice(&ev_fountain, &p_clean, &starter_deck, 100, 15),
        1,
        "Fountain must leave when deck has zero curses"
    );

    // 5. Beggar: gold >= 75 and basic cards -> Option 0 (purge); low gold -> Option 1
    let ev_beggar = GameEvent::from_id(EventId::Beggar);
    assert_eq!(
        eval_safe_event_choice(&ev_beggar, &p_clean, &starter_deck, 100, 28),
        0,
        "Beggar must purge with 100 gold"
    );
    assert_eq!(
        eval_safe_event_choice(&ev_beggar, &p_clean, &starter_deck, 20, 28),
        1,
        "Beggar must leave with 20 gold"
    );

    // 6. Forgotten Altar: holding Golden Idol -> Option 0 (Bloody Idol)
    let ev_altar = GameEvent::from_id(EventId::ForgottenAltar);
    assert_eq!(
        eval_safe_event_choice(&ev_altar, &p_idol, &starter_deck, 100, 26),
        0,
        "Forgotten Altar holding Golden Idol must transform to Bloody Idol"
    );

    // 7. Mind Bloom: floor 38 without Omamori -> War (0) or Awake (1) depending on HP
    let ev_bloom = GameEvent::from_id(EventId::MindBloom);
    let p_bloom_healthy = make_test_player(75, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_bloom, &p_bloom_healthy, &starter_deck, 100, 38),
        1,
        "Mind Bloom healthy at floor 38 must choose Awake (upgrade all)"
    );
    let p_bloom_mid = make_test_player(50, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_bloom, &p_bloom_mid, &starter_deck, 100, 38),
        0,
        "Mind Bloom mid HP at floor 38 must choose War (boss fight + Pear)"
    );

    // 8. We Meet Again: with potion -> Option 0; 0 potions & >=50 gold -> Option 1
    let ev_meet = GameEvent::from_id(EventId::WeMeetAgain);
    let mut p_pot = make_test_player(50, 80);
    p_pot.potions[0] = Some(PotionId::StrengthPotion);
    assert_eq!(
        eval_safe_event_choice(&ev_meet, &p_pot, &starter_deck, 100, 12),
        0,
        "We Meet Again with potion gives potion for Pen Nib"
    );
    let p_no_pot = make_test_player(50, 80);
    assert_eq!(
        eval_safe_event_choice(&ev_meet, &p_no_pot, &starter_deck, 100, 12),
        1,
        "We Meet Again without potion gives 50G for Happy Flower"
    );
}

#[test]
fn test_all_48_events_safe_choice_no_panic() {
    let starter_deck = make_starter_deck();
    let hp_levels = [1, 5, 15, 30, 50, 80];

    for &event_id in &ALL_48_EVENTS {
        let ev = GameEvent::from_id(event_id);
        for &hp in &hp_levels {
            let mut p = make_test_player(hp, 80);
            p.relics.push("GoldenIdol".to_string());
            p.relics.push("RedMask".to_string());
            p.potions[0] = Some(PotionId::BlockPotion);

            let choice = eval_safe_event_choice(&ev, &p, &starter_deck, 100, 20);
            assert!(
                choice < ev.options.len(),
                "Event {:?} returned out-of-bounds choice {} for options len {}",
                event_id,
                choice,
                ev.options.len()
            );

            // At 1 HP, chosen option must not be a known lethal option
            if hp == 1 && ev.options.len() > 1 {
                match event_id {
                    EventId::ShiningLight | EventId::CursedTome | EventId::ScrapOoze | EventId::WorldOfGoop | EventId::GoldenIdol => {
                        assert_ne!(choice, 0, "At 1 HP, event {:?} selected lethal option 0", event_id);
                    }
                    _ => {}
                }
            }
        }
    }
}
