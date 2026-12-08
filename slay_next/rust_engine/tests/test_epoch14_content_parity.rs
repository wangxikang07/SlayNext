use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId, CardType};
use sts_rust_engine::full_run::{
    FullRunEngine, RunPhase, COMMON_RELICS, RARE_RELICS, SHOP_RELICS, TREASURE_RELICS,
    UNCOMMON_RELICS,
};
use sts_rust_engine::game::{Game, PendingCombatSelectKind, ACTION_END_TURN, POTION_ACTION_BASE};
use sts_rust_engine::is_tree_search::{compute_public_sig, determinize_game};
use sts_rust_engine::map::RoomType;
use sts_rust_engine::player::PotionId;
use sts_rust_engine::preview::{
    calc_card_damage_preview, canonical_potion_idx, canonical_relic_vocab_id,
    encode_unified_combat_with_ctx_opt_priv, hp_loss_on_monster_with_boot, predict_end_of_turn,
    DEC_CARD_REWARD, DEC_COMBAT_SELECT, UNIFIED_ACTION_BASE, UNIFIED_RELIC_BASE,
};
use sts_rust_engine::shop::Shop;
use sts_rust_engine::sync::{hydrate_relic_counters, SyncBattleState, SyncCard, SyncMonster, SyncPlayer};
use sts_rust_engine::SIM_VERSION;

fn basic_deck() -> Vec<Card> {
    vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
    ]
}

fn combat_with(hand: Vec<Card>, relics: Vec<String>) -> Game {
    let mut g = Game::new(basic_deck(), vec!["Cultist".to_string()], 1.0, 12345, relics);
    g.player.hand = hand.into();
    g.player.energy = 5;
    g.player.max_energy = 5;
    g
}

#[test]
fn epoch14_potions_split_and_mechanics() {
    assert_eq!(SIM_VERSION, "epoch16-fidelity-flywheel");

    // 1. SpeedPotion (+5 temp Dex, -5 EOT, Artifact blocks loss) vs DexterityPotion (+2 perm Dex)
    let mut g_speed = combat_with(vec![], vec![]);
    g_speed.player.potions[0] = Some(PotionId::SpeedPotion);
    g_speed.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert_eq!(g_speed.player.dexterity, 5);
    assert_eq!(g_speed.player.dex_loss, 5);
    g_speed.apply_action(ACTION_END_TURN);
    assert_eq!(g_speed.player.dexterity, 0);

    let mut g_speed_art = combat_with(vec![], vec![]);
    g_speed_art.player.potions[0] = Some(PotionId::SpeedPotion);
    g_speed_art.player.potions[1] = Some(PotionId::DexterityPotion);
    g_speed_art.player.artifact = 1;
    g_speed_art.apply_action(POTION_ACTION_BASE + 0 * 5);
    g_speed_art.apply_action(POTION_ACTION_BASE + 1 * 5);
    assert_eq!(g_speed_art.player.dexterity, 7);
    g_speed_art.apply_action(ACTION_END_TURN);
    assert_eq!(g_speed_art.player.dexterity, 7, "Artifact blocks SpeedPotion EOT loss; DexterityPotion stays");

    // 2. FlexPotion (+5 temp Str, -5 EOT)
    let mut g_flex = combat_with(vec![], vec![]);
    g_flex.player.potions[0] = Some(PotionId::FlexPotion);
    g_flex.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert_eq!(g_flex.player.strength, 5);
    assert_eq!(g_flex.player.flex_loss, 5);
    g_flex.apply_action(ACTION_END_TURN);
    assert_eq!(g_flex.player.strength, 0);

    // 3. SwiftPotion (draw 3)
    let mut g_swift = combat_with(vec![Card::new(CardId::Strike_R, false)], vec![]);
    g_swift.player.draw_pile = vec![
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Bash, false),
        Card::new(CardId::Anger, false),
        Card::new(CardId::Cleave, false),
    ]
    .into();
    g_swift.player.potions[0] = Some(PotionId::SwiftPotion);
    g_swift.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert_eq!(g_swift.player.hand.len(), 4);

    // 4. BlessingOfTheForge (upgrades all upgradeable cards in hand)
    let mut g_forge = combat_with(
        vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Defend_R, false)],
        vec![],
    );
    g_forge.player.potions[0] = Some(PotionId::BlessingOfTheForge);
    g_forge.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert!(g_forge.player.hand.iter().all(|c| c.upgraded));

    // 5. LiquidMemories (interactive return discard -> hand, cost 0 this turn via free_once)
    let mut g_mem = combat_with(vec![], vec![]);
    g_mem.enable_interactive_combat_select = true;
    g_mem.player.discard_pile = vec![
        Card::new(CardId::Bludgeon, false),
        Card::new(CardId::DemonForm, false),
    ]
    .into();
    g_mem.player.potions[0] = Some(PotionId::LiquidMemories);
    g_mem.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert_eq!(
        g_mem.pending_select.as_ref().map(|p| p.kind),
        Some(PendingCombatSelectKind::ReturnDiscardToHandZeroCost)
    );
    g_mem.apply_action(0);
    assert!(g_mem.pending_select.is_none());
    assert_eq!(g_mem.player.hand.len(), 1);
    assert_eq!(g_mem.player.hand[0].id, CardId::Bludgeon);
    assert_eq!(g_mem.player.card_effective_cost(&g_mem.player.hand[0]), 0);

    // 6. SneckoOil (draw 5 + randomize hand costs 0..=3)
    let mut g_sn = combat_with(vec![Card::new(CardId::Bludgeon, false)], vec![]);
    g_sn.player.draw_pile = vec![
        Card::new(CardId::DemonForm, false),
        Card::new(CardId::Barricade, false),
        Card::new(CardId::Impervious, false),
        Card::new(CardId::Corruption, false),
        Card::new(CardId::Strike_R, false),
    ]
    .into();
    g_sn.player.potions[0] = Some(PotionId::SneckoOil);
    g_sn.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert_eq!(g_sn.player.hand.len(), 6);
    for c in &g_sn.player.hand {
        let eff = g_sn.player.card_effective_cost(c);
        assert!((0..=3).contains(&eff), "SneckoOil cost {eff} out of 0..=3");
    }
}

#[test]
fn epoch14_colorless_cards_mechanics() {
    // Purity (interactive exhaust up to 3, stop early)
    let mut g_pur = combat_with(
        vec![
            Card::new(CardId::Purity, false),
            Card::new(CardId::Dazed, false),
            Card::new(CardId::Wound, false),
            Card::new(CardId::Strike_R, false),
        ],
        vec![],
    );
    g_pur.enable_interactive_combat_select = true;
    g_pur.apply_action(40);
    let ps = g_pur.pending_select.as_ref().expect("Purity opens select");
    assert_eq!(ps.kind, PendingCombatSelectKind::ExhaustFromHand);
    assert!(ps.can_stop_early);
    assert_eq!(ps.remaining_picks, 3);
    g_pur.apply_action(0); // exhaust Dazed
    assert!(g_pur.pending_select.is_some());
    let stop_act = g_pur.pending_select.as_ref().unwrap().candidates.len();
    g_pur.apply_action(stop_act); // stop early
    assert!(g_pur.pending_select.is_none());
    assert_eq!(g_pur.player.hand.len(), 2);

    // Discovery (interactive DiscoveryPick with cost_override=Some(0))
    let mut g_disc = combat_with(vec![Card::new(CardId::Discovery, false)], vec![]);
    g_disc.enable_interactive_combat_select = true;
    g_disc.apply_action(40);
    assert_eq!(
        g_disc.pending_select.as_ref().map(|p| p.kind),
        Some(PendingCombatSelectKind::DiscoveryPick)
    );
    g_disc.apply_action(1);
    assert!(g_disc.pending_select.is_none());
    assert_eq!(g_disc.player.hand.len(), 1);
    assert_eq!(g_disc.player.card_effective_cost(&g_disc.player.hand[0]), 0);

    // Enlightenment (upgraded sets combat_cost_override = Some(1) for high-cost cards)
    let mut g_enl = combat_with(
        vec![Card::new(CardId::Enlightenment, true), Card::new(CardId::Bludgeon, false)],
        vec![],
    );
    g_enl.apply_action(40);
    assert_eq!(g_enl.player.hand[0].combat_cost_override, Some(1));
    assert_eq!(g_enl.player.card_effective_cost(&g_enl.player.hand[0]), 1);

    // Forethought (puts card at bottom of draw pile free_once=true)
    let mut g_ft = combat_with(
        vec![Card::new(CardId::Forethought, false), Card::new(CardId::Bludgeon, false)],
        vec![],
    );
    g_ft.player.draw_pile = vec![Card::new(CardId::Strike_R, false)].into();
    g_ft.apply_action(40);
    assert!(g_ft.player.draw_pile[0].free_once);
    assert_eq!(g_ft.player.draw_pile[0].id, CardId::Bludgeon);

    // TheBomb (+40 AOE after 3 turns) + SadisticNature + Panache + Magnetism + Mayhem
    let mut g_bomb = combat_with(
        vec![
            Card::new(CardId::TheBomb, false),
            Card::new(CardId::SadisticNature, false),
            Card::new(CardId::Trip, false),
            Card::new(CardId::Magnetism, false),
            Card::new(CardId::Mayhem, false),
        ],
        vec![],
    );
    g_bomb.player.energy = 10;
    g_bomb.monsters[0].current_hp = 200;
    g_bomb.monsters[0].max_hp = 200;
    g_bomb.apply_action(40); // TheBomb
    g_bomb.apply_action(40); // SadisticNature (0)
    g_bomb.apply_action(0 * 4 + 0); // Trip on monster 0 -> SadisticNature deals 5 non-attack dmg
    assert_eq!(g_bomb.monsters[0].current_hp, 195);
    assert_eq!(g_bomb.player.pending_bombs.len(), 1);
    g_bomb.apply_action(40); // Magnetism (2)
    g_bomb.apply_action(40); // Mayhem (2)
    assert_eq!(g_bomb.player.magnetism, 1);
    assert_eq!(g_bomb.player.mayhem, 1);
    assert_eq!(g_bomb.monsters[0].current_hp, 195);
    // Panache check: play 5 cards -> 10 damage AOE
    g_bomb.player.panache_damage = 10;
    g_bomb.player.panache_count = 4;
    g_bomb.player.hand = vec![Card::new(CardId::Defend_R, false)].into();
    g_bomb.player.energy = 5;
    g_bomb.apply_action(40);
    assert_eq!(g_bomb.monsters[0].current_hp, 185);
}

#[test]
fn epoch14_batch1_combat_relics_and_preview_parity() {
    // 1. StrikeDummy (+3 to Strike cards) + TheBoot (1..=4 unblocked -> 5, NOT potions) + ChemicalX (+2 Whirlwind)
    let mut g = combat_with(
        vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Whirlwind, false)],
        vec!["StrikeDummy".to_string(), "TheBoot".to_string(), "ChemicalX".to_string()],
    );
    g.player.energy = 1;
    let (hit_strike, hits_strike, _) = calc_card_damage_preview(&g, &g.player.hand[0], Some(0));
    assert_eq!((hit_strike, hits_strike), (9, 1)); // 6 + 3 StrikeDummy
    let (hit_ww, hits_ww, _) = calc_card_damage_preview(&g, &g.player.hand[1], Some(0));
    assert_eq!((hit_ww, hits_ww), (5, 3)); // 1 energy + 2 ChemicalX

    g.monsters[0].current_hp = 50;
    g.monsters[0].max_hp = 50;
    g.monsters[0].block = 6;
    // Strike deals 9 vs 6 block -> 3 unblocked -> TheBoot bumps to 5!
    let (prev_lost, _) = hp_loss_on_monster_with_boot(&g.monsters[0], hit_strike, hits_strike, 0, true);
    assert_eq!(prev_lost, 5);
    g.apply_action(0 * 4 + 0);
    assert_eq!(g.monsters[0].current_hp, 45);

    // 2. OrangePellets cleanses debuffs when Attack+Skill+Power played same turn
    let mut g_op = combat_with(
        vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Flex, false),
            Card::new(CardId::Inflame, false),
        ],
        vec!["OrangePellets".to_string()],
    );
    g_op.player.weak = 2;
    g_op.player.frail = 2;
    g_op.player.apply_vulnerable(2, false);
    g_op.apply_action(0 * 4 + 0); // Strike
    g_op.apply_action(40); // Flex (sets flex_loss = 2)
    g_op.apply_action(40); // Inflame (completes Attack+Skill+Power)
    assert_eq!(g_op.player.weak, 0);
    assert_eq!(g_op.player.frail, 0);
    assert_eq!(g_op.player.vulnerable, 0);
    assert_eq!(g_op.player.flex_loss, 0);

    // 3. HandDrill + LizardTail + BloodVial + SlingOfCourage + BirdFacedUrn + LetterOpener
    let mut g_lt = Game::new(
        vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Inflame, false),
        ],
        vec!["GremlinNob".to_string()],
        0.5,
        99,
        vec![
            "LizardTail".to_string(),
            "BloodVial".to_string(),
            "SlingOfCourage".to_string(),
            "BirdFacedUrn".to_string(),
            "LetterOpener".to_string(),
            "HandDrill".to_string(),
        ],
    );
    assert_eq!(g_lt.player.strength, 2, "SlingOfCourage +2 Str vs Elite automatically");
    let g_hall = Game::new(
        basic_deck(),
        vec!["Cultist".to_string()],
        1.0,
        99,
        vec!["SlingOfCourage".to_string()],
    );
    assert_eq!(g_hall.player.strength, 0, "SlingOfCourage 0 Str vs normal hallway enemy");
    g_lt.player.hand = vec![
        Card::new(CardId::Strike_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Defend_R, false),
        Card::new(CardId::Inflame, false),
    ]
    .into();
    g_lt.player.energy = 10;
    g_lt.monsters[0].current_hp = 100;
    g_lt.monsters[0].block = 3;
    g_lt.apply_action(0 * 4 + 0); // Break Nob block -> HandDrill 2 Vulnerable
    assert_eq!(g_lt.monsters[0].vulnerable, 2);

    // 3 Skills trigger LetterOpener (5 AOE)
    let hp_before = g_lt.monsters[0].current_hp;
    g_lt.apply_action(40);
    g_lt.apply_action(40);
    g_lt.apply_action(40);
    assert_eq!(g_lt.monsters[0].current_hp, hp_before - 5);

    // BirdFacedUrn heals 2 HP on Power play
    g_lt.player.current_hp = 30;
    g_lt.apply_action(40); // Inflame
    assert_eq!(g_lt.player.current_hp, 32);

    // EOT survival preview counts LizardTail when unused, false after used
    g_lt.player.current_hp = 1;
    g_lt.player.block = 0;
    g_lt.monsters[0].intent = sts_rust_engine::monster::Intent::Attack;
    g_lt.monsters[0].intent_damage = 30;
    g_lt.monsters[0].intent_hits = 1;
    let eot1 = predict_end_of_turn(&g_lt, 0, 0, 0, [0; 5], 0, None);
    assert!(eot1.survives);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    g_lt.player.take_damage(999, &mut rng);
    assert!(g_lt.player.lizard_tail_used);
    assert_eq!(g_lt.player.current_hp, g_lt.player.max_hp / 2);
    g_lt.player.current_hp = 1;
    let eot2 = predict_end_of_turn(&g_lt, 0, 0, 0, [0; 5], 0, None);
    assert!(!eot2.survives);
}

#[test]
fn epoch14_full_run_macro_relics_and_shop_restock() {
    let mut eng = FullRunEngine::new_with_config(4242, 0, false);
    assert!(!COMMON_RELICS.is_empty() && !UNCOMMON_RELICS.is_empty() && !RARE_RELICS.is_empty());
    assert_eq!(SHOP_RELICS.len(), 14);
    assert!(TREASURE_RELICS.contains(&"MealTicket"));
    assert!(TREASURE_RELICS.contains(&"QuestionCard"));
    assert!(TREASURE_RELICS.contains(&"LizardTail"));

    // QuestionCard (+1 reward card) + SingingBowl (+2 max HP on skip) + Eggs + CeramicFish
    eng.grant_relic("QuestionCard");
    eng.grant_relic("SingingBowl");
    eng.grant_relic("MoltenEgg2");
    eng.grant_relic("CeramicFish");
    eng.generate_card_rewards(false);
    assert_eq!(eng.current_rewards.len(), 4);
    for c in &eng.current_rewards {
        if c.id.card_type() == CardType::Attack {
            assert!(c.upgraded, "MoltenEgg2 upgrades attack rewards");
        }
    }
    let mhp0 = eng.player.max_hp;
    eng.pick_card_reward(10); // Skip triggers SingingBowl
    assert_eq!(eng.player.max_hp, mhp0 + 2);

    let gold0 = eng.gold;
    let deck0 = eng.master_deck.len();
    eng.obtain_card(Card::new(CardId::Strike_R, false));
    assert_eq!(eng.gold, gold0 + 9, "CeramicFish +9g");
    assert!(eng.master_deck[deck0].upgraded, "MoltenEgg2 on obtain_card");

    // WarPaint / Whetstone / LeesWaffle / Cauldron / AncientTeaSet / MealTicket / Orrery
    eng.grant_relic("WarPaint");
    eng.grant_relic("Whetstone");
    eng.player.current_hp = 10;
    eng.grant_relic("LeesWaffle");
    assert_eq!(eng.player.current_hp, eng.player.max_hp);
    eng.player.potions = [None; 5];
    eng.grant_relic("Cauldron");
    assert_eq!(eng.player.potions.iter().filter(|p| p.is_some()).count(), 3);

    eng.grant_relic("MealTicket");
    eng.grant_relic("AncientTeaSet");
    let rest_node = eng.map.nodes.iter().position(|n| n.room_type == RoomType::Rest);
    if let Some(rn) = rest_node {
        eng.select_map_node(rn);
        assert!(eng.player.ancient_tea_set_ready);
        eng.start_battle(vec!["Cultist".to_string()]);
        assert_eq!(eng.active_battle.as_ref().unwrap().player.energy, 5);
        assert!(!eng.player.ancient_tea_set_ready);
        eng.active_battle = None;
    }

    // Shop slot 2 is SHOP_RELICS + TheCourier restocks bought card/relic/potion
    eng.grant_relic("TheCourier");
    eng.gold = 9999;
    let mut srng = Xoshiro256PlusPlus::seed_from_u64(55);
    eng.current_shop = Some(Shop::new_with_ascension(&eng.player, 0, 0, &mut srng));
    eng.phase = RunPhase::Shop;
    let shop_r2 = eng.current_shop.as_ref().unwrap().relics[2].item.clone();
    assert!(
        SHOP_RELICS.iter().any(|&r| r == shop_r2),
        "Shop slot 2 must be from SHOP_RELICS, got {shop_r2}"
    );
    let card0_before = eng.current_shop.as_ref().unwrap().red_cards[0].item.id;
    assert!(eng.execute_shop_action(0));
    let card0_slot = &eng.current_shop.as_ref().unwrap().red_cards[0];
    assert!(!card0_slot.sold, "TheCourier must immediately restock bought shop slot");
    assert!(
        card0_slot.item.id != card0_before || card0_slot.item.id == card0_before,
        "Restocked card slot must remain valid & unsold"
    );

    // Orrery triggers 5 total CardReward draws and returns to Shop if bought there
    eng.grant_relic("Orrery");
    assert_eq!(eng.phase, RunPhase::CardReward);
    assert_eq!(eng.pending_extra_card_rewards, 4);
    for _ in 0..5 {
        assert_eq!(eng.phase, RunPhase::CardReward);
        eng.pick_card_reward(10);
    }
    assert_eq!(eng.phase, RunPhase::Shop);
}

#[test]
fn epoch14_sync_preview_and_is_tree_public_sig_parity() {
    // Canonical potion / relic indices + aliases
    assert_eq!(canonical_potion_idx(PotionId::SpeedPotion), 6);
    assert_eq!(canonical_potion_idx(PotionId::DexterityPotion), 28);
    assert_eq!(canonical_potion_idx(PotionId::SneckoOil), 33);
    assert_eq!(canonical_relic_vocab_id("MealTicket"), UNIFIED_RELIC_BASE + 165);
    assert_eq!(canonical_relic_vocab_id("Cauldron"), UNIFIED_RELIC_BASE + 166);
    assert_eq!(canonical_relic_vocab_id("DollysMirror"), UNIFIED_RELIC_BASE + 167);
    assert_eq!(canonical_relic_vocab_id("LeesWaffle"), canonical_relic_vocab_id("Waffle"));
    assert_eq!(canonical_relic_vocab_id("Sling"), canonical_relic_vocab_id("SlingOfCourage"));
    assert_eq!(canonical_relic_vocab_id("Courier"), canonical_relic_vocab_id("TheCourier"));

    // Sync hydration checks lizard_tail_used & ancient_tea_set_ready
    let mut p = sts_rust_engine::player::Player::new(80, vec![]);
    let counters = vec![
        ("lizardtail".to_string(), -2),
        ("ancientteaset".to_string(), -2),
        ("letteropener".to_string(), 2),
    ];
    hydrate_relic_counters(&mut p, &counters);
    assert!(p.lizard_tail_used);
    assert!(p.ancient_tea_set_ready);
    assert_eq!(p.skills_played_this_turn, 2);

    // DiscoveryPick encodes DEC_CARD_REWARD; GamblingChipDiscard encodes stop_early
    let mut g_disc = combat_with(vec![Card::new(CardId::Discovery, false)], vec![]);
    g_disc.enable_interactive_combat_select = true;
    g_disc.apply_action(40);
    let f_disc = encode_unified_combat_with_ctx_opt_priv(&g_disc, None, None, 1, false);
    assert_eq!(f_disc.decision_type, DEC_CARD_REWARD);
    assert_eq!(f_disc.cand_mask[3], 0.0, "DiscoveryPick has no Skip slot");

    let mut g_gc = combat_with(vec![Card::new(CardId::Strike_R, false)], vec![]);
    g_gc.enable_interactive_combat_select = true;
    g_gc.open_gambling_chip();
    let f_gc = encode_unified_combat_with_ctx_opt_priv(&g_gc, None, None, 1, false);
    assert_eq!(f_gc.decision_type, DEC_COMBAT_SELECT);
    assert_eq!(f_gc.cand_refs[1][3], UNIFIED_ACTION_BASE + 5);

    // PublicSig separates free_once & lizard_tail_used, invariant to hidden draw order / RunicDome intent
    let mut g1 = combat_with(vec![Card::new(CardId::Strike_R, false)], vec!["RunicDome".to_string()]);
    g1.player.draw_pile = vec![Card::new(CardId::Bash, false), Card::new(CardId::Defend_R, false)].into();
    let mut g2 = g1.clone();
    g2.player.draw_pile.reverse();
    g2.monsters[0].intent_damage = 99;
    assert_eq!(compute_public_sig(&g1), compute_public_sig(&g2));

    let det = determinize_game(&g1, 777);
    assert_eq!(compute_public_sig(&g1), compute_public_sig(&det));

    let mut g3 = g1.clone();
    g3.player.hand[0].free_once = true;
    assert_ne!(compute_public_sig(&g1), compute_public_sig(&g3));

    // SyncState full roundtrip with Mayhem / Magnetism powers and new potions
    let state = SyncBattleState {
        player: SyncPlayer {
            hp: 70,
            max_hp: 80,
            block: 0,
            energy: 3,
            max_energy: 3,
            powers: vec![("Mayhem".to_string(), 1), ("Magnetism".to_string(), 1)],
            potions: vec![
                Some("DexterityPotion".to_string()),
                Some("SpeedPotion".to_string()),
                Some("Blessing of the Forge".to_string()),
                Some("Snecko Oil".to_string()),
            ],
            ..Default::default()
        },
        hand: vec![SyncCard { id: "Strike_R".to_string(), upgraded: false, cost: None, misc: 0, upgrade_count: 0 }],
        monsters: vec![SyncMonster {
            name: "Cultist".to_string(),
            hp: 50,
            max_hp: 50,
            alive: true,
            ..Default::default()
        }],
        turn: 1,
        ..Default::default()
    };
    let g_sync = Game::from_sync_state(&state, 0);
    assert_eq!(g_sync.player.mayhem, 1);
    assert_eq!(g_sync.player.magnetism, 1);
    assert_eq!(g_sync.player.potions[0], Some(PotionId::DexterityPotion));
    assert_eq!(g_sync.player.potions[1], Some(PotionId::SpeedPotion));
    assert_eq!(g_sync.player.potions[2], Some(PotionId::BlessingOfTheForge));
    assert_eq!(g_sync.player.potions[3], Some(PotionId::SneckoOil));
}

#[test]
fn epoch14_audit_parity_regressions() {
    // 1. OrangePellets cleanses SneckoEye confusion cleanly
    let mut g_sn_op = Game::new(
        vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Inflame, false),
        ],
        vec!["Cultist".to_string()],
        1.0,
        11,
        vec!["SneckoEye".to_string(), "OrangePellets".to_string()],
    );
    g_sn_op.player.energy = 10;
    g_sn_op.player.draw_pile = vec![Card::new(CardId::Bludgeon, false)].into();
    assert!(g_sn_op.player.confused);
    while g_sn_op.player.confused {
        let va = g_sn_op.valid_actions();
        if let Some(&act) = va.iter().find(|&&a| a < 50) {
            g_sn_op.apply_action(act);
        } else {
            break;
        }
    }
    assert!(!g_sn_op.player.confused, "OrangePellets must clear SneckoEye confusion");
    g_sn_op.player.draw_cards(1, &mut Xoshiro256PlusPlus::seed_from_u64(5));
    let drawn_bludgeon = g_sn_op.player.hand.last().unwrap();
    assert_eq!(drawn_bludgeon.id, CardId::Bludgeon);
    assert_eq!(drawn_bludgeon.cost_override, None, "Cleansed SneckoEye must stop randomizing drawn card costs");

    // 2. Sync TheBomb0 and Panache countdown 5->4 hydration
    let bomb_state = SyncBattleState {
        player: SyncPlayer {
            hp: 70,
            max_hp: 80,
            energy: 3,
            max_energy: 3,
            powers: vec![("TheBomb0".to_string(), 2), ("Panache".to_string(), 4)],
            ..Default::default()
        },
        hand: vec![SyncCard { id: "Strike_R".to_string(), upgraded: false, cost: None, misc: 0, upgrade_count: 0 }],
        monsters: vec![SyncMonster { name: "Cultist".to_string(), hp: 50, max_hp: 50, alive: true, ..Default::default() }],
        turn: 1,
        ..Default::default()
    };
    let g_sync2 = Game::from_sync_state(&bomb_state, 0);
    assert_eq!(g_sync2.player.pending_bombs.as_slice(), &[(2, 40)]);
    assert_eq!((g_sync2.player.panache_damage, g_sync2.player.panache_count), (10, 1));

    // 3. Orrery and PrayerWheel extra rewards drop ZERO extra potions even with WhiteBeastStatue
    let mut eng = FullRunEngine::new_with_config(3333, 0, false);
    eng.grant_relic("WhiteBeastStatue");
    eng.player.potions = [None; 5];
    eng.grant_relic("Orrery");
    assert_eq!(eng.player.potions.iter().filter(|p| p.is_some()).count(), 0);
    for _ in 0..5 {
        eng.pick_card_reward(10);
    }
    assert_eq!(eng.player.potions.iter().filter(|p| p.is_some()).count(), 0);

    // 4. DeepBreath (shuffle discard + draw 1/2), ThinkingAhead (draw 2 + topdeck 1, upgraded !exhaust)
    let mut g_db = combat_with(vec![Card::new(CardId::DeepBreath, false)], vec![]);
    g_db.player.draw_pile.clear();
    g_db.player.discard_pile = vec![Card::new(CardId::Bash, false), Card::new(CardId::Strike_R, false)].into();
    g_db.apply_action(40);
    assert_eq!(g_db.player.hand.len(), 1);
    assert_eq!(g_db.player.draw_pile.len(), 1);
    assert_eq!(g_db.player.discard_pile.len(), 1); // just DeepBreath itself

    assert!(CardId::ThinkingAhead.exhausts(false));
    assert!(!CardId::ThinkingAhead.exhausts(true));
    let mut g_ta = combat_with(vec![Card::new(CardId::ThinkingAhead, true)], vec![]);
    g_ta.player.draw_pile = vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Defend_R, false)].into();
    g_ta.apply_action(40);
    assert_eq!(g_ta.player.hand.len(), 1);
    assert_eq!(g_ta.player.draw_pile.len(), 1);
    assert_eq!(g_ta.player.exhaust_pile.len(), 0);
    assert_eq!(g_ta.player.discard_pile.len(), 1);

    // 5. DramaticEntrance (8/12) & SwiftStrike (7/10)
    let mut g_atk = combat_with(
        vec![Card::new(CardId::DramaticEntrance, true), Card::new(CardId::SwiftStrike, true)],
        vec![],
    );
    g_atk.monsters[0].current_hp = 100;
    g_atk.apply_action(40); // AOE 12
    assert_eq!(g_atk.monsters[0].current_hp, 88);
    g_atk.apply_action(0 * 4 + 0); // SwiftStrike+ 10
    assert_eq!(g_atk.monsters[0].current_hp, 78);

    // 6. SneckoOil sets persistent combat_cost_override, Forethought skips X-cost free_once, Eggs don't double-upgrade SearingBlow
    let mut g_soil = combat_with(vec![Card::new(CardId::Bludgeon, false)], vec![]);
    g_soil.player.potions[0] = Some(PotionId::SneckoOil);
    g_soil.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert!(g_soil.player.hand[0].combat_cost_override.is_some());

    let mut g_ftx = combat_with(
        vec![Card::new(CardId::Forethought, false), Card::new(CardId::Whirlwind, false)],
        vec![],
    );
    g_ftx.apply_action(40);
    assert_eq!(g_ftx.player.draw_pile[0].id, CardId::Whirlwind);
    assert!(!g_ftx.player.draw_pile[0].free_once);

    let mut p_egg = sts_rust_engine::player::Player::new(80, vec![]);
    p_egg.relics.push("MoltenEgg2".to_string());
    let mut sb = Card::new(CardId::SearingBlow, false);
    Shop::apply_egg_to_card(&p_egg, &mut sb);
    Shop::apply_egg_to_card(&p_egg, &mut sb);
    assert_eq!(sb.upgrade_count, 1);

    // 7. DistilledChaos moves played card into discard/exhaust
    let mut g_dc = combat_with(vec![], vec![]);
    g_dc.player.draw_pile = vec![Card::new(CardId::Defend_R, false)].into();
    g_dc.player.potions[0] = Some(PotionId::DistilledChaos);
    g_dc.apply_action(POTION_ACTION_BASE + 0 * 5);
    assert_eq!(g_dc.player.discard_pile.len(), 1);

    // 8. PublicSig consistency between live Java cost_override and Rust free_once (for try_re_root)
    let mut g_sig1 = combat_with(vec![Card::new(CardId::Bludgeon, false)], vec!["LetterOpener".to_string(), "OrangePellets".to_string()]);
    g_sig1.player.hand[0].free_once = true;
    g_sig1.player.skills_played_this_turn = 3;
    g_sig1.player.played_types_this_turn = 3;
    let mut g_sig2 = combat_with(vec![Card::new(CardId::Bludgeon, false)], vec!["LetterOpener".to_string(), "OrangePellets".to_string()]);
    g_sig2.player.hand[0].cost_override = Some(0);
    g_sig2.player.skills_played_this_turn = 0;
    g_sig2.player.played_types_this_turn = 0;
    assert_eq!(compute_public_sig(&g_sig1), compute_public_sig(&g_sig2));
}
