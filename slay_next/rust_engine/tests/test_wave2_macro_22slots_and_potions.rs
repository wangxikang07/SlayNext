use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::events::get_random_ironclad_potion;
use sts_rust_engine::full_run::{DeckSelectKind, FullRunEngine, RunPhase};
use sts_rust_engine::game::Game;
use sts_rust_engine::player::{Player, PotionId};
use sts_rust_engine::preview::{
    encode_unified_macro, DEC_DECK_REMOVE, DEC_SHOP, KIND_MACRO_OPT, UNIFIED_CARD_BASE,
    UNIFIED_WIRE_BYTES,
};
use sts_rust_engine::shop::Shop;
use sts_rust_engine::SIM_VERSION;

#[test]
fn epoch12_sim_version_and_shop_16_core_slots() {
    assert_eq!(SIM_VERSION, "epoch16-fidelity-flywheel");
    assert_eq!(UNIFIED_WIRE_BYTES, 17804);

    let mut eng = FullRunEngine::new(202801);
    eng.player.potions = [None; 5]; // ensure empty potion slot so all 3 shop potions are offered
    eng.gold = 9999; // ensure all 14 shop items (5 red + 2 colorless + 3 relics + 1 purge + 3 potions) + Leave = 15 choices
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    eng.current_shop = Some(Shop::new_with_ascension(&eng.player, 0, 0, &mut rng));
    eng.phase = RunPhase::Shop;

    let (frame, action_map) = encode_unified_macro(&eng);
    assert_eq!(frame.decision_type, DEC_SHOP);
    assert_eq!(action_map.len(), 15, "Expected full 14 shop items + Leave = 15 shop choices");

    for i in 0..15 {
        let expected_slot = if i < 7 { 29 + i } else { 2 + (i - 7) };
        assert_eq!(frame.cand_mask[i], 1.0, "slot {i} should be unmasked");
        assert_eq!(
            frame.cand_refs[i][1], expected_slot as i32,
            "Shop candidate {i} must point to core slot {expected_slot} (never 0)"
        );
        assert_eq!(frame.tok_ints[expected_slot][0], KIND_MACRO_OPT);
        assert_eq!(frame.tok_ints[expected_slot][1], frame.cand_refs[i][3]);
        assert!(frame.tok_feats[expected_slot][1] > 0.5, "affordable item flag");
    }
    // Unused slots 10..=16 remain PAD (0), and slots 17..=21 remain potion slots
    for pad_s in 10..=16 {
        assert_eq!(frame.tok_ints[pad_s][0], 0);
    }
    assert_eq!(frame.cand_mask[15], 0.0);
}

#[test]
fn epoch12_deck_select_22_deduplicated_core_slots() {
    let mut eng = FullRunEngine::new(202802);
    eng.interactive_unified = true;
    // Build a deck with duplicates + 23 distinct (card_id, upgraded) pairs:
    // 5 Strike_R, 1 Strike_R+, 4 Defend_R, plus 20 distinct Ironclad cards = 23 distinct total.
    let mut deck = Vec::new();
    for _ in 0..5 {
        deck.push(Card::new(CardId::Strike_R, false));
    }
    deck.push(Card::new(CardId::Strike_R, true));
    for _ in 0..4 {
        deck.push(Card::new(CardId::Defend_R, false));
    }
    let extra_ids = [
        CardId::Bash,
        CardId::Anger,
        CardId::Cleave,
        CardId::PommelStrike,
        CardId::ShrugItOff,
        CardId::IronWave,
        CardId::Armaments,
        CardId::TrueGrit,
        CardId::BattleTrance,
        CardId::BurningPact,
        CardId::FeelNoPain,
        CardId::DarkEmbrace,
        CardId::Corruption,
        CardId::Barricade,
        CardId::DemonForm,
        CardId::Feed,
        CardId::Reaper,
        CardId::Offering,
        CardId::Impervious,
        CardId::LimitBreak,
    ];
    for &cid in &extra_ids {
        deck.push(Card::new(cid, false));
    }
    eng.master_deck = deck;
    assert!(eng.open_deck_select(DeckSelectKind::Purge, 1, false, false, false));

    let (frame, action_map) = encode_unified_macro(&eng);
    assert_eq!(frame.decision_type, DEC_DECK_REMOVE);
    assert_eq!(action_map.len(), 30);

    // Copies 0..5 are all Strike_R (unupgraded) -> ALL share core slot 29!
    for i in 0..5 {
        assert_eq!(frame.cand_refs[i][1], 29);
        assert_eq!(frame.cand_refs[i][3], UNIFIED_CARD_BASE + CardId::Strike_R as i32);
    }
    // Index 5 is Strike_R+ (upgraded) -> gets distinct slot 30!
    assert_eq!(frame.cand_refs[5][1], 30);
    assert_eq!(frame.tok_ints[30][3], 1);
    // Indices 6..10 are Defend_R -> ALL share slot 31!
    for i in 6..10 {
        assert_eq!(frame.cand_refs[i][1], 31);
    }
    // Distinct #3..#6 (indices 10..13) -> slots 32..35
    assert_eq!(frame.cand_refs[10][1], 32);
    assert_eq!(frame.cand_refs[13][1], 35);
    // Distinct #7..#21 (indices 14..28) -> idle core slots 2..16!
    assert_eq!(frame.cand_refs[14][1], 2);
    assert_eq!(frame.cand_refs[28][1], 16);
    assert_eq!(frame.tok_ints[16][0], KIND_MACRO_OPT);
    assert_eq!(frame.tok_ints[16][1], UNIFIED_CARD_BASE + CardId::Impervious as i32);
    // 23rd distinct card (index 29 = LimitBreak) gracefully falls back to ref_opt = -1
    assert_eq!(frame.cand_mask[29], 1.0);
    assert_eq!(frame.cand_refs[29][1], -1);
    assert_eq!(frame.cand_refs[29][3], UNIFIED_CARD_BASE + CardId::LimitBreak as i32);
}

#[test]
fn epoch12_fruit_juice_combat_and_out_of_combat_auto_drink() {
    // 1. In combat: FruitJuice is now usable (matching decompiled FruitJuice.java)
    assert!(PotionId::FruitJuice.can_use_in_combat(false, false, 80, 80));
    assert!(PotionId::FruitJuice.can_use_in_combat(true, true, 10, 80));
    assert!(!PotionId::FairyInABottle.can_use_in_combat(false, false, 10, 80));

    let mut g = Game::new(
        vec![Card::new(CardId::Strike_R, false); 5],
        vec!["Cultist".to_string()],
        1.0,
        123,
        vec!["SacredBark".to_string(), "ToyOrnithopter".to_string()],
    );
    g.player.max_hp = 80;
    g.player.current_hp = 50;
    g.player.potions[0] = Some(PotionId::FruitJuice);
    let valid = g.valid_actions();
    assert!(valid.contains(&(50 + 4)), "FruitJuice slot 0 should be legal in combat");
    g.apply_action(50 + 4);
    assert_eq!(g.player.potions[0], None);
    assert_eq!(g.player.max_hp, 90, "SacredBark doubles FruitJuice +5 -> +10 Max HP");
    assert_eq!(g.player.current_hp, 65, "+10 FruitJuice heal + 5 ToyOrnithopter");

    // 2. Out-of-combat obtain auto-drinks FruitJuice and keeps slot free
    let mut p = Player::new(80, vec![]);
    p.relics.push("ToyOrnithopter".to_string());
    p.current_hp = 60;
    assert!(p.obtain_potion_out_of_combat(PotionId::FruitJuice));
    assert_eq!(p.max_hp, 85);
    assert_eq!(p.current_hp, 70, "+5 FruitJuice + 5 ToyOrnithopter");
    assert_eq!(p.potions[0], None, "FruitJuice must not occupy a belt slot out-of-combat");

    // 3. Sozu blocks obtaining FruitJuice
    let mut p_sozu = Player::new(80, vec![]);
    p_sozu.relics.push("Sozu".to_string());
    assert!(!p_sozu.obtain_potion_out_of_combat(PotionId::FruitJuice));
    assert_eq!(p_sozu.max_hp, 80);

    // 4. Post-combat sweep drinks FruitJuice generated mid-combat (e.g. via EntropicBrew)
    let mut eng = FullRunEngine::new(202803);
    let base_max = eng.player.max_hp;
    eng.player.potions[0] = Some(PotionId::FruitJuice);
    eng.resolve_battle_end(true, eng.player.current_hp);
    assert_eq!(eng.player.potions[0], None);
    assert_eq!(eng.player.max_hp, base_max + 5);
}

#[test]
fn epoch12_full_belt_blood_potion_auto_drink_a0_and_a11() {
    // A11+ 2-slot belt full with [BlockPotion, BloodPotion]
    let mut p = Player::new(80, vec![]);
    p.potion_slots = 2;
    p.potions[0] = Some(PotionId::BlockPotion);
    p.potions[1] = Some(PotionId::BloodPotion);

    // Missing < 20% (70/80 -> missing 10 < 16): MUST NOT drink BloodPotion
    p.current_hp = 70;
    assert!(!p.obtain_potion_out_of_combat(PotionId::FirePotion));
    assert_eq!(p.current_hp, 70);
    assert_eq!(p.potions[1], Some(PotionId::BloodPotion));

    // Missing >= 20% (64/80 -> missing 16 == 20%): drinks BloodPotion (+16 HP -> 80) and picks up FirePotion!
    p.current_hp = 64;
    assert!(p.obtain_potion_out_of_combat(PotionId::FirePotion));
    assert_eq!(p.current_hp, 80);
    assert_eq!(p.potions[0], Some(PotionId::BlockPotion));
    assert_eq!(p.potions[1], Some(PotionId::FirePotion));

    // MarkOfTheBloom prevents wasting BloodPotion
    let mut p_bloom = Player::new(80, vec![]);
    p_bloom.relics.push("MarkOfTheBloom".to_string());
    p_bloom.potion_slots = 2;
    p_bloom.current_hp = 40;
    p_bloom.potions[0] = Some(PotionId::BlockPotion);
    p_bloom.potions[1] = Some(PotionId::BloodPotion);
    assert!(!p_bloom.obtain_potion_out_of_combat(PotionId::FirePotion));
    assert_eq!(p_bloom.potions[1], Some(PotionId::BloodPotion));
}

#[test]
fn epoch12_event_potion_rarity_weights_match_vanilla() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9999);
    let mut n_common = 0usize;
    let mut n_uncommon = 0usize;
    let mut n_rare = 0usize;
    let mut n_heart_of_iron = 0usize;
    let total = 20_000usize;
    for _ in 0..total {
        let pot = get_random_ironclad_potion(&mut rng);
        match pot {
            PotionId::BloodPotion
            | PotionId::FirePotion
            | PotionId::BlockPotion
            | PotionId::StrengthPotion
            | PotionId::SpeedPotion
            | PotionId::EnergyPotion
            | PotionId::ExplosivePotion
            | PotionId::WeakPotion
            | PotionId::FearPotion
            | PotionId::AttackPotion
            | PotionId::SkillPotion
            | PotionId::PowerPotion
            | PotionId::ColorlessPotion
            | PotionId::DexterityPotion
            | PotionId::SwiftPotion
            | PotionId::FlexPotion
            | PotionId::BlessingOfTheForge => n_common += 1,
            PotionId::ElixirPotion
            | PotionId::RegenPotion
            | PotionId::DuplicationPotion
            | PotionId::DistilledChaos
            | PotionId::LiquidBronze
            | PotionId::GamblersBrew
            | PotionId::EssenceOfSteel
            | PotionId::AncientPotion
            | PotionId::LiquidMemories => n_uncommon += 1,
            PotionId::HeartOfIron
            | PotionId::CultistPotion
            | PotionId::FairyInABottle
            | PotionId::FruitJuice
            | PotionId::EntropicBrew
            | PotionId::SmokeBomb
            | PotionId::SneckoOil => {
                n_rare += 1;
                if pot == PotionId::HeartOfIron {
                    n_heart_of_iron += 1;
                }
            }
            PotionId::UnknownPotion => panic!("Unexpected UnknownPotion"),
        }
    }
    let f_c = n_common as f64 / total as f64;
    let f_u = n_uncommon as f64 / total as f64;
    let f_r = n_rare as f64 / total as f64;
    assert!((f_c - 0.65).abs() < 0.02, "Common rate {f_c:.4} != 0.65");
    assert!((f_u - 0.25).abs() < 0.02, "Uncommon rate {f_u:.4} != 0.25");
    assert!((f_r - 0.10).abs() < 0.015, "Rare rate {f_r:.4} != 0.10");
    assert!(n_heart_of_iron > 200 && n_heart_of_iron < 500, "HeartOfIron rare count {n_heart_of_iron}");
}
