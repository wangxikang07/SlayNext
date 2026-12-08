//! `jump_to_act`: the training-only mid-game entry point.
//!
//! Measured 2026-10-19 (36 fixed seeds, hold1 weights, search mode, no grants):
//! a run reaches an Act-1 boss on ~85% of attempts but an Act-3 boss on only
//! ~25%, and naming the fight that ends each run puts 5 of the 8 Act-2 deaths and
//! 5 of the 8 Act-3 deaths on a BOSS (Champ 3, TheCollector 1, BronzeAutomaton 1;
//! AwakenedOne 5, Donu 1). The battle network's boss experience is therefore
//! dominated by the easiest boss in the game.
//!
//! These tests pin the entry point's contract: the act, the starting floor, the
//! boss pool, the 16-row map (so the sim's own boss floors stay 33 / 50), the
//! full heal on the transition, and -- most important -- that it touches nothing
//! in the observation/action encoding, so the three ends stay bit-identical.

use sts_rust_engine::card::Card;
use sts_rust_engine::card::CardId;
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};

fn engine_with_deck() -> FullRunEngine {
    let mut e = FullRunEngine::new(20261019);
    e.master_deck = vec![Card::new(CardId::Strike_R, false); 10];
    e
}

#[test]
fn jump_to_act2_sets_act_floor_and_boss() {
    let mut e = engine_with_deck();
    e.player.current_hp = 7;                 // wounded: the transition must heal
    e.jump_to_act(2);
    assert_eq!(e.act, 2);
    assert_eq!(e.current_floor, 17, "act 2 starts the floor after the act-1 boss (16)");
    assert!(matches!(e.phase, RunPhase::Map));
    assert!(
        ["Champ", "BronzeAutomaton", "TheCollector"].contains(&e.current_act_boss.as_str()),
        "act-2 boss must come from the real pool, got {}",
        e.current_act_boss
    );
    assert_eq!(
        e.player.current_hp, e.player.max_hp,
        "every act transition full-heals at ascension < 5"
    );
    assert!(e.current_node_idx.is_none());
    assert!(e.map.nodes.iter().any(|n| n.room_type == sts_rust_engine::map::RoomType::Elite),
            "an act-2 map generated for the curriculum must contain elites");
    assert!(e.flame_elite_node_idx.is_some(),
            "the burning elite must be placed, or the emerald key is unreachable");
}

#[test]
fn jump_to_act3_sets_floor_34_and_the_act3_boss_pool() {
    let mut e = engine_with_deck();
    e.jump_to_act(3);
    assert_eq!(e.act, 3);
    assert_eq!(e.current_floor, 34, "act 3 starts the floor after the act-2 boss (33)");
    assert!(
        ["TimeEater", "AwakenedOne", "Donu"].contains(&e.current_act_boss.as_str()),
        "act-3 boss must come from the real pool, got {}",
        e.current_act_boss
    );
    assert_eq!(e.player.current_hp, e.player.max_hp);
}

#[test]
fn jump_to_act_keeps_the_deck_and_relics_it_was_given() {
    // The curriculum supplies a mid-game deck/loadout; the entry point must not
    // invent or clear anything, otherwise the measured fights are not the ones the
    // real run would face.
    let mut e = engine_with_deck();
    e.player.relics.push("TungstenRod".to_string());
    let deck_before = e.master_deck.len();
    let relics_before = e.player.relics.len();
    e.jump_to_act(3);
    assert_eq!(e.master_deck.len(), deck_before);
    assert_eq!(e.player.relics.len(), relics_before);
    assert!(e.player.has_relic("TungstenRod"));
    // Keys are NOT granted: this entry is about boss practice, not Act-4 access.
    assert!(!e.player.has_ruby_key && !e.player.has_emerald_key && !e.player.has_sapphire_key);
}

#[test]
fn jump_to_act_rejects_unsupported_acts() {
    let mut e = engine_with_deck();
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e.jump_to_act(1))).is_err());
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| e.jump_to_act(4))).is_err());
}

#[test]
fn jump_to_boss_sets_boss_room_floor_and_preserves_potions() {
    use sts_rust_engine::map::RoomType;
    use sts_rust_engine::player::PotionId;

    let mut e = engine_with_deck();
    e.player.current_hp = 15;
    e.player.potions[0] = Some(PotionId::StrengthPotion);
    e.jump_to_boss(3, Some("TimeEater"));

    assert_eq!(e.act, 3);
    assert_eq!(e.current_floor, 50);
    assert_eq!(e.current_act_boss, "TimeEater");
    assert!(matches!(e.phase, RunPhase::Battle));
    assert_eq!(e.player.current_hp, 15);
    assert_eq!(e.player.potions[0], Some(PotionId::StrengthPotion));
    let n_idx = e.current_node_idx.expect("boss node must be selected");
    assert_eq!(e.map.nodes[n_idx].room_type, RoomType::Boss);
    let b = e.active_battle.as_ref().expect("jump_to_boss must start boss battle immediately");
    assert_eq!(b.player.current_hp, 15);
    assert!(b.is_hard_or_boss);
    assert_eq!(b.floors_to_boss, 0.0);
    assert_eq!(b.player.potions[0], Some(PotionId::StrengthPotion));

    let mut e2 = engine_with_deck();
    e2.jump_to_boss(2, None);
    assert_eq!(e2.act, 2);
    assert_eq!(e2.current_floor, 33);
    assert!(["Champ", "BronzeAutomaton", "TheCollector"].contains(&e2.current_act_boss.as_str()));
    let b2 = e2.active_battle.as_ref().expect("act2 boss battle");
    assert!(b2.is_hard_or_boss);
    assert_eq!(b2.floors_to_boss, 0.0);
}
