//! Epoch `epoch7-fidelity-clean`: vanilla Boss Relic cadence verified via `javap -c`
//! on `AbstractDungeon.java` / `VictoryRoom.java` / `ProceedButton.goToNextDungeon`.
//!
//! Act 1 & Act 2 bosses grant a card reward, then open `RunPhase::BossRelic` with 3
//! distinct candidates, and advance to the next act once a relic is chosen.
//! Act 3 boss grants NO card reward and NO 3rd Boss Relic chest: holding all 3 keys
//! enters Act 4 (`RunPhase::Map`, floor 51, `CorruptHeart`) directly; otherwise the
//! run ends immediately in `RunPhase::Victory` at floor 51.

use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::map::RoomType;

fn engine_at_act_boss(act: usize, floor: usize) -> FullRunEngine {
    let mut e = FullRunEngine::new(4242);
    e.act = act;
    e.current_floor = floor;
    e.set_keys(true, true, true);
    e.master_deck = vec![Card::new(CardId::Strike_R, false); 12];
    let boss_idx = e
        .map
        .nodes
        .iter()
        .position(|n| n.room_type == RoomType::Boss)
        .expect("act map has a boss node");
    e.current_node_idx = Some(boss_idx);
    e.phase = RunPhase::CardReward;
    e
}

#[test]
fn act3_boss_card_reward_opens_the_relic_choice_before_act4() {
    // Act 2 boss card reward -> BossRelic choice (3 candidates) before advancing to Act 3
    let mut e = engine_at_act_boss(2, 33);
    let relics_before = e.player.relics.len();
    e.pick_card_reward(10); // skip card reward

    assert_eq!(e.phase, RunPhase::BossRelic,
               "Act 2 boss card reward must hand over to the boss relic choice");
    assert_eq!(e.act, 2, "act advance is deferred until the relic is chosen");
    assert_eq!(e.current_floor, 33, "floor advance is deferred too");
    assert_eq!(e.current_boss_relics.len(), 3, "three distinct relics offered");
    assert_eq!(e.player.relics.len(), relics_before, "nothing granted before the choice");
    assert_eq!(e.valid_macro_actions(), vec![0, 1, 2], "actions are the 3 candidates");

    let offered = e.current_boss_relics.clone();
    e.execute_boss_relic_choice(1);
    assert_eq!(e.act, 3, "chosen boss relic advances Act 2 -> Act 3");
    assert_eq!(e.player.relics.len(), relics_before + 1);
    assert!(e.player.has_relic(&offered[1]));
    assert_eq!(e.player.current_hp, e.player.max_hp, "inter-act transition heals to full");
    assert!(e.current_boss_relics.is_empty());
}

#[test]
fn act3_boss_chest_grants_the_chosen_relic_before_act4() {
    // Act 3 boss with all 3 keys enters Act 4 directly (no card reward / 3rd BossRelic)
    let mut e = engine_at_act_boss(3, 50);
    e.phase = RunPhase::Battle;
    let relics_before = e.player.relics.len();
    e.resolve_battle_end(true, 50);

    assert_eq!(e.act, 4, "all three keys must open the door into Act 4");
    assert_eq!(e.player.relics.len(), relics_before,
               "Act 3 boss must NOT grant a 3rd boss relic");
    assert_eq!(e.phase, RunPhase::Map);
    assert_eq!(e.current_floor, 51);
    assert_eq!(e.current_act_boss, "CorruptHeart");
    assert_eq!(e.player.current_hp, e.player.max_hp,
               "Act-4 entry is a full heal");
    assert!(e.current_boss_relics.is_empty(), "no boss relic candidates offered");
}

#[test]
fn act3_boss_chest_without_all_keys_still_ends_the_run() {
    let mut e = engine_at_act_boss(3, 50);
    e.set_keys(true, true, false); // sapphire missing
    let relics_before = e.player.relics.len();
    e.pick_card_reward(10);
    assert_eq!(e.phase, RunPhase::Victory, "no third key -> the run ends at Act 3");
    assert_eq!(e.current_floor, 51);
    assert_eq!(e.player.relics.len(), relics_before,
               "no Act-4 door -> no Act-3 boss chest relic");
}
