//! A0 Corrupt Heart fidelity (epoch `fidelity37-act4-heart-epoch3`).
//!
//! Everything here is checked against the decompiled game source
//! (`decompiled/com/megacrit/cardcrawl/monsters/ending/CorruptHeart.java`):
//!
//!   * HP 750 (A9+ 800), Invincible 300, Beat of Death 1, **no starting Artifact**
//!     (:66-96)
//!   * damage table at A0 = {40 (Echo), 2 x 12 (Blood Shots)}; the A4+ table is
//!     {45, 2 x 15} and is only used from ascension 4 (:71-78)
//!   * move selection (`getMove`, :166-194): first move Debilitate, then a 3-cycle of
//!     [random of {Blood Shots, Echo}] -> [the other] -> Buff
//!   * buff (`takeTurn` case 4, :114-145): always cleanse negative Strength and gain
//!     +2, then by buffCount: Artifact 2, Beat of Death +1, Painful Stabs,
//!     Strength +10, and Strength +50 from the 4th buff on.
//!
//! The pre-epoch3 sim used the A4+ damage table on every run, granted Artifact 2
//! (and Beat of Death) on every buff without escalation, and cycled the attacks in a
//! fixed order -- i.e. it fought a different, front-loaded heart.

use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::game::Game;
use sts_rust_engine::monster::{Intent, Monster};

fn heart(seed: u64) -> (Monster, Xoshiro256PlusPlus) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let m = Monster::new("CorruptHeart", 1.0, &mut rng);
    (m, rng)
}

#[test]
fn a0_heart_starts_with_invincible_and_beat_of_death_but_no_artifact() {
    let (m, _rng) = heart(7);
    assert_eq!(m.max_hp, 750, "A0 heart HP is 750");
    assert_eq!(m.invincible_max, 300);
    assert_eq!(m.invincible, 300);
    assert_eq!(m.beat_of_death, 1);
    assert_eq!(m.artifact, 0, "Artifact 2 arrives with the FIRST buff, not at spawn");
    assert!(!m.painful_stabs);
}

#[test]
fn a0_damage_table_is_40_echo_and_12x2_blood_shots() {
    let (mut m, mut rng) = heart(11);
    // Turn 0 is Debilitate.
    m.turn = 0;
    m.roll_intent(80, &mut rng);
    assert_eq!(m.intent, Intent::Debuff);

    // The two attack turns of a cycle always contain exactly one of each, in either
    // order; the third turn is the buff. Check across seeds so both orders are seen.
    let mut saw_blood_first = false;
    let mut saw_echo_first = false;
    for seed in 0..24u64 {
        let (mut m, mut rng) = heart(seed);
        m.turn = 1;
        m.roll_intent(80, &mut rng);
        let first = (m.intent_damage, m.intent_hits);
        m.turn = 2;
        m.roll_intent(80, &mut rng);
        let second = (m.intent_damage, m.intent_hits);
        m.turn = 3;
        m.roll_intent(80, &mut rng);
        assert_eq!(m.intent, Intent::Buff, "third move of every cycle is the buff");

        let mut pair = [first, second];
        pair.sort();
        assert_eq!(pair, [(2, 12), (40, 1)], "one Blood Shots (2x12) + one Echo (40), seed {seed}");
        if first == (2, 12) {
            saw_blood_first = true;
        } else {
            saw_echo_first = true;
        }
    }
    assert!(saw_blood_first && saw_echo_first,
            "the attack order must be randomized, not a fixed cycle");
}

#[test]
fn buff_schedule_escalates_like_the_real_heart() {
    // Big-HP player so the heart gets through its whole buff schedule.
    let deck = vec![Card::new(CardId::Defend_R, false); 20];
    let mut game = Game::new(deck, vec!["CorruptHeart".to_string()], 1.0, 3, vec![]);
    game.player.max_hp = 9999;
    game.player.current_hp = 9999;

    let mut buffs = 0;
    for _ in 0..18 {
        // Record what the buff will do before ending the turn.
        let is_buff_turn = game.monsters[0].intent == Intent::Buff;
        let before = (
            game.monsters[0].artifact,
            game.monsters[0].beat_of_death,
            game.monsters[0].painful_stabs,
            game.monsters[0].strength,
        );
        game.end_player_turn();
        if is_buff_turn {
            let m = &game.monsters[0];
            // Every buff grants the flat +2 Strength (after cleansing negative
            // Strength); the buffCount schedule adds its bonus on top:
            //   0 -> +2 & Artifact 2, 1 -> +2 & Beat of Death +1, 2 -> +2 & Painful Stabs,
            //   3 -> +2 +10, 4+ -> +2 +50.
            let expected_delta = match buffs {
                0..=2 => 2,
                3 => 12,
                _ => 52,
            };
            assert_eq!(m.strength, before.3 + expected_delta,
                       "buff {buffs} must add {expected_delta} Strength");
            match buffs {
                0 => assert_eq!(m.artifact, before.0 + 2, "buff 0 grants Artifact 2"),
                1 => assert_eq!(m.beat_of_death, before.1 + 1, "buff 1 grants Beat of Death +1"),
                2 => assert!(m.painful_stabs, "buff 2 grants Painful Stabs"),
                _ => {}
            }
            buffs += 1;
        }
        if game.monsters[0].current_hp <= 0 || game.player.current_hp <= 0 {
            break;
        }
    }
    assert!(buffs >= 4, "expected at least four buffs, saw {buffs}");
}
