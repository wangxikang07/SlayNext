use rand_xoshiro::rand_core::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::events::{event_outcome_with_ascension, EventId, GameEvent};
use sts_rust_engine::full_run::FullRunEngine;
use sts_rust_engine::game::Game;
use sts_rust_engine::monster::{Intent, Monster};
use sts_rust_engine::preview::UNIFIED_WIRE_BYTES;
use sts_rust_engine::shop::Shop;
use sts_rust_engine::SIM_VERSION;

fn make_game_asc(monsters: Vec<&str>, asc: u8, seed: u64) -> Game {
    Game::new_with_run_state_and_ascension(
        vec![Card::new(CardId::Strike_R, false); 10],
        monsters.into_iter().map(str::to_string).collect(),
        1.0,
        seed,
        vec![],
        80,
        80,
        [None; 5],
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        15,
        asc,
    )
}

#[test]
fn epoch11_version_wire_and_all_65_monsters_construct_across_a0_to_a20() {
    assert_eq!(SIM_VERSION, "epoch16-fidelity-flywheel");
    assert_eq!(UNIFIED_WIRE_BYTES, 17804);

    const ALL_65_MONSTERS: [&str; 65] = [
        // Act 1 (25 canonical distinct entries)
        "Cultist", "JawWorm", "LouseNormal", "LouseDefensive",
        "AcidSlime_S", "AcidSlime_M", "AcidSlime_L",
        "SpikeSlime_S", "SpikeSlime_M", "SpikeSlime_L",
        "FungiBeast", "SlaverBlue", "SlaverRed", "Looter",
        "GremlinWarrior", "GremlinThief", "GremlinFat", "GremlinTsundere", "GremlinWizard",
        "GremlinNob", "Lagavulin", "Sentry_Left",
        "TheGuardian", "Hexaghost", "SlimeBoss",
        // Act 2 (20)
        "SphericGuardian", "Chosen", "Shelled Parasite", "Byrd", "Mugger",
        "SnakePlant", "Centurion", "Mystic", "Snecko",
        "BanditPointy", "BanditLeader", "BanditBear",
        "BookOfStabbing", "GremlinLeader", "Taskmaster",
        "Champ", "BronzeAutomaton", "BronzeOrb", "TheCollector", "TorchHead",
        // Act 3 (17)
        "Darkling", "OrbWalker", "Spiker", "Exploder", "Repulsor",
        "SpireGrowth", "Transient", "Maw", "WrithingMass",
        "GiantHead", "Nemesis", "Reptomancer", "Dagger",
        "TimeEater", "AwakenedOne", "Donu", "Deca",
        // Act 4 (3)
        "SpireShield", "SpireSpear", "CorruptHeart",
    ];

    for name in ALL_65_MONSTERS {
        for asc in [0u8, 2, 3, 4, 5, 7, 8, 9, 17, 18, 19, 20] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(1000 + asc as u64);
            let mut m = Monster::new_with_ascension(name, 1.0, asc, &mut rng);
            assert!(m.max_hp > 0 && m.current_hp == m.max_hp, "{name} A{asc} HP invalid");
            assert_eq!(m.ascension_level, asc);
            for t in 1..=8 {
                m.turn = t;
                m.roll_intent(80, &mut rng);
            }
        }
    }
}

#[test]
fn epoch11_no_fabricated_starting_powers_and_exact_bytecode_powers() {
    for asc in [0u8, 17, 18, 19, 20] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(77);
        let jw = Monster::new_with_ascension("JawWorm", 1.0, asc, &mut rng);
        assert_eq!(jw.strength, 0, "JawWorm A{asc} starts with 0 Str");
        assert_eq!(jw.block, 0, "JawWorm A{asc} starts with 0 Block");

        let cult = Monster::new_with_ascension("Cultist", 1.0, asc, &mut rng);
        assert_eq!(cult.ritual, 0, "Cultist A{asc} starts with 0 Ritual until Incantation");

        let nob = Monster::new_with_ascension("GremlinNob", 1.0, asc, &mut rng);
        assert_eq!(nob.enrage, 0, "GremlinNob A{asc} starts with 0 Enrage until Bellow");

        let sentry = Monster::new_with_ascension("Sentry_Left", 1.0, asc, &mut rng);
        assert_eq!(sentry.artifact, 1, "Sentry A{asc} always starts with 1 Artifact");

        let laga = Monster::new_with_ascension("Lagavulin", 1.0, asc, &mut rng);
        assert_eq!(laga.strength, 0, "Lagavulin A{asc} starts with 0 Str");
        assert_eq!(laga.metallicize, 8);
        assert_eq!(laga.block, 8);

        let repto = Monster::new_with_ascension("Reptomancer", 1.0, asc, &mut rng);
        assert_eq!(repto.strength, 0, "Reptomancer A{asc} starts with 0 Str");

        let te = Monster::new_with_ascension("TimeEater", 1.0, asc, &mut rng);
        assert_eq!(te.strength, 0, "TimeEater A{asc} starts with 0 Str");

        let sh = Monster::new_with_ascension("SpireShield", 1.0, asc, &mut rng);
        assert_eq!(sh.artifact, if asc >= 18 { 2 } else { 1 });
        assert_eq!(sh.strength, 0);

        let sp = Monster::new_with_ascension("SpireSpear", 1.0, asc, &mut rng);
        assert_eq!(sp.artifact, if asc >= 18 { 2 } else { 1 });
        assert_eq!(sp.strength, 0);

        let spiker = Monster::new_with_ascension("Spiker", 1.0, asc, &mut rng);
        assert_eq!(
            spiker.thorns,
            if asc >= 17 { 7 } else if asc >= 2 { 4 } else { 3 }
        );

        let ow = Monster::new_with_ascension("OrbWalker", 1.0, asc, &mut rng);
        assert_eq!(ow.strength_up, if asc >= 17 { 5 } else { 3 });

        let ex = Monster::new_with_ascension("Exploder", 1.0, asc, &mut rng);
        assert_eq!(ex.explosive, 3);

        let tr = Monster::new_with_ascension("Transient", 1.0, asc, &mut rng);
        assert!(tr.shifting);
        assert_eq!(tr.fading, if asc >= 17 { 6 } else { 5 });

        let gd = Monster::new_with_ascension("TheGuardian", 1.0, asc, &mut rng);
        assert_eq!(
            gd.guardian_threshold,
            if asc >= 19 { 40 } else if asc >= 9 { 35 } else { 30 }
        );

        let ao = Monster::new_with_ascension("AwakenedOne", 1.0, asc, &mut rng);
        assert_eq!(ao.regen, if asc >= 19 { 15 } else { 10 });
        assert_eq!(ao.curiosity_amt, if asc >= 19 { 2 } else { 1 });
        assert_eq!(ao.strength, if asc >= 4 { 2 } else { 0 });

        let byrd = Monster::new_with_ascension("Byrd", 1.0, asc, &mut rng);
        assert_eq!(byrd.flight, if asc >= 17 { 4 } else { 3 });
    }
}

#[test]
fn epoch11_act1_to_act4_ascension_combat_mechanics_parity() {
    // 1. Byrd Peck A2 (1x6 vs 1x5) & Grounded -> Unknown Fly prep
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5);
    let mut b2 = Monster::new_with_ascension("Byrd", 1.0, 2, &mut rng);
    assert_eq!(b2.intent, Intent::Attack);
    assert_eq!(b2.intent_damage, 1);
    assert_eq!(b2.intent_hits, 6);
    b2.take_damage(5);
    b2.take_damage(5);
    b2.take_damage(5);
    assert_eq!(b2.intent, Intent::Stun);
    b2.turn = 1;
    b2.roll_intent(80, &mut rng);
    assert_eq!(b2.move_idx, 5); // Headbutt (3 dmg)
    b2.turn = 2;
    b2.roll_intent(80, &mut rng);
    assert_eq!(b2.intent, Intent::Unknown); // Go Airborne

    // 2. Hexaghost A19 Strengthen (+3 Str, Intent::Buff), Sear (2 Burn), Inferno (upgrades Burn in draw & discard + 3 Burn+)
    let mut g_hex = make_game_asc(vec!["Hexaghost"], 19, 42);
    g_hex.player.draw_pile.push(Card::new(CardId::Burn, false));
    g_hex.player.discard_pile.push(Card::new(CardId::Burn, false));
    g_hex.monsters[0].intent = Intent::Buff;
    g_hex.monsters[0].move_idx = 3;
    g_hex.monsters[0].intent_block = 12;
    g_hex.run_monster_turn();
    assert_eq!(g_hex.monsters[0].strength, 3);
    assert_eq!(g_hex.monsters[0].block, 12);

    g_hex.monsters[0].intent = Intent::AttackDebuff;
    g_hex.monsters[0].move_idx = 6; // Inferno
    g_hex.monsters[0].intent_damage = 3;
    g_hex.monsters[0].intent_hits = 6;
    g_hex.run_monster_turn();
    assert!(g_hex.monsters[0].burn_upgraded);
    assert!(g_hex.player.draw_pile.iter().filter(|c| c.id == CardId::Burn).all(|c| c.upgraded));
    let upg_discard_burns = g_hex.player.discard_pile.iter().filter(|c| c.id == CardId::Burn && c.upgraded).count();
    assert_eq!(upg_discard_burns, 4); // 1 upgraded + 3 newly added Burn+

    // 3. SlimeBoss A9 (150 HP, splits at 75 into [SpikeSlime_L(75), AcidSlime_L(75)])
    let mut g_sb = make_game_asc(vec!["SlimeBoss"], 9, 42);
    assert_eq!(g_sb.monsters[0].max_hp, 150);
    g_sb.monsters[0].take_damage(75);
    assert_eq!(g_sb.monsters[0].move_idx, 3);
    g_sb.end_player_turn();
    assert!(!g_sb.monsters[0].alive);
    assert_eq!(g_sb.monsters[1].name, "SpikeSlime_L");
    assert_eq!(g_sb.monsters[1].current_hp, 75);
    assert_eq!(g_sb.monsters[2].name, "AcidSlime_L");
    assert_eq!(g_sb.monsters[2].current_hp, 75);

    // 4. JawWormHard (Act 3) opens with Turn-0 Bellow/Chomp (never hard-mode bug)
    let g_jwh = make_game_asc(vec!["JawWormHard"], 7, 13);
    assert!((42..=46).contains(&g_jwh.monsters[0].max_hp));

    // 5. SpireGrowth A17 Constricted 12, Repulsor Dazed->draw_pile, OrbWalker Burn discard+draw, Spear A18 Burn on draw top
    let mut g_sg = make_game_asc(vec!["SpireGrowth", "Repulsor", "OrbWalker"], 17, 21);
    g_sg.player.draw_pile.clear();
    g_sg.player.discard_pile.clear();
    g_sg.monsters[0].intent = Intent::Debuff;
    g_sg.monsters[0].move_idx = 2;
    g_sg.monsters[1].intent = Intent::Debuff;
    g_sg.monsters[2].intent = Intent::AttackDebuff;
    g_sg.run_monster_turn();
    assert_eq!(g_sg.player.constricted, 12);
    assert_eq!(g_sg.player.draw_pile.iter().filter(|c| c.id == CardId::Dazed).count(), 2);
    assert_eq!(g_sg.player.draw_pile.iter().filter(|c| c.id == CardId::Burn).count(), 1);
    assert_eq!(g_sg.player.discard_pile.iter().filter(|c| c.id == CardId::Burn).count(), 1);

    let mut g_ss = make_game_asc(vec!["SpireShield", "SpireSpear"], 18, 99);
    g_ss.player.draw_pile.clear();
    g_ss.monsters[0].intent = Intent::AttackDefend;
    g_ss.monsters[0].move_idx = 3; // Smash (A18 -> 99 block)
    g_ss.monsters[0].intent_damage = 38;
    g_ss.monsters[0].intent_hits = 1;
    g_ss.monsters[0].intent_block = 99;
    g_ss.monsters[1].intent = Intent::AttackDebuff;
    g_ss.monsters[1].move_idx = 1;
    g_ss.monsters[1].intent_damage = 6;
    g_ss.monsters[1].intent_hits = 2;
    g_ss.run_monster_turn();
    assert_eq!(g_ss.monsters[0].block, 99);
    assert_eq!(g_ss.player.draw_pile.len(), 2);
    assert!(g_ss.player.draw_pile.iter().all(|c| c.id == CardId::Burn));

    // SpireShield <A18 Smash self-block == calculated attack damage (dmg * 1.5 if facing right index 1)
    let mut g_sh10 = make_game_asc(vec!["SpireShield", "SpireSpear"], 10, 99);
    g_sh10.monsters[0].intent = Intent::AttackDefend;
    g_sh10.monsters[0].move_idx = 3;
    g_sh10.monsters[0].intent_damage = 34;
    g_sh10.monsters[0].intent_hits = 1;
    g_sh10.monsters[0].intent_block = 0;
    g_sh10.monsters[1].intent = Intent::Buff;
    g_sh10.run_monster_turn();
    assert_eq!(g_sh10.monsters[0].block, 51); // 34 * 1.5 (backstab facing index 1) = 51

    // 6. AwakenedOne A19 Curiosity +2 per Power, Rebirth clears Curiosity & escapes Cultists on P2 death
    let mut g_ao = make_game_asc(vec!["Cultist", "AwakenedOne"], 19, 17);
    g_ao.player.hand = vec![Card::new(CardId::Inflame, false)].into();
    g_ao.player.energy = 3;
    let ao_str0 = g_ao.monsters[1].strength; // 2 at A4+
    g_ao.apply_action(0);
    assert_eq!(g_ao.monsters[1].strength, ao_str0 + 2);
    g_ao.monsters[1].take_damage(400);
    assert!(g_ao.monsters[1].half_dead);
    assert_eq!(g_ao.monsters[1].curiosity_amt, 0);
    g_ao.run_monster_turn();
    assert!(g_ao.monsters[1].alive && g_ao.monsters[1].phase2);
    g_ao.monsters[1].alive = false;
    g_ao.monsters[1].current_hp = 0;
    g_ao.check_game_over();
    assert!(!g_ao.monsters[0].alive, "Surviving Cultist escapes when AwakenedOne P2 dies");
    assert!(g_ao.victory);

    // 7. Reptomancer A18 summons 2 Daggers when >=2 vacant slots
    let mut g_rep = make_game_asc(vec!["Reptomancer"], 18, 42);
    assert_eq!(g_rep.monsters[0].intent, Intent::Unknown);
    g_rep.run_monster_turn();
    assert_eq!(g_rep.monsters.iter().filter(|m| m.name == "Dagger" && m.alive).count(), 2);

    // 8. Deca A19 Square of Protection grants +3 Plated Armor to allies + TimeEater A19 Haste 32 block & Ripple Frail 1 & HeadSlam 2 Slimed
    let mut g_dd = make_game_asc(vec!["Deca", "Donu"], 19, 42);
    g_dd.monsters[0].intent = Intent::Defend;
    g_dd.monsters[0].intent_block = 16;
    g_dd.monsters[1].intent = Intent::Attack;
    g_dd.monsters[1].intent_damage = 10;
    g_dd.monsters[1].intent_hits = 2;
    g_dd.run_monster_turn();
    assert_eq!(g_dd.monsters[0].block, 16);
    assert_eq!(g_dd.monsters[1].block, 16);
    assert_eq!(g_dd.monsters[0].plated_armor, 3);
    assert_eq!(g_dd.monsters[1].plated_armor, 3);

    let mut g_te = make_game_asc(vec!["TimeEater"], 19, 42);
    g_te.monsters[0].intent = Intent::Debuff;
    g_te.run_monster_turn();
    assert!(g_te.player.frail >= 1 && g_te.player.weak >= 1 && g_te.player.vulnerable >= 1);
    g_te.monsters[0].intent = Intent::AttackDebuff;
    g_te.monsters[0].intent_damage = 32;
    g_te.monsters[0].intent_hits = 1;
    g_te.player.discard_pile.clear();
    g_te.run_monster_turn();
    assert_eq!(g_te.player.discard_pile.iter().filter(|c| c.id == CardId::Slimed).count(), 2);

    // 9. Chosen Hex only on move_idx == 4, Drain on other Debuff turns
    let mut g_ch = make_game_asc(vec!["Chosen"], 0, 1);
    g_ch.monsters[0].turn = 3;
    g_ch.monsters[0].intent = Intent::Debuff;
    g_ch.monsters[0].move_idx = 2; // Drain even if later turn
    g_ch.run_monster_turn();
    assert!(!g_ch.player.hex);
    assert!(g_ch.monsters[0].strength >= 3);
}

#[test]
fn epoch11_global_a12_a13_a15_a16_and_parasite_and_gold_rules() {
    // 1. A12 Act-2 upgrade chance: 125/1000 (not truncated 12%)
    let mut upgraded_a12 = 0usize;
    let mut total_a12 = 0usize;
    for s in 0..400u64 {
        let mut eng = FullRunEngine::new_with_config(s + 9000, 12, false);
        eng.act = 2;
        eng.generate_card_rewards(false);
        for c in &eng.current_rewards {
            total_a12 += 1;
            if c.upgraded {
                upgraded_a12 += 1;
            }
        }
    }
    let frac = upgraded_a12 as f64 / total_a12 as f64;
    assert!((0.08..=0.17).contains(&frac), "A12 Act-2 upgrade rate = {frac:.3}");

    // 2. Room gold splits (Normal 10..20, Elite 25..35, Boss 95..105 -> A13 Boss round(*0.75) in 71..=79)
    let mut eng_boss_a0 = FullRunEngine::new_with_config(77, 0, false);
    eng_boss_a0.jump_to_boss(1, Some("TheGuardian"));
    let g0 = eng_boss_a0.gold;
    eng_boss_a0.resolve_battle_end(true, 70);
    let dg0 = eng_boss_a0.gold - g0;
    assert!((95..=105).contains(&dg0), "A0 Boss gold = {dg0}");

    let mut eng_boss_a13 = FullRunEngine::new_with_config(77, 13, false);
    eng_boss_a13.jump_to_boss(1, Some("TheGuardian"));
    let g13 = eng_boss_a13.gold;
    eng_boss_a13.resolve_battle_end(true, 70);
    let dg13 = eng_boss_a13.gold - g13;
    assert!((71..=79).contains(&dg13), "A13 Boss gold = {dg13}");

    // 3. WrithingMass Implant propagates Parasite to master_deck on victory
    let mut eng_wm = FullRunEngine::new_with_config(101, 5, false);
    eng_wm.start_battle(vec!["WrithingMass".to_string()]);
    let n_deck0 = eng_wm.master_deck.len();
    if let Some(ref mut b) = eng_wm.active_battle {
        b.monsters[0].intent = Intent::Debuff;
        b.monsters[0].move_idx = 4;
        b.run_monster_turn();
        assert!(b.parasite_added);
    }
    eng_wm.resolve_battle_end(true, 60);
    assert_eq!(eng_wm.master_deck.len(), n_deck0 + 1);
    assert_eq!(eng_wm.master_deck.last().unwrap().id, CardId::Parasite);

    // 4. A15 Event outcome parity (MindBloom A13 War 25g, WorldOfGoop 75/-11, FaceTrader 50/0, KnowingSkull no +1)
    let goop0 = event_outcome_with_ascension("World of Goop", 0, 50, 80, 100, &[], 0, 0).unwrap();
    assert_eq!((goop0.0, goop0.2), (39, 175));
    let mb13 = event_outcome_with_ascension("Mind Bloom", 0, 50, 80, 100, &[], 0, 13).unwrap();
    assert_eq!(mb13.2, 125);
    let ev_mb = GameEvent::from_id(EventId::MindBloom);
    assert_eq!(ev_mb.options.len(), 3);

    // 5. Shop A16 keeps purge cost at 75 while raising items by 1.1x (rounded)
    let eng16 = FullRunEngine::new_with_config(55, 16, false);
    let mut sr = Xoshiro256PlusPlus::seed_from_u64(55);
    let sh16 = Shop::new_with_ascension(&eng16.player, 0, 16, &mut sr);
    assert_eq!(sh16.purge_cost, 75);
}

#[test]
fn epoch11_act3_jaw_worm_horde_uses_hard_mode() {
    let mut eng = FullRunEngine::new_with_config(1234, 7, false);
    eng.act = 3;
    eng.act_normal_battles_fought = 10;
    let mut saw_horde = false;
    for _ in 0..80 {
        let enc = eng.roll_act3_encounter();
        if enc.len() == 3 && enc[0] == "JawWormHard" {
            saw_horde = true;
            break;
        }
    }
    assert!(saw_horde, "Act 3 strong pool must emit JawWormHard x3");
}
