use rand_xoshiro::rand_core::SeedableRng;
use sts_rust_engine::card::{Card, CardId};
use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::game::{Game, ACTION_END_TURN};
use sts_rust_engine::mcts::{terminal_value, RustMCTS, TurnLethalSolver};
use sts_rust_engine::monster::{Intent, Monster};
use sts_rust_engine::player::PotionId;
use sts_rust_engine::SIM_VERSION;

#[test]
fn epoch7_sim_version_and_boss_floors() {
    assert_eq!(SIM_VERSION, "epoch16-fidelity-flywheel");

    let mut engine = FullRunEngine::new(1234);
    engine.set_keys(false, false, false);

    let walk_to_boss = |engine: &mut FullRunEngine| {
        let mut cur = engine.map.get_start_nodes()[0];
        engine.current_node_idx = Some(cur);
        engine.current_floor += 1;
        for _ in 0..14 {
            cur = engine.map.nodes[cur].children[0];
            engine.current_node_idx = Some(cur);
            engine.current_floor += 1;
        }
        engine.select_map_node(engine.map.boss_node_idx);
    };

    // Walk Act 1 -> boss floor 16
    walk_to_boss(&mut engine);
    assert_eq!(engine.current_floor, 16, "Act 1 boss must be on floor 16");
    engine.resolve_battle_end(true, 60);
    assert_eq!(engine.phase, RunPhase::CardReward);
    engine.pick_card_reward(10);
    assert_eq!(engine.phase, RunPhase::BossRelic);
    engine.execute_boss_relic_choice(0);
    assert_eq!(engine.act, 2);
    assert_eq!(engine.current_floor, 17);

    // Walk Act 2 -> boss floor 33
    walk_to_boss(&mut engine);
    assert_eq!(engine.current_floor, 33, "Act 2 boss must be on floor 33");
    engine.resolve_battle_end(true, 60);
    engine.pick_card_reward(10);
    assert_eq!(engine.phase, RunPhase::BossRelic);
    engine.execute_boss_relic_choice(0);
    assert_eq!(engine.act, 3);
    assert_eq!(engine.current_floor, 34);

    // Walk Act 3 -> boss floor 50
    walk_to_boss(&mut engine);
    assert_eq!(engine.current_floor, 50, "Act 3 boss must be on floor 50");

    // Act 3 boss without all keys directly finishes in Victory at floor 51
    engine.resolve_battle_end(true, 60);
    assert_eq!(engine.current_floor, 51);
    assert_eq!(engine.phase, RunPhase::Victory);
}

#[test]
fn emerald_elite_single_buff_regen_and_emerald_key_suppress() {
    let mut seen_buffs = [false; 4];
    for seed in 0..64u64 {
        let mut engine = FullRunEngine::new(seed);
        engine.set_keys(false, false, false);
        let flame_idx = engine.flame_elite_node_idx.expect("flame elite must exist in Act 1");
        engine.select_map_node(flame_idx);
        let battle = engine.active_battle.as_ref().unwrap();
        let elite = battle.monsters.iter().find(|m| m.is_elite).unwrap();
        let base_m = Monster::new(&elite.name, 1.0, &mut rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(seed));
        let unbuffed_hi = match elite.name.as_str() {
            "Lagavulin" => 113,
            "GremlinNob" => 86,
            _ => 42,
        };
        let mut count = 0;
        if elite.strength > base_m.strength {
            seen_buffs[0] = true;
            count += 1;
        }
        if elite.max_hp > unbuffed_hi {
            seen_buffs[1] = true;
            count += 1;
        }
        if elite.metallicize > base_m.metallicize {
            seen_buffs[2] = true;
            count += 1;
        }
        if elite.regen > 0 {
            seen_buffs[3] = true;
            count += 1;
        }
        assert!(count <= 1, "Emerald elite must receive at most 1 buff type per battle (got {})", count);
    }
    assert!(seen_buffs[0] && seen_buffs[1] && seen_buffs[2] && seen_buffs[3], "All 4 Emerald elite buffs must be reachable: {:?}", seen_buffs);

    // Monster Regen heals at end of monster turn
    let mut g = Game::new(vec![Card::new(CardId::Defend_R, false)], vec!["Cultist".to_string()], 1.0, 1, vec![]);
    g.monsters[0].current_hp = 20;
    g.monsters[0].max_hp = 40;
    g.monsters[0].regen = 5;
    g.apply_action(ACTION_END_TURN);
    assert_eq!(g.monsters[0].current_hp, 25, "Monster regen must heal at end of monster turn");

    // Suppress future-act flame elite once Emerald key is already owned
    let mut eng = FullRunEngine::new(9);
    eng.set_keys(false, true, false);
    eng.jump_to_act(2);
    assert!(eng.flame_elite_node_idx.is_none(), "No flame elite should spawn once Emerald Key is owned");
}

#[test]
fn magic_flower_and_ectoplasm_and_calling_bell() {
    // 1. MagicFlower does NOT boost out-of-combat campfire rest or Fruit pickup
    let mut eng = FullRunEngine::new(77);
    eng.grant_relic("MagicFlower");
    eng.player.max_hp = 80;
    eng.player.current_hp = 40;
    eng.phase = RunPhase::Campfire;
    eng.execute_campfire_choice(0); // Rest: floor(80*0.30) = 24, NOT 36
    assert_eq!(eng.player.current_hp, 64, "MagicFlower must NOT boost out-of-combat Campfire Rest");

    eng.player.current_hp = 40;
    eng.grant_relic("Pear"); // Pear = +10 max_hp, +10 heal (no 1.5x out of combat)
    assert_eq!(eng.player.max_hp, 90);
    assert_eq!(eng.player.current_hp, 50);

    // Post-combat MeatOnTheBone fires BEFORE BurningBlood with MagicFlower (COMBAT phase)
    let mut eng2 = FullRunEngine::new(78);
    eng2.grant_relic("MagicFlower");
    eng2.grant_relic("MeatOnTheBone");
    let first_node = eng2.map.nodes.iter().position(|n| n.room_type == sts_rust_engine::map::RoomType::Monster).unwrap();
    eng2.select_map_node(first_node);
    // Start at HP = 35 (<= 50% of 80): MeatOnTheBone heals +18 -> 53, then BurningBlood heals +9 -> 62
    eng2.resolve_battle_end(true, 35);
    assert_eq!(eng2.player.current_hp, 62);

    // 2. Ectoplasm blocks gold everywhere
    let mut ecto = FullRunEngine::new(11);
    ecto.grant_relic("Ectoplasm");
    let g0 = ecto.gold;
    ecto.grant_relic("TinyHouse");
    assert_eq!(ecto.gold, g0, "Ectoplasm must block TinyHouse gold");
    ecto.open_treasure_chest();
    ecto.execute_treasure_choice(0);
    assert_eq!(ecto.gold, g0, "Ectoplasm must block chest gold");

    // 3. CallingBell grants CurseOfTheBell + Common + Uncommon + Rare unowned relics
    let mut bell = FullRunEngine::new(22);
    let r0 = bell.player.relics.len();
    bell.grant_relic("CallingBell");
    assert!(bell.master_deck.iter().any(|c| c.id == CardId::CurseOfTheBell));
    assert_eq!(bell.player.relics.len(), r0 + 4, "CallingBell adds itself + 3 relics");
}

#[test]
fn artifact_buffer_thorns_minions_and_legality_guards() {
    use rand_xoshiro::rand_core::SeedableRng;

    // 1. Artifact blocks Flex / SpeedPotion / PanicButton / LouseDefensive / Lagavulin / SpireShield / Chosen
    let deck = vec![
        Card::new(CardId::Flex, false),
        Card::new(CardId::PanicButton, false),
    ];
    let mut g = Game::new(deck, vec!["LouseDefensive".to_string()], 1.0, 5, vec![]);
    g.player.hand = vec![Card::new(CardId::Flex, false), Card::new(CardId::PanicButton, false)].into();
    g.player.potions[0] = Some(PotionId::SpeedPotion);
    g.player.artifact = 3;
    g.apply_action(40); // Flex (+2 Str, flex_loss=2)
    g.apply_action(40); // PanicButton (1st Artifact blocks no_block!)
    assert_eq!(g.player.no_block, 0, "Artifact must block PanicButton's NoBlock debuff");
    assert_eq!(g.player.artifact, 2);
    g.apply_action(50); // SpeedPotion (+5 Dex, dex_loss=5)
    assert_eq!(g.player.dexterity, 5);
    g.monsters[0].intent = Intent::Debuff; // LouseDefensive Spit Web would apply 2 Weak
    g.apply_action(ACTION_END_TURN);
    // flex_loss consumed 2nd Artifact (keeps +2 Str), dex_loss consumed 3rd Artifact (keeps +5 Dex)!
    assert_eq!(g.player.strength, 2);
    assert_eq!(g.player.dexterity, 5);
    assert_eq!(g.player.weak, 2); // All 3 artifacts spent on Flex, PanicButton, SpeedPotion

    // 2. Buffer applies AFTER Block
    let mut g_buf = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 5, vec![]);
    g_buf.player.block = 10;
    g_buf.player.buffer = 1;
    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(1);
    g_buf.player.take_damage_direct(8, &mut rng);
    assert_eq!(g_buf.player.block, 2);
    assert_eq!(g_buf.player.buffer, 1, "Fully blocked hit must NOT consume Buffer");
    g_buf.player.take_damage_direct(10, &mut rng);
    assert_eq!(g_buf.player.block, 0);
    assert_eq!(g_buf.player.buffer, 0, "Unblocked hit must consume Buffer and prevent HP loss");
    assert_eq!(g_buf.player.current_hp, g_buf.player.max_hp);

    // 3. Pummel stops hitting dead Spiker instead of taking phantom thorns hits
    let mut g_th = Game::new(vec![], vec!["Spiker".to_string()], 1.0, 1, vec![]);
    g_th.monsters[0].current_hp = 3;
    g_th.monsters[0].thorns = 4;
    g_th.player.block = 0;
    g_th.player.strength = 3; // Each Pummel hit deals 5 -> kills Spiker on Hit 1!
    g_th.player.hand = vec![Card::new(CardId::Pummel, false)].into();
    let hp_before = g_th.player.current_hp;
    g_th.apply_action(0);
    assert!(!g_th.monsters[0].alive);
    assert_eq!(hp_before - g_th.player.current_hp, 4, "Killing Spiker on hit 1 must only reflect thorns once");

    // 4. Feed / HandOfGreed do NOT trigger on TorchHead minion
    let mut g_min = Game::new(vec![], vec!["TorchHead".to_string()], 1.0, 1, vec![]);
    g_min.monsters[0].current_hp = 5;
    g_min.player.hand = vec![Card::new(CardId::Feed, false)].into();
    let mhp0 = g_min.player.max_hp;
    g_min.apply_action(0);
    assert!(!g_min.monsters[0].alive);
    assert_eq!(g_min.player.max_hp, mhp0, "Feed killing a minion must NOT grant Max HP");

    // 5. Illegality guard rejects unplayable Strike without energy or SmokeBomb vs Boss
    let mut g_leg = Game::new(vec![], vec!["TheGuardian".to_string()], 1.0, 1, vec![]);
    g_leg.player.energy = 0;
    g_leg.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
    g_leg.player.potions[0] = Some(PotionId::SmokeBomb);
    g_leg.apply_action(0); // Illegal 1-cost Strike at 0 energy
    assert_eq!(g_leg.player.energy, 0);
    assert_eq!(g_leg.player.hand.len(), 1);
    g_leg.apply_action(50); // Illegal SmokeBomb vs Boss
    assert_eq!(g_leg.player.potions[0], Some(PotionId::SmokeBomb));
}

#[test]
fn ismcts_terminal_value_scale_and_feed_lethal_deferral() {
    let deck = vec![Card::new(CardId::Feed, false), Card::new(CardId::Strike_R, false)];
    let mut root = Game::new(deck.clone(), vec!["Cultist".to_string()], 1.0, 3, vec![]);
    root.monsters[0].current_hp = 6;
    root.player.energy = 2;
    root.player.hand = vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Feed, false)].into();

    // Strike is 1-step lethal, but playable Feed exists against non-minion -> TurnLethalSolver defers to MCTS
    assert!(
        TurnLethalSolver::solve(&root).is_none(),
        "TurnLethalSolver must defer when playable Feed can claim permanent Max HP on non-minion"
    );

    // Plain win vs Feed win under terminal_value in [1.0, 1.5]
    let mut win_plain = root.clone();
    win_plain.victory = true;
    win_plain.monsters[0].alive = false;
    win_plain.monsters[0].current_hp = 0;

    let mut win_feed = win_plain.clone();
    win_feed.player.max_hp += 3;
    win_feed.player.current_hp += 3;

    let (v_plain, _) = terminal_value(&win_plain, &root, 1);
    let (v_feed, _) = terminal_value(&win_feed, &root, 1);
    assert!(v_plain >= 1.0 && v_plain <= 1.5);
    assert!(v_feed >= 1.0 && v_feed <= 1.5);
    assert!(v_feed > v_plain, "Feed permanent Max HP + heal gain must outscore plain lethal ({} vs {})", v_feed, v_plain);

    // Search action returns valid move inside [-1.0, 1.5]
    let mcts = RustMCTS::new(64);
    let (best_act, _dist, q, _) = mcts.search_with_outcome(&root, 42, None);
    assert!(root.valid_actions().contains(&best_act));
    assert!(q >= -1.0 && q <= 1.5);
}
