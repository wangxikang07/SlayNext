use sts_rust_engine::full_run::{FullRunEngine, RunPhase};
use sts_rust_engine::map::{DungeonMap, MapNode, RoomType};
use sts_rust_engine::shop::Shop;
use sts_rust_engine::shop_search::{enumerate_shop_bundles, enumerate_shop_bundles_with_seq};

#[test]
fn wave3_map_key_reachability_dp_detects_flame_and_multi_rest_forks() {
    // 6-node fork DAG:
    //   row 0: node 0 (Monster) -> node 2 (Elite = FLAME) -> node 4 (Rest) -> node 5 (Boss)
    //   row 0: node 1 (Monster) -> node 3 (Rest) -> node 4 (Rest) -> node 5 (Boss)
    let map = DungeonMap {
        nodes: vec![
            MapNode { idx: 0, x: 0, y: 0, room_type: RoomType::Monster, children: vec![2], parents: vec![] },
            MapNode { idx: 1, x: 1, y: 0, room_type: RoomType::Monster, children: vec![3], parents: vec![] },
            MapNode { idx: 2, x: 0, y: 1, room_type: RoomType::Elite, children: vec![4], parents: vec![0] },
            MapNode { idx: 3, x: 1, y: 1, room_type: RoomType::Rest, children: vec![4], parents: vec![1] },
            MapNode { idx: 4, x: 0, y: 2, room_type: RoomType::Rest, children: vec![5], parents: vec![2, 3] },
            MapNode { idx: 5, x: 0, y: 3, room_type: RoomType::Boss, children: vec![], parents: vec![4] },
        ],
        width: 2,
        height: 3,
        boss_node_idx: 5,
    };

    let reach = map.compute_key_reachability(Some(2));
    assert_eq!(reach[0], (true, 1, false), "left branch reaches flame + 1 pre-boss rest");
    assert_eq!(reach[1], (false, 2, false), "right branch reaches 2 rests (Recall + pre-boss rest)");
    assert_eq!(reach[2], (true, 1, false));
    assert_eq!(reach[3], (false, 2, false));
    assert_eq!(reach[4], (false, 1, false));
    assert_eq!(reach[5], (false, 0, false));

    let reach_none = map.compute_key_reachability(None);
    assert!(!reach_none[0].0 && !reach_none[1].0);
    assert_eq!(reach_none[1].1, 2);
}

#[test]
fn wave3_full_run_map_key_reachability_matches_flame_node() {
    let eng = FullRunEngine::new(202612);
    let reach = eng.map.compute_key_reachability(eng.flame_elite_node_idx);
    assert_eq!(reach.len(), eng.map.nodes.len());
    if let Some(f_idx) = eng.flame_elite_node_idx {
        assert!(reach[f_idx].0, "flame elite node must report can_reach_flame=true");
        let start_nodes = eng.next_travelable_nodes();
        assert!(
            start_nodes.iter().any(|&n| reach[n].0),
            "at least one Act start node must reach the spawned flame elite"
        );
    }
    for &n in &eng.next_travelable_nodes() {
        assert!(reach[n].1 >= 1, "start node {n} must reach at least 1 Rest site");
        assert!(reach[n].2, "start node {n} must reach a Treasure chest");
    }
}

#[test]
fn wave3_shop_bundles_purge_removes_card_under_interactive_unified_h1() {
    // Audit H1 regression: with interactive_unified = true, PURGE (action 7) in enumerate_shop_bundles
    // MUST actually reduce master_deck pool_counts[3] by 1 instead of stalling in DeckSelect!
    let mut eng = FullRunEngine::new(202613);
    eng.interactive_unified = true;
    eng.gold = 300;
    eng.phase = RunPhase::Shop;
    eng.current_shop = Some(Shop::new(&eng.player, eng.removal_count, &mut eng.rng));
    let deck_before = eng.master_deck.len() as f32;

    let bundles = enumerate_shop_bundles(&eng, 6, 4);
    assert!(bundles.len() >= 2, "300g shop should enumerate multiple bundles");
    assert_eq!(bundles[0].0, 99, "bundle 0 must always be LEAVE (action 99)");
    assert_eq!(bundles[0].1.pool_counts[3], deck_before);

    // Find the standalone depth-1 PURGE bundle (first_action == 7 with minimum pool_counts[3])
    let purge_decks: Vec<f32> = bundles
        .iter()
        .filter(|(act, _)| *act == 7)
        .map(|(_, f)| f.pool_counts[3])
        .collect();
    assert!(!purge_decks.is_empty(), "PURGE (7) must be enumerated when affordable");
    assert!(
        purge_decks.iter().any(|&cnt| cnt == deck_before - 1.0),
        "PURGE bundle under interactive_unified=true must remove 1 card (got {purge_decks:?} vs {deck_before})"
    );

    let seq_bundles = enumerate_shop_bundles_with_seq(&eng, 6, 4);
    assert_eq!(seq_bundles.len(), bundles.len());
    assert_eq!(seq_bundles[0].action_seq, vec![99]);
    for b in &seq_bundles {
        assert_eq!(b.action_seq[0], b.first_act);
        assert_eq!(b.action_seq.last().copied(), Some(99));
    }
}
