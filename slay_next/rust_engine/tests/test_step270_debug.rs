use sts_rust_engine::jni_bridge::parse_snapshot_json_with_prior;
use sts_rust_engine::game::Game;
use sts_rust_engine::mcts::RustMCTS;

#[test]
fn test_debug_step270_search() {
    let json_data = include_str!("fixtures/step270_raw.json");
    let (state, prior) = parse_snapshot_json_with_prior(json_data).expect("parse failed");

    println!("State parsed successfully!");
    println!("Player HP: {}/{}, block: {}, energy: {}", state.player.hp, state.player.max_hp, state.player.block, state.player.energy);
    println!("Hand len: {}, draw len: {}, discard len: {}", state.hand.len(), state.draw_pool.len(), state.discard.len());
    for (i, c) in state.hand.iter().enumerate() {
        println!("  Hand[{}]: {} (cost: {:?})", i, c.id, c.cost);
    }
    for (i, m) in state.monsters.iter().enumerate() {
        println!("  Monster[{}]: {} HP:{}/{} Intent:{} Dmg:{}x{}", i, m.name, m.hp, m.max_hp, m.intent, m.intent_damage, m.intent_hits);
    }

    let game = Game::from_sync_state(&state, 0);
    println!("Game valid actions: {:?}", game.valid_actions());

    let num_dets = if state.draw_pool.len() >= 2 { 3 } else { 1 };
    let mcts = RustMCTS::new(100);

    let mut all_acts = Vec::with_capacity(num_dets);
    let mut all_dists = Vec::with_capacity(num_dets);
    let mut all_qs = Vec::with_capacity(num_dets);
    let mut all_survived = Vec::with_capacity(num_dets);

    let mut exact_prior = vec![0.0f32; 76];
    exact_prior[0] = 0.1794;
    exact_prior[1] = 0.1469;
    exact_prior[12] = 0.1794;
    exact_prior[13] = 0.1469;
    exact_prior[41] = 0.1585;
    exact_prior[42] = 0.1677;
    exact_prior[75] = 0.0213;
    let prior_ref = Some(exact_prior.as_slice());

    for d in 0..num_dets {
        let game = Game::from_sync_state(&state, d as u64);
        let d_seed = state.search_seed(d as u64).wrapping_add(10007);
        let (act, dist, q, survived) = mcts.search_with_outcome(&game, d_seed, prior_ref);
        println!("Determinization {}: act={}, q={:.4}, survived={}", d, act, q, survived);
        for (a, &p) in dist.iter().enumerate() {
            if p > 0.001 {
                println!("  Det {} Action {:2}: prob={:.4}", d, a, p);
            }
        }
        all_acts.push(act);
        all_dists.push(dist);
        all_qs.push(q);
        all_survived.push(survived);
    }

    let grounded_act = all_acts.first().copied().unwrap_or(75);

    let best_act = if num_dets <= 1 {
        grounded_act
    } else {
        let incoming_threat: i32 = state.monsters.iter()
            .filter(|m| m.alive && m.hp > 0)
            .map(|m| m.intent_damage * m.intent_hits.max(1))
            .sum();
        let unblocked_threat = (incoming_threat - state.player.block).max(0);
        let lambda_risk = if unblocked_threat > 0 { 0.40f32 } else { 0.15f32 };
        println!("incoming_threat={}, unblocked_threat={}, lambda_risk={}", incoming_threat, unblocked_threat, lambda_risk);

        let mut best_candidate = grounded_act;
        let mut best_score = -1e9f32;

        for a in 0..76 {
            let total_p: f32 = all_dists.iter().map(|d| d[a]).sum();
            if total_p < 1e-5 {
                continue;
            }

            let mean_p = total_p / (num_dets as f32);
            let var_p = all_dists.iter()
                .map(|d| (d[a] - mean_p).powi(2))
                .sum::<f32>() / (num_dets as f32);
            let std_p = var_p.sqrt();
            let robust_score = mean_p - lambda_risk * std_p;
            println!("Action {:2} robust score: {:.4} (mean={:.4}, std={:.4})", a, robust_score, mean_p, std_p);

            if robust_score > best_score || (robust_score == best_score && all_dists[0][a] > all_dists[0][best_candidate]) {
                best_score = robust_score;
                best_candidate = a;
            }
        }
        best_candidate
    };

    println!("\n=> FINAL JNI BEST ACT: {}", best_act);
}
