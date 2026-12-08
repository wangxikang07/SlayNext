//! JNI Bridge for direct native in-process search from Java Mod.
//! Eliminates socket IPC overhead and port 18080 contention across parallel instances.
//! std::panic::catch_unwind prevents any panics from propagating into JVM.

use crate::game::{Game, ACTION_SPACE_SIZE, ACTION_END_TURN, OBS_DIM};
use crate::mcts::RustMCTS;
use crate::preview::{CombatRunContext, UNIFIED_TOK_FEAT_DIM};
use crate::sync::{
    parse_card_token_with_cost, SyncBattleState, SyncCard, SyncMonster, SyncPlayer, SyncRngChannel,
    SyncRngState,
};
use jni_sys::{jclass, jfloat, jfloatArray, jint, jintArray, jlong, jobject, jstring, JNIEnv};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::catch_unwind;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

fn map_monster_name(name: &str) -> &str {
    match name {
        "Jaw Worm" => "JawWorm",
        "Gremlin Nob" => "GremlinNob",
        "Slime Boss" => "SlimeBoss",
        "The Guardian" => "TheGuardian",
        // Champ.java ID = "Champ" (only the display name carries "The"); the spaced
        // spelling is accepted too so a NAME-shaped snapshot still hydrates the
        // whole state machine (misc_info included).
        "The Champ" => "Champ",
        "Book of Stabbing" => "BookOfStabbing",
        "Gremlin Leader" => "GremlinLeader",
        "Bronze Automaton" => "BronzeAutomaton",
        "The Collector" => "TheCollector",
        "Torch Head" => "TorchHead",
        "Orb Walker" => "OrbWalker",
        "Writhing Mass" => "WrithingMass",
        "Spire Growth" => "SpireGrowth",
        "Giant Head" => "GiantHead",
        "Time Eater" => "TimeEater",
        "Awakened One" => "AwakenedOne",
        "ShelledParasite" => "Shelled Parasite",
        "Snake Plant" => "SnakePlant",
        "Spheric Guardian" => "SphericGuardian",
        "Fungi Beast" => "FungiBeast",
        // LouseNormal.java / LouseDefensive.java declare ID = "FuzzyLouseNormal" /
        // "FuzzyLouseDefensive", which is what the live snapshot carries. Without
        // this mapping the injected louse keeps a name the engine's HP table and
        // misc_info arms never match, so the rolled biteDamage would be dropped.
        "FuzzyLouseNormal" => "LouseNormal",
        "FuzzyLouseDefensive" => "LouseDefensive",
        "Spire Shield" => "SpireShield",
        "Spire Spear" => "SpireSpear",
        other => other,
    }
}

pub fn parse_snapshot_json(json_str: &str) -> Result<SyncBattleState, String> {
    parse_snapshot_json_with_prior(json_str).map(|(s, _)| s)
}

pub fn parse_snapshot_json_with_prior(json_str: &str) -> Result<(SyncBattleState, Option<Vec<f32>>), String> {
    let root: serde_json::Value =
        serde_json::from_str(json_str).map_err(|e| format!("JSON parse error: {}", e))?;

    let combat = root
        .get("combat_state")
        .or_else(|| root.get("snap"))
        .unwrap_or(&root);

    // Player
    let player_val = combat.get("player").unwrap_or(combat);
    let hp = player_val
        .get("current_hp")
        .or_else(|| player_val.get("hp"))
        .and_then(|v| v.as_i64())
        .unwrap_or(80) as i32;
    let max_hp = player_val
        .get("max_hp")
        .or_else(|| player_val.get("max"))
        .and_then(|v| v.as_i64())
        .unwrap_or(80) as i32;
    let block = player_val
        .get("block")
        .and_then(|v| v.as_i64())
        .unwrap_or(0) as i32;
    let energy = player_val
        .get("energy")
        .or_else(|| combat.get("energy"))
        .or_else(|| root.get("energy"))
        .and_then(|v| v.as_i64())
        .unwrap_or(3) as i32;
    let max_energy = combat
        .get("energy_per_turn")
        .or_else(|| root.get("energy_max"))
        .and_then(|v| v.as_i64())
        .unwrap_or(3) as i32;

    let mut powers = Vec::new();
    if let Some(pows) = player_val.get("powers").or_else(|| combat.get("powers")) {
        if let Some(arr) = pows.as_array() {
            for p in arr {
                if let Some(obj) = p.as_object() {
                    let id = obj.get("id").or_else(|| obj.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                    let amt = obj.get("amount").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
                    powers.push((id.to_string(), amt));
                }
            }
        } else if let Some(obj) = pows.as_object() {
            for (k, v) in obj {
                let amt = v.as_i64().unwrap_or(1) as i32;
                powers.push((k.clone(), amt));
            }
        }
    }
    if let Some(cp) = combat
        .get("cards_played_this_turn")
        .or_else(|| root.get("cards_played_this_turn"))
        .and_then(|v| v.as_i64())
    {
        powers.push(("CardsPlayedThisTurn".to_string(), cp as i32));
    }
    if let Some(td) = combat
        .get("times_damaged")
        .or_else(|| root.get("times_damaged"))
        .and_then(|v| v.as_i64())
    {
        powers.push(("TimesDamaged".to_string(), td as i32));
    }

    // Relics
    let mut relics = Vec::new();
    if let Some(rels) = root.get("relics").or_else(|| combat.get("relics")) {
        if let Some(arr) = rels.as_array() {
            for r in arr {
                if let Some(s) = r.as_str() {
                    relics.push(s.to_string());
                } else if let Some(obj) = r.as_object() {
                    let id = obj.get("id").or_else(|| obj.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                    let cnt = obj.get("counter").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
                    if cnt >= 0 {
                        relics.push(format!(r#"{{"id":"{}","counter":{}}}"#, id, cnt));
                    } else {
                        relics.push(id.to_string());
                    }
                }
            }
        }
    }

    // Potions
    let mut potions = Vec::new();
    if let Some(pots) = root.get("potions").or_else(|| combat.get("potions")) {
        if let Some(arr) = pots.as_array() {
            for p in arr {
                if let Some(s) = p.as_str() {
                    if s == "Potion Slot" || s == "PotionSlot" || s == "slot" || s.is_empty() {
                        potions.push(None);
                    } else {
                        potions.push(Some(s.to_string()));
                    }
                } else if let Some(obj) = p.as_object() {
                    let id = obj.get("id").and_then(|v| v.as_str()).unwrap_or("");
                    if id == "Potion Slot" || id == "PotionSlot" || id == "slot" || id.is_empty() {
                        potions.push(None);
                    } else {
                        potions.push(Some(id.to_string()));
                    }
                }
            }
        }
    }
    while potions.len() < 5 {
        potions.push(None);
    }
    potions.truncate(5);

    let player = SyncPlayer {
        hp,
        max_hp,
        block,
        energy,
        max_energy,
        powers,
        potions,
        relics,
    };

    // Cards helper
    let parse_cards = |key_arr: &[&str], costs_key: Option<&str>| -> Vec<SyncCard> {
        let mut out = Vec::new();
        let arr = key_arr
            .iter()
            .find_map(|k| combat.get(*k).and_then(|v| v.as_array()));
        let costs = costs_key.and_then(|ck| combat.get(ck).and_then(|v| v.as_array()));

        if let Some(arr) = arr {
            for (i, c) in arr.iter().enumerate() {
                let cost_override = costs
                    .and_then(|cs| cs.get(i))
                    .and_then(|cv| cv.as_i64())
                    .map(|v| v as i32);

                if let Some(s) = c.as_str() {
                    out.push(parse_card_token_with_cost(s, cost_override));
                } else if let Some(obj) = c.as_object() {
                    let id = obj.get("id").or_else(|| obj.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                    let upg = obj.get("upgrades").and_then(|v| v.as_i64()).unwrap_or(0);
                    let token = if upg > 0 { format!("{}+{}", id, upg) } else { id.to_string() };
                    let obj_cost = obj.get("cost").and_then(|v| v.as_i64()).map(|v| v as i32);
                    let mut sc = parse_card_token_with_cost(&token, obj_cost.or(cost_override));
                    sc.misc = obj.get("misc").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                    out.push(sc);
                }
            }
        }
        out
    };

    let hand = parse_cards(&["hand"], Some("hand_costs"));
    let draw_pool = parse_cards(&["draw_pile", "draw"], Some("draw_costs"));
    let discard = parse_cards(&["discard_pile", "discard"], Some("discard_costs"));
    let exhaust = parse_cards(&["exhaust_pile", "exhaust"], Some("exhaust_costs"));

    // Monsters
    let mut monsters = Vec::new();
    let mut monster_misc: Vec<i32> = Vec::new();
    if let Some(m_arr) = combat.get("monsters").and_then(|v| v.as_array()) {
        for m_val in m_arr.iter().take(5) {
            if let Some(m) = m_val.as_object() {
                let raw_name = m.get("id").or_else(|| m.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                let name = map_monster_name(raw_name).to_string();
                let cur_hp = m.get("current_hp").or_else(|| m.get("hp")).and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let max_hp_m = m.get("max_hp").or_else(|| m.get("max")).and_then(|v| v.as_i64()).unwrap_or(cur_hp.max(1) as i64) as i32;
                let m_block = m.get("block").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let is_gone = m.get("is_gone").and_then(|v| v.as_bool()).unwrap_or(false);
                let half_dead = m.get("half_dead").and_then(|v| v.as_bool()).unwrap_or(false);
                let alive = cur_hp > 0 && !is_gone && !half_dead;

                let intent = m.get("intent").and_then(|v| v.as_str()).unwrap_or("UNKNOWN").to_string();
                let intent_dmg = m.get("intent_dmg").or_else(|| m.get("intent_damage")).and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let intent_hits = m.get("intent_hits").and_then(|v| v.as_i64()).unwrap_or(if intent_dmg > 0 { 1 } else { 0 }) as i32;
                let intent_block = m.get("intent_block").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let intent_slimed = m.get("intent_slimed").and_then(|v| v.as_i64()).unwrap_or(0) as i32;

                let mut m_powers = Vec::new();
                let mut stasis_card: Option<SyncCard> = None;
                if let Some(mpows) = m.get("powers") {
                    if let Some(arr) = mpows.as_array() {
                        for p in arr {
                            if let Some(obj) = p.as_object() {
                                let pid = obj.get("id").or_else(|| obj.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                                let amt = obj.get("amount").and_then(|v| v.as_i64()).unwrap_or(1) as i32;
                                m_powers.push((pid.to_string(), amt));
                                if let Some(sc_obj) = obj.get("card").and_then(|v| v.as_object()) {
                                    let cid = sc_obj.get("id").or_else(|| sc_obj.get("name")).and_then(|v| v.as_str()).unwrap_or("");
                                    if !cid.is_empty() {
                                        let upg = sc_obj.get("upgrades").and_then(|v| v.as_i64()).unwrap_or(0);
                                        let tok = if upg > 0 { format!("{}+{}", cid, upg) } else { cid.to_string() };
                                        let c_cost = sc_obj.get("cost").and_then(|v| v.as_i64()).map(|v| v as i32);
                                        let mut sc = parse_card_token_with_cost(&tok, c_cost);
                                        sc.misc = sc_obj.get("misc").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                                        stasis_card = Some(sc);
                                    }
                                }
                            }
                        }
                    } else if let Some(obj) = mpows.as_object() {
                        for (k, v) in obj {
                            let amt = v.as_i64().unwrap_or(1) as i32;
                            m_powers.push((k.clone(), amt));
                        }
                    }
                }
                // Per-monster live-state telemetry (BossSnapshotBuilder
                // .getMonsterMiscInfo): 0 when the monster reports nothing.
                let misc_info = m.get("misc_info").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                // The live move byte and the previous one. -1 means "the game did
                // not report it" (older dumps / non-boss monsters), which keeps the
                // parser compatible with snapshots that omit the fields.
                let move_id = m.get("move_id").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
                let last_move_id = m.get("last_move_id").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;
                let second_last_move_id = m.get("second_last_move_id").and_then(|v| v.as_i64()).unwrap_or(-1) as i32;

                monsters.push(SyncMonster {
                    name,
                    hp: cur_hp,
                    max_hp: max_hp_m,
                    block: m_block,
                    alive,
                    intent,
                    intent_damage: intent_dmg,
                    intent_hits,
                    intent_block,
                    intent_slimed,
                    powers: m_powers,
                    move_id,
                    last_move_id,
                    second_last_move_id,
                    stasis_card,
                });
                monster_misc.push(misc_info);
            }
        }
    }

    let turn = combat.get("turn").or_else(|| root.get("turn")).and_then(|v| v.as_i64()).unwrap_or(1) as i32;
    let rng_seed = root.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    let floor = root.get("floor").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
    let act = root.get("act").and_then(|v| v.as_i64()).unwrap_or(if floor <= 16 { 1 } else if floor <= 33 { 2 } else if floor <= 50 { 3 } else { 4 }) as i32;
    let is_hard_or_boss = root.get("is_hard_or_boss").and_then(|v| v.as_bool());
    let floors_to_boss = root.get("floors_to_boss").and_then(|v| v.as_f64()).map(|f| f as f32);
    let flip_horizontal = player_val
        .get("flip_horizontal")
        .or_else(|| combat.get("flip_horizontal"))
        .or_else(|| root.get("flip_horizontal"))
        .and_then(|v| v.as_bool());
    let player_facing = player_val
        .get("player_facing")
        .or_else(|| combat.get("player_facing"))
        .or_else(|| root.get("player_facing"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .or_else(|| flip_horizontal.map(|fh| if fh { 0 } else { 1 }));
    let prior = root
        .get("prior")
        .or_else(|| root.get("policy_prior"))
        .or_else(|| combat.get("prior"))
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                .collect::<Vec<f32>>()
        });

    let rng_state = parse_rngs(combat);
    let ascension_level = root
        .get("ascension_level")
        .and_then(|v| v.as_u64())
        .unwrap_or(0)
        .min(20) as u8;

    Ok((
        SyncBattleState {
            player,
            hand,
            draw_pool,
            discard,
            exhaust,
            monsters,
            monster_misc,
            rng_state,
            turn,
            rng_seed,
            floor,
            act,
            is_hard_or_boss,
            floors_to_boss,
            player_facing,
            ascension_level,
        },
        prior,
    ))
}

/// Parse one `rngJson` object: `{"counter":N,"seed0":"<unsigned decimal>","seed1":"..."}`.
/// `Long.toUnsignedString` on the Java side means the seeds may exceed i64::MAX,
/// hence the u64 parse of the decimal string.
fn parse_rng_channel(v: &serde_json::Value) -> SyncRngChannel {
    let counter = v.get("counter").and_then(|c| c.as_i64()).unwrap_or(0);
    let seed0 = v
        .get("seed0")
        .and_then(|s| s.as_str())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let seed1 = v
        .get("seed1")
        .and_then(|s| s.as_str())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(0);
    SyncRngChannel { counter, seed0, seed1 }
}

/// Parse `combat_state.rngs` (audit §1.5: the Rust side used to ignore it, so the
/// on-device search seeded itself purely from `Settings.seed`).
fn parse_rngs(combat: &serde_json::Value) -> Option<SyncRngState> {
    let v = combat.get("rngs")?;
    if !v.is_object() {
        return None;
    }
    Some(SyncRngState {
        ai: parse_rng_channel(v.get("ai").unwrap_or(v)),
        card_random: parse_rng_channel(v.get("card_random").unwrap_or(v)),
        misc: parse_rng_channel(v.get("misc").unwrap_or(v)),
        monster_hp: parse_rng_channel(v.get("monster_hp").unwrap_or(v)),
        potion: parse_rng_channel(v.get("potion").unwrap_or(v)),
        shuffle: parse_rng_channel(v.get("shuffle").unwrap_or(v)),
    })
}

unsafe fn jstring_to_string(env: *mut JNIEnv, j_str: jstring) -> Option<String> {
    if j_str.is_null() {
        return None;
    }
    let get_str = (**env).GetStringUTFChars?;
    let release_str = (**env).ReleaseStringUTFChars?;
    let chars: *const c_char = get_str(env, j_str, std::ptr::null_mut());
    if chars.is_null() {
        return None;
    }
    let s = CStr::from_ptr(chars).to_string_lossy().into_owned();
    release_str(env, j_str, chars);
    Some(s)
}

unsafe fn string_to_jstring(env: *mut JNIEnv, s: &str) -> jstring {
    let new_str = match (**env).NewStringUTF {
        Some(f) => f,
        None => return std::ptr::null_mut(),
    };
    let c_str = match CString::new(s) {
        Ok(cs) => cs,
        Err(_) => return std::ptr::null_mut(),
    };
    new_str(env, c_str.as_ptr())
}

// Not #[no_mangle]: this is a Rust-internal helper (called from jni_bridge and
// py_binding), and the attribute was leaking a Rust-ABI symbol out of the cdylib.
// The only symbols the shared library is allowed to export are the four
// Java_com_stsai_SearchClient_* entry points (tests/test_jni_exports.py pins them).
pub fn search_sync_state(
    state: &SyncBattleState,
    prior: Option<&[f32]>,
    simulations: usize,
) -> (usize, Vec<f32>, f32, bool, usize, bool) {
    let hide_intents = state.hides_enemy_intents();
    let num_dets = if state.draw_pool.len() >= 2 || hide_intents { 3 } else { 1 };
    let n_sims = simulations.max(1);
    let sims_per_det = n_sims;
    let mcts = RustMCTS::new(sims_per_det);

    let mut all_acts = Vec::with_capacity(num_dets);
    let mut all_dists = Vec::with_capacity(num_dets);
    let mut all_qs = Vec::with_capacity(num_dets);
    let mut all_survived = Vec::with_capacity(num_dets);

    for d in 0..num_dets {
        let game = Game::from_sync_state(state, d as u64);
        let d_seed = state.search_seed(d as u64).wrapping_add(10007);
        let (act, dist, q, survived) = mcts.search_with_outcome(&game, d_seed, prior);
        all_acts.push(act);
        all_dists.push(dist);
        all_qs.push(q);
        all_survived.push(survived);
    }

    let grounded_act = all_acts.first().copied().unwrap_or(ACTION_END_TURN);

    let best_act = if num_dets <= 1 {
        grounded_act
    } else {
        let base_game = Game::from_sync_state(state, 0);
        let incoming_threat = crate::mcts::compute_observable_incoming_threat(&base_game);
        let unblocked_threat = (incoming_threat - state.player.block).max(0);
        let lambda_risk = if base_game.hides_enemy_intents() || unblocked_threat > 0 { 0.40f32 } else { 0.15f32 };

        let mut best_candidate = grounded_act;
        let mut best_score = -1e9f32;

        for a in 0..ACTION_SPACE_SIZE {
            let total_p: f32 = all_dists.iter().map(|d| d[a]).sum();
            if total_p < 1e-5 {
                continue;
            }

            let mean_p = total_p / (num_dets as f32);
            let var_p = all_dists
                .iter()
                .map(|d| (d[a] - mean_p).powi(2))
                .sum::<f32>() / (num_dets as f32);
            let std_p = var_p.sqrt();
            let robust_score = mean_p - lambda_risk * std_p;

            if robust_score > best_score
                || (robust_score == best_score && all_dists[0][a] > all_dists[0][best_candidate])
            {
                best_score = robust_score;
                best_candidate = a;
            }
        }
        best_candidate
    };

    let mut counts = [0usize; ACTION_SPACE_SIZE];
    for &a in &all_acts {
        if a < ACTION_SPACE_SIZE {
            counts[a] += 1;
        }
    }
    let best_vote = counts[best_act];
    let vote_agrees = best_vote * 2 > num_dets;

    let mut agg_dist = vec![0.0f32; ACTION_SPACE_SIZE];
    for dist in &all_dists {
        for a in 0..ACTION_SPACE_SIZE {
            agg_dist[a] += dist[a] / (num_dets as f32);
        }
    }

    let max_q = all_qs.iter().sum::<f32>() / (num_dets as f32);
    let is_survived = all_survived.iter().filter(|&&s| s).count() > num_dets / 2;

    (best_act, agg_dist, max_q, is_survived, num_dets, vote_agrees)
}

pub fn run_native_search(json_str: &str, simulations: i32) -> String {
    let t0 = Instant::now();
    let (state, prior) = match parse_snapshot_json_with_prior(json_str) {
        Ok(s) => s,
        Err(e) => {
            return format!(r#"{{"ok":false,"status":"error","action_id":-1,"error":"{}"}}"#, e);
        }
    };

    let (best_act, _, max_q, is_survived, num_dets, vote_agrees) =
        search_sync_state(&state, prior.as_deref(), simulations as usize);
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    format!(
        r#"{{"ok":true,"status":"ok","action_id":{},"command":"ACTION {}","desc":"Native JNI Rust MCTS action {}","val":{:.4},"survived":{},"latency_ms":{:.2},"dets":{},"vote_agrees":{}}}"#,
        best_act, best_act, best_act, max_q, is_survived, latency_ms, num_dets, vote_agrees
    )
}

// ---------------------------------------------------------------------------
// Flat search (2026-10-30): same leaf evaluator, a different budget shape.
//
// The tree arm above spends its simulations on a PUCT tree with three
// determinizations and a risk-averse vote. The flat arm gives every root action
// an equal share of the simulations, plays each one greedily out to a real
// ending, and averages the terminal value. Both arms were measured on the
// trainer over the same 100 fixed seeds and the same weights: flat scored +8.06
// floors (95% CI +5.42..+10.70, paired t=5.98, act3 clear 30 vs 13, McNemar
// p=0.0005). The structure was the missing piece, not the weights.
//
// Kept as an opt-in JNI entry point (SearchClient.nativeSearchFlat, enabled with
// -Dstsai.search.flat=1) so the default device path is unchanged until the
// instrument has been measured on the real client.
// ---------------------------------------------------------------------------

/// Play-out horizon, matching the trainer's rollout depth (mcts.rs
/// MAX_ROLLOUT_TURNS / MAX_ROLLOUT_STEPS).
pub const FLAT_HORIZON_TURNS: i32 = 25;
pub const FLAT_HORIZON_STEPS: usize = 200;
/// search_value.VALUE_CLIP on the trainer. Real terminals live inside it; the
/// clip only stops one ended rollout from dominating a sample mean.
const FLAT_VALUE_CLIP: (f32, f32) = (-1.0, 1.5);

/// Flat roll-out search over the same determinizations the tree arm uses.
/// Returns (best action, its mean terminal value, determinizations, vote agrees).
pub fn search_sync_state_flat(
    state: &SyncBattleState,
    simulations: usize,
) -> (usize, f32, usize, bool) {
    let hide_intents = state.hides_enemy_intents();
    let num_dets = if state.draw_pool.len() >= 2 || hide_intents { 3 } else { 1 };
    let n_sims = simulations.max(1);

    let mut sum = [0f64; ACTION_SPACE_SIZE];
    let mut cnt = [0usize; ACTION_SPACE_SIZE];

    let mut per_det: Vec<usize> = Vec::with_capacity(num_dets);
    for d in 0..num_dets {
        let game = Game::from_sync_state(state, d as u64);
        let d_seed = state.search_seed(d as u64).wrapping_add(10007);
        let leaves = crate::mcts::rollout_leaves(
            &game,
            n_sims,
            FLAT_HORIZON_TURNS,
            FLAT_HORIZON_STEPS,
            d_seed,
            true,
        );

        let mut det_sum = [0f64; ACTION_SPACE_SIZE];
        let mut det_cnt = [0usize; ACTION_SPACE_SIZE];
        for leaf in &leaves {
            if leaf.action >= ACTION_SPACE_SIZE {
                continue;
            }
            let raw = leaf.terminal.unwrap_or(0.0);
            // An unresolved rollout counts as its neutral 0.0, exactly like
            // leaf_decision(prefer_terminal=True) does on the trainer.
            let v = raw.clamp(FLAT_VALUE_CLIP.0, FLAT_VALUE_CLIP.1) as f64;
            sum[leaf.action] += v;
            cnt[leaf.action] += 1;
            det_sum[leaf.action] += v;
            det_cnt[leaf.action] += 1;
        }

        let mut det_best = ACTION_END_TURN;
        let mut det_q = f64::NEG_INFINITY;
        for a in 0..ACTION_SPACE_SIZE {
            if det_cnt[a] == 0 {
                continue;
            }
            let mean = det_sum[a] / det_cnt[a] as f64;
            if mean > det_q {
                det_q = mean;
                det_best = a;
            }
        }
        per_det.push(det_best);
    }

    // argmax of the mean terminal value; ties prefer more samples, then the
    // lower action id, so a given snapshot always yields the same answer.
    let mut best = ACTION_END_TURN;
    let mut best_mean = f64::NEG_INFINITY;
    let mut best_cnt = 0usize;
    for a in 0..ACTION_SPACE_SIZE {
        if cnt[a] == 0 {
            continue;
        }
        let mean = sum[a] / cnt[a] as f64;
        if mean > best_mean
            || (mean == best_mean && (cnt[a] > best_cnt || (cnt[a] == best_cnt && a < best)))
        {
            best_mean = mean;
            best_cnt = cnt[a];
            best = a;
        }
    }

    // A state with no legal action yields no leaves at all; report a finite 0.0
    // rather than -inf, which is not valid JSON and would poison the Mod parser.
    if best_cnt == 0 {
        best = ACTION_END_TURN;
        best_mean = 0.0;
    }

    let agree = per_det.iter().filter(|&&a| a == best).count();
    let vote_agrees = agree * 2 > num_dets;

    (best, best_mean as f32, num_dets, vote_agrees)
}

pub fn run_native_search_flat(json_str: &str, simulations: i32) -> String {
    let t0 = Instant::now();
    let state = match parse_snapshot_json(json_str) {
        Ok(s) => s,
        Err(e) => {
            return format!(r#"{{"ok":false,"status":"error","action_id":-1,"error":"{}"}}"#, e);
        }
    };

    let (best_act, best_q, num_dets, vote_agrees) =
        search_sync_state_flat(&state, simulations.max(1) as usize);
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    format!(
        r#"{{"ok":true,"status":"ok","action_id":{},"command":"ACTION {}","desc":"Native JNI flat rollout action {}","val":{:.4},"survived":{},"latency_ms":{:.2},"dets":{},"vote_agrees":{},"mode":"flat"}}"#,
        best_act,
        best_act,
        best_act,
        best_q,
        best_q > 0.0,
        latency_ms,
        num_dets,
        vote_agrees
    )
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeSearchFlat(
    env: *mut JNIEnv,
    _class: jclass,
    snapshot_json: jstring,
    simulations: jint,
) -> jstring {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let json_str = match jstring_to_string(env, snapshot_json) {
            Some(s) => s,
            None => {
                return format!(
                    r#"{{"ok":false,"status":"error","action_id":-1,"error":"Null or invalid JNI String"}}"#
                );
            }
        };

        run_native_search_flat(&json_str, simulations)
    }));

    let response_str = match result {
        Ok(s) => s,
        Err(_) => r#"{"ok":false,"status":"error","action_id":-1,"error":"Rust flat search caught panic"}"#.to_string(),
    };

    string_to_jstring(env, &response_str)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeSearch(
    env: *mut JNIEnv,
    _class: jclass,
    snapshot_json: jstring,
    simulations: jint,
) -> jstring {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let json_str = match jstring_to_string(env, snapshot_json) {
            Some(s) => s,
            None => {
                return format!(
                    r#"{{"ok":false,"status":"error","action_id":-1,"error":"Null or invalid JNI String"}}"#
                );
            }
        };

        run_native_search(&json_str, simulations)
    }));

    let response_str = match result {
        Ok(s) => s,
        Err(_) => r#"{"ok":false,"status":"error","action_id":-1,"error":"Rust search caught panic"}"#.to_string(),
    };

    string_to_jstring(env, &response_str)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativePlan(
    env: *mut JNIEnv,
    _class: jclass,
    snapshot_json: jstring,
) -> jstring {
    let t0 = Instant::now();

    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let json_str = match jstring_to_string(env, snapshot_json) {
            Some(s) => s,
            None => {
                return format!(r#"{{"ok":false,"status":"error","error":"Null or invalid JNI String"}}"#);
            }
        };

        let state = match parse_snapshot_json(&json_str) {
            Ok(s) => s,
            Err(e) => {
                return format!(r#"{{"ok":false,"status":"error","error":"{}"}}"#, e);
            }
        };

        let game = Game::from_sync_state(&state, 0);
        let plans = crate::turn_planner::TurnSequencePlanner::plan_pareto(&game, 16, 8);

        let mut plan_items = Vec::new();
        for p in &plans {
            let acts_json = format!("[{}]", p.actions.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(","));
            plan_items.push(format!(
                r#"{{"first_action":{},"actions":{},"has_power":{},"delta_hp":{},"effective_block":{},"delta_damage":{},"kills":{},"potions_used":{},"terminal":{}}}"#,
                p.first_action,
                acts_json,
                p.has_power,
                p.outcome.delta_hp,
                p.outcome.effective_block,
                p.outcome.delta_damage,
                p.outcome.kills,
                p.outcome.potions_used,
                p.terminal
            ));
        }

        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        format!(
            r#"{{"ok":true,"status":"ok","count":{},"latency_ms":{:.2},"plans":[{}]}}"#,
            plans.len(),
            latency_ms,
            plan_items.join(",")
        )
    }));

    let response_str = match result {
        Ok(s) => s,
        Err(_) => r#"{"ok":false,"status":"error","error":"Rust plan caught panic"}"#.to_string(),
    };

    string_to_jstring(env, &response_str)
}

pub const DIRECT_REQ_MAGIC_V2: u32 = 0x5354_5332; // "STS2"
pub const DIRECT_RESP_MAGIC_V2: u32 = 0x5354_5352; // "STSR"
pub const DIRECT_HEADER_BYTES: usize = 68;
pub const DIRECT_RESP_HEADER_BYTES: usize = 24;

const FLAG_FLAT_MODE: u8 = 0x01;
const FLAG_HAS_PRIOR: u8 = 0x02;
const FLAG_HAS_RNG_STATE: u8 = 0x04;
const FLAG_HAS_IS_HARD_OR_BOSS: u8 = 0x08;
const FLAG_IS_HARD_OR_BOSS_VAL: u8 = 0x10;
const FLAG_HAS_FLOORS_TO_BOSS: u8 = 0x20;
const FLAG_HAS_PLAYER_FACING: u8 = 0x40;
const FLAG_HAS_V2_EXT: u8 = 0x80;

const CARD_COST_NONE: i32 = -99;

struct BinaryCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinaryCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| "cursor overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!("truncated direct buffer at offset {} (need {} bytes, len {})", self.pos, n, self.buf.len()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn peek_i32(&self) -> Option<i32> {
        let end = self.pos.checked_add(4)?;
        if end > self.buf.len() {
            return None;
        }
        let s = &self.buf[self.pos..end];
        Some(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let s = self.take(2)?;
        Ok(i16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let s = self.take(4)?;
        Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let s = self.take(8)?;
        Ok(i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let s = self.take(4)?;
        Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn read_str(&mut self, max_bytes: usize) -> Result<String, String> {
        let len = self.read_u16()? as usize;
        if len > max_bytes {
            return Err(format!("string length {} exceeds max {}", len, max_bytes));
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(|s| s.to_string())
            .map_err(|e| format!("invalid utf8 string in direct buffer: {}", e))
    }
}

pub fn parse_direct_request(
    req_bytes: &[u8],
) -> Result<(SyncBattleState, Option<Vec<f32>>, usize, bool), String> {
    let (state, prior, sims, flat_mode, _) = parse_direct_request_ex(req_bytes)?;
    Ok((state, prior, sims, flat_mode))
}

#[allow(clippy::type_complexity)]
pub fn parse_direct_request_ex(
    req_bytes: &[u8],
) -> Result<
    (
        SyncBattleState,
        Option<Vec<f32>>,
        usize,
        bool,
        Option<CombatRunContext>,
    ),
    String,
> {
    if req_bytes.len() < DIRECT_HEADER_BYTES {
        return Err(format!("direct req buffer too small ({} < {})", req_bytes.len(), DIRECT_HEADER_BYTES));
    }
    let mut hdr = BinaryCursor::new(req_bytes);
    let magic = hdr.read_u32()?;
    if magic != DIRECT_REQ_MAGIC_V2 {
        return Err(format!("unsupported direct magic 0x{:08x}", magic));
    }
    let payload_bytes = hdr.read_u32()? as usize;
    if payload_bytes < DIRECT_HEADER_BYTES || payload_bytes > req_bytes.len() {
        return Err(format!("invalid payload_bytes {} (cap {})", payload_bytes, req_bytes.len()));
    }

    let mut cur = BinaryCursor::new(&req_bytes[..payload_bytes]);
    cur.pos = 8; // skip magic + payload_bytes already validated
    let version = cur.read_u8()?;
    if version != 2 && version != 3 {
        return Err(format!("unsupported direct version {}", version));
    }
    let flags = cur.read_u8()?;
    let ascension_level = (cur.read_u16()? as u8).min(20);
    let simulations = cur.read_i32()?.max(1) as usize;
    let rng_seed = cur.read_u64()?;
    let floor = cur.read_i32()?;
    let act = cur.read_i32()?;
    let turn = cur.read_i32()?;
    let floors_to_boss_val = cur.read_f32()?;
    let player_facing_val = cur.read_i32()?;
    let hp = cur.read_i32()?;
    let max_hp = cur.read_i32()?.max(1);
    let block = cur.read_i32()?;
    let energy = cur.read_i32()?;
    let max_energy = cur.read_i32()?.max(1);
    let cards_played_this_turn = cur.read_i32()?;

    let flat_mode = (flags & FLAG_FLAT_MODE) != 0;
    let is_hard_or_boss = if (flags & FLAG_HAS_IS_HARD_OR_BOSS) != 0 {
        Some((flags & FLAG_IS_HARD_OR_BOSS_VAL) != 0)
    } else {
        None
    };
    let floors_to_boss = if (flags & FLAG_HAS_FLOORS_TO_BOSS) != 0 {
        Some(floors_to_boss_val)
    } else {
        None
    };
    let player_facing = if (flags & FLAG_HAS_PLAYER_FACING) != 0 && player_facing_val >= 0 {
        Some(player_facing_val as usize)
    } else {
        None
    };

    let prior = if (flags & FLAG_HAS_PRIOR) != 0 {
        let mut p = Vec::with_capacity(ACTION_SPACE_SIZE);
        for _ in 0..ACTION_SPACE_SIZE {
            p.push(cur.read_f32()?);
        }
        Some(p)
    } else {
        None
    };

    let rng_state = if (flags & FLAG_HAS_RNG_STATE) != 0 {
        let mut read_ch = || -> Result<SyncRngChannel, String> {
            Ok(SyncRngChannel {
                counter: cur.read_i64()?,
                seed0: cur.read_u64()?,
                seed1: cur.read_u64()?,
            })
        };
        Some(SyncRngState {
            ai: read_ch()?,
            card_random: read_ch()?,
            misc: read_ch()?,
            monster_hp: read_ch()?,
            potion: read_ch()?,
            shuffle: read_ch()?,
        })
    } else {
        None
    };

    let relic_cnt = (cur.read_u16()? as usize).min(256);
    let mut relics = Vec::with_capacity(relic_cnt);
    for _ in 0..relic_cnt {
        let id = cur.read_str(256)?;
        let cnt = cur.read_i32()?;
        if cnt >= 0 {
            relics.push(format!(r#"{{"id":"{}","counter":{}}}"#, id, cnt));
        } else {
            relics.push(id);
        }
    }

    let pot_cnt = cur.read_u16()? as usize;
    if pot_cnt > 16 {
        return Err(format!("potion count {} exceeds 16", pot_cnt));
    }
    let mut potions = Vec::with_capacity(5);
    for _ in 0..pot_cnt {
        let id = cur.read_str(128)?;
        if id.is_empty() || id == "Potion Slot" || id == "PotionSlot" || id == "slot" {
            potions.push(None);
        } else {
            potions.push(Some(id));
        }
    }
    while potions.len() < 5 {
        potions.push(None);
    }
    potions.truncate(5);

    let p_pow_cnt = cur.read_u16()? as usize;
    if p_pow_cnt > 128 {
        return Err(format!("player power count {} exceeds 128", p_pow_cnt));
    }
    let mut powers = Vec::with_capacity(p_pow_cnt + 1);
    for _ in 0..p_pow_cnt {
        let id = cur.read_str(128)?;
        let amt = cur.read_i32()?;
        powers.push((id, amt));
    }
    if cards_played_this_turn > 0 {
        powers.push(("CardsPlayedThisTurn".to_string(), cards_played_this_turn));
    }

    fn read_pile(cur: &mut BinaryCursor<'_>) -> Result<Vec<SyncCard>, String> {
        let cnt = cur.read_u16()? as usize;
        if cnt > 512 {
            return Err(format!("card pile count {} exceeds 512", cnt));
        }
        let mut pile = Vec::with_capacity(cnt);
        for _ in 0..cnt {
            let id = cur.read_str(128)?;
            let upg = cur.read_i32()?;
            let cost_raw = cur.read_i32()?;
            let cost_opt = if cost_raw == CARD_COST_NONE { None } else { Some(cost_raw) };
            let token = if upg > 0 { format!("{}+{}", id, upg) } else { id };
            pile.push(parse_card_token_with_cost(&token, cost_opt));
        }
        Ok(pile)
    }
    let mut hand = read_pile(&mut cur)?;
    let mut draw_pool = read_pile(&mut cur)?;
    let mut discard = read_pile(&mut cur)?;
    let mut exhaust = read_pile(&mut cur)?;

    let m_cnt = cur.read_u16()? as usize;
    if m_cnt > 16 {
        return Err(format!("monster count {} exceeds 16", m_cnt));
    }
    let mut monsters = Vec::with_capacity(m_cnt.min(5));
    let mut monster_misc = Vec::with_capacity(m_cnt.min(5));
    for idx in 0..m_cnt {
        let raw_id = cur.read_str(128)?;
        let m_hp = cur.read_i32()?;
        let m_max_hp = cur.read_i32()?.max(1);
        let m_block = cur.read_i32()?;
        let m_alive = cur.read_u8()? != 0;
        let intent = cur.read_str(64)?;
        let intent_dmg = cur.read_i32()?;
        let intent_hits = cur.read_i32()?;
        let intent_block = cur.read_i32()?;
        let intent_slimed = cur.read_i32()?;
        let move_id = cur.read_i32()?;
        let last_move_id = cur.read_i32()?;
        let second_last_move_id = cur.read_i32()?;
        let misc_info = cur.read_i32()?;
        let mp_cnt = cur.read_u16()? as usize;
        if mp_cnt > 64 {
            return Err(format!("monster power count {} exceeds 64", mp_cnt));
        }
        let mut m_powers = Vec::with_capacity(mp_cnt);
        for _ in 0..mp_cnt {
            let pid = cur.read_str(128)?;
            let amt = cur.read_i32()?;
            m_powers.push((pid, amt));
        }
        if idx < 5 {
            let name = map_monster_name(&raw_id).to_string();
            monsters.push(SyncMonster {
                name,
                hp: m_hp,
                max_hp: m_max_hp,
                block: m_block,
                alive: m_alive && m_hp > 0,
                intent,
                intent_damage: intent_dmg,
                intent_hits,
                intent_block,
                intent_slimed,
                powers: m_powers,
                move_id,
                last_move_id,
                second_last_move_id,
                stasis_card: None,
            });
            monster_misc.push(misc_info);
        }
    }

    if (flags & FLAG_HAS_V2_EXT) != 0 {
        let td = cur.read_i32()?;
        if td >= 0 {
            powers.push(("TimesDamaged".to_string(), td));
        }
        let stasis_cnt = cur.read_u16()? as usize;
        if stasis_cnt > 32 {
            return Err(format!("stasis card count {} exceeds 32", stasis_cnt));
        }
        for _ in 0..stasis_cnt {
            let m_idx = cur.read_u16()? as usize;
            let cid = cur.read_str(128)?;
            let upg = cur.read_i32()?;
            let cost_raw = cur.read_i32()?;
            let misc = cur.read_i32()?;
            let cost_opt = if cost_raw == CARD_COST_NONE { None } else { Some(cost_raw) };
            let token = if upg > 0 { format!("{}+{}", cid, upg) } else { cid };
            let mut sc = parse_card_token_with_cost(&token, cost_opt);
            sc.misc = misc;
            if m_idx < monsters.len() {
                monsters[m_idx].stasis_card = Some(sc);
            }
        }
        let misc_cnt = cur.read_u16()? as usize;
        if misc_cnt > 1024 {
            return Err(format!("card misc count {} exceeds 1024", misc_cnt));
        }
        for _ in 0..misc_cnt {
            let pile_id = cur.read_u8()?;
            let card_idx = cur.read_u16()? as usize;
            let misc = cur.read_i32()?;
            let target_pile = match pile_id {
                0 => Some(&mut hand),
                1 => Some(&mut draw_pool),
                2 => Some(&mut discard),
                3 => Some(&mut exhaust),
                _ => None,
            };
            if let Some(pile) = target_pile {
                if card_idx < pile.len() {
                    pile[card_idx].misc = misc;
                }
            }
        }
    }

    let combat_ctx = if version >= 3 {
        let gold = cur.read_i32()?;
        let keys_mask = cur.read_u8()?;
        let keys = (
            (keys_mask & 0x01) != 0,
            (keys_mask & 0x02) != 0,
            (keys_mask & 0x04) != 0,
        );
        let boss_name = cur.read_str(128)?;
        let master_sync = read_pile(&mut cur)?;
        let mut master_deck: Vec<crate::card::Card> = master_sync.iter().map(SyncCard::card).collect();
        let n_routes_raw = cur.read_u8()? as usize;
        if n_routes_raw > 7 {
            return Err(format!("v3 route count {} exceeds 7", n_routes_raw));
        }
        let mut route_tok_ints = [[0i32; 4]; 7];
        let mut route_tok_feats = [[0.0f32; UNIFIED_TOK_FEAT_DIM]; 7];
        for k in 0..n_routes_raw {
            for j in 0..4 {
                route_tok_ints[k][j] = cur.read_i32()?;
            }
            for j in 0..24 {
                let fv = cur.read_f32()?;
                route_tok_feats[k][j] = if fv.is_finite() { fv } else { 0.0 };
            }
        }
        let mut removal_count = 0u32;
        let mut is_flame_elite = false;
        let mut act3_second_boss_pending = false;
        if cur.remaining() >= 4 && cur.peek_i32() == Some(0x5354_5334) {
            cur.pos += 4;
            removal_count = cur.read_i32()?.max(0) as u32;
            is_flame_elite = cur.read_u8()? != 0;
            act3_second_boss_pending = cur.read_u8()? != 0;
            let ext_deck_n = cur.read_u16()? as usize;
            if ext_deck_n > 512 {
                return Err(format!("v4 ext deck count {} exceeds 512", ext_deck_n));
            }
            for i in 0..ext_deck_n {
                let tu = cur.read_i16()?;
                let _misc = cur.read_i16()?;
                if i < master_deck.len() && tu > 0 {
                    let tu_u8 = (tu as u32).min(u8::MAX as u32) as u8;
                    master_deck[i].upgrade_count = tu_u8;
                    master_deck[i].upgraded = true;
                }
            }
        }
        Some(CombatRunContext {
            act: act.max(1) as usize,
            floor: floor.max(0) as usize,
            gold,
            keys,
            boss_name,
            ascension_level,
            master_deck,
            route_tok_ints,
            route_tok_feats,
            removal_count,
            is_flame_elite,
            act3_second_boss_pending,
        })
    } else {
        None
    };

    Ok((
        SyncBattleState {
            player: SyncPlayer {
                hp,
                max_hp,
                block,
                energy,
                max_energy,
                powers,
                potions,
                relics,
            },
            hand,
            draw_pool,
            discard,
            exhaust,
            monsters,
            monster_misc,
            rng_state,
            turn,
            rng_seed,
            floor,
            act,
            is_hard_or_boss,
            floors_to_boss,
            player_facing,
            ascension_level,
        },
        prior,
        simulations,
        flat_mode,
        combat_ctx,
    ))
}

fn write_direct_response(
    resp_bytes: &mut [u8],
    ok: bool,
    flat_mode: bool,
    vote_agrees: bool,
    num_dets: usize,
    action_id: i32,
    val: f32,
    latency_us: u32,
    err_msg: &str,
) {
    if resp_bytes.len() < DIRECT_RESP_HEADER_BYTES {
        return;
    }
    resp_bytes[0..4].copy_from_slice(&DIRECT_RESP_MAGIC_V2.to_le_bytes());
    resp_bytes[4] = if ok { 1 } else { 0 };
    resp_bytes[5] = if flat_mode { 1 } else { 0 };
    resp_bytes[6] = if vote_agrees { 1 } else { 0 };
    resp_bytes[7] = num_dets.min(255) as u8;
    resp_bytes[8..12].copy_from_slice(&action_id.to_le_bytes());
    let finite_val = if val.is_finite() { val } else { 0.0 };
    resp_bytes[12..16].copy_from_slice(&finite_val.to_le_bytes());
    resp_bytes[16..20].copy_from_slice(&latency_us.to_le_bytes());
    let max_err = resp_bytes.len() - DIRECT_RESP_HEADER_BYTES;
    let err_raw = if ok { &[][..] } else { err_msg.as_bytes() };
    let copy_len = err_raw.len().min(max_err).min(u16::MAX as usize);
    resp_bytes[20..22].copy_from_slice(&(copy_len as u16).to_le_bytes());
    resp_bytes[22..24].copy_from_slice(&0u16.to_le_bytes());
    if copy_len > 0 {
        resp_bytes[DIRECT_RESP_HEADER_BYTES..DIRECT_RESP_HEADER_BYTES + copy_len]
            .copy_from_slice(&err_raw[..copy_len]);
    }
}

pub fn eval_direct_bytes(req_bytes: &[u8], resp_bytes: &mut [u8]) {
    let t0 = Instant::now();
    match parse_direct_request(req_bytes) {
        Ok((state, prior, sims, flat_mode)) => {
            if flat_mode {
                let (best_act, best_q, num_dets, vote_agrees) = search_sync_state_flat(&state, sims);
                let lat_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
                write_direct_response(
                    resp_bytes,
                    true,
                    true,
                    vote_agrees,
                    num_dets,
                    best_act as i32,
                    best_q,
                    lat_us,
                    "",
                );
            } else {
                let (best_act, _, max_q, _, num_dets, vote_agrees) =
                    search_sync_state(&state, prior.as_deref(), sims);
                let lat_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
                write_direct_response(
                    resp_bytes,
                    true,
                    false,
                    vote_agrees,
                    num_dets,
                    best_act as i32,
                    max_q,
                    lat_us,
                    "",
                );
            }
        }
        Err(e) => {
            let lat_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
            write_direct_response(resp_bytes, false, false, false, 0, -1, 0.0, lat_us, &e);
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_evaluateDirect(
    env: *mut JNIEnv,
    _class: jclass,
    req_buf: jobject,
    resp_buf: jobject,
) {
    let _ = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if req_buf.is_null() || resp_buf.is_null() {
            return;
        }
        let get_direct = match (**env).GetDirectBufferAddress {
            Some(f) => f,
            None => return,
        };
        let get_cap = match (**env).GetDirectBufferCapacity {
            Some(f) => f,
            None => return,
        };
        let req_ptr = get_direct(env, req_buf) as *const u8;
        let resp_ptr = get_direct(env, resp_buf) as *mut u8;
        if req_ptr.is_null() || resp_ptr.is_null() {
            return;
        }
        let req_cap = get_cap(env, req_buf);
        let resp_cap = get_cap(env, resp_buf);
        if req_cap <= 0 || resp_cap < DIRECT_RESP_HEADER_BYTES as jlong {
            return;
        }
        let req_bytes = std::slice::from_raw_parts(req_ptr, req_cap as usize);
        let resp_bytes = std::slice::from_raw_parts_mut(resp_ptr, resp_cap as usize);
        eval_direct_bytes(req_bytes, resp_bytes);
    }));
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativePreviewActions(
    env: *mut JNIEnv,
    _class: jclass,
    snapshot_json: jstring,
    actions: jintArray,
    out_rewards: jfloatArray,
    out_flags: jintArray,
    out_obs: jfloatArray,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let json_str = match jstring_to_string(env, snapshot_json) {
            Some(s) => s,
            None => return -1,
        };

        let (state, _) = match parse_snapshot_json_with_prior(&json_str) {
            Ok(s) => s,
            Err(_) => return -2,
        };

        let get_len = match (**env).GetArrayLength {
            Some(f) => f,
            None => return -3,
        };
        let get_ints = match (**env).GetIntArrayElements {
            Some(f) => f,
            None => return -4,
        };
        let release_ints = match (**env).ReleaseIntArrayElements {
            Some(f) => f,
            None => return -5,
        };
        let get_floats = match (**env).GetFloatArrayElements {
            Some(f) => f,
            None => return -6,
        };
        let release_floats = match (**env).ReleaseFloatArrayElements {
            Some(f) => f,
            None => return -7,
        };

        let num_acts = get_len(env, actions) as usize;
        if num_acts == 0 {
            return 0;
        }

        let acts_ptr = get_ints(env, actions, std::ptr::null_mut());
        let rewards_ptr = get_floats(env, out_rewards, std::ptr::null_mut());
        let flags_ptr = get_ints(env, out_flags, std::ptr::null_mut());
        let obs_ptr = get_floats(env, out_obs, std::ptr::null_mut());

        if acts_ptr.is_null() || rewards_ptr.is_null() || flags_ptr.is_null() || obs_ptr.is_null() {
            if !acts_ptr.is_null() { release_ints(env, actions, acts_ptr, 0); }
            if !rewards_ptr.is_null() { release_floats(env, out_rewards, rewards_ptr, 0); }
            if !flags_ptr.is_null() { release_ints(env, out_flags, flags_ptr, 0); }
            if !obs_ptr.is_null() { release_floats(env, out_obs, obs_ptr, 0); }
            return -8;
        }

        let game = Game::from_sync_state(&state, 0);

        for i in 0..num_acts {
            let act = *acts_ptr.add(i) as usize;
            let (sim, reward, is_over, is_win) = game.preview_action(act, 0.02);

            *rewards_ptr.add(i) = reward;
            *flags_ptr.add(i * 2) = if is_over { 1 } else { 0 };
            *flags_ptr.add(i * 2 + 1) = if is_win { 1 } else { 0 };

            let mut obs = [0.0f32; OBS_DIM];
            sim.encode_state(&mut obs);
            let dst_slice = std::slice::from_raw_parts_mut(obs_ptr.add(i * OBS_DIM), OBS_DIM);
            dst_slice.copy_from_slice(&obs);
        }

        release_ints(env, actions, acts_ptr, 0);
        release_floats(env, out_rewards, rewards_ptr, 0);
        release_ints(env, out_flags, flags_ptr, 0);
        release_floats(env, out_obs, obs_ptr, 0);

        num_acts as jint
    }));

    match result {
        Ok(code) => code,
        Err(_) => -99,
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeSetPlayoutWeights(
    env: *mut JNIEnv,
    _class: jclass,
    weights_json: jstring,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        let text = match jstring_to_string(env, weights_json) {
            Some(s) => s,
            None => return -1,
        };
        let (dense, nnue, leaf) = match crate::playout_policy::parse_playout_payload_ex(&text) {
            Some(triple) => triple,
            None => return -2,
        };
        let n = (dense.len()
            + nnue.as_ref().map(|v| v.len()).unwrap_or(0)
            + leaf.as_ref().map(|v| v.len()).unwrap_or(0)) as jint;
        match crate::playout_policy::set_active_mlp_weights_all(&dense, nnue.as_deref(), leaf.as_deref()) {
            Ok(()) => n,
            Err(_) => -3,
        }
    }));

    match result {
        Ok(code) => code,
        Err(_) => -99,
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeSetSearchConfig(
    env: *mut JNIEnv,
    _class: jclass,
    root_mode: jstring,
    prior_tau: f32,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(m) = jstring_to_string(env, root_mode) {
            if !m.trim().is_empty() && crate::mcts::set_search_root_mode(&m).is_err() {
                return -1;
            }
        }
        if prior_tau > 0.05 && crate::mcts::set_search_prior_tau(prior_tau).is_err() {
            return -2;
        }
        0
    }));

    match result {
        Ok(code) => code,
        Err(_) => -99,
    }
}

static TREE_SESSIONS: OnceLock<Mutex<HashMap<i64, crate::is_tree_search::IsTreeSession>>> =
    OnceLock::new();
static NEXT_TREE_HANDLE: AtomicI64 = AtomicI64::new(1);

#[derive(Copy, Clone, Debug, PartialEq)]
struct IsTreeEnvConfig {
    kl_beta: f32,
    uncertainty_gate: f32,
    max_root_actions: usize,
    auto_end_turn: bool,
    leaf_mode_override: Option<i64>,
    res_delta_scale: f32,
    pub_res_at_terminal: bool,
    unified_vpub_terminal: bool,
    vpub_rel_dv_eps: f32,
    gate_temp: f32,
}

static IS_TREE_ENV_CFG: OnceLock<IsTreeEnvConfig> = OnceLock::new();

#[inline]
fn parse_env_bool(raw: Option<String>, default: bool) -> bool {
    match raw {
        None => default,
        Some(s) => {
            let t = s.trim();
            if t == "1"
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case("yes")
                || t.eq_ignore_ascii_case("on")
            {
                true
            } else if t == "0"
                || t.eq_ignore_ascii_case("false")
                || t.eq_ignore_ascii_case("no")
                || t.eq_ignore_ascii_case("off")
            {
                false
            } else {
                default
            }
        }
    }
}

fn parse_is_tree_env_config<F>(mut lookup: F) -> IsTreeEnvConfig
where
    F: FnMut(&str) -> Option<String>,
{
    let def = crate::is_tree_search::IsTreeConfig::default();
    let kl_beta = lookup("STSAI_IS_TREE_KL_BETA")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(def.kl_beta);
    let uncertainty_gate = lookup("STSAI_IS_TREE_GATE")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(def.uncertainty_gate);
    let max_root_actions = lookup("STSAI_IS_TREE_MAX_ROOT")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|v| v.max(2))
        .unwrap_or(def.max_root_actions);
    let auto_end_turn = parse_env_bool(lookup("STSAI_IS_TREE_AUTO_END_TURN"), def.auto_end_turn);
    let leaf_mode_override = lookup("STSAI_IS_TREE_LEAF_MODE").and_then(|s| match s.trim() {
        "0" => Some(0i64),
        "1" => Some(1i64),
        _ => None,
    });
    let res_delta_scale = lookup("STSAI_IS_TREE_RES_SCALE")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.clamp(0.0, 2.5))
        .unwrap_or(def.res_delta_scale);
    let pub_res_at_terminal =
        parse_env_bool(lookup("STSAI_IS_TREE_PUB_RES_TERMINAL"), def.pub_res_at_terminal);
    let unified_vpub_terminal =
        parse_env_bool(lookup("STSAI_IS_TREE_UNIFIED_VPUB"), def.unified_vpub_terminal);
    let vpub_rel_dv_eps = lookup("STSAI_IS_TREE_VPUB_REL_EPS")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.clamp(0.0, 2.0))
        .unwrap_or(def.vpub_rel_dv_eps);
    let gate_temp = lookup("STSAI_IS_TREE_GATE_TEMP")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.max(0.05))
        .unwrap_or(def.gate_temp);
    IsTreeEnvConfig {
        kl_beta,
        uncertainty_gate,
        max_root_actions,
        auto_end_turn,
        leaf_mode_override,
        res_delta_scale,
        pub_res_at_terminal,
        unified_vpub_terminal,
        vpub_rel_dv_eps,
        gate_temp,
    }
}

fn is_tree_env_config() -> &'static IsTreeEnvConfig {
    IS_TREE_ENV_CFG.get_or_init(|| parse_is_tree_env_config(|k| std::env::var(k).ok()))
}

fn tree_sessions() -> &'static Mutex<HashMap<i64, crate::is_tree_search::IsTreeSession>> {
    TREE_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

unsafe fn read_jfloat_vec(env: *mut JNIEnv, arr: jfloatArray) -> Option<Vec<f32>> {
    if arr.is_null() {
        return None;
    }
    let get_len = (**env).GetArrayLength?;
    let get_floats = (**env).GetFloatArrayElements?;
    let release_floats = (**env).ReleaseFloatArrayElements?;
    let len = get_len(env, arr);
    if len < 0 {
        return None;
    }
    if len == 0 {
        return Some(Vec::new());
    }
    let ptr = get_floats(env, arr, std::ptr::null_mut());
    if ptr.is_null() {
        return None;
    }
    let out = std::slice::from_raw_parts(ptr, len as usize).to_vec();
    release_floats(env, arr, ptr, jni_sys::JNI_ABORT);
    Some(out)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeTreeInit(
    env: *mut JNIEnv,
    _class: jclass,
    req_buf: jobject,
    root_logits: jfloatArray,
    root_value: jfloat,
    n_sims: jint,
    seed: jlong,
) -> jlong {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if req_buf.is_null() {
            return 0i64;
        }
        let get_direct = match (**env).GetDirectBufferAddress {
            Some(f) => f,
            None => return 0i64,
        };
        let get_cap = match (**env).GetDirectBufferCapacity {
            Some(f) => f,
            None => return 0i64,
        };
        let req_ptr = get_direct(env, req_buf) as *const u8;
        let req_cap = get_cap(env, req_buf);
        if req_ptr.is_null() || req_cap <= 0 {
            return 0i64;
        }
        let req_bytes = std::slice::from_raw_parts(req_ptr, req_cap as usize);
        let (state, _, _, _, combat_ctx) = match parse_direct_request_ex(req_bytes) {
            Ok(parsed) => parsed,
            Err(_) => return 0i64,
        };
        let logits = match read_jfloat_vec(env, root_logits) {
            Some(v) if v.len() >= ACTION_SPACE_SIZE => v,
            _ => return 0i64,
        };
        let mut game = Game::from_sync_state(&state, 0);
        if let Some(ref c) = combat_ctx {
            game.player.has_ruby_key = c.keys.0;
            game.player.has_emerald_key = c.keys.1;
            game.player.has_sapphire_key = c.keys.2;
        }
        let env_cfg = is_tree_env_config();
        let mut cfg = crate::is_tree_search::IsTreeConfig::default();
        cfg.n_sims = (n_sims.max(1)) as usize;
        cfg.kl_beta = env_cfg.kl_beta;
        cfg.uncertainty_gate = env_cfg.uncertainty_gate;
        cfg.max_root_actions = env_cfg.max_root_actions;
        cfg.auto_end_turn = env_cfg.auto_end_turn;
        cfg.res_delta_scale = env_cfg.res_delta_scale;
        cfg.leaf_eval_mode = env_cfg
            .leaf_mode_override
            .unwrap_or(if combat_ctx.is_some() { 1 } else { 0 });
        cfg.pub_res_at_terminal = env_cfg.pub_res_at_terminal && cfg.leaf_eval_mode != 0;
        cfg.unified_vpub_terminal = env_cfg.unified_vpub_terminal;
        cfg.vpub_rel_dv_eps = env_cfg.vpub_rel_dv_eps;
        cfg.gate_temp = env_cfg.gate_temp;
        let mut sess = crate::is_tree_search::IsTreeSession::new_with_combat_ctx(
            game,
            combat_ctx,
            cfg,
            seed as u64,
        );
        if sess.set_root_prior(&logits, root_value).is_err() {
            return 0i64;
        }
        let handle = NEXT_TREE_HANDLE.fetch_add(1, Ordering::Relaxed);
        let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= 64 {
            if let Some(&oldest_h) = map.keys().min() {
                map.remove(&oldest_h);
            }
        }
        map.insert(handle, sess);
        handle
    }));
    result.unwrap_or(0i64)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeTreeStep(
    env: *mut JNIEnv,
    _class: jclass,
    handle: jlong,
    eval_logits: jfloatArray,
    eval_values: jfloatArray,
    out_wire_buf: jobject,
    max_batch: jint,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle <= 0 || out_wire_buf.is_null() {
            return -1i32;
        }
        let get_direct = match (**env).GetDirectBufferAddress {
            Some(f) => f,
            None => return -2i32,
        };
        let get_cap = match (**env).GetDirectBufferCapacity {
            Some(f) => f,
            None => return -2i32,
        };
        let out_ptr = get_direct(env, out_wire_buf) as *mut u8;
        let out_cap = get_cap(env, out_wire_buf);
        if out_ptr.is_null() || out_cap <= 0 {
            return -3i32;
        }
        let cap_frames = (out_cap as usize) / crate::preview::UNIFIED_WIRE_BYTES;
        if cap_frames == 0 {
            return -4i32;
        }

        let eval_v = if !eval_values.is_null() {
            match read_jfloat_vec(env, eval_values) {
                Some(v) => Some(v),
                None => return -5i32,
            }
        } else {
            None
        };
        let eval_l = if eval_v.as_ref().map_or(false, |v| !v.is_empty()) {
            match read_jfloat_vec(env, eval_logits) {
                Some(v) => Some(v),
                None => return -6i32,
            }
        } else {
            None
        };

        let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
        let sess = match map.get_mut(&handle) {
            Some(s) => s,
            None => return -7i32,
        };
        if let (Some(vs), Some(ls)) = (eval_v.as_deref(), eval_l.as_deref()) {
            if !vs.is_empty() && sess.apply_leaf_eval(ls, vs).is_err() {
                return -8i32;
            }
        }
        if sess.is_done() {
            return 0i32;
        }
        let eff_batch = (max_batch.max(1) as usize).min(cap_frames);
        let wires = sess.next_leaf_batch(eff_batch);
        let k = wires.len();
        let out_slice =
            std::slice::from_raw_parts_mut(out_ptr, k * crate::preview::UNIFIED_WIRE_BYTES);
        for (i, w) in wires.iter().enumerate() {
            let off = i * crate::preview::UNIFIED_WIRE_BYTES;
            out_slice[off..off + crate::preview::UNIFIED_WIRE_BYTES].copy_from_slice(w);
        }
        k as jint
    }));
    result.unwrap_or(-99i32)
}

unsafe fn write_pi_to_jfloat_array(env: *mut JNIEnv, out_pi: jfloatArray, root_pi: &[f32; ACTION_SPACE_SIZE]) {
    if out_pi.is_null() {
        return;
    }
    if let (Some(get_len), Some(get_floats), Some(release_floats)) = (
        (**env).GetArrayLength,
        (**env).GetFloatArrayElements,
        (**env).ReleaseFloatArrayElements,
    ) {
        let raw_len = get_len(env, out_pi);
        if raw_len <= 0 {
            return;
        }
        let n = (raw_len as usize).min(ACTION_SPACE_SIZE);
        if n > 0 {
            let ptr = get_floats(env, out_pi, std::ptr::null_mut());
            if !ptr.is_null() {
                let dst = std::slice::from_raw_parts_mut(ptr, n);
                dst.copy_from_slice(&root_pi[..n]);
                release_floats(env, out_pi, ptr, 0);
            }
        }
    }
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeTreeFinish(
    env: *mut JNIEnv,
    _class: jclass,
    handle: jlong,
    out_pi: jfloatArray,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle <= 0 {
            return -1i32;
        }
        let sess = {
            let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
            map.remove(&handle)
        };
        let Some(sess) = sess else {
            return -2i32;
        };
        let res = sess.finish();
        write_pi_to_jfloat_array(env, out_pi, &res.root_pi);
        res.best_action as jint
    }));
    result.unwrap_or(-99i32)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeTreeFinishKeep(
    env: *mut JNIEnv,
    _class: jclass,
    handle: jlong,
    out_pi: jfloatArray,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle <= 0 {
            return -1i32;
        }
        let res = {
            let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
            let Some(sess) = map.get(&handle) else {
                return -2i32;
            };
            let r = sess.finish();
            // Do not keep empty gate-skipped handles (no children to reuse) or end-turn handles
            if r.gate_skipped || r.best_action == ACTION_END_TURN {
                map.remove(&handle);
            }
            r
        };
        write_pi_to_jfloat_array(env, out_pi, &res.root_pi);
        res.best_action as jint
    }));
    result.unwrap_or(-99i32)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeTreeReRoot(
    env: *mut JNIEnv,
    _class: jclass,
    handle: jlong,
    taken_action: jint,
    req_buf: jobject,
    root_logits: jfloatArray,
    root_value: jfloat,
    n_sims: jint,
    seed: jlong,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle <= 0 {
            return -1i32;
        }
        // Remove handle up-front so any early error or panic leaves zero leaked/half-mutated session.
        let sess_opt = {
            let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
            map.remove(&handle)
        };
        let Some(mut sess) = sess_opt else {
            return 0i32;
        };
        if taken_action < 0 || (taken_action as usize) >= ACTION_SPACE_SIZE || req_buf.is_null() {
            return -1i32;
        }
        let get_direct = match (**env).GetDirectBufferAddress {
            Some(f) => f,
            None => return -2i32,
        };
        let get_cap = match (**env).GetDirectBufferCapacity {
            Some(f) => f,
            None => return -2i32,
        };
        let req_ptr = get_direct(env, req_buf) as *const u8;
        let req_cap = get_cap(env, req_buf);
        if req_ptr.is_null() || req_cap <= 0 {
            return -3i32;
        }
        let req_bytes = std::slice::from_raw_parts(req_ptr, req_cap as usize);
        let (state, _, _, _, combat_ctx) = match parse_direct_request_ex(req_bytes) {
            Ok(parsed) => parsed,
            Err(_) => return -4i32,
        };
        let logits = match read_jfloat_vec(env, root_logits) {
            Some(v) if v.len() >= ACTION_SPACE_SIZE => v,
            _ => return -5i32,
        };
        let mut game = Game::from_sync_state(&state, 0);
        if let Some(ref c) = combat_ctx {
            game.player.has_ruby_key = c.keys.0;
            game.player.has_emerald_key = c.keys.1;
            game.player.has_sapphire_key = c.keys.2;
        }
        let ctx_match = match (sess.combat_ctx(), combat_ctx.as_ref()) {
            (Some(a), Some(b)) => a.act == b.act && a.floor == b.floor,
            (None, None) => true,
            _ => false,
        };
        let hit = if ctx_match {
            sess.try_re_root(
                taken_action as usize,
                game,
                &logits,
                root_value,
                n_sims.max(1) as usize,
                seed as u64,
            )
        } else {
            false
        };
        if hit {
            let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
            map.insert(handle, sess);
            1i32
        } else {
            0i32
        }
    }));
    result.unwrap_or(-99i32)
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_stsai_SearchClient_nativeTreeRelease(
    _env: *mut JNIEnv,
    _class: jclass,
    handle: jlong,
) -> jint {
    let result = catch_unwind(std::panic::AssertUnwindSafe(|| {
        if handle <= 0 {
            return 0i32;
        }
        let mut map = tree_sessions().lock().unwrap_or_else(|e| e.into_inner());
        if map.remove(&handle).is_some() { 1i32 } else { 0i32 }
    }));
    result.unwrap_or(-99i32)
}




#[cfg(test)]
mod flat_search_tests {
    use super::*;
    use crate::sync::{SyncCard, SyncMonster, SyncPlayer};

    fn card(id: &str) -> SyncCard {
        SyncCard { id: id.to_string(), upgraded: false, cost: None, misc: 0, ..Default::default() }
    }

    /// A hand-built snapshot: 5-card hand, a 5-card draw pile (so the search runs
    /// three determinizations) and one JawWorm. No relics, no powers -- the point
    /// is the budget shape, not the content.
    fn snapshot(draw: usize) -> SyncBattleState {
        SyncBattleState {
            player: SyncPlayer {
                hp: 70,
                max_hp: 80,
                block: 0,
                energy: 3,
                max_energy: 3,
                powers: Vec::new(),
                potions: vec![None, None, None],
                relics: Vec::new(),
            },
            hand: vec![card("Strike_R"), card("Strike_R"), card("Defend_R"), card("Bash"), card("Strike_R")],
            draw_pool: (0..draw)
                .map(|i| if i % 2 == 0 { card("Strike_R") } else { card("Defend_R") })
                .collect(),
            discard: Vec::new(),
            exhaust: Vec::new(),
            monsters: vec![SyncMonster {
                name: "JawWorm".to_string(),
                hp: 40,
                max_hp: 44,
                block: 0,
                alive: true,
                intent: "Attack".to_string(),
                intent_damage: 11,
                intent_hits: 1,
                intent_block: 0,
                intent_slimed: 0,
                powers: Vec::new(),
                move_id: 0,
                last_move_id: 0,
                second_last_move_id: 0,
                stasis_card: None,
            }],
            monster_misc: vec![0],
            rng_state: None,
            turn: 1,
            rng_seed: 20261030,
            floor: 1,
            act: 1,
            is_hard_or_boss: None,
            floors_to_boss: None,
            player_facing: None,
            ascension_level: 0,
        }
    }

    #[test]
    fn flat_search_returns_a_legal_deterministic_action() {
        let _mode_guard = crate::mcts::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let state = snapshot(5);
        let legal: Vec<usize> = Game::from_sync_state(&state, 0).valid_actions();
        let (act, q, dets, _agree) = search_sync_state_flat(&state, 24);
        assert_eq!(dets, 3, "a non-empty draw pile must be determinized three ways");
        assert!(legal.contains(&act), "flat search picked {act}, which is not a legal action");
        assert!(q.is_finite());
        // Same snapshot, same answer: the searcher must not be a coin flip.
        let again = search_sync_state_flat(&state, 24);
        assert_eq!(again.0, act, "flat search is not deterministic on a fixed snapshot");
    }

    #[test]
    fn flat_search_handles_an_known_draw_pile() {
        let _mode_guard = crate::mcts::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Empty draw pile => one determinization (the real order is fully known).
        let state = snapshot(0);
        let (act, _q, dets, _agree) = search_sync_state_flat(&state, 12);
        assert_eq!(dets, 1);
        assert!(Game::from_sync_state(&state, 0).valid_actions().contains(&act));
    }

    #[test]
    fn a_degenerate_snapshot_still_answers_with_valid_json() {
        // "{}" parses into an empty state (no hand, no monsters, no draw pile):
        // there is nothing to roll out, so the honest answer is END_TURN with a
        // finite value. -inf here would be invalid JSON and break the Mod parser.
        let json = run_native_search_flat("{}", 8);
        assert!(json.contains(r#""ok":true"#), "an empty state is degenerate, not an error: {json}");
        assert!(json.contains(r#""action_id":75"#), "nothing legal to do means END_TURN: {json}");
        assert!(!json.contains("inf"), "value must stay finite: {json}");
        let err = run_native_search_flat("not json at all", 8);
        assert!(err.contains(r#""ok":false"#), "unparseable input must fail loudly: {err}");
        assert!(err.contains(r#""action_id":-1"#));
    }

    fn encode_test_direct_v2(
        state: &SyncBattleState,
        prior: Option<&[f32]>,
        sims: i32,
        flat_mode: bool,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; DIRECT_HEADER_BYTES];
        let mut flags: u8 = 0;
        if flat_mode { flags |= FLAG_FLAT_MODE; }
        if prior.is_some() { flags |= FLAG_HAS_PRIOR; }
        if state.rng_state.is_some() { flags |= FLAG_HAS_RNG_STATE; }
        if let Some(hb) = state.is_hard_or_boss {
            flags |= FLAG_HAS_IS_HARD_OR_BOSS;
            if hb { flags |= FLAG_IS_HARD_OR_BOSS_VAL; }
        }
        if state.floors_to_boss.is_some() { flags |= FLAG_HAS_FLOORS_TO_BOSS; }
        if state.player_facing.is_some() { flags |= FLAG_HAS_PLAYER_FACING; }

        if let Some(pr) = prior {
            for i in 0..ACTION_SPACE_SIZE {
                let v = pr.get(i).copied().unwrap_or(0.0);
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        if let Some(rng) = &state.rng_state {
            for ch in [&rng.ai, &rng.card_random, &rng.misc, &rng.monster_hp, &rng.potion, &rng.shuffle] {
                buf.extend_from_slice(&ch.counter.to_le_bytes());
                buf.extend_from_slice(&ch.seed0.to_le_bytes());
                buf.extend_from_slice(&ch.seed1.to_le_bytes());
            }
        }
        let write_str = |b: &mut Vec<u8>, s: &str| {
            let bytes = s.as_bytes();
            b.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            b.extend_from_slice(bytes);
        };
        buf.extend_from_slice(&(state.player.relics.len() as u16).to_le_bytes());
        for r in &state.player.relics {
            write_str(&mut buf, r);
            buf.extend_from_slice(&(-1i32).to_le_bytes());
        }
        buf.extend_from_slice(&(state.player.potions.len() as u16).to_le_bytes());
        for pot in &state.player.potions {
            write_str(&mut buf, pot.as_deref().unwrap_or("Potion Slot"));
        }
        buf.extend_from_slice(&(state.player.powers.len() as u16).to_le_bytes());
        for (pid, amt) in &state.player.powers {
            write_str(&mut buf, pid);
            buf.extend_from_slice(&amt.to_le_bytes());
        }
        for pile in [&state.hand, &state.draw_pool, &state.discard, &state.exhaust] {
            buf.extend_from_slice(&(pile.len() as u16).to_le_bytes());
            for c in pile {
                write_str(&mut buf, &c.id);
                buf.extend_from_slice(&(if c.upgraded { 1i32 } else { 0i32 }).to_le_bytes());
                buf.extend_from_slice(&c.cost.unwrap_or(CARD_COST_NONE).to_le_bytes());
            }
        }
        buf.extend_from_slice(&(state.monsters.len() as u16).to_le_bytes());
        for (idx, m) in state.monsters.iter().enumerate() {
            write_str(&mut buf, &m.name);
            buf.extend_from_slice(&m.hp.to_le_bytes());
            buf.extend_from_slice(&m.max_hp.to_le_bytes());
            buf.extend_from_slice(&m.block.to_le_bytes());
            buf.push(if m.alive { 1 } else { 0 });
            write_str(&mut buf, &m.intent);
            buf.extend_from_slice(&m.intent_damage.to_le_bytes());
            buf.extend_from_slice(&m.intent_hits.to_le_bytes());
            buf.extend_from_slice(&m.intent_block.to_le_bytes());
            buf.extend_from_slice(&m.intent_slimed.to_le_bytes());
            buf.extend_from_slice(&m.move_id.to_le_bytes());
            buf.extend_from_slice(&m.last_move_id.to_le_bytes());
            buf.extend_from_slice(&m.second_last_move_id.to_le_bytes());
            let misc = state.monster_misc.get(idx).copied().unwrap_or(0);
            buf.extend_from_slice(&misc.to_le_bytes());
            buf.extend_from_slice(&(m.powers.len() as u16).to_le_bytes());
            for (pid, amt) in &m.powers {
                write_str(&mut buf, pid);
                buf.extend_from_slice(&amt.to_le_bytes());
            }
        }

        let total_len = buf.len() as u32;
        buf[0..4].copy_from_slice(&DIRECT_REQ_MAGIC_V2.to_le_bytes());
        buf[4..8].copy_from_slice(&total_len.to_le_bytes());
        buf[8] = 2u8;
        buf[9] = flags;
        buf[12..16].copy_from_slice(&sims.to_le_bytes());
        buf[16..24].copy_from_slice(&state.rng_seed.to_le_bytes());
        buf[24..28].copy_from_slice(&state.floor.to_le_bytes());
        buf[28..32].copy_from_slice(&state.act.to_le_bytes());
        buf[32..36].copy_from_slice(&state.turn.to_le_bytes());
        buf[36..40].copy_from_slice(&state.floors_to_boss.unwrap_or(0.0).to_le_bytes());
        buf[40..44].copy_from_slice(&(state.player_facing.map(|v| v as i32).unwrap_or(-1)).to_le_bytes());
        buf[44..48].copy_from_slice(&state.player.hp.to_le_bytes());
        buf[48..52].copy_from_slice(&state.player.max_hp.to_le_bytes());
        buf[52..56].copy_from_slice(&state.player.block.to_le_bytes());
        buf[56..60].copy_from_slice(&state.player.energy.to_le_bytes());
        buf[60..64].copy_from_slice(&state.player.max_energy.to_le_bytes());
        buf[64..68].copy_from_slice(&0i32.to_le_bytes());
        buf
    }

    #[test]
    fn direct_buffer_matches_json_search_and_flat_mode() {
        let _mode_guard = crate::mcts::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut st = snapshot(5);
        st.player.relics.push("Burning Blood".to_string());
        st.player.potions = vec![Some("Fire Potion".to_string()), None, None, None, None];
        st.player.powers.push(("Strength".to_string(), 2));
        st.is_hard_or_boss = Some(false);
        st.floors_to_boss = Some(0.9375);
        st.player_facing = Some(1);

        let (expected_act, _, expected_q, _, expected_dets, expected_agree) =
            search_sync_state(&st, None, 24);
        let req = encode_test_direct_v2(&st, None, 24, false);
        let mut resp = vec![0u8; 256];
        eval_direct_bytes(&req, &mut resp);
        assert_eq!(u32::from_le_bytes(resp[0..4].try_into().unwrap()), DIRECT_RESP_MAGIC_V2);
        assert_eq!(resp[4], 1);
        assert_eq!(resp[5], 0);
        assert_eq!(resp[6], if expected_agree { 1 } else { 0 });
        assert_eq!(resp[7] as usize, expected_dets);
        assert_eq!(i32::from_le_bytes(resp[8..12].try_into().unwrap()), expected_act as i32);
        let got_q = f32::from_le_bytes(resp[12..16].try_into().unwrap());
        assert!((got_q - expected_q).abs() < 1e-6);

        let (flat_act, flat_q, flat_dets, flat_agree) = search_sync_state_flat(&st, 24);
        let flat_req = encode_test_direct_v2(&st, None, 24, true);
        let mut flat_resp = vec![0u8; 256];
        eval_direct_bytes(&flat_req, &mut flat_resp);
        assert_eq!(flat_resp[4], 1);
        assert_eq!(flat_resp[5], 1);
        assert_eq!(flat_resp[6], if flat_agree { 1 } else { 0 });
        assert_eq!(flat_resp[7] as usize, flat_dets);
        assert_eq!(i32::from_le_bytes(flat_resp[8..12].try_into().unwrap()), flat_act as i32);
        let got_fq = f32::from_le_bytes(flat_resp[12..16].try_into().unwrap());
        assert!((got_fq - flat_q).abs() < 1e-6);
    }

    #[test]
    fn direct_buffer_rejects_bad_magic_and_truncation_cleanly() {
        let mut resp = vec![0u8; 256];
        eval_direct_bytes(&[0u8; 16], &mut resp);
        assert_eq!(u32::from_le_bytes(resp[0..4].try_into().unwrap()), DIRECT_RESP_MAGIC_V2);
        assert_eq!(resp[4], 0);
        assert_eq!(i32::from_le_bytes(resp[8..12].try_into().unwrap()), -1);
        let err_len = u16::from_le_bytes(resp[20..22].try_into().unwrap()) as usize;
        assert!(err_len > 0);
    }

    #[test]
    fn parse_snapshot_supports_five_monsters_and_act4_floor_fallback() {
        let json = r#"{
            "hp": 60, "max_hp": 80, "block": 0, "energy": 3, "energy_max": 4,
            "floor": 54, "turn": 2,
            "hand": [{"id": "RitualDagger", "upgrades": 0, "cost": 1, "misc": 31}],
            "draw": [], "discard": [], "exhaust": [],
            "monsters": [
                {"id": "Reptomancer", "current_hp": 180, "max_hp": 190, "intent": "ATTACK", "intent_dmg": 16, "intent_hits": 2},
                {"id": "Dagger", "current_hp": 25, "max_hp": 25, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1},
                {"id": "Dagger", "current_hp": 25, "max_hp": 25, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1},
                {"id": "Dagger", "current_hp": 25, "max_hp": 25, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1},
                {"id": "Dagger", "current_hp": 25, "max_hp": 25, "intent": "ATTACK", "intent_dmg": 9, "intent_hits": 1}
            ]
        }"#;
        let st = parse_snapshot_json(json).unwrap();
        assert_eq!(st.monsters.len(), 5, "must keep all 5 monsters");
        assert_eq!(st.act, 4, "floor 54 without act field must resolve to act 4");
        assert_eq!(st.player.max_energy, 4);
        assert_eq!(st.hand[0].misc, 31);
        let g = Game::from_sync_state(&st, 0);
        assert_eq!(g.monsters.len(), 5);
        assert_eq!(g.player.max_energy, 4);
        assert_eq!(g.player.ritual_dagger_damage, 31);
    }

    #[test]
    fn parse_direct_v2_supports_five_monsters_and_v2_ext() {
        let mut st = snapshot(2);
        st.monsters = vec![
            SyncMonster { name: "BronzeOrb".to_string(), hp: 40, max_hp: 52, alive: true, intent: "ATTACK".to_string(), intent_damage: 8, intent_hits: 1, ..Default::default() },
            SyncMonster { name: "BronzeOrb".to_string(), hp: 40, max_hp: 52, alive: true, intent: "ATTACK".to_string(), intent_damage: 8, intent_hits: 1, ..Default::default() },
            SyncMonster { name: "BronzeOrb".to_string(), hp: 40, max_hp: 52, alive: true, intent: "ATTACK".to_string(), intent_damage: 8, intent_hits: 1, ..Default::default() },
            SyncMonster { name: "BronzeOrb".to_string(), hp: 40, max_hp: 52, alive: true, intent: "ATTACK".to_string(), intent_damage: 8, intent_hits: 1, ..Default::default() },
            SyncMonster { name: "BronzeOrb".to_string(), hp: 40, max_hp: 52, alive: true, intent: "ATTACK".to_string(), intent_damage: 8, intent_hits: 1, ..Default::default() },
        ];
        st.monster_misc = vec![0; 5];
        let mut buf = encode_test_direct_v2(&st, None, 16, false);
        buf[9] |= FLAG_HAS_V2_EXT;
        // times_damaged = 5
        buf.extend_from_slice(&5i32.to_le_bytes());
        // stasis_cards_cnt = 1 (monster 4 holds Strike_R+1, upg=1, cost=1, misc=0)
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&4u16.to_le_bytes());
        let cid = b"Strike_R";
        buf.extend_from_slice(&(cid.len() as u16).to_le_bytes());
        buf.extend_from_slice(cid);
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&0i32.to_le_bytes());
        // card_misc_cnt = 1 (hand[0] misc = 19)
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.push(0u8);
        buf.extend_from_slice(&0u16.to_le_bytes());
        buf.extend_from_slice(&19i32.to_le_bytes());

        let total = buf.len() as u32;
        buf[4..8].copy_from_slice(&total.to_le_bytes());
        let (parsed, _, _, _) = parse_direct_request(&buf).unwrap();
        assert_eq!(parsed.monsters.len(), 5);
        assert!(parsed.monsters[4].stasis_card.is_some());
        assert_eq!(parsed.hand[0].misc, 19);
        assert!(parsed.player.powers.iter().any(|(k, v)| k == "TimesDamaged" && *v == 5));
    }

    #[test]
    fn parse_is_tree_env_config_defaults_and_overrides() {
        let def_cfg = parse_is_tree_env_config(|_| None);
        assert!((def_cfg.kl_beta - 0.02).abs() < 1e-6);
        assert!((def_cfg.uncertainty_gate - 0.98).abs() < 1e-6);
        assert_eq!(def_cfg.max_root_actions, 4);
        assert!(def_cfg.auto_end_turn);
        assert!(!def_cfg.unified_vpub_terminal);
        assert!((def_cfg.gate_temp - 1.0).abs() < 1e-6);

        let custom = parse_is_tree_env_config(|k| match k {
            "STSAI_IS_TREE_KL_BETA" => Some("0.06".to_string()),
            "STSAI_IS_TREE_GATE" => Some("0.90".to_string()),
            "STSAI_IS_TREE_MAX_ROOT" => Some("8".to_string()),
            "STSAI_IS_TREE_AUTO_END_TURN" => Some("false".to_string()),
            "STSAI_IS_TREE_UNIFIED_VPUB" => Some("1".to_string()),
            "STSAI_IS_TREE_GATE_TEMP" => Some("2.25".to_string()),
            _ => None,
        });
        assert!((custom.kl_beta - 0.06).abs() < 1e-6);
        assert!((custom.uncertainty_gate - 0.90).abs() < 1e-6);
        assert_eq!(custom.max_root_actions, 8);
        assert!(!custom.auto_end_turn);
        assert!(custom.unified_vpub_terminal);
        assert!((custom.gate_temp - 2.25).abs() < 1e-6);

        let with_eps = parse_is_tree_env_config(|k| match k {
            "STSAI_IS_TREE_UNIFIED_VPUB" => Some("1".to_string()),
            "STSAI_IS_TREE_VPUB_REL_EPS" => Some("0.20".to_string()),
            _ => None,
        });
        assert!(with_eps.unified_vpub_terminal);
        assert!((with_eps.vpub_rel_dv_eps - 0.20).abs() < 1e-6);

        let clamped = parse_is_tree_env_config(|k| match k {
            "STSAI_IS_TREE_UNIFIED_VPUB" => Some("0".to_string()),
            "STSAI_IS_TREE_VPUB_REL_EPS" => Some("-0.5".to_string()),
            "STSAI_IS_TREE_GATE_TEMP" => Some("0.001".to_string()),
            _ => None,
        });
        assert!(!clamped.unified_vpub_terminal);
        assert!((clamped.vpub_rel_dv_eps - 0.0).abs() < 1e-6);
        assert!((clamped.gate_temp - 0.05).abs() < 1e-6);
    }

}
