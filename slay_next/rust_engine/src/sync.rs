//! fidelity12 search-pilot milestone 2: mid-battle state injection.
//!
//! The Java mod sends the LIVE battle state at every decision point (SYNC
//! protocol, docs/plans/search_pilot.md §3). The engine reconstructs a `Game`
//! from it and runs neural-guided search on top.
//!
//! DETERMINIZATION (ISMCTS core): the draw-pile ORDER is hidden information —
//! the AI never sees it in the real game. The caller therefore sends the
//! unknown-card multiset (`draw_pool` = master deck minus hand/discard/exhaust)
//! and each search simulation gets its OWN seeded reshuffle of that pool, so
//! card-order luck averages out across simulations. The mod serialises the REAL
//! ordered `p.drawPile.group`, so the grounded determinization (sim_idx 0) keeps
//! that order and only sim_idx > 0 reshuffles.
//!
//! Known approximations (documented, acceptable for the pilot):
//!   * draw-pile cards carry no upgrade info (upgrades of unseen cards are
//!     unknowable; the mod may still mark known-upgraded cards);
//!   * monster future move sequences restart from `move_idx = 0` — search only
//!     trusts the CURRENT intent, exactly what the real game shows;
//!   * unknown potions encode as empty slots (safe side).

use crate::card::{Card, CardId};
use crate::game::{Game, MonsterVec};
use crate::monster::{
    Intent, Monster, AUTO_BOOST, AUTO_FLAIL, AUTO_HYPER_BEAM, AUTO_STUNNED,
    CHAMP_ANGER, CHAMP_EXECUTE, CHAMP_FACE_SLAP, CHAMP_HEAVY_SLASH, CHAMP_TAUNT,
};
use crate::player::{Player, PotionId, Stance};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// One card reference. `upgraded` may legitimately be unknown for draw-pool
/// cards (hidden information) — the mod decides what it can know.
/// `cost` carries the real-game costForTurn when known (fidelity13 M3
/// cost-override channel: Snecko randomization, discounts, Setup, Madness —
/// modifiers that leave no traceable power); None = use the table cost.
#[derive(Debug, Clone, Default)]
pub struct SyncCard {
    pub id: String,
    pub upgraded: bool,
    pub upgrade_count: u8,
    pub cost: Option<i32>,
    pub misc: i32,
}

impl SyncCard {
    pub fn card(&self) -> Card {
        let up_cnt = if self.upgrade_count > 0 {
            self.upgrade_count
        } else if self.upgraded {
            1
        } else {
            0
        };
        let mut c = Card::new_with_upgrades(CardId::from_str(&self.id), up_cnt);
        c.cost_override = self.cost;
        c
    }
}

/// Parse the mod's card-token format: "CardId", "CardId+", or "CardId+N" (upgrade level).
/// Used by both the Java snapshot and the pyo3 SYNC bindings.
pub fn parse_card_token(s: &str) -> SyncCard {
    if let Some(pos) = s.rfind('+') {
        let tail = &s[pos + 1..];
        if pos > 0 && !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
            let cnt: u8 = tail.parse::<u32>().unwrap_or(1).clamp(1, u8::MAX as u32) as u8;
            return SyncCard {
                id: s[..pos].to_string(),
                upgraded: cnt > 0,
                upgrade_count: cnt,
                cost: None,
                misc: 0,
            };
        }
    }
    SyncCard {
        id: s.to_string(),
        upgraded: false,
        upgrade_count: 0,
        cost: None,
        misc: 0,
    }
}

/// Token + optional live costForTurn -> SyncCard.
pub fn parse_card_token_with_cost(s: &str, cost: Option<i32>) -> SyncCard {
    let mut sc = parse_card_token(s);
    sc.cost = cost;
    sc
}

#[derive(Debug, Clone, Default)]
pub struct SyncPlayer {
    pub hp: i32,
    pub max_hp: i32,
    pub block: i32,
    pub energy: i32,
    pub max_energy: i32,
    /// (power name, amount) pairs using real-game power IDs ("Strength",
    /// "Vulnerable", "Demon Form", ...). Unmapped names are ignored.
    pub powers: Vec<(String, i32)>,
    /// Up to 3 potion ids (real-game IDs); None/unknown = empty slot.
    pub potions: Vec<Option<String>>,
    pub relics: Vec<String>,
}

impl SyncPlayer {
    pub fn add_relic(&mut self, id: &str, counter: i32) {
        if counter >= 0 {
            self.relics.push(format!("{{\"id\":\"{}\",\"counter\":{}}}", id, counter));
        } else {
            self.relics.push(id.to_string());
        }
    }
}

/// Parse a single relic JSON object or key-value token:
/// e.g. `{"id": "Happy Flower", "counter": 2}`, `{"id":"Pen Nib","counter":9}`, or `"Happy Flower:2"`.
pub fn parse_single_relic_json(s: &str) -> Option<(String, i32)> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Check key-value separator if not JSON (e.g. "Happy Flower:2")
    if !trimmed.starts_with('{') {
        if let Some(pos) = trimmed.rfind(':') {
            let (name, val_str) = trimmed.split_at(pos);
            if let Ok(val) = val_str[1..].trim().parse::<i32>() {
                return Some((name.trim().to_string(), val));
            }
        }
        return None;
    }

    // JSON format: extract "id" or "name"
    let id_key = if trimmed.contains("\"id\"") {
        "\"id\""
    } else if trimmed.contains("\"name\"") {
        "\"name\""
    } else {
        return None;
    };

    let key_pos = trimmed.find(id_key)?;
    let after_key = &trimmed[key_pos + id_key.len()..];
    let colon_pos = after_key.find(':')?;
    let after_colon = after_key[colon_pos + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let rest = &after_colon[1..];
    let end_quote = rest.find('"')?;
    let id = rest[..end_quote].to_string();

    // Extract "counter": N (optional, default -1)
    let counter = if let Some(cnt_pos) = trimmed.find("\"counter\"") {
        let after_cnt = &trimmed[cnt_pos + 9..];
        if let Some(c_colon) = after_cnt.find(':') {
            let num_part = after_cnt[c_colon + 1..].trim_start();
            let mut digits = String::new();
            for ch in num_part.chars() {
                if ch.is_ascii_digit() || (ch == '-' && digits.is_empty()) {
                    digits.push(ch);
                } else if !digits.is_empty() {
                    break;
                }
            }
            digits.parse::<i32>().unwrap_or(-1)
        } else {
            -1
        }
    } else {
        -1
    };

    Some((id, counter))
}

/// Parse JSON array or string containing multiple relic objects:
/// e.g. `[{"id":"Burning Blood","counter":-1},{"id":"Happy Flower","counter":2}]`.
pub fn parse_relics_from_json(json: &str) -> Vec<(String, i32)> {
    let mut results = Vec::new();
    let s = json.trim();
    let mut pos = 0;
    while let Some(start) = s[pos..].find('{') {
        let abs_start = pos + start;
        if let Some(end) = s[abs_start..].find('}') {
            let obj_str = &s[abs_start..=abs_start + end];
            if let Some((id, counter)) = parse_single_relic_json(obj_str) {
                results.push((id, counter));
            }
            pos = abs_start + end + 1;
        } else {
            break;
        }
    }
    results
}

/// Parse a list of relic entries (which may be plain names, JSON objects, or key-value tokens).
/// Returns clean relic names for observation encoding and extracted counters.
pub fn parse_relic_list(relics: &[String]) -> (Vec<String>, Vec<(String, i32)>) {
    let mut names = Vec::new();
    let mut counters = Vec::new();
    for r in relics {
        let trimmed = r.trim();
        if trimmed.starts_with('[') {
            let parsed = parse_relics_from_json(trimmed);
            for (id, cnt) in parsed {
                names.push(id.clone());
                counters.push((id, cnt));
            }
            continue;
        }
        if let Some((id, cnt)) = parse_single_relic_json(trimmed) {
            names.push(id.clone());
            counters.push((id, cnt));
            continue;
        }
        names.push(r.clone());
    }
    (names, counters)
}

/// Hydrate live relic counters onto Player.
pub fn hydrate_relic_counters(player: &mut Player, counters: &[(String, i32)]) {
    for (name, counter) in counters {
        let n = norm(name);
        match n.as_str() {
            "pennib" => {
                if *counter >= 0 {
                    player.pen_nib_count = *counter;
                    player.pen_nib_active = *counter == 9;
                }
            }
            "happyflower" => {
                if *counter >= 0 {
                    player.happy_flower_counter = *counter % 3;
                }
            }
            "incenseburner" => {
                if *counter >= 0 {
                    player.incense_burner_counter = *counter % 6;
                }
            }
            "sundial" => {
                if *counter >= 0 {
                    player.sundial_counter = *counter % 3;
                }
            }
            "centennialpuzzle" => {
                if *counter == 1 || *counter == -2 {
                    player.centennial_triggered = true;
                } else if *counter == 0 {
                    player.centennial_triggered = false;
                }
            }
            "girya" => {
                if *counter >= 0 {
                    player.girya_counter = (*counter).min(3);
                }
            }
            "nunchaku" => {
                if *counter >= 0 {
                    player.nunchaku_count = *counter % 10;
                }
            }
            "inkbottle" => {
                if *counter >= 0 {
                    player.ink_bottle_count = *counter % 10;
                }
            }
            "velvetchoker" | "cardsplayedthisturn" => {
                if *counter >= 0 {
                    player.cards_played_this_turn = *counter as usize;
                }
            }
            "shuriken" | "kunai" | "ornamentalfan" => {
                if *counter >= 0 {
                    player.attacks_played_this_turn = player.attacks_played_this_turn.max(*counter as usize);
                }
            }
            "pocketwatch" => {
                if *counter >= 0 {
                    player.cards_played_this_turn = player.cards_played_this_turn.max(*counter as usize);
                }
            }
            "necronomicon" => {
                player.necronomicon_active = *counter != 0 && *counter != -2;
            }
            "omamori" => {
                if *counter >= 0 {
                    player.omamori_charges = (*counter).clamp(0, 2) as u8;
                }
            }
            "lizardtail" => {
                if *counter == -2 {
                    player.lizard_tail_used = true;
                }
            }
            "ancientteaset" => {
                if *counter == -2 {
                    player.ancient_tea_set_ready = true;
                }
            }
            "letteropener" => {
                if *counter >= 0 {
                    player.skills_played_this_turn = (*counter as usize) % 3;
                }
            }
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SyncMonster {
    pub name: String,
    pub hp: i32,
    pub max_hp: i32,
    pub block: i32,
    pub alive: bool,
    /// Intent name as the game reports it ("ATTACK", "ATTACK_DEBUFF",
    /// "STRONG_DEBUFF", "BUFF", "DEBUFF", "DEFEND", "SLEEP", "UNKNOWN", ...).
    pub intent: String,
    /// Base damage (Strength NOT folded in — the encoder folds it live, same
    /// semantics as the training-side obs).
    pub intent_damage: i32,
    pub intent_hits: i32,
    pub intent_block: i32,
    pub intent_slimed: i32,
    pub powers: Vec<(String, i32)>,
    /// The live move byte the game is telegraphing, and the previous one
    /// (`AbstractMonster.nextMove` / the tail of `moveHistory`). The mod has
    /// always serialised both (`BossSnapshotBuilder.java:209-210`) and the parser
    /// used to drop them, which left the injected monster's move state to whatever
    /// `Monster::new`'s discarded construction roll happened to leave behind. For
    /// every monster whose `getMove` branches on `num` or on `lastMove(...)` that
    /// is a phantom state: the move can never repeat when it should, or the real
    /// move sequence is unpredictable. See `hydrate_move_history`.
    pub move_id: i32,
    pub last_move_id: i32,
    pub second_last_move_id: i32,
    pub stasis_card: Option<SyncCard>,
}

#[derive(Debug, Clone, Default)]
pub struct SyncBattleState {
    pub player: SyncPlayer,
    pub hand: Vec<SyncCard>,
    /// Unknown cards (multiset, no order) — determinized per simulation.
    pub draw_pool: Vec<SyncCard>,
    pub discard: Vec<SyncCard>,
    pub exhaust: Vec<SyncCard>,
    pub monsters: Vec<SyncMonster>,
    /// Index-aligned with `monsters`: the mod's per-monster `misc_info`
    /// telemetry (`BossSnapshotBuilder.getMonsterMiscInfo`), 0 = "nothing to
    /// restore`. See `monster_misc_info` for the encoding.
    pub monster_misc: Vec<i32>,
    /// Live real-game RNG counters/seeds (`combat_state.rngs`). Purely a search
    /// seed mixer — the engine does NOT reimplement java.util Random.
    pub rng_state: Option<SyncRngState>,
    pub turn: i32,
    pub rng_seed: u64,
    pub floor: i32,
    pub act: i32,
    pub is_hard_or_boss: Option<bool>,
    pub floors_to_boss: Option<f32>,
    pub player_facing: Option<usize>,
    pub ascension_level: u8,
}

/// One real-game RNG channel exactly as `BossSnapshotBuilder.rngJson` writes it:
/// java.util's per-RNG draw `counter` plus the two unsigned state words
/// (`Long.toUnsignedString` -> decimal, so they can exceed i64::MAX).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SyncRngChannel {
    pub counter: i64,
    pub seed0: u64,
    pub seed1: u64,
}

/// The six `combat_state.rngs` channels the mod serialises. Only the channels
/// that actually shape a battle simulation are mixed into the search seed:
/// ai (monster move rolls), card_random (card RNG), misc, monster_hp (per-monster
/// damage rolls) and shuffle (pile shuffles). `potion` is deliberately unused.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SyncRngState {
    pub ai: SyncRngChannel,
    pub card_random: SyncRngChannel,
    pub misc: SyncRngChannel,
    pub monster_hp: SyncRngChannel,
    pub potion: SyncRngChannel,
    pub shuffle: SyncRngChannel,
}

/// Golden-ratio multiplier used to spread determinization seeds (unchanged from
/// the original determinization scheme).
pub const DET_SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;

impl SyncRngState {
    /// FNV-1a style mix of the five battle-relevant channels. Deterministic and
    /// cheap: different real battles that share `Settings.seed` produce different
    /// mixes, so the on-device search no longer replays the same noise.
    fn search_mix(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let absorb = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01B3);
        };
        for ch in [self.ai, self.card_random, self.misc, self.monster_hp, self.shuffle] {
            absorb(&mut h, ch.counter as u64);
            absorb(&mut h, ch.seed0);
            absorb(&mut h, ch.seed1);
        }
        // Finish so that an all-mix-zero input still scrambles the low bits.
        h ^ (h >> 29)
    }
}

impl SyncBattleState {
    /// Deterministic search/determinization seed for `sim_idx`: the real seed,
    /// the determinization stride and — when the mod shipped `rngs` — a mix of
    /// the live real-game RNG state.
    pub fn search_seed(&self, sim_idx: u64) -> u64 {
        self.rng_seed
            .wrapping_add(sim_idx.wrapping_mul(DET_SEED_STRIDE))
            .wrapping_add(self.rng_state.map_or(0, |r| r.search_mix()))
    }

    pub fn hides_enemy_intents(&self) -> bool {
        let (clean, _) = parse_relic_list(&self.player.relics);
        clean.iter().any(|r| {
            let n = norm(r);
            n == "runicdome"
        })
    }
}

/// Encode a monster's live state into the mod's `misc_info` integer
/// (`BossSnapshotBuilder.getMonsterMiscInfo`). Used by the SYNC extract helper so
/// the injection round-trip carries these fields, and as the single place that
/// documents the encoding next to its decoder.
pub fn monster_misc_info(m: &Monster, _player_hp: i32) -> i32 {
    match m.name.as_str() {
        // 1. Hexaghost: orbActiveCount (0..6)
        "Hexaghost" => {
            if m.turn == 0 {
                0
            } else if m.turn == 1 {
                6
            } else {
                (m.hex_orb_count + 6) % 7
            }
        }
        // 2. BookOfStabbing: stabCount (hex_orb_count is repurposed for it).
        "BookOfStabbing" => m.hex_orb_count,
        // 3. GremlinWizard: currentCharge.
        "GremlinWizard" => m.charge_count,
        // 4. Champ: bit0-1 forgeTimes, bit2 phase2(thresholdReached).
        "Champ" => (if m.phase2 { 4 } else { 0 }) | (m.forge_count & 0x3),
        // 5. TimeEater: bit0 usedHaste (phase2).
        "TimeEater" => i32::from(m.phase2),
        // 6. BronzeOrb: bit0 usedStasis.
        "BronzeOrb" => i32::from(m.used_stasis),
        // 7. RedSlaver: bit0 usedEntangle.
        "SlaverRed" | "RedSlaver" => i32::from(m.used_entangle),
        // 9. Spiker: thornsCount.
        "Spiker" => m.charge_count,
        // 10. BronzeAutomaton: num_turns (0..4).
        "BronzeAutomaton" => m.num_turns.clamp(0, 4),
        // 11. AwakenedOne: bit0 = phase 2 (engine: move_idx 10).
        "AwakenedOne" => i32::from(m.move_idx == 10),
        // 12. Lice: biteDamage roll. 13. Darkling: nipDmg roll.
        "LouseNormal" | "LouseDefensive" | "Darkling" => m.rolled_damage,
        // 14. TheGuardian: dmgThreshold (30 base, +10 per mode shift).
        "TheGuardian" => m.guardian_threshold,
        // Lagavulin: bit 4 isOut, bit 0-3 debuffTurnCount.
        "Lagavulin" => {
            let is_out = if m.move_idx == 1 { 16 } else { 0 };
            let dt = match m.hex_orb_count {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            is_out | dt
        }
        // 8. WrithingMass (usedImplant) and 15. Looter/Mugger (stolenGold) have no
        // engine-side counterpart: the sim models neither Implant nor gold theft.
        _ => 0,
    }
}

/// Restore the monster's live move position from the game's own move bytes.
///
/// `BossSnapshotBuilder.java:209-210` has always serialised `move_id`
/// (`AbstractMonster.nextMove`, the move being telegraphed right now) and
/// `last_move_id` (the tail of `moveHistory`), and the parser used to drop both.
/// That left the injected monster's move state to whatever `Monster::new`'s
/// discarded construction roll happened to leave, i.e. a phantom history.
///
/// The on-device MCTS reconstructs a battle from this state and then plays it out
/// against the engine's own move table, so a wrong position means the search values
/// a fight that is not the fight the player is in. It only affects the deployed path
/// (the sim's own battles advance their rings from the constructor onward).
///
/// Java move bytes (`AbstractMonster.setMove`) are per-monster, so the mapping is
/// per-monster; where the engine's `move_idx` already uses the Java bytes
/// (Champ 1-7, Automaton 1-5, Collector 1-5) `last_move` is set directly. TheGuardian
/// uses a different encoding (a ring counter), so its position is re-derived here.
///
/// `-1` means the field was absent from the snapshot, in which case nothing is
/// changed and the intent-derived hydration stays in charge.
fn hydrate_move_history(m: &mut Monster, move_id: i32, last_move_id: i32, second_last_move_id: i32) {
    let mn = norm(&m.name);
    if mn.contains("theguardian") || mn == "guardian" {
        // TheGuardian.java:71-77 move bytes, and the engine's ring encoding:
        //   open ring     hex_orb_count 0 Charge Up, 1 Fierce Bash, 2 Vent Steam,
        //                                  3 Whirlwind
        //   defensive     move_idx 2, hex_orb_count 0 Roll Attack, 1 Twin Slam
        // TheGuardian.getMove itself only branches on `isOpen` (CHARGE_UP when open,
        // ROLL_ATTACK when closed), so the live move byte identifies the ring exactly.
        let ring = match move_id {
            6 => Some((0u8, 1)),   // CHARGE_UP    -> open, position 0
            2 => Some((0u8, 2)),   // FIERCE_BASH  -> open, position 1
            7 => Some((0u8, 3)),   // VENT_STEAM   -> open, position 2
            5 => Some((0u8, 0)),   // WHIRLWIND    -> open, position 3 (ring wraps)
            1 => Some((2u8, 0)),   // CLOSE_UP     -> defensive, position 0
            3 => Some((2u8, 1)),   // ROLL_ATTACK  -> defensive, position 1
            4 => Some((2u8, 2)),   // TWIN_SLAM    -> defensive, position 2
            _ => None,
        };
        if let Some((move_idx, orb)) = ring {
            m.move_idx = move_idx;
            m.hex_orb_count = orb;
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }

    if mn.contains("hexaghost") {
        match move_id {
            5 => {
                m.turn = 0;
            }
            1 => {
                m.turn = 1;
                m.hex_orb_count = 0;
            }
            _ => {
                m.turn = 2.max(m.turn);
            }
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }

    if mn.contains("lagavulin") {
        if move_id != 5 && move_id >= 0 {
            m.move_idx = 1;
            m.metallicize = 0;
            if move_id == 3 {
                if last_move_id == 3 {
                    m.hex_orb_count = 2;
                } else {
                    m.hex_orb_count = 1;
                }
            } else if move_id == 1 {
                m.hex_orb_count = 0;
            }
        } else if move_id == 5 {
            m.move_idx = 0;
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }

    if mn.contains("automaton") {
        m.turn = 1.max(m.turn);
        match move_id {
            x if x == AUTO_HYPER_BEAM as i32 => {
                m.move_idx = 2;
                m.last_move = AUTO_HYPER_BEAM;
                m.num_turns = 0;
            }
            x if x == AUTO_STUNNED as i32 => {
                m.move_idx = 3;
                m.last_move = AUTO_STUNNED;
                m.num_turns = 0;
            }
            x if x == AUTO_FLAIL as i32 => {
                m.move_idx = AUTO_FLAIL;
                m.last_move = AUTO_FLAIL;
            }
            x if x == AUTO_BOOST as i32 => {
                m.move_idx = AUTO_BOOST;
                m.last_move = AUTO_BOOST;
            }
            _ => {}
        }
        if last_move_id >= 0 {
            if move_id != AUTO_HYPER_BEAM as i32 && move_id != AUTO_STUNNED as i32 {
                m.last_move = last_move_id.clamp(0, 255) as u8;
            }
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }

    // Generic path: monsters whose engine move_idx uses the Java move byte, so
    // restoring last_move and second_last_move makes last_two_moves(...) guards behave.
    if last_move_id >= 0 {
        m.last_move = last_move_id.clamp(0, 255) as u8;
    }
    if second_last_move_id >= 0 {
        m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
    }
    if mn.contains("bronzeorb") {
        if move_id >= 0 {
            m.move_idx = move_id.clamp(0, 255) as u8;
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }
    if mn.contains("champ") {
        // Champ's own bytes already match the engine's CHAMP_* constants.
        if move_id >= 0 {
            m.move_idx = move_id.clamp(0, 255) as u8;
        }
        return;
    }
    if mn.contains("collector") || mn == "thecollector" {
        if move_id > 0 {
            m.move_idx = match move_id {
                2 if second_last_move_id == 2 => 12,
                1..=5 => move_id as u8,
                _ => m.move_idx,
            };
        } else if last_move_id > 0 {
            // Runic Dome (move_id == -1): restore executed move history sentinels
            // so !lastMove(5), !lastMove(3), and !lastTwoMoves(2) hold on re-roll.
            m.move_idx = match last_move_id {
                5 => 55,
                2 if second_last_move_id == 2 => 12,
                1..=4 => last_move_id as u8,
                _ => m.move_idx,
            };
        }
        return;
    }
    if mn.contains("spireshield") {
        if (1..=3).contains(&move_id) {
            m.move_idx = move_id as u8;
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }
    if mn.contains("spirespear") {
        if (1..=3).contains(&move_id) {
            m.move_idx = move_id as u8;
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
        return;
    }
    if mn.contains("corruptheart") || mn == "heart" {
        if (1..=4).contains(&move_id) {
            m.move_idx = move_id as u8;
        } else if (1..=4).contains(&last_move_id) {
            m.move_idx = last_move_id as u8;
        }
        if last_move_id >= 0 {
            m.last_move = last_move_id.clamp(0, 255) as u8;
        }
        if second_last_move_id >= 0 {
            m.second_last_move = second_last_move_id.clamp(0, 255) as u8;
        }
    }
}

/// Restore the per-monster state carried by `misc_info`
/// (`BossSnapshotBuilder.getMonsterMiscInfo`). A 0 channel carries no state (the
/// mod only writes it when there is something to report), so constructor defaults
/// are kept — that is the "intent-derived hydration" fallback path.
fn apply_monster_misc_info(m: &mut Monster, misc: i32) {
    match m.name.as_str() {
        // 1. Hexaghost: misc is orbActiveCount (0..6).
        // Since m.hex_orb_count stores the NEXT move index to be rolled at the end
        // of the current turn, advance it by 1 from the snapshot's orbActiveCount.
        "Hexaghost" => {
            m.hex_orb_count = (misc.clamp(0, 6) + 1) % 7;
        }
        // 2. BookOfStabbing: stabCount -> the multi-stab chain length.
        "BookOfStabbing" => {
            if misc > 0 {
                m.hex_orb_count = misc;
            }
        }
        // 3. GremlinWizard: currentCharge.
        "GremlinWizard" => m.charge_count = misc,
        // 4. Champ: bit0-1 forgeTimes, bit2 phase2.
        "Champ" => {
            if misc & 4 != 0 {
                m.phase2 = true;
            }
            m.forge_count = misc & 0x3;
        }
        // 5. TimeEater: usedHaste — the engine models spent Haste as phase2.
        "TimeEater" => {
            if misc & 1 != 0 {
                m.phase2 = true;
                m.move_idx = 2;
            }
        }
        // 6. BronzeOrb: usedStasis (OR-ed with the "Stasis" power-list path).
        "BronzeOrb" => {
            if misc & 1 != 0 {
                m.used_stasis = true;
            }
        }
        // 7. RedSlaver: usedEntangle.
        "SlaverRed" | "RedSlaver" => {
            if misc & 1 != 0 {
                m.used_entangle = true;
            }
        }
        // 9. Spiker: thornsCount.
        "Spiker" => m.charge_count = misc,
        // 10. BronzeAutomaton: num_turns (0..4).
        "BronzeAutomaton" => {
            m.num_turns = misc.clamp(0, 4);
        }
        // 11. AwakenedOne: phase 2 (no "Unawakened" power) -> move_idx 10, curiosity false.
        "AwakenedOne" => {
            if misc & 1 != 0 {
                m.phase2 = true;
                m.curiosity = false;
                m.move_idx = 10;
            }
        }
        // 12. Lice: biteDamage roll. 13. Darkling: nipDmg roll.
        "LouseNormal" | "LouseDefensive" | "Darkling" => {
            if misc > 0 {
                m.rolled_damage = misc;
            }
        }
        // 14. TheGuardian: dmgThreshold — the highest-value channel: it decides
        // when the reconstructed Guardian mode-shifts.
        "TheGuardian" => {
            if misc > 0 {
                m.guardian_threshold = misc;
            }
        }
        // Lagavulin: bit 4 isOut, bit 0-3 debuffTurnCount.
        "Lagavulin" => {
            let is_out = (misc & 16) != 0;
            let debuff_turns = misc & 0xF;
            if is_out {
                m.move_idx = 1;
                m.hex_orb_count = match debuff_turns {
                    0 => 1,
                    1 => 2,
                    _ => 0,
                };
                m.metallicize = 0;
            }
        }
        // 8. WrithingMass (usedImplant) and 15. Looter/Mugger (stolenGold) are
        // reported by the mod but have no engine-side state to restore.
        _ => {}
    }
}

fn parse_intent(s: &str) -> Intent {
    match s.to_ascii_uppercase().as_str() {
        "ATTACK" => Intent::Attack,
        "ATTACK_DEFEND" => Intent::AttackDefend,
        "ATTACK_BUFF" => Intent::AttackBuff,
        "ATTACK_DEBUFF" => Intent::AttackDebuff,
        "BUFF" | "DEFEND_BUFF" => Intent::Buff,
        "DEBUFF" | "STRONG_DEBUFF" | "DEFEND_DEBUFF" => Intent::Debuff,
        "DEFEND" => Intent::Defend,
        "SLEEP" => Intent::Sleep,
        "STUN" => Intent::Stun,
        // The engine has no Escape variant: fleeing monsters encode as
        // non-threatening unknowns.
        "ESCAPE" => Intent::Unknown,
        _ => Intent::Unknown,
    }
}

fn norm(name: &str) -> String {
    name.chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

pub(crate) fn parse_potion(name: &str) -> Option<PotionId> {
    use PotionId::*;
    // Real-game potion IDs mix spaced names ("Fruit Juice", "Block Potion")
    // and class-style ids ("BloodPotion", "LiquidBronze"); normalize both.
    Some(match norm(name).as_str() {
        "bloodpotion" => BloodPotion,
        "elixir" | "elixirpotion" => ElixirPotion,
        "heartofiron" => HeartOfIron,
        "firepotion" => FirePotion,
        "blockpotion" => BlockPotion,
        "strengthpotion" => StrengthPotion,
        "speedpotion" => SpeedPotion,
        "dexteritypotion" => DexterityPotion,
        "swiftpotion" => SwiftPotion,
        "flexpotion" | "steroidpotion" => FlexPotion,
        "blessingoftheforge" => BlessingOfTheForge,
        "liquidmemories" => LiquidMemories,
        "sneckooil" => SneckoOil,
        "energypotion" => EnergyPotion,
        "explosivepotion" => ExplosivePotion,
        "fearpotion" => FearPotion,
        "weakpotion" | "weakenpotion" => WeakPotion,
        "attackpotion" => AttackPotion,
        "skillpotion" => SkillPotion,
        "powerpotion" => PowerPotion,
        "colorlesspotion" => ColorlessPotion,
        "regenpotion" => RegenPotion,
        "duplicationpotion" => DuplicationPotion,
        "distilledchaos" | "distilledchaospotion" => DistilledChaos,
        "liquidbronze" => LiquidBronze,
        "gamblersbrew" => GamblersBrew,
        "essenceofsteel" => EssenceOfSteel,
        "ancientpotion" => AncientPotion,
        "cultistpotion" => CultistPotion,
        "fairyinabottle" | "fairypotion" => FairyInABottle,
        "fruitjuice" => FruitJuice,
        "entropicbrew" => EntropicBrew,
        "smokebomb" => SmokeBomb,
        // Real-game potions outside the known table (BlessingOfTheForge etc.):
        // Java encodes them with the 0.16 fallback — UnknownPotion mirrors it.
        _ => UnknownPotion,
    })
}

fn apply_player_powers(p: &mut Player, powers: &[(String, i32)]) {
    for (name, amt) in powers {
        let n = norm(name);
        match n.as_str() {
            "strength" => p.strength = *amt,
            "dexterity" => p.dexterity = *amt,
            "vulnerable" => p.vulnerable = *amt,
            // Real-game power ID for weak is "Weakened" (75 dump occurrences
            // previously fell through unmapped -> obs[6] always 0 on real obs).
            "weak" | "weakened" => p.weak = *amt,
            "frail" => p.frail = *amt,
            "metallicize" => p.metallicize = *amt,
            "ritual" => p.ritual = *amt,
            // The real player-side Intangible power id is "IntangiblePlayer"
            // (IntangiblePlayerPower.POWER_ID, applied by Apparition / Wraith Form /
            // Ghost in a Jar / Incense Burner). StateEncoder reads both spellings,
            // so the injection path must too — otherwise the Java-encoded obs
            // carries obs[13] != 0 while the reconstructed battle the MCTS actually
            // plays has player.intangible == 0, and every turn under Intangible is
            // mis-valued (audit finding B2, second half).
            "intangible" | "intangibleplayer" => p.intangible = *amt,
            "artifact" => p.artifact = *amt,
            "thorns" => p.thorns = *amt,
            "buffer" => p.buffer = *amt,
            "regen" | "regeneration" => p.regen = *amt,
            "demonform" => p.demon_form = *amt,
            "feel nopain" | "feelnopain" => p.feel_no_pain = *amt,
            "darkembrace" => p.dark_embrace = *amt,
            "corruption" => p.corruption = *amt != 0,
            "barricade" => p.barricade = *amt != 0,
            "flamebarrier" => p.flame_barrier = *amt,
            "juggernaut" => p.juggernaut = *amt,
            "rupture" => p.rupture = *amt,
            "combust" => p.combust = *amt,
            "rage" => p.rage = *amt,
            "doubletap" => p.double_tap = *amt,
            "berserk" => p.berserk = *amt,
            "brutality" => p.brutality = *amt,
            "evolve" => p.evolve = *amt,
            "firebreathing" => p.fire_breathing = *amt,
            "focus" => p.focus = *amt,
            "mantra" => p.mantra = *amt,
            "platedarmor" => p.plated_armor = *amt,
            "hex" => p.hex = *amt != 0,
            "confusion" => p.confused = *amt != 0,
            "entangled" => p.entangled = *amt != 0,
            "constricted" => p.constricted = *amt,
            "no draw" | "nodraw" => p.no_draw_this_turn = *amt != 0,
            "no block" | "noblock" => p.no_block = *amt,
            "draw reduction" | "drawreduction" => p.draw_reduction = *amt,
            "wrath" | "stance_wrath" => p.stance = Stance::Wrath,
            "calm" | "stance_calm" => p.stance = Stance::Calm,
            "divinity" | "stance_divinity" => p.stance = Stance::Divinity,
            "flex" | "losestrength" => p.flex_loss = *amt,
            "dexloss" | "losedexterity" => p.dex_loss = *amt,
            "vigor" => p.vigor = *amt,
            "blur" => p.blur = *amt,
            "nextturnblock" => p.self_forming_clay_block += *amt,
            "duplication" | "duplicationpower" => p.duplication = *amt,
            "energized" | "energizedblue" => p.energized = *amt,
            "drawcard" | "drawcardnextturn" => p.draw_card_next_turn = *amt,
            "burst" => p.burst_count = *amt,
            "noxiousfumes" => p.noxious_fumes = *amt,
            "equilibrium" | "retainhand" => p.retain_hand = *amt != 0,
            "echo" | "echoform" => p.echo_form_charges = *amt,
            "electrodynamics" => p.electrodynamics = *amt != 0,
            "selfrepair" => p.self_repair = *amt,
            "sadistic" | "sadisticnature" => p.sadistic_nature = *amt,
            "panache" => {
                // Vanilla PanachePower.amount is the remaining card countdown (5..=1); damage (10/14) is private.
                if *amt > 5 {
                    p.panache_damage = *amt;
                    p.panache_count = 0;
                } else if *amt > 0 {
                    p.panache_damage = 10;
                    p.panache_count = (5 - (*amt).clamp(1, 5)) as usize;
                }
            }
            "omega" => p.omega_damage = *amt,
            "mayhem" => p.mayhem = *amt,
            "magnetism" => p.magnetism = *amt,
            "surrounded" => p.surrounded = *amt != 0,
            "pennib" => p.pen_nib_power = *amt != 0,
            k if k.starts_with("thebomb") => {
                if *amt > 0 {
                    p.pending_bombs.push(((*amt).clamp(1, 255) as u8, 40));
                }
            }
            "timesdamaged" => {
                if *amt >= 0 {
                    p.hp_lost_count = *amt;
                }
            }
            "cardsplayedthisturn" => {
                if *amt >= 0 {
                    p.cards_played_this_turn = *amt as usize;
                }
            }
            _ => {}
        }
    }
}

fn apply_monster_powers(m: &mut Monster, powers: &[(String, i32)]) {
    for (name, amt) in powers {
        let n = norm(name);
        match n.as_str() {
            "strength" => m.strength = *amt,
            "vulnerable" => m.vulnerable = *amt,
            // Real-game power ID is "Weakened" (the floor-10 FungiBeast parity
            // miss was exactly this: monster weak fell through unmapped).
            "weak" | "weakened" => m.weak = *amt,
            "metallicize" => m.metallicize = *amt,
            "ritual" => m.ritual = *amt,
            "barricade" => m.barricade = *amt != 0,
            "artifact" => m.artifact = *amt,
            "thorns" => m.thorns = *amt,
            // fidelity14 V3: the real Guardian reflect power is named "Sharp
            // Hide" (norm -> "sharphide"), NOT "Thorns" — injected defensive-mode
            // Guardians lost their reflect entirely (constructor-default zeroing
            // then kept it at 0). Sharp Hide maps onto the same thorns field.
            "sharphide" => m.thorns = *amt,
            "poison" => m.poison = *amt,
            "curlup" => m.curl_up = *amt,
            "sporecloud" => m.spore_cloud = *amt,
            "enrage" => m.enrage = *amt,
            "anger" | "angry" => m.angry = *amt,
            "slow" => m.slow = *amt,
            "shackled" => m.shackled = *amt,
            "explosive" => m.explosive = *amt,
            "fading" => m.fading = *amt,
            "shifting" => m.shifting = *amt != 0,
            "flight" => m.flight = *amt,
            "platedarmor" => m.plated_armor = *amt,
            "malleable" => m.malleable = *amt,
            "intangible" => m.intangible = *amt,
            "timewarp" => m.time_warp = true,
            "regenerate" | "regeneration" | "regen" => m.regen = *amt,
            "minion" => m.is_minion = true,
            "curiosity" => {
                m.curiosity = *amt > 0;
                m.curiosity_amt = *amt;
            }
            "painfulstabs" => m.painful_stabs = *amt != 0,
            "genericstrengthuppower" | "genericstrengthup" | "strengthup" => {
                m.strength_up = *amt;
            }
            "invincible" => {
                m.invincible = *amt;
                if m.invincible_max <= 0 {
                    m.invincible_max = if m.ascension_level >= 19 { 200 } else { 300 };
                }
            }
            "beatofdeath" => m.beat_of_death = *amt,
            "corpseexplosion" => m.corpse_explosion = *amt != 0,
            "talktothehand" => m.talk_to_the_hand = *amt,
            "lockon" => m.lock_on = *amt,
            "modeshift" => {
                if *amt > 0 {
                    m.guardian_threshold = *amt;
                    m.damage_since_act = 0;
                    m.phase2 = false;
                }
            }
            "lifelink" | "regrow" => m.life_link = *amt != 0,
            "thievery" => m.thievery = *amt,
            "split" => m.has_split = *amt != 0,
            "unawakened" => {
                m.unawakened = *amt != 0;
                if *amt != 0 {
                    m.phase2 = false;
                }
            }
            // BronzeOrb.java Stasis: the stolen card travels as a power in the
            // mod's `powersJson`, so the power list is the primary path for
            // "this orb already used its one-shot steal"; misc_info OR-s in.
            "stasis" => {
                m.used_stasis = true;
                m.has_stasis_power = *amt != 0;
            }
            "compulsive" | "reactive" => m.reactive = *amt != 0,
            "backattack" => m.back_attack = *amt != 0,
            _ => {}
        }
    }
}

impl Game {
    /// Reconstruct a battle from a SYNC state. `sim_idx` selects the
    /// determinization of the hidden draw pile — pass a different value per
    /// search simulation.
    pub fn from_sync_state(s: &SyncBattleState, sim_idx: u64) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(s.search_seed(sim_idx));
        let asc = s.ascension_level.min(20);

        let mut player = Player::new(s.player.max_hp.max(1), Vec::new());
        player.current_hp = s.player.hp;
        player.max_hp = s.player.max_hp.max(1);
        player.block = s.player.block.max(0);
        player.energy = s.player.energy;
        player.max_energy = s.player.max_energy.max(1);
        let (clean_relics, parsed_counters) = parse_relic_list(&s.player.relics);
        player.relics = clean_relics.into();
        hydrate_relic_counters(&mut player, &parsed_counters);
        if (player.has_relic("RedSkull") || player.has_relic("Red Skull")) && player.current_hp <= player.max_hp / 2 {
            player.red_skull_active = true;
        }
        apply_player_powers(&mut player, &s.player.powers);

        player.potion_slots = if asc >= 11 { 2 } else { 3 };
        for (slot, pot) in s.player.potions.iter().take(5).enumerate() {
            player.potions[slot] = pot.as_deref().and_then(parse_potion);
        }

        player.hand = s.hand.iter().map(|c| c.card()).collect();
        player.discard_pile = s.discard.iter().map(|c| c.card()).collect();
        player.exhaust_pile = s.exhaust.iter().map(|c| c.card()).collect();

        for sc in s.hand.iter().chain(s.draw_pool.iter()).chain(s.discard.iter()).chain(s.exhaust.iter()) {
            if sc.misc > 0 {
                let card = sc.card();
                if card.id == CardId::RitualDagger {
                    player.ritual_dagger_damage = player.ritual_dagger_damage.max(sc.misc);
                } else if card.id == CardId::Rampage {
                    let base = if card.upgraded { 8 } else { 8 };
                    let extra = (sc.misc - base).max(0);
                    if extra > 0 {
                        player.rampage_bonus = player.rampage_bonus.max(extra);
                    }
                }
            }
        }

        // DETERMINIZATION (ISMCTS core): the draw-pile ORDER is hidden information
        // unless the player owns Frozen Eye; shuffle on EVERY simulation including
        // sim_idx == 0 when the player lacks Frozen Eye so MCTS never leaks deck order.
        let mut draw: Vec<Card> = s.draw_pool.iter().map(|c| c.card()).collect();
        let has_frozen_eye = player.has_relic("FrozenEye") || player.has_relic("Frozen Eye");
        if !has_frozen_eye {
            crate::card::canonical_sort_cards(&mut draw);
            draw.shuffle(&mut rng);
        }
        player.draw_pile = draw.into();

        let hide_intent = player.has_relic("RunicDome") || player.has_relic("Runic Dome");
        let mut rng_roll = Xoshiro256PlusPlus::seed_from_u64(
            s.search_seed(sim_idx) ^ 0x517C_C1B7_2722_0A95,
        );
        let mut blind_reroll_flags: Vec<bool> = Vec::with_capacity(s.monsters.len());

        let mut monsters: MonsterVec = s
            .monsters
            .iter()
            .enumerate()
            .map(|(sm_idx, sm)| {
                // HP sampling is irrelevant here: every injected field is
                // overwritten from the live state below.
                let mut tmp_rng = Xoshiro256PlusPlus::seed_from_u64(s.rng_seed ^ 0x5EED);
                let intent_upper = sm.intent.to_ascii_uppercase();
                let is_public_special = matches!(intent_upper.as_str(), "STUN" | "SLEEP" | "ESCAPE");
                let alive_now = sm.alive && sm.hp > 0;
                let blind_reroll = hide_intent && alive_now && !is_public_special;
                let mut m = if blind_reroll {
                    Monster::new_unrolled_with_ascension(&sm.name, 1.0, asc, &mut tmp_rng)
                } else {
                    let mut m_init = Monster::new_with_ascension(&sm.name, 1.0, asc, &mut tmp_rng);
                    // Clear constructor turn-0 roll history so hydrate_move_history owns it cleanly
                    m_init.last_move = 255;
                    m_init.second_last_move = 255;
                    m_init.pre_roll = None;
                    m_init
                };
                if sm.name == "JawWorm" && (s.act == 3 || s.floor >= 35) {
                    m.hard_mode = true;
                }
                m.current_hp = sm.hp;
                m.max_hp = sm.max_hp.max(1);
                m.block = sm.block.max(0);
                m.alive = alive_now;
                if !blind_reroll {
                    m.intent = parse_intent(&sm.intent);
                    m.intent_damage = sm.intent_damage;
                    m.intent_hits = sm.intent_hits;
                    m.intent_block = sm.intent_block;
                    m.intent_slimed = sm.intent_slimed;
                }
                m.turn = (s.turn - 1).max(0);
                apply_monster_powers(&mut m, &sm.powers);
                if let Some(ref sc) = sm.stasis_card {
                    m.stasis_card = Some(sc.card());
                }
                // fidelity12 parity: the metallicize FLAG must track the live
                // power list exactly (real dumps show Lagavulin lighting it
                // only when the power is listed). The constructor default for
                // sleeping Lagavulin is dropped when the list lacks it.
                if !sm.powers.iter().any(|(n, _)| norm(n) == "metallicize") {
                    m.metallicize = 0;
                }
                // fidelity13 parity (Sentry x13): Monster::new grants starting
                // buffs (Sentry artifact, Shelled Parasite plated armor, ...)
                // that the REAL game only reports when they are in the live
                // power list. Zero every constructor-default buff the injected
                // list does not contain, so injected obs match real obs.
                let has = |key: &str| sm.powers.iter().any(|(n, _)| norm(n) == key);
                // fidelity14 V4: norm() strips whitespace, so the old spaced keys
                // ("curl up", "spore cloud", "plated armor", "time warp") NEVER
                // matched and the constructor defaults were zeroed even when the
                // live power list contained them (latent parity break, mirror of
                // the Sentry fix in reverse).
                if !has("strength") { m.strength = 0; }
                if !has("artifact") { m.artifact = 0; }
                if !has("ritual") { m.ritual = 0; }
                if !has("thorns") && !has("sharphide") { m.thorns = 0; }
                if !has("curlup") { m.curl_up = 0; }
                if !has("sporecloud") { m.spore_cloud = 0; }
                if !has("flight") { m.flight = 0; }
                if !has("platedarmor") { m.plated_armor = 0; }
                if !has("malleable") { m.malleable = 0; }
                if !has("intangible") { m.intangible = 0; }
                if !has("barricade") { m.barricade = false; }
                if !has("enrage") { m.enrage = 0; }
                if !has("timewarp") { m.time_warp = false; }
                if !has("regenerate") && !has("regeneration") && !has("regen") { m.regen = 0; }
                if !has("invincible") && !norm(&m.name).contains("heart") { m.invincible = 0; m.invincible_max = 0; }
                if !has("beatofdeath") && !norm(&m.name).contains("heart") { m.beat_of_death = 0; }
                if !has("painfulstabs") { m.painful_stabs = false; }
                if !has("anger") && !has("angry") { m.angry = 0; }
                if !has("curiosity") { m.curiosity = false; m.curiosity_amt = 0; }
                if !has("strengthup") && !has("genericstrengthup") && !has("genericstrengthuppower") { m.strength_up = 0; }
                if !has("explosive") { m.explosive = 0; }
                if !has("fading") { m.fading = 0; }
                if !has("shifting") { m.shifting = false; }
                if !has("minion") { m.is_minion = false; }
                if !has("modeshift") { m.guardian_threshold = 0; }
                if !has("lifelink") && !has("regrow") { m.life_link = false; }
                if !has("thievery") { m.thievery = 0; }
                if !has("split") { m.has_split = false; }
                if !has("unawakened") { m.unawakened = false; }
                if !has("stasis") { m.has_stasis_power = false; }
                if !has("compulsive") && !has("reactive") { m.reactive = false; }
                if !has("backattack") { m.back_attack = false; }

                // State-machine hydration parity. First restore the telemetry
                // channel (misc_info): the mod reports the exact live counters
                // (Champ forge/phase2, Automaton numTurns, Guardian dmgThreshold,
                // ...), which the intent alone cannot reconstruct (audit §1.5).
                let misc = s.monster_misc.get(sm_idx).copied().unwrap_or(0);
                apply_monster_misc_info(&mut m, misc);

                if blind_reroll {
                    // Under Runic Dome, keep only observable pre-roll state & executed history.
                    if m.name == "Hexaghost" {
                        m.hex_orb_count = misc.clamp(0, 6);
                    } else if m.name == "Lagavulin" && (misc & 16) != 0 {
                        m.hex_orb_count = misc & 0xF;
                    }
                    hydrate_move_history(
                        &mut m,
                        -1,
                        s.monsters[sm_idx].last_move_id,
                        s.monsters[sm_idx].second_last_move_id,
                    );
                    let m_norm = norm(&m.name);
                    if m_norm.contains("theguardian") || m_norm == "guardian" {
                        if has("sharphide") || has("thorns") {
                            m.move_idx = 2;
                            if m.thorns == 0 {
                                m.thorns = if asc >= 19 { 4 } else { 3 };
                            }
                            m.hex_orb_count = match s.monsters[sm_idx].last_move_id {
                                1 => 0,
                                3 => 1,
                                _ => 0,
                            };
                        } else if !has("modeshift") {
                            // Mid-turn Close Up already fired (Mode Shift removed, Sharp Hide not yet armed)
                            m.move_idx = 2;
                            m.hex_orb_count = 0;
                            m.thorns = 0;
                            m.intent = Intent::Buff;
                            m.intent_damage = 0;
                            m.intent_hits = 0;
                            m.intent_block = 0;
                            m.intent_locked_midturn = true;
                        } else {
                            m.move_idx = 0;
                            m.hex_orb_count = match s.monsters[sm_idx].last_move_id {
                                6 => 1,
                                2 => 2,
                                7 => 3,
                                5 => 0,
                                _ => 0,
                            };
                        }
                    } else if m_norm == "lagavulin" && (misc & 16) != 0 {
                        m.move_idx = 1;
                        m.metallicize = 0;
                    } else if m_norm.contains("automaton") {
                        m.turn = 1.max(m.turn);
                    }
                    blind_reroll_flags.push(!m.intent_locked_midturn);
                    return m;
                }

                // Non-hidden path: restore full live move byte & intent hydration.
                hydrate_move_history(&mut m, s.monsters[sm_idx].move_id, s.monsters[sm_idx].last_move_id, s.monsters[sm_idx].second_last_move_id);

                let m_norm = norm(&m.name);
                if (m_norm.contains("theguardian") || m_norm == "guardian")
                    && (has("sharphide") || m.intent == Intent::Buff || m.thorns > 0) {
                    m.move_idx = 2; // Defensive Mode (curled up)
                    if has("sharphide") || has("thorns") {
                        if m.thorns == 0 {
                            m.thorns = if asc >= 19 { 4 } else { 3 };
                        }
                    } else {
                        // Mid-turn mode shift: Guardian flipped to Defensive Mode (Intent::Buff),
                        // but Sharp Hide is only granted at end-of-turn when Close Up executes.
                        m.thorns = 0;
                    }
                } else if m_norm == "lagavulin" && m.intent != Intent::Sleep {
                    m.move_idx = 1; // Awake
                    m.metallicize = 0;
                } else if m_norm.contains("automaton") {
                    m.turn = 1.max(m.turn);
                    // BronzeAutomaton.java ids (FLAIL 1 / HYPER_BEAM 2 / STUNNED 3 /
                    // SPAWN_ORBS 4 / BOOST 5) plus num_turns drive the real cycle.
                    let has_explicit_last = s.monsters[sm_idx].last_move_id >= 0;
                    if m.intent == Intent::Attack && m.intent_damage >= 40 {
                        // HYPERBEAM is telegraphed: its roll already reset numTurns.
                        m.move_idx = 2;
                        if !has_explicit_last && !hide_intent {
                            m.last_move = AUTO_HYPER_BEAM;
                        }
                        m.num_turns = 0;
                    } else if m.intent == Intent::Stun {
                        m.move_idx = 3;
                        if !has_explicit_last && !hide_intent {
                            m.last_move = AUTO_STUNNED;
                        }
                        m.num_turns = 0;
                    } else if m.intent == Intent::Attack && m.intent_hits == 2 {
                        m.move_idx = AUTO_FLAIL;
                        if !has_explicit_last && !hide_intent {
                            m.last_move = AUTO_FLAIL;
                        }
                        if m.num_turns == 0 {
                            m.num_turns = 1;
                        }
                    } else if m.intent == Intent::Buff {
                        m.move_idx = AUTO_BOOST;
                        if !has_explicit_last && !hide_intent {
                            m.last_move = AUTO_BOOST;
                        }
                        if m.num_turns == 0 && !(asc >= 19 && m.last_move == AUTO_HYPER_BEAM) {
                            m.num_turns = 2;
                        }
                    }
                } else if (m_norm.contains("champ") || m_norm == "thechamp")
                    && (m.phase2 || (m.current_hp as f32) < (m.max_hp as f32) / 2.0)
                {
                    m.phase2 = true;
                    let is_anger = s.monsters[sm_idx].move_id == 7
                        || (s.monsters[sm_idx].move_id <= 0 && m.intent == Intent::Buff);
                    if is_anger {
                        m.move_idx = CHAMP_ANGER;
                    } else if s.monsters[sm_idx].move_id > 0 {
                        m.move_idx = s.monsters[sm_idx].move_id.clamp(1, 7) as u8;
                    } else {
                        m.move_idx = match (m.intent, m.intent_hits) {
                            (Intent::Attack, 2) => CHAMP_EXECUTE,
                            (Intent::AttackDebuff, _) => CHAMP_FACE_SLAP,
                            (Intent::Debuff, _) => CHAMP_TAUNT,
                            _ => CHAMP_HEAVY_SLASH,
                        };
                    }
                    if s.monsters[sm_idx].last_move_id > 0 {
                        m.last_move = s.monsters[sm_idx].last_move_id.clamp(1, 7) as u8;
                    }
                } else if m_norm.contains("collector") || m_norm == "thecollector" {
                    if s.monsters[sm_idx].move_id <= 0 {
                        m.move_idx = match m.intent {
                            Intent::Debuff => 4, // Mega debuff "You are Mine!"
                            Intent::Buff => 3,
                            Intent::Attack => 2,
                            Intent::Unknown => if m.turn == 0 { 1 } else { 5 },
                            _ => m.move_idx,
                        };
                    }
                } else if m_norm == "bronzeorb" {
                    if s.monsters[sm_idx].move_id > 0 {
                        m.move_idx = s.monsters[sm_idx].move_id.clamp(1, 3) as u8;
                    } else if m.intent == Intent::Debuff {
                        m.move_idx = crate::monster::AUTO_ORB_STASIS;
                    } else if m.intent == Intent::Defend {
                        m.move_idx = crate::monster::AUTO_ORB_SUPPORT;
                    } else if m.intent == Intent::Attack {
                        m.move_idx = crate::monster::AUTO_ORB_BEAM;
                    }
                } else if m_norm == "timeeater" && m.intent == Intent::Buff {
                    m.move_idx = 1; // Currently executing Haste
                }
                if m.intent == Intent::Stun {
                    m.intent_locked_midturn = true;
                }
                blind_reroll_flags.push(false);
                m
            })
            .collect();

        let total_alive = monsters.iter().filter(|m| m.alive).count();
        let alive_gremlins = monsters.iter().filter(|m| m.alive && m.name.starts_with("Gremlin") && m.name != "GremlinLeader").count();
        let alive_torchheads = monsters.iter().filter(|m| m.alive && m.name == "TorchHead").count();
        let alive_daggers = monsters.iter().filter(|m| m.alive && m.name == "Dagger").count();
        for (m_idx, m) in monsters.iter_mut().enumerate() {
            m.slot_idx = m_idx;
            m.player_constricted = player.constricted > 0;
            m.can_spawn_dagger = alive_daggers <= 3;
            if m.name == "GremlinLeader" {
                m.num_alive_minions = alive_gremlins;
            } else if m.name == "TheCollector" {
                m.num_alive_minions = alive_torchheads;
            } else {
                m.num_alive_minions = total_alive;
            }
            if blind_reroll_flags.get(m_idx).copied().unwrap_or(false) {
                m.roll_intent(s.player.hp, &mut rng_roll);
            }
        }

        let mut time_warp_count = 0;
        for sm in &s.monsters {
            for (n, amt) in &sm.powers {
                if norm(n) == "timewarp" {
                    time_warp_count = *amt;
                }
            }
        }

        let is_hard_or_boss = s.is_hard_or_boss.unwrap_or_else(|| {
            // Boss floors (16 in Act 1, 33 in Act 2, 50 in Act 3, 56 in Act 4) are guaranteed boss encounters
            // (including SlimeBoss split minions like AcidSlime_L/SpikeSlime_L).
            if s.floor == 16 || s.floor == 33 || s.floor == 50 || s.floor == 56 {
                return true;
            }
            s.monsters.iter().any(|sm| {
                let n = norm(&sm.name);
                n.contains("gremlinnob") || n.contains("lagavulin") || n.contains("sentry")
                    || n.contains("bookofstabbing") || n.contains("gremlinleader")
                    || n.contains("taskmaster") || n.contains("slaverboss")
                    || n.contains("gianthead") || n.contains("nemesis")
                    || n.contains("reptomancer")
                    || (n.contains("guardian") && !n.contains("spheric"))
                    || n.contains("hexaghost") || n.contains("slimeboss")
                    || n.contains("champ") || n.contains("automaton")
                    || n.contains("collector") || n.contains("timeeater")
                    || n.contains("awakened") || n.contains("donu")
                    || n.contains("deca") || n.contains("heart")
            })
        });

        let floors_to_boss = s.floors_to_boss.unwrap_or_else(|| {
            if s.floor > 0 {
                let act = if s.act > 0 {
                    s.act
                } else if s.floor <= 16 {
                    1
                } else if s.floor <= 33 {
                    2
                } else if s.floor <= 50 {
                    3
                } else {
                    4
                };
                let act_boss_floor = match act {
                    1 => 16,
                    2 => 33,
                    3 => 50,
                    _ => 55,
                };
                ((act_boss_floor as f32 - s.floor as f32) / 16.0).clamp(0.0, 1.0)
            } else {
                0.0
            }
        });

        let is_shield_spear = monsters.iter().any(|m| m.name == "SpireShield" || m.name == "SpireSpear");
        if let Some(pf) = s.player_facing {
            player.player_facing = pf;
        } else if is_shield_spear {
            player.player_facing = 1;
        }

        Self {
            player,
            monsters,
            turn: s.turn.max(1),
            victory: false,
            defeat: false,
            rng,
            initial_player_hp: s.player.hp,
            rampage_bonus: 0,
            pending_havoc: false,
            time_warp_count,
            is_hard_or_boss,
            floors_to_boss,
            smoked: false,
            pending_select: None,
            enable_interactive_combat_select: false,
            ascension_level: asc,
            parasite_added: false,
            pending_gambling_chip: false,
            pending_mayhem: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn card_token_parsing() {
        let c = parse_card_token("Strike_R");
        assert_eq!(c.id, "Strike_R");
        assert!(!c.upgraded);
        let c = parse_card_token("Strike_R+1");
        assert_eq!(c.id, "Strike_R");
        assert!(c.upgraded);
        let c = parse_card_token("Bash+2");
        assert_eq!(c.id, "Bash");
        assert!(c.upgraded);
        // Trailing '+' with no digits is not an upgrade marker.
        let c = parse_card_token("Weird+");
        assert_eq!(c.id, "Weird+");
        assert!(!c.upgraded);
    }

    /// Extract a SYNC state from a live engine battle (test oracle: the
    /// reconstructed game must encode identically to the source).
    fn extract(g: &Game) -> SyncBattleState {
        let p = &g.player;
        let mut powers = Vec::new();
        if p.strength != 0 { powers.push(("Strength".into(), p.strength)); }
        if p.dexterity != 0 { powers.push(("Dexterity".into(), p.dexterity)); }
        if p.vulnerable != 0 { powers.push(("Vulnerable".into(), p.vulnerable)); }
        if p.weak != 0 { powers.push(("Weak".into(), p.weak)); }
        if p.frail != 0 { powers.push(("Frail".into(), p.frail)); }
        if p.metallicize != 0 { powers.push(("Metallicize".into(), p.metallicize)); }
        if p.ritual != 0 { powers.push(("Ritual".into(), p.ritual)); }
        if p.barricade { powers.push(("Barricade".into(), 1)); }
        if p.demon_form != 0 { powers.push(("Demon Form".into(), p.demon_form)); }
        if p.artifact != 0 { powers.push(("Artifact".into(), p.artifact)); }
        if p.buffer != 0 { powers.push(("Buffer".into(), p.buffer)); }
        if p.thorns != 0 { powers.push(("Thorns".into(), p.thorns)); }
        if p.plated_armor != 0 { powers.push(("Plated Armor".into(), p.plated_armor)); }
        if p.entangled { powers.push(("Entangled".into(), 1)); }
        if p.flame_barrier != 0 { powers.push(("Flame Barrier".into(), p.flame_barrier)); }
        if p.juggernaut != 0 { powers.push(("Juggernaut".into(), p.juggernaut)); }
        if p.combust != 0 { powers.push(("Combust".into(), p.combust)); }
        if p.brutality != 0 { powers.push(("Brutality".into(), p.brutality)); }
        if p.evolve != 0 { powers.push(("Evolve".into(), p.evolve)); }
        if p.fire_breathing != 0 { powers.push(("Fire Breathing".into(), p.fire_breathing)); }
        if p.double_tap != 0 { powers.push(("Double Tap".into(), p.double_tap)); }
        if p.rage != 0 { powers.push(("Rage".into(), p.rage)); }
        if p.no_draw_this_turn { powers.push(("No Draw".into(), 1)); }
        if p.cards_played_this_turn != 0 {
            powers.push(("CardsPlayedThisTurn".into(), p.cards_played_this_turn as i32));
        }
        let sc = |c: &Card| SyncCard { id: format!("{:?}", c.id), upgraded: c.upgraded, upgrade_count: c.upgrade_count, cost: None, misc: 0 };
        let relics_with_counters: Vec<String> = p
            .relics
            .iter()
            .map(|r| {
                let rn = norm(r);
                if rn == "pennib" {
                    format!("{{\"id\":\"{}\",\"counter\":{}}}", r, p.pen_nib_count)
                } else if rn == "incenseburner" {
                    format!("{{\"id\":\"{}\",\"counter\":{}}}", r, p.incense_burner_counter)
                } else {
                    r.clone()
                }
            })
            .collect();
        SyncBattleState {
            player: SyncPlayer {
                hp: p.current_hp,
                max_hp: p.max_hp,
                block: p.block,
                energy: p.energy,
                max_energy: p.max_energy,
                powers,
                potions: vec![None, None, None],
                relics: relics_with_counters,
            },
            hand: p.hand.iter().map(sc).collect(),
            draw_pool: p.draw_pile.iter().map(sc).collect(),
            discard: p.discard_pile.iter().map(sc).collect(),
            exhaust: p.exhaust_pile.iter().map(sc).collect(),
            monsters: g
                .monsters
                .iter()
                .map(|m| SyncMonster {
                    name: m.name.to_string(),
                    hp: m.current_hp,
                    max_hp: m.max_hp,
                    block: m.block,
                    alive: m.alive,
                    intent: format!("{:?}", m.intent),
                    intent_damage: m.intent_damage,
                    intent_hits: m.intent_hits,
                    intent_block: m.intent_block,
                    intent_slimed: m.intent_slimed,
                    powers: {
                        let mut mp = Vec::new();
                        if m.strength != 0 { mp.push(("Strength".into(), m.strength)); }
                        if m.vulnerable != 0 { mp.push(("Vulnerable".into(), m.vulnerable)); }
                        if m.weak != 0 { mp.push(("Weak".into(), m.weak)); }
                        if m.ritual != 0 { mp.push(("Ritual".into(), m.ritual)); }
                        if m.metallicize != 0 { mp.push(("Metallicize".into(), m.metallicize)); }
                        if m.plated_armor != 0 { mp.push(("Plated Armor".into(), m.plated_armor)); }
                        if m.artifact != 0 { mp.push(("Artifact".into(), m.artifact)); }
                        if m.thorns != 0 { mp.push(("Thorns".into(), m.thorns)); }
                        if m.poison != 0 { mp.push(("Poison".into(), m.poison)); }
                        if m.curl_up != 0 { mp.push(("Curl Up".into(), m.curl_up)); }
                        if m.spore_cloud != 0 { mp.push(("Spore Cloud".into(), m.spore_cloud)); }
                        if m.enrage != 0 { mp.push(("Enrage".into(), m.enrage)); }
                        if m.flight != 0 { mp.push(("Flight".into(), m.flight)); }
                        if m.malleable != 0 { mp.push(("Malleable".into(), m.malleable)); }
                        if m.intangible != 0 { mp.push(("Intangible".into(), m.intangible)); }
                        if m.curiosity { mp.push(("Curiosity".into(), 1)); }
                        if m.painful_stabs { mp.push(("Painful Stabs".into(), 1)); }
                        if m.barricade { mp.push(("Barricade".into(), 1)); }
                        mp
                    },
                    move_id: -1,
                    last_move_id: -1,
                    second_last_move_id: -1,
                    stasis_card: None,
                })
                .collect(),
            // Round-trip the per-monster misc_info channel (test oracle for the
            // encode/decode pair in monster_misc_info / apply_monster_misc_info).
            monster_misc: g.monsters.iter().map(|m| monster_misc_info(m, p.current_hp)).collect(),
            rng_state: None,
            turn: g.turn,
            rng_seed: 99,
            floor: 0,
            act: 0,
            is_hard_or_boss: Some(g.is_hard_or_boss),
            floors_to_boss: Some(g.floors_to_boss),
            player_facing: Some(g.player.player_facing),
            ascension_level: g.ascension_level,
        }
    }

    #[test]
    fn injected_state_encodes_identically() {
        for (deck, mons) in [
            (vec!["Strike"; 5], vec!["Cultist".to_string()]),
            (
                vec!["Strike", "Strike", "Defend", "Bash", "Cleave"],
                vec!["JawWorm".to_string()],
            ),
        ] {
            let deck_cards: Vec<Card> = deck.iter().map(|n| Card::new(CardId::from_str(n), false)).collect();
            let mut g = Game::new(deck_cards, mons.clone(), 1.0, 777, vec!["BurningBlood".to_string()]);
            // Advance a couple of actions so buffs/piles move.
            for _ in 0..4 {
                let v = g.valid_actions();
                if v.is_empty() || g.is_terminal() { break; }
                g.apply_action(v[0]);
            }
            let mut expected = [0.0f32; crate::game::OBS_DIM];
            g.encode_state(&mut expected);

            let mut state = extract(&g);
            if !state.draw_pool.is_empty() {
                state.player.relics.push("Frozen Eye".to_string());
                let mut expected_fe = expected;
                let mut g_fe = g.clone();
                g_fe.player.relics.push("Frozen Eye".to_string());
                g_fe.encode_state(&mut expected_fe);
                let g2 = Game::from_sync_state(&state, 0);
                let mut got = [0.0f32; crate::game::OBS_DIM];
                g2.encode_state(&mut got);
                for d in 0..crate::game::OBS_DIM {
                    assert!(
                        (expected_fe[d] - got[d]).abs() < 1e-4,
                        "dim {} mismatch with Frozen Eye: expected {} got {} (encounter {:?})",
                        d, expected_fe[d], got[d], mons
                    );
                }
                assert!(!g2.valid_actions().is_empty(), "injected battle has no legal actions");
            } else {
                let g2 = Game::from_sync_state(&state, 0);
                let mut got = [0.0f32; crate::game::OBS_DIM];
                g2.encode_state(&mut got);
                for d in 0..crate::game::OBS_DIM {
                    assert!(
                        (expected[d] - got[d]).abs() < 1e-4,
                        "dim {} mismatch: expected {} got {} (encounter {:?})",
                        d, expected[d], got[d], mons
                    );
                }
                assert!(!g2.valid_actions().is_empty(), "injected battle has no legal actions");
            }
        }
    }

    #[test]
    fn determinization_preserves_pool_and_diversifies() {
        let deck_cards: Vec<Card> = (0..10).map(|_| Card::new(CardId::from_str("Strike"), false)).collect();
        let g = Game::new(deck_cards, vec!["Cultist".to_string()], 1.0, 5, vec![]);
        let state = extract(&g);
        let pool_size = state.draw_pool.len();

        let g1 = Game::from_sync_state(&state, 0);
        let g1b = Game::from_sync_state(&state, 0);
        let g2 = Game::from_sync_state(&state, 1);
        // Same sim_idx -> identical determinization.
        assert_eq!(g1.player.draw_pile.len(), g1b.player.draw_pile.len());
        // Multiset preserved across determinizations.
        assert_eq!(g2.player.draw_pile.len(), pool_size);
        let ids = |g: &Game| {
            let mut v: Vec<String> = g.player.draw_pile.iter().map(|c| format!("{:?}", c.id)).collect();
            v.sort();
            v
        };
        assert_eq!(ids(&g1), ids(&g2), "determinization must preserve the card multiset");
    }

    #[test]
    fn chosen_hex_shuffles_dazed_on_skill() {
        let deck: Vec<Card> = vec![
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
        ];
        let mut g = Game::new(deck, vec!["Chosen".to_string()], 1.0, 42, vec![]);
        g.player.hex = true;
        let dazed_before = g.player.draw_pile.iter().filter(|c| c.id == CardId::Dazed).count();
        let defend_idx = g.player.hand.iter().position(|c| c.id == CardId::Defend_R).unwrap();
        g.apply_action(40 + defend_idx);
        let dazed_after = g.player.draw_pile.iter().filter(|c| c.id == CardId::Dazed).count();
        assert_eq!(dazed_after, dazed_before + 1, "Hex must shuffle a Dazed into draw pile when playing a Skill");
    }

    #[test]
    fn time_warp_snapshot_injection_preserves_count_and_status() {
        let state = SyncBattleState {
            player: SyncPlayer::default(),
            hand: vec![],
            draw_pool: vec![],
            discard: vec![],
            exhaust: vec![],
            monsters: vec![
                SyncMonster {
                    name: "TimeEater".to_string(),
                    hp: 350,
                    max_hp: 456,
                    block: 0,
                    alive: true,
                    intent: "DEFEND_DEBUFF".to_string(),
                    intent_damage: 0,
                    intent_hits: 0,
                    intent_block: 20,
                    intent_slimed: 0,
                    powers: vec![("Time Warp".to_string(), 9)],
                    move_id: -1,
                    last_move_id: -1,
                    second_last_move_id: -1,
                    stasis_card: None,
                }
            ],
            turn: 5,
            rng_seed: 42,
            ..Default::default()
        };
        let g = Game::from_sync_state(&state, 0);
        assert_eq!(g.time_warp_count, 9);
        assert!(g.monsters[0].time_warp);
        assert_eq!(g.monsters[0].intent, Intent::Debuff);
    }

    /// Without Frozen Eye, ISMCTS must shuffle the draw pile on EVERY sim_idx
    /// (including 0) so search cannot peek at hidden card order. With Frozen Eye,
    /// the exact transmitted order must be preserved verbatim.
    #[test]
    fn determinization_zero_keeps_known_draw_order() {
        let deck_cards: Vec<Card> = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
            Card::new(CardId::Cleave, false),
            Card::new(CardId::Anger, false),
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::TwinStrike, false),
            Card::new(CardId::ShrugItOff, false),
            Card::new(CardId::TrueGrit, false),
            Card::new(CardId::Thunderclap, false),
            Card::new(CardId::Clothesline, false),
            Card::new(CardId::Headbutt, false),
            Card::new(CardId::IronWave, false),
            Card::new(CardId::PerfectedStrike, false),
        ];
        let g = Game::new(deck_cards, vec!["Cultist".to_string()], 1.0, 5, vec![]);
        let mut state = extract(&g);
        let pool_ids: Vec<String> = state.draw_pool.iter().map(|c| c.id.clone()).collect();
        assert!(pool_ids.len() >= 2, "need a non-trivial draw pool");
        let distinct = pool_ids.iter().collect::<std::collections::HashSet<_>>().len();
        assert!(distinct >= 2, "need >= 2 distinct cards to detect a reshuffle");
        let order = |g: &Game| -> Vec<String> {
            g.player.draw_pile.iter().map(|c| format!("{:?}", c.id)).collect()
        };

        // Without Frozen Eye: sim_idx 0 shuffles deterministically and preserves multiset.
        let g0_hidden = Game::from_sync_state(&state, 0);
        let g0_hidden_b = Game::from_sync_state(&state, 0);
        assert_eq!(order(&g0_hidden), order(&g0_hidden_b), "sim_idx 0 shuffle must be deterministic");
        assert_ne!(order(&g0_hidden), pool_ids, "without Frozen Eye, sim_idx 0 must shuffle hidden draw pile");

        let g1_hidden = Game::from_sync_state(&state, 1);
        assert_ne!(order(&g1_hidden), order(&g0_hidden), "sim_idx 1 must differ from sim_idx 0");
        let mut sorted_pool = pool_ids.clone();
        sorted_pool.sort();
        let mut sorted_g0 = order(&g0_hidden);
        sorted_g0.sort();
        assert_eq!(sorted_g0, sorted_pool);

        // With Frozen Eye: both sim_idx 0 and 1 keep exact transmitted order.
        state.player.relics.push("Frozen Eye".to_string());
        let g0_eye = Game::from_sync_state(&state, 0);
        let g1_eye = Game::from_sync_state(&state, 1);
        assert_eq!(order(&g0_eye), pool_ids, "with Frozen Eye, sim_idx 0 must preserve transmitted draw order");
        assert_eq!(order(&g1_eye), pool_ids, "with Frozen Eye, sim_idx 1 must preserve transmitted draw order");
    }

    /// misc_info round-trip: TheGuardian's dmgThreshold, BronzeAutomaton's
    /// numTurns bit and Champ's forge/phase2 bits (BossSnapshotBuilder.java).
    #[test]
    fn misc_info_restores_guardian_threshold_automaton_turns_and_champ_forge() {
        let mk = |name: &str, misc: i32, hp: i32, max_hp: i32, intent: &str, dmg: i32, hits: i32| {
            SyncBattleState {
                player: SyncPlayer::default(),
                hand: vec![],
                draw_pool: vec![],
                discard: vec![],
                exhaust: vec![],
                monsters: vec![SyncMonster {
                    name: name.to_string(),
                    hp,
                    max_hp,
                    block: 0,
                    alive: true,
                    intent: intent.to_string(),
                    intent_damage: dmg,
                    intent_hits: hits,
                    intent_block: 0,
                    intent_slimed: 0,
                    powers: vec![],
                    move_id: -1,
                    last_move_id: -1,
                    second_last_move_id: -1,
                    stasis_card: None,
                }],
                // Index-aligned telemetry channel (0 for everything else).
                monster_misc: vec![misc],
                turn: 3,
                rng_seed: 7,
                ..Default::default()
            }
        };
        let default_threshold = {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
            Monster::new("TheGuardian", 1.0, &mut rng).guardian_threshold
        };

        // 14. TheGuardian: dmgThreshold 50 => the reconstructed Guardian waits for
        // 50 accumulated damage (not the default 30) before mode-shifting.
        let mut g = Game::from_sync_state(&mk("TheGuardian", 50, 200, 240, "ATTACK", 32, 1), 0);
        assert_eq!(g.monsters[0].guardian_threshold, 50);
        assert_ne!(g.monsters[0].guardian_threshold, default_threshold);
        // 30 damage of accumulated damage must NOT shift it any more.
        g.monsters[0].damage_since_act = 40;
        g.monsters[0].take_damage(1);
        assert_eq!(g.monsters[0].move_idx, 0, "no mode shift below the injected threshold");
        g.monsters[0].take_damage(20);
        assert_eq!(g.monsters[0].move_idx, 2, "Guardian mode-shifts at the injected threshold");

        // 10. BronzeAutomaton: numTurns = 3 -> the loop resumes at Flail(3)/Boost(4)
        // and the next Boost roll is the HYPERBEAM.
        let mut g = Game::from_sync_state(&mk("BronzeAutomaton", 3, 300, 300, "ATTACK", 7, 2), 0);
        assert_eq!(g.monsters[0].num_turns, 3);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        g.monsters[0].turn = 3;
        g.monsters[0].roll_intent(80, &mut rng); // Boost (num_turns -> 4)
        g.monsters[0].turn = 4;
        g.monsters[0].roll_intent(80, &mut rng); // num_turns == 4 -> HYPERBEAM
        assert_eq!(g.monsters[0].intent_damage, 45, "numTurns 3 puts HYPERBEAM two rolls out");

        // 4. Champ: bit2 = phase2, bits0-1 = forgeTimes. The telegraphed move is
        // a Face Slap (ATTACK_DEBUFF), so with phase 2 restored the next roll is
        // forced into Execute — exactly like the real phase-2 rotation.
        let mut g = Game::from_sync_state(
            &mk("Champ", 4 | 1, 200, 420, "ATTACK_DEBUFF", 12, 1),
            0,
        );
        assert!(g.monsters[0].phase2, "bit2 restores thresholdReached");
        assert_eq!(g.monsters[0].forge_count, 1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
        g.monsters[0].roll_intent(80, &mut rng);
        assert_eq!(g.monsters[0].move_idx, CHAMP_EXECUTE, "phase-2 Champ is forced into Execute");

        // Without the bit, a fresh Champ starts with 0 forges and phase 1.
        let g = Game::from_sync_state(&mk("Champ", 0, 419, 420, "ATTACK", 16, 1), 0);
        assert!(!g.monsters[0].phase2);
        assert_eq!(g.monsters[0].forge_count, 0);
    }

    /// Two snapshots that differ ONLY in their real-game `rngs` must produce
    /// different per-determinization search seeds (audit §1.5): previously the
    /// seed came only from `Settings.seed`, so every battle of a run searched
    /// identical noise.
    #[test]
    fn rng_state_mixes_into_the_search_seed() {
        let chan = |c: i64, s0: u64, s1: u64| SyncRngChannel { counter: c, seed0: s0, seed1: s1 };
        let base = SyncBattleState {
            rng_seed: 4242,
            ..Default::default()
        };
        let mut with_rngs = base.clone();
        with_rngs.rng_state = Some(SyncRngState {
            ai: chan(12, 1, 2),
            card_random: chan(3, 4, 5),
            misc: chan(6, 7, 8),
            monster_hp: chan(9, 10, 11),
            potion: chan(12, 13, 14),
            shuffle: chan(15, 16, 17),
        });
        let mut other_rngs = with_rngs.clone();
        if let Some(r) = other_rngs.rng_state.as_mut() {
            r.ai.seed0 = 99;
        }

        // No rngs -> the seed is the legacy Settings.seed-derived one.
        assert_eq!(base.search_seed(0), 4242);
        // rngs present -> different seed, and still deterministic.
        assert_ne!(base.search_seed(0), with_rngs.search_seed(0));
        assert_eq!(with_rngs.search_seed(0), with_rngs.search_seed(0));
        assert_ne!(with_rngs.search_seed(0), other_rngs.search_seed(0));
        // Different determinizations still differ, with the mix folded in.
        for d in 0..4u64 {
            assert_ne!(with_rngs.search_seed(d), with_rngs.search_seed(d + 1));
        }
    }

    #[test]
    fn runic_dome_sync_ignores_leaked_intent_and_uses_three_determinizations() {
        let _mode_guard = crate::mcts::TEST_ROOT_MODE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mk_dome_state = |monster_name: &str, hp: i32, max_hp: i32, misc: i32, intent: &str, dmg: i32, hits: i32, block: i32, move_id: i32, relic: &str| {
            SyncBattleState {
                player: SyncPlayer {
                    hp: 70,
                    max_hp: 80,
                    block: 0,
                    energy: 3,
                    max_energy: 3,
                    relics: vec![relic.to_string()],
                    ..Default::default()
                },
                hand: vec![
                    parse_card_token("SpotWeakness"),
                    parse_card_token("Defend_R"),
                    parse_card_token("Strike_R"),
                ],
                draw_pool: vec![],
                discard: vec![],
                exhaust: vec![],
                monsters: vec![SyncMonster {
                    name: monster_name.to_string(),
                    hp,
                    max_hp,
                    block: 0,
                    alive: true,
                    intent: intent.to_string(),
                    intent_damage: dmg,
                    intent_hits: hits,
                    intent_block: block,
                    intent_slimed: 0,
                    powers: vec![],
                    move_id,
                    last_move_id: 1,
                    second_last_move_id: -1,
                    stasis_card: None,
                }],
                monster_misc: vec![misc],
                turn: 2,
                rng_seed: 2026,
                ..Default::default()
            }
        };

        let s_atk = mk_dome_state("JawWorm", 35, 42, 0, "ATTACK", 28, 1, 0, 1, "Runic Dome");
        let s_buf = mk_dome_state("JawWorm", 35, 42, 0, "DEFEND_BUFF", 0, 0, 6, 2, "Runic Dome");

        let g_a = Game::from_sync_state(&s_atk, 0);
        let g_b = Game::from_sync_state(&s_buf, 0);
        assert_eq!(g_a.monsters[0].intent, g_b.monsters[0].intent);
        assert_eq!(g_a.monsters[0].intent_damage, g_b.monsters[0].intent_damage);
        assert_eq!(g_a.monsters[0].intent_hits, g_b.monsters[0].intent_hits);
        assert_eq!(g_a.monsters[0].intent_block, g_b.monsters[0].intent_block);
        assert_eq!(g_a.monsters[0].move_idx, g_b.monsters[0].move_idx);

        let mut obs_a = [0.0f32; crate::game::OBS_DIM];
        let mut obs_b = [0.0f32; crate::game::OBS_DIM];
        g_a.encode_state(&mut obs_a);
        g_b.encode_state(&mut obs_b);
        assert_eq!(obs_a, obs_b);

        let r_a = crate::jni_bridge::search_sync_state(&s_atk, None, 24);
        let r_b = crate::jni_bridge::search_sync_state(&s_buf, None, 24);
        assert_eq!(r_a.4, 3, "RunicDome must run 3 determinizations even with empty draw_pool");
        assert_eq!(r_a, r_b, "search_sync_state must be completely invariant to leaked intent fields");

        let f_a = crate::jni_bridge::search_sync_state_flat(&s_atk, 24);
        let f_b = crate::jni_bridge::search_sync_state_flat(&s_buf, 24);
        assert_eq!(f_a.2, 3, "search_sync_state_flat must run 3 determinizations under RunicDome");
        assert_eq!(f_a, f_b, "search_sync_state_flat must ignore leaked intent fields");

        // BookOfStabbing with RunicDome relic name (no space) and misc_info=2
        let b_multi = mk_dome_state("BookOfStabbing", 140, 160, 2, "ATTACK", 7, 2, 0, 1, "RunicDome");
        let b_single = mk_dome_state("BookOfStabbing", 140, 160, 2, "ATTACK", 21, 1, 0, 2, "RunicDome");
        let gb_a = Game::from_sync_state(&b_multi, 0);
        let gb_b = Game::from_sync_state(&b_single, 0);
        assert_eq!(gb_a.monsters[0].intent_damage, gb_b.monsters[0].intent_damage);
        assert_eq!(gb_a.monsters[0].intent_hits, gb_b.monsters[0].intent_hits);
        assert_eq!(
            crate::jni_bridge::search_sync_state_flat(&b_multi, 24),
            crate::jni_bridge::search_sync_state_flat(&b_single, 24),
        );
    }

    #[test]
    fn sync_restores_max_energy_and_wave2_powers() {
        let mut st = SyncBattleState {
            player: SyncPlayer {
                hp: 65,
                max_hp: 80,
                block: 12,
                energy: 2,
                max_energy: 4,
                powers: vec![
                    ("LoseStrength".to_string(), 2),
                    ("DexLoss".to_string(), 1),
                    ("Vigor".to_string(), 5),
                    ("Blur".to_string(), 2),
                    ("NextTurnBlock".to_string(), 6),
                    ("DuplicationPower".to_string(), 1),
                    ("Energized".to_string(), 1),
                    ("DrawCardNextTurn".to_string(), 2),
                    ("TimesDamaged".to_string(), 4),
                    ("Strength".to_string(), 2),
                    ("Dexterity".to_string(), 1),
                ],
                potions: vec![None; 5],
                relics: vec!["Akabeko".to_string()],
            },
            hand: vec![SyncCard { id: "RitualDagger".to_string(), upgraded: false, cost: None, misc: 27, ..Default::default() }],
            draw_pool: vec![
                parse_card_token("Strike_R"),
                parse_card_token("Defend_R"),
                parse_card_token("Bash"),
                parse_card_token("Cleave"),
                parse_card_token("Anger"),
                parse_card_token("PommelStrike"),
                parse_card_token("TwinStrike"),
            ],
            discard: vec![],
            exhaust: vec![],
            monsters: vec![SyncMonster {
                name: "GremlinWarrior".to_string(),
                hp: 40,
                max_hp: 40,
                block: 0,
                alive: true,
                intent: "ATTACK".to_string(),
                intent_damage: 4,
                intent_hits: 1,
                intent_block: 0,
                intent_slimed: 0,
                powers: vec![
                    ("Angry".to_string(), 2),
                    ("Slow".to_string(), 3),
                    ("Shackled".to_string(), 4),
                    ("Fading".to_string(), 2),
                    ("Shifting".to_string(), 1),
                ],
                move_id: 1,
                last_move_id: 1,
                second_last_move_id: -1,
                stasis_card: Some(parse_card_token("Strike_R+1")),
            }],
            monster_misc: vec![0],
            turn: 1,
            rng_seed: 99,
            ..Default::default()
        };
        let mut g = Game::from_sync_state(&st, 0);
        assert_eq!(g.player.max_energy, 4);
        assert_eq!(g.player.flex_loss, 2);
        assert_eq!(g.player.dex_loss, 1);
        assert_eq!(g.player.vigor, 5);
        assert_eq!(g.player.blur, 2);
        assert_eq!(g.player.self_forming_clay_block, 6);
        assert_eq!(g.player.duplication, 1);
        assert_eq!(g.player.energized, 1);
        assert_eq!(g.player.draw_card_next_turn, 2);
        assert_eq!(g.player.hp_lost_count, 4);
        assert!(!g.player.akabeko_active, "Akabeko must NOT double-stack when Vigor power is already synced");
        let mut st_no_vigor = st.clone();
        st_no_vigor.player.powers.retain(|(n, _)| n != "Vigor");
        let g_no_vigor = Game::from_sync_state(&st_no_vigor, 0);
        assert!(!g_no_vigor.player.akabeko_active, "Akabeko migrates cleanly to Vigor power without phantom turn-1 fallback");
        assert_eq!(g_no_vigor.player.vigor, 0);
        assert_eq!(g.player.ritual_dagger_damage, 27);
        assert_eq!(g.monsters[0].angry, 2);
        assert_eq!(g.monsters[0].slow, 3);
        assert_eq!(g.monsters[0].shackled, 4);
        assert_eq!(g.monsters[0].fading, 2);
        assert!(g.monsters[0].shifting);
        assert!(g.monsters[0].stasis_card.is_some());

        g.end_player_turn();
        assert_eq!(g.player.strength, 0);
        assert_eq!(g.player.dexterity, 0);
        assert_eq!(g.player.energy, 5, "max_energy 4 + energized 1");
        assert_eq!(g.player.block, 12 - 4 + 6, "Blur preserves remaining block after 4-dmg hit + NextTurnBlock added");
        assert_eq!(g.player.hand.len(), 7, "base 5 + DrawCardNextTurn 2");
        assert_eq!(g.monsters[0].strength, 4, "Shackled restored +4 Strength at end of monster turn");
        assert_eq!(g.monsters[0].fading, 1);

        st.monsters[0].powers = vec![("Angry".to_string(), 1)];
        let g_no_shift = Game::from_sync_state(&st, 0);
        assert_eq!(g_no_shift.monsters[0].angry, 1);
    }

    #[test]
    fn sync_restores_corrupt_heart_move_idx_and_subturn_sequence() {
        let state = SyncBattleState {
            player: SyncPlayer { hp: 80, max_hp: 80, energy: 3, max_energy: 3, ..Default::default() },
            hand: vec![],
            draw_pool: vec![],
            discard: vec![],
            exhaust: vec![],
            monsters: vec![SyncMonster {
                name: "CorruptHeart".to_string(),
                hp: 700,
                max_hp: 750,
                block: 0,
                alive: true,
                intent: "ATTACK".to_string(),
                intent_damage: 40,
                intent_hits: 1,
                intent_block: 0,
                intent_slimed: 0,
                powers: vec![("Invincible".to_string(), 300), ("Beat of Death".to_string(), 1)],
                move_id: 2, // Echo (sub_turn == 0 when turn == 2 -> roll at turn == 2 is sub_turn == 1)
                last_move_id: 3,
                second_last_move_id: -1,
                stasis_card: None,
            }],
            monster_misc: vec![0],
            turn: 2,
            rng_seed: 123,
            ..Default::default()
        };
        let mut g = Game::from_sync_state(&state, 0);
        assert_eq!(g.monsters[0].move_idx, 2);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        g.monsters[0].turn += 1; // turn 1 -> 2, sub_turn == 1
        g.monsters[0].roll_intent(80, &mut rng);
        assert_eq!(g.monsters[0].move_idx, 1, "after Echo (2), CorruptHeart sub_turn 1 must roll Blood Shots (1)");
    }

    #[test]
    fn sync_restores_collector_revive_buff_fireball_and_champ_strict_half_hp() {
        // 1) TheCollector telegraphing Revive (move_id=5) with a dead TorchHead
        let collector_revive_state = SyncBattleState {
            player: SyncPlayer { hp: 70, max_hp: 80, energy: 3, max_energy: 3, ..Default::default() },
            hand: vec![],
            draw_pool: vec![],
            discard: vec![],
            exhaust: vec![],
            monsters: vec![
                SyncMonster {
                    name: "TorchHead".to_string(),
                    hp: 0,
                    max_hp: 40,
                    alive: false,
                    intent: "NONE".to_string(),
                    ..Default::default()
                },
                SyncMonster {
                    name: "TheCollector".to_string(),
                    hp: 200,
                    max_hp: 282,
                    alive: true,
                    intent: "UNKNOWN".to_string(),
                    move_id: 5,
                    last_move_id: 5,
                    second_last_move_id: 2,
                    ..Default::default()
                },
            ],
            monster_misc: vec![0, 0],
            turn: 6,
            rng_seed: 777,
            ..Default::default()
        };
        let mut g = Game::from_sync_state(&collector_revive_state, 0);
        assert_eq!(g.monsters[1].move_idx, 5, "Collector must hydrate move_idx=5 for Revive");
        g.run_monster_turn();
        assert!(g.monsters[0].alive, "Collector Revive must restore dead TorchHead on monster turn");
        assert_ne!(g.monsters[1].move_idx, 5, "Collector must not re-arm Revive consecutively");

        // 2) TheCollector after two consecutive Fireballs (move_id=2, second_last_move_id=2) -> must Buff (3) next
        let mut collector_fireball2 = collector_revive_state.clone();
        collector_fireball2.monsters[0].hp = 40;
        collector_fireball2.monsters[0].alive = true;
        collector_fireball2.monsters[1].intent = "ATTACK".to_string();
        collector_fireball2.monsters[1].intent_damage = 18;
        collector_fireball2.monsters[1].intent_hits = 1;
        collector_fireball2.monsters[1].move_id = 2;
        collector_fireball2.monsters[1].last_move_id = 2;
        collector_fireball2.monsters[1].second_last_move_id = 2;
        let mut g_fb = Game::from_sync_state(&collector_fireball2, 0);
        assert_eq!(g_fb.monsters[1].move_idx, 12, "two consecutive Fireballs must hydrate sentinel 12");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
        g_fb.monsters[1].turn += 1;
        g_fb.monsters[1].roll_intent(70, &mut rng);
        assert_eq!(g_fb.monsters[1].move_idx, 3, "after two Fireballs, Collector must roll Buff (3)");

        // 3) Champ exact half HP (210/420) without phase2 bit must stay phase1; 209/420 must be phase2
        let mut champ_half = SyncBattleState {
            player: SyncPlayer { hp: 70, max_hp: 80, energy: 3, max_energy: 3, ..Default::default() },
            monsters: vec![SyncMonster {
                name: "Champ".to_string(),
                hp: 210,
                max_hp: 420,
                alive: true,
                intent: "BUFF".to_string(),
                move_id: 5, // Gloat
                last_move_id: 5,
                second_last_move_id: 1,
                ..Default::default()
            }],
            monster_misc: vec![0],
            turn: 3,
            rng_seed: 99,
            ..Default::default()
        };
        let g_exact = Game::from_sync_state(&champ_half, 0);
        assert!(!g_exact.monsters[0].phase2, "Champ at exact max_hp/2 (210/420) with misc=0 must stay phase 1");

        champ_half.monsters[0].hp = 209;
        let g_below = Game::from_sync_state(&champ_half, 0);
        assert!(g_below.monsters[0].phase2, "Champ strictly below max_hp/2 (209/420) must enter phase 2");
    }
}
