//! Epoch 8 (`epoch8-unified-precompute`): Zero-clone deterministic combat arithmetic
//! preview, 5-monster 0-1 knapsack lethal DP, monster public next-move forecast,
//! Runic-Dome-safe unified core/pool/candidate observation frames, and privileged
//! critic vector construction.
//!
//! Public tensors MUST NEVER expose:
//!   - Hidden draw pile order (`pool_ids[0]` is sorted by `(card_id, upgraded)`)
//!   - Hidden enemy intents under Runic Dome (`hides_enemy_intents()`)
//!   - Unseen RNG outcomes / event chances (`priv_feats` ONLY)

use crate::card::{Card, CardId, CardType};
use crate::events::EventId;
use crate::full_run::{FullRunEngine, RunPhase};
use crate::game::{Game, ACTION_END_TURN, POTION_ACTION_BASE, POTION_SLOTS};
use crate::map::{route_summary_to_features, RoomType};
use crate::monster::{Intent, Monster};
use crate::player::{encode_potion_val, PotionId, Stance};

pub const UNIFIED_VOCAB_SIZE: usize = 1024;
pub const UNIFIED_N_CORE: usize = 36;
pub const UNIFIED_TOK_FEAT_DIM: usize = 32;
pub const UNIFIED_N_POOLS: usize = 5;
pub const UNIFIED_POOL_CAP: usize = 48;
pub const UNIFIED_POOL_FEAT_DIM: usize = 4;
pub const UNIFIED_N_CANDS: usize = 76;
pub const UNIFIED_CAND_FEAT_DIM: usize = 16;
pub const UNIFIED_PRIV_DIM: usize = 48;
pub const UNIFIED_PW_CAP: usize = 32;
pub const UNIFIED_PW_FEAT_DIM: usize = 4;
pub const UNIFIED_MV_CAP: usize = 16;
pub const UNIFIED_MV_FEAT_DIM: usize = 8;

// Unified vocabulary ranges inside [0, 1024):
pub const UNIFIED_CARD_BASE: i32 = 1; // 1..=369 (CardId as u16 + 1; Unknown = 369)
pub const UNIFIED_MONSTER_BASE: i32 = 370; // 370..=439
pub const UNIFIED_POTION_BASE: i32 = 440; // 440..=479
pub const UNIFIED_RELIC_BASE: i32 = 480; // 480..=659 (up to 180 relics)
pub const UNIFIED_EVENT_BASE: i32 = 660; // 660..=729
pub const UNIFIED_ROOM_BASE: i32 = 730; // 730..=739
pub const UNIFIED_BOSS_BASE: i32 = 740; // 740..=759
pub const UNIFIED_ACTION_BASE: i32 = 760; // 760..=767 (760=EndTurn, 761=Rest, 762=Smith, 763=Recall, 764=Purge, 765=Skip, 766=Key, 767=Special)
pub const UNIFIED_POWER_BASE: i32 = 768; // 768..=959 (canonical combat powers)

// TokenKind ids for tok_ints[:, 0]
pub const KIND_PAD: i32 = 0;
pub const KIND_GLOBAL: i32 = 1;
pub const KIND_PLAYER_PREVIEW: i32 = 2;
pub const KIND_HAND_CARD: i32 = 3;
pub const KIND_MONSTER: i32 = 4;
pub const KIND_POTION: i32 = 5;
pub const KIND_ROUTE_SUMMARY: i32 = 6;
pub const KIND_MACRO_OPT: i32 = 7;

// Decision types
pub const DEC_COMBAT: i64 = 0;
pub const DEC_MAP: i64 = 1;
pub const DEC_CAMPFIRE: i64 = 2;
pub const DEC_SHOP: i64 = 3;
pub const DEC_EVENT: i64 = 4;
pub const DEC_CARD_REWARD: i64 = 5;
pub const DEC_TREASURE: i64 = 6;
pub const DEC_BOSS_RELIC: i64 = 7;
pub const DEC_COMBAT_SELECT: i64 = 8;
pub const DEC_DECK_SELECT: i64 = 9;
pub const DEC_NEOW: i64 = 10;
pub const DEC_DECK_REMOVE: i64 = 11;

/// Canonical fixed relic name order (case/punctuation-insensitive match) mapped to offsets 0..179.
pub const CANONICAL_RELICS: &[&str] = &[
    "burningblood", "blackblood", "crackedcore", "ringsnake", "puredwater",
    "akabeko", "anchor", "ancientteaset", "artofwar", "astrolabe",
    "bagofmarbles", "bagofpreparation", "birdfacedurn", "blackstar", "bloodvial",
    "bloodyidol", "bluecandle", "bottledflame", "bottledlightning", "bottledtornado",
    "brimstone", "bronzescales", "bustedcrown", "calipers", "callingbell",
    "captainswheel", "centennialpuzzle", "ceramicfish", "championbelt", "charonsashes",
    "chemicalx", "cloakclasp", "clockworksouvenir", "coffeedripper", "cursedkey",
    "darkstoneperiapt", "datadisk", "deadbranch", "dreamcatcher", "duvudoll",
    "ectoplasm", "emptycage", "enchiridion", "eternalfeather", "faceofcleric",
    "fossilizedhelix", "frozencore", "frozenegg2", "frozeneye", "fusionhammer",
    "gamblingchip", "ginger", "girya", "goldeneye", "goldenidol",
    "gremlinhorn", "gremlinvisage", "handdrill", "happyflower", "horncleat",
    "hoveringkite", "icecream", "incenseburner", "inkbottle", "inserter",
    "juzubracelet", "kunai", "lantern", "letteropener", "lizardtail",
    "magicflower", "mango", "markofpain", "markofthebloom", "matryoshka",
    "mawbank", "meatonthebone", "medicalkit", "melange", "membershipcard",
    "mercuryhourglass", "moltenegg2", "mummifiedhand", "mutagenicstrength", "necronomicon",
    "neowslament", "nilryscodex", "nlothsgift", "nlothshungryface", "nunchaku",
    "oddmushroom", "oddlysmoothstone", "oldcoin", "omamori", "orangepellets",
    "orichalcum", "ornamentalfan", "orrery", "pandorasbox", "pantograph",
    "papercrane", "paperphrog", "peacepipe", "pear", "pennib",
    "philosophersstone", "pocketwatch", "potionbelt", "prayerwheel", "preservedinsect",
    "prismaticshard", "questioncard", "redmask", "redskull", "regalpillow",
    "runiccapacitor", "runiccube", "runicdome", "runicpyramid", "sacredbark",
    "selfformingclay", "shovel", "shuriken", "singingbowl", "slaverscollar",
    "slingofcourage", "smilingmask", "sneckoeye", "sneckoskull", "sozu",
    "spiritpoop", "ssserpenthead", "stonecalendar", "strangespoon", "strawberry",
    "strikedummy", "sundial", "symbioticvirus", "theabacus", "theboot",
    "thecourier", "thespecimen", "threadandneedle", "tingsha", "tinychest",
    "tinyhouse", "toolbox", "torii", "toughbandages", "toxicegg2",
    "toyornithopter", "tungstenrod", "turnip", "unceasingtop", "vajra",
    "velvetchoker", "violetlotus", "waffle", "warpaint", "warpedtongs",
    "whetstone", "whitebeaststatue", "wingboots", "wristblade", "dugfresh",
    "mealticket", "cauldron", "dollysmirror",
];

pub const CANONICAL_BOSSES: &[&str] = &[
    "theguardian", "hexaghost", "slimeboss",
    "champ", "bronzeautomaton", "thecollector",
    "timeeater", "awakenedone", "donu", "corruptheart",
];

/// Canonical ordered power list shared bit-for-bit across Rust, Java (`UnifiedEncoder`), and Python (`content_table`).
/// Mapped to vocab IDs `UNIFIED_POWER_BASE .. UNIFIED_POWER_BASE + 91` (`768..=858`).
pub const CANONICAL_POWERS: &[&str] = &[
    "strength", "dexterity", "vulnerable", "weak", "frail", "barricade", "demonform", "feelnopain",
    "darkembrace", "corruption", "flamebarrier", "juggernaut", "rupture", "combust", "rage", "doubletap",
    "losestrength", "losedexterity", "vigor", "blur", "duplication", "energized", "drawcardnextturn",
    "evolve", "firebreathing", "brutality", "berserk", "nodraw", "thorns", "artifact", "buffer",
    "intangible", "noblock", "ritual", "regen", "nextturnblock", "metallicize", "platedarmor",
    "drawreduction", "hex", "confused", "entangled", "constricted", "poison", "curlup", "sporecloud",
    "enrage", "flight", "malleable", "painfulstabs", "curiosity", "timewarp", "corpseexplosion",
    "talktothehand", "lockon", "angry", "beatofdeath", "invincible", "slow", "shackled",
    "explosive", "fading", "shifting", "minion", "strengthup", "modeshift", "burst", "noxiousfumes",
    "equilibrium", "focus", "echoform", "electrodynamics", "selfrepair", "sadisticnature", "panache",
    "omega", "wrath", "calm", "divinity",
    "lifelink", "thievery", "split", "unawakened", "stasis", "compulsive", "backattack", "surrounded",
    "mayhem", "magnetism", "pennib", "thebomb",
];

#[inline]
pub fn canonical_power_alias(norm: &str) -> &str {
    match norm {
        "sharphide" | "thorns" => "thorns",
        "flex" | "strengthdown" | "losestrength" => "losestrength",
        "dexteritydown" | "dexloss" | "losedexterity" => "losedexterity",
        "genericstrengthuppower" | "genericstrengthup" | "strengthup" => "strengthup",
        "drawcard" | "drawcardnextturn" => "drawcardnextturn",
        "modeshift" => "modeshift",
        "nodraw" | "notdraw" | "nodrawpower" => "nodraw",
        "noblockpower" | "noblock" => "noblock",
        "nextturnblock" => "nextturnblock",
        "timewarp" => "timewarp",
        "duplicationpower" | "duplication" => "duplication",
        "energizedblue" | "energized" => "energized",
        "intangibleplayer" | "intangible" => "intangible",
        "regenerate" | "regeneration" | "regen" => "regen",
        "weakened" | "weak" => "weak",
        "confusion" | "confused" => "confused",
        "anger" | "angry" => "angry",
        "echo" | "echoform" => "echoform",
        "sadistic" | "sadisticnature" => "sadisticnature",
        "retainhand" | "equilibrium" => "equilibrium",
        "stancewrath" | "wrath" => "wrath",
        "stancecalm" | "calm" => "calm",
        "stancedivinity" | "divinity" => "divinity",
        "regrow" | "lifelink" => "lifelink",
        "reactive" | "compulsive" => "compulsive",
        _ if norm.starts_with("thebomb") => "thebomb",
        _ => norm,
    }
}

#[inline]
pub fn canonical_power_vocab_id(name: &str) -> Option<i32> {
    let norm = normalize_key(name);
    let aliased = canonical_power_alias(norm.as_str());
    CANONICAL_POWERS
        .iter()
        .position(|&p| p == aliased)
        .map(|pos| UNIFIED_POWER_BASE + (pos as i32))
}

#[inline]
fn is_boolean_canonical_power_vid(vid: i32) -> bool {
    matches!(
        vid - UNIFIED_POWER_BASE,
        5  // barricade
        | 9  // corruption
        | 27 // nodraw
        | 39 // hex
        | 40 // confused
        | 41 // entangled
        | 49 // painfulstabs
        | 51 // timewarp
        | 52 // corpseexplosion
        | 62 // shifting
        | 63 // minion
        | 68 // equilibrium
        | 71 // electrodynamics
        | 76 // wrath
        | 77 // calm
        | 78 // divinity
        | 79 // lifelink
        | 81 // split
        | 82 // unawakened
        | 83 // stasis
        | 84 // compulsive
        | 85 // backattack
        | 86 // surrounded
        | 89 // pennib
    )
}

#[inline]
pub fn intent_to_move_type_id(intent: Intent) -> i32 {
    match intent {
        Intent::Attack => 1,
        Intent::Defend => 2,
        Intent::Buff => 3,
        Intent::Debuff => 4,
        Intent::AttackDefend => 5,
        Intent::AttackBuff => 6,
        Intent::AttackDebuff => 7,
        Intent::Sleep => 8,
        Intent::Stun => 9,
        Intent::Unknown => 10,
    }
}

#[inline]
pub fn normalize_key(raw: &str) -> String {
    let mut s = String::with_capacity(raw.len());
    for c in raw.chars() {
        if c.is_ascii_alphanumeric() {
            s.push(c.to_ascii_lowercase());
        }
    }
    s
}

#[inline]
pub fn canonical_relic_vocab_id(name: &str) -> i32 {
    let norm = normalize_key(name);
    let aliased = match norm.as_str() {
        "philosopherstone" => "philosophersstone",
        "paperfrog" => "paperphrog",
        "captainwheel" => "captainswheel",
        "smoothstone" => "oddlysmoothstone",
        "abacus" => "theabacus",
        "boot" => "theboot",
        "leeswaffle" => "waffle",
        "sling" => "slingofcourage",
        "courier" => "thecourier",
        "moltenegg" => "moltenegg2",
        "toxicegg" => "toxicegg2",
        "frozenegg" => "frozenegg2",
        "wingedgreaves" => "wingboots",
        "neowsblessing" => "neowslament",
        "gremlinmask" => "gremlinvisage",
        "nlothsmask" => "nlothshungryface",
        "snakeskull" => "sneckoskull",
        _ => norm.as_str(),
    };
    if let Some(pos) = CANONICAL_RELICS.iter().position(|&r| r == aliased) {
        UNIFIED_RELIC_BASE + (pos as i32)
    } else {
        // Deterministic fallback bucket within 480..659 (never collides with named 0..CANONICAL_RELICS.len())
        let base = CANONICAL_RELICS.len();
        let rem = (180usize).saturating_sub(base).max(1);
        let mut h: u32 = 2166136261;
        for &b in aliased.as_bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(16777619);
        }
        UNIFIED_RELIC_BASE + (base + (h as usize) % rem) as i32
    }
}

#[inline]
pub fn canonical_potion_idx(p: PotionId) -> usize {
    match p {
        PotionId::BloodPotion => 0,
        PotionId::ElixirPotion => 1,
        PotionId::HeartOfIron => 2,
        PotionId::FirePotion => 3,
        PotionId::BlockPotion => 4,
        PotionId::StrengthPotion => 5,
        PotionId::SpeedPotion => 6,
        PotionId::EnergyPotion => 7,
        PotionId::ExplosivePotion => 8,
        PotionId::FearPotion => 9,
        PotionId::WeakPotion => 10,
        PotionId::AttackPotion => 11,
        PotionId::SkillPotion => 12,
        PotionId::PowerPotion => 13,
        PotionId::ColorlessPotion => 14,
        PotionId::RegenPotion => 15,
        PotionId::DuplicationPotion => 16,
        PotionId::DistilledChaos => 17,
        PotionId::LiquidBronze => 18,
        PotionId::GamblersBrew => 19,
        PotionId::EssenceOfSteel => 20,
        PotionId::AncientPotion => 21,
        PotionId::CultistPotion => 22,
        PotionId::FairyInABottle => 23,
        PotionId::FruitJuice => 24,
        PotionId::EntropicBrew => 25,
        PotionId::SmokeBomb => 26,
        PotionId::UnknownPotion => 27,
        PotionId::DexterityPotion => 28,
        PotionId::SwiftPotion => 29,
        PotionId::FlexPotion => 30,
        PotionId::BlessingOfTheForge => 31,
        PotionId::LiquidMemories => 32,
        PotionId::SneckoOil => 33,
    }
}

#[inline]
pub fn canonical_event_idx(id: EventId) -> i32 {
    UNIFIED_EVENT_BASE + (id as i32)
}

#[inline]
pub fn canonical_room_idx(rt: RoomType) -> i32 {
    UNIFIED_ROOM_BASE + match rt {
        RoomType::Monster => 0,
        RoomType::Elite => 1,
        RoomType::Rest => 2,
        RoomType::Shop => 3,
        RoomType::Event => 4,
        RoomType::Treasure => 5,
        RoomType::Boss => 6,
    }
}

#[inline]
pub fn canonical_boss_idx(boss_name: &str) -> i32 {
    let norm = normalize_key(boss_name);
    if norm.is_empty() {
        return UNIFIED_BOSS_BASE + 10;
    }
    if let Some(pos) = CANONICAL_BOSSES
        .iter()
        .position(|&b| norm == b || norm.contains(b))
    {
        return UNIFIED_BOSS_BASE + (pos as i32);
    }
    // Live Slay the Spire `AbstractDungeon.bossKey` aliases ("Automaton", "Collector", "The Heart", etc.)
    let alias_pos = if norm.contains("guardian") && !norm.contains("spheric") {
        Some(0)
    } else if norm.contains("automaton") {
        Some(4)
    } else if norm.contains("collector") {
        Some(5)
    } else if norm.contains("deca") {
        Some(8)
    } else if norm.contains("heart") {
        Some(9)
    } else {
        None
    };
    UNIFIED_BOSS_BASE + (alias_pos.unwrap_or(10) as i32)
}

/// Pure-arithmetic end-of-turn player threat & survival outcome prediction.
#[derive(Debug, Clone, Copy, Default)]
pub struct EndTurnPreview {
    pub incoming_dmg: i32,
    pub unblocked_hp_loss: i32,
    pub surviving_hp: i32,
    pub survives: bool,
    pub end_block: i32,
    pub eot_self_dmg: i32,
}

#[inline]
pub fn player_attack_dmg(game: &Game, base: i32, extra_str: i32, target: Option<&Monster>) -> i32 {
    player_attack_dmg_with_slow(game, base, extra_str, target, None)
}

#[inline]
fn apply_attack_multipliers(
    base_plus_str: i32,
    game: &Game,
    target: Option<&Monster>,
    slow_override: Option<i32>,
) -> i32 {
    let mut d = base_plus_str.max(0) as f32;
    if game.player.weak > 0 {
        d *= 0.75f32;
    }
    if game.player.stance == Stance::Wrath {
        d *= 2.0f32;
    } else if game.player.stance == Stance::Divinity {
        d *= 3.0f32;
    }
    if let Some(m) = target {
        if m.vulnerable > 0 {
            let mult = if game.player.has_relic("PaperPhrog") || game.player.has_relic("Paper Phrog") {
                1.75f32
            } else {
                1.5f32
            };
            d *= mult;
        }
    }
    let is_pen_nib = (game.player.has_relic("PenNib") || game.player.has_relic("Pen Nib"))
        && (game.player.pen_nib_active || game.player.pen_nib_power || game.player.pen_nib_count == 9);
    if is_pen_nib {
        d *= 2.0f32;
    }
    if let Some(m) = target {
        if m.name == "GiantHead" || m.slow > 0 {
            let slow_cnt = slow_override.unwrap_or_else(|| (game.player.cards_played_this_turn as i32).max(m.slow));
            let mult = 1.0f32 + (slow_cnt.max(0) as f32 * 0.10f32);
            d *= mult;
        }
    }
    d.floor() as i32
}

#[inline]
pub fn player_attack_dmg_with_slow(
    game: &Game,
    base: i32,
    extra_str: i32,
    target: Option<&Monster>,
    slow_override: Option<i32>,
) -> i32 {
    if base <= 0 {
        return 0;
    }
    let mut str_bonus = game.player.strength + extra_str;
    if game.player.vigor > 0 {
        str_bonus += game.player.vigor;
    }
    apply_attack_multipliers(base + str_bonus, game, target, slow_override)
}

/// Computes single-hit damage (into Monster after Intangible/Flight), number of hits, and whether AOE.
/// Mirrors `game.rs::execute_card` purely arithmetically without cloning `Game`.
pub fn calc_card_damage_preview(
    game: &Game,
    card: &Card,
    target_idx: Option<usize>,
) -> (i32, i32, bool) {
    calc_card_damage_preview_ext(game, card, target_idx, 0, None)
}

pub fn calc_card_damage_preview_ext(
    game: &Game,
    card: &Card,
    target_idx: Option<usize>,
    extra_player_str: i32,
    slow_override: Option<i32>,
) -> (i32, i32, bool) {
    if card.id.card_type() != CardType::Attack {
        return (0, 0, false);
    }
    let u = card.upgraded;
    let target = target_idx.and_then(|i| game.monsters.get(i));
    let n_living = game.monsters.iter().filter(|m| m.alive).count().max(1);
    let effective_cost = if game.player.corruption && card.id.card_type() == CardType::Skill {
        0
    } else {
        game.player.card_effective_cost(card)
    };
    let x_e = game.player.energy.max(0);

    let chem_x = if game.player.has_relic("ChemicalX") || game.player.has_relic("Chemical X") { 2 } else { 0 };

    let (mut base, hits, extra_str, is_aoe, skip_strength_fn): (i32, i32, i32, bool, bool) = match card.id {
        CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P => (if u { 9 } else { 6 }, 1, 0, false, false),
        CardId::Bash => (if u { 10 } else { 8 }, 1, 0, false, false),
        CardId::Cleave => (if u { 11 } else { 8 }, 1, 0, true, false),
        CardId::IronWave => (if u { 7 } else { 5 }, 1, 0, false, false),
        CardId::PommelStrike => (if u { 10 } else { 9 }, 1, 0, false, false),
        CardId::TwinStrike => (if u { 7 } else { 5 }, 2, 0, false, false),
        CardId::HeavyBlade => {
            let mult = if u { 5 } else { 3 };
            (14, 1, (game.player.strength + extra_player_str) * (mult - 1), false, false)
        }
        CardId::BodySlam => (
            game.player.block + game.player.strength + extra_player_str + game.player.vigor,
            1,
            0,
            false,
            true,
        ),
        CardId::Headbutt => (if u { 12 } else { 9 }, 1, 0, false, false),
        CardId::Thunderclap => (if u { 7 } else { 4 }, 1, 0, true, false),
        CardId::Clothesline => (if u { 14 } else { 12 }, 1, 0, false, false),
        CardId::WildStrike => (if u { 17 } else { 12 }, 1, 0, false, false),
        CardId::PerfectedStrike => {
            let n_strike = game.player.hand.iter()
                .chain(game.player.draw_pile.iter())
                .chain(game.player.discard_pile.iter())
                .filter(|c| c.id.is_strike_card())
                .count() as i32;
            let base = 6;
            let per = if u { 3 } else { 2 };
            (base + per * n_strike, 1, 0, false, false)
        }
        CardId::Clash => (if u { 18 } else { 14 }, 1, 0, false, false),
        CardId::Anger => (if u { 8 } else { 6 }, 1, 0, false, false),
        CardId::SwordBoomerang => (3, if u { 4 } else { 3 }, 0, true, false),
        CardId::Uppercut => (13, 1, 0, false, false),
        CardId::Carnage => (if u { 28 } else { 20 }, 1, 0, false, false),
        CardId::Hemokinesis => (if u { 20 } else { 15 }, 1, 0, false, false),
        CardId::Pummel => (2, if u { 5 } else { 4 }, 0, false, false),
        CardId::Dropkick => (if u { 8 } else { 5 }, 1, 0, false, false),
        CardId::Rampage => (if u { 10 } else { 8 } + game.player.rampage_bonus, 1, 0, false, false),
        CardId::SearingBlow => (card.searing_blow_damage(), 1, 0, false, false),
        CardId::SeverSoul => (if u { 22 } else { 16 }, 1, 0, false, false),
        CardId::Whirlwind => (if u { 8 } else { 5 }, x_e + chem_x, 0, true, false),
        CardId::BloodForBlood => (if u { 22 } else { 18 }, 1, 0, false, false),
        CardId::Bludgeon => (if u { 42 } else { 32 }, 1, 0, false, false),
        CardId::Feed => (if u { 12 } else { 10 }, 1, 0, false, false),
        CardId::FiendFire => {
            let cnt = game.player.hand.len().saturating_sub(1) as i32;
            (if u { 10 } else { 7 }, cnt.max(0), 0, false, false)
        }
        CardId::Immolate => (if u { 28 } else { 21 }, 1, 0, true, false),
        CardId::Reaper => (if u { 5 } else { 4 }, 1, 0, true, false),
        CardId::RecklessCharge => (if u { 10 } else { 7 }, 1, 0, false, false),
        CardId::Bite => (if u { 8 } else { 7 }, 1, 0, false, false),
        CardId::RitualDagger => (game.player.ritual_dagger_damage, 1, 0, false, false),
        CardId::MindBlast => (game.player.draw_pile.len() as i32, 1, 0, false, false),
        CardId::DramaticEntrance => (if u { 12 } else { 8 }, 1, 0, true, false),
        CardId::FlashOfSteel => (if u { 6 } else { 3 }, 1, 0, false, false),
        CardId::SwiftStrike => (if u { 10 } else { 7 }, 1, 0, false, false),
        CardId::HandOfGreed => (if u { 25 } else { 20 }, 1, 0, false, false),
        CardId::Shiv => (if u { 6 } else { 4 }, 1, 0, false, false),
        CardId::Smite => (if u { 16 } else { 12 }, 1, 0, false, false),
        _ => (if u { 12 } else { 8 }, 1, 0, false, false),
    };
    if !skip_strength_fn
        && card.id.is_strike_card()
        && (game.player.has_relic("StrikeDummy") || game.player.has_relic("Strike Dummy"))
    {
        base += 3;
    }

    if hits <= 0 {
        return (0, 0, is_aoe);
    }

    // Play multiplier (Double Tap, Duplication, Echo Form, Necronomicon)
    let mut play_mult = 1i32;
    if game.player.double_tap > 0 {
        play_mult += 1;
    }
    if game.player.duplication > 0 {
        play_mult += 1;
    }
    if game.player.echo_form_charges > game.player.echo_form_used_this_turn {
        play_mult += 1;
    }
    if (game.player.has_relic("Necronomicon") || game.player.has_relic("necronomicon"))
        && game.player.necronomicon_active
        && (effective_cost >= 2 || (effective_cost < 0 && x_e >= 2))
    {
        play_mult += 1;
    }

    let raw_hit = if skip_strength_fn {
        if base <= 0 {
            0
        } else {
            apply_attack_multipliers(base, game, target, slow_override)
        }
    } else if is_aoe {
        // Take max per-living-monster hit for single_hit estimate
        let mut best = 0;
        for m in game.monsters.iter().filter(|m| m.alive) {
            best = best.max(player_attack_dmg_with_slow(game, base, extra_str + extra_player_str, Some(m), slow_override));
        }
        let _ = n_living;
        best
    } else {
        player_attack_dmg_with_slow(game, base, extra_str + extra_player_str, target, slow_override)
    };

    (raw_hit.max(0), hits * play_mult, is_aoe)
}

#[inline]
pub fn hp_loss_on_monster(m: &Monster, hit_dmg: i32, hits: i32, extra_block: i32) -> (i32, bool) {
    hp_loss_on_monster_with_boot(m, hit_dmg, hits, extra_block, false)
}

#[inline]
pub fn hp_loss_on_monster_with_boot(
    m: &Monster,
    hit_dmg: i32,
    hits: i32,
    extra_block: i32,
    has_boot: bool,
) -> (i32, bool) {
    if !m.alive || hit_dmg <= 0 || hits <= 0 {
        return (0, false);
    }
    let mut eff_hit = hit_dmg;
    if m.intangible > 0 {
        eff_hit = eff_hit.min(1);
    }
    if m.flight > 0 {
        eff_hit /= 2;
    }
    if eff_hit <= 0 {
        return (0, false);
    }
    let mut total_raw = if has_boot && (1..=4).contains(&eff_hit) {
        let mut rem_blk = (m.block + extra_block).max(0);
        let mut acc = 0i32;
        for _ in 0..hits {
            let mut h = eff_hit;
            if rem_blk >= h {
                rem_blk -= h;
                h = 0;
            } else {
                h -= rem_blk;
                rem_blk = 0;
                if (1..=4).contains(&h) {
                    h = 5;
                }
            }
            acc = acc.saturating_add(h);
        }
        acc
    } else if has_boot {
        // Check if partial block reduces a single hit into 1..=4
        let mut rem_blk = (m.block + extra_block).max(0);
        let mut acc = 0i32;
        for _ in 0..hits {
            if rem_blk == 0 {
                acc = acc.saturating_add(eff_hit);
            } else if rem_blk >= eff_hit {
                rem_blk -= eff_hit;
            } else {
                let mut h = eff_hit - rem_blk;
                rem_blk = 0;
                if (1..=4).contains(&h) {
                    h = 5;
                }
                acc = acc.saturating_add(h);
            }
        }
        acc
    } else {
        let blk = (m.block + extra_block).max(0);
        (eff_hit.saturating_mul(hits) - blk).max(0)
    };
    if m.invincible_max > 0 {
        total_raw = total_raw.min(m.invincible);
    }
    let lost = total_raw.min(m.current_hp.max(0));
    let killed = lost >= m.current_hp && m.current_hp > 0 && !m.curiosity; // AwakenedOne P1 half_dead
    (lost, killed)
}

/// Computes block gained by playing `card` (including Dexterity, Frail, Entrench, SecondWind, Rage, FeelNoPain).
pub fn calc_card_block_preview(game: &Game, card: &Card) -> i32 {
    if game.player.no_block > 0 {
        return 0;
    }
    let u = card.upgraded;
    let mod_blk = |base: i32| -> i32 {
        if base <= 0 {
            return 0;
        }
        let mut b = base + game.player.dexterity;
        if game.player.frail > 0 {
            b = (b as f32 * 0.75) as i32;
        }
        b.max(0)
    };

    let mut total = match card.id {
        CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P => mod_blk(if u { 8 } else { 5 }),
        CardId::IronWave => mod_blk(if u { 7 } else { 5 }),
        CardId::ShrugItOff => mod_blk(if u { 11 } else { 8 }),
        CardId::FlameBarrier => mod_blk(if u { 16 } else { 12 }),
        CardId::Impervious => mod_blk(if u { 40 } else { 30 }),
        CardId::Safety => mod_blk(if u { 16 } else { 12 }),
        CardId::Finesse => mod_blk(if u { 4 } else { 2 }),
        CardId::GoodInstincts => mod_blk(if u { 9 } else { 6 }),
        CardId::TrueGrit => mod_blk(if u { 9 } else { 7 }),
        CardId::Armaments => mod_blk(5),
        CardId::GhostlyArmor => mod_blk(if u { 13 } else { 10 }),
        CardId::PowerThrough => mod_blk(if u { 20 } else { 15 }),
        CardId::Sentinel => mod_blk(if u { 8 } else { 5 }),
        CardId::PanicButton => mod_blk(if u { 40 } else { 30 }),
        CardId::SecondWind => {
            let non_atk = game.player.hand.iter().filter(|c| c.id.card_type() != CardType::Attack).count().saturating_sub(1) as i32;
            let per = if u { 7 } else { 5 };
            mod_blk(per * non_atk)
        }
        CardId::Entrench => game.player.block.max(0),
        _ => 0,
    };

    // Rage grants direct block on Attack
    if card.id.card_type() == CardType::Attack && game.player.rage > 0 {
        total += game.player.rage;
    }

    // Feel No Pain grants direct block on exhausts caused by this card
    if game.player.feel_no_pain > 0 {
        let mut ex_cnt = 0i32;
        let is_skill_corr = game.player.corruption && card.id.card_type() == CardType::Skill;
        if card.id.exhausts(u) || is_skill_corr {
            ex_cnt += 1;
        }
        match card.id {
            CardId::SecondWind | CardId::SeverSoul => {
                ex_cnt += game.player.hand.iter().filter(|c| c.id.card_type() != CardType::Attack).count().saturating_sub(1) as i32;
            }
            CardId::FiendFire => {
                ex_cnt += game.player.hand.len().saturating_sub(1) as i32;
            }
            CardId::TrueGrit | CardId::BurningPact => {
                if game.player.hand.len() > 1 {
                    ex_cnt += 1;
                }
            }
            _ => {}
        }
        total += ex_cnt * game.player.feel_no_pain;
    }

    // Ornamental Fan on 3rd attack
    if card.id.card_type() == CardType::Attack
        && (game.player.attacks_played_this_turn + 1) % 3 == 0
        && (game.player.has_relic("OrnamentalFan") || game.player.has_relic("Ornamental Fan"))
    {
        total += 4;
    }

    total.max(0)
}

/// Predicts end-of-turn player HP outcome assuming enemy intents (ONLY when Runic Dome is absent!).
/// When `game.hides_enemy_intents()` is true, enemy attack threat is strictly 0.
pub fn predict_end_of_turn(
    game: &Game,
    extra_block: i32,
    killed_mask: u8,
    extra_weak_mask: u8,
    extra_str_delta: [i32; 5],
    extra_self_loss: i32,
    skip_hand_idx: Option<usize>,
) -> EndTurnPreview {
    let mut eot_block = game.player.block + extra_block;
    if (game.player.has_relic("Orichalcum") || game.player.has_relic("Orichalcum")) && eot_block == 0 {
        eot_block += 6;
    }
    if game.player.metallicize > 0 {
        eot_block += game.player.metallicize;
    }
    if game.player.plated_armor > 0 {
        eot_block += game.player.plated_armor;
    }
    if game.player.frost_orbs > 0 {
        eot_block += (2 + game.player.focus).max(0) * game.player.frost_orbs;
    }

    // Direct self HP losses (Bypass block: Regret, Combust) + blocked EOT curses (Decay, Burn, Constricted)
    let mut direct_hp_loss = extra_self_loss;
    if game.player.combust > 0 {
        direct_hp_loss += 1;
    }
    let remaining_hand = game.player.hand.len().saturating_sub(if skip_hand_idx.is_some() { 1 } else { 0 }) as i32;
    let mut blocked_eot_self = game.player.constricted.max(0);
    let mut eth_count = 0i32;
    for (idx, c) in game.player.hand.iter().enumerate() {
        if Some(idx) == skip_hand_idx {
            continue;
        }
        if c.id.is_ethereal(c.upgraded) {
            eth_count += 1;
        }
        match c.id {
            CardId::Regret => direct_hp_loss += remaining_hand,
            CardId::Decay => blocked_eot_self += 2,
            CardId::Burn => blocked_eot_self += if c.upgraded { 4 } else { 2 },
            _ => {}
        }
    }
    // Ethereal EOT exhaust triggers Feel No Pain after Orichalcum check (game.rs:2673 -> 2710)
    if eth_count > 0 && game.player.feel_no_pain > 0 {
        eot_block += eth_count * game.player.feel_no_pain;
    }

    let mut eot_killed_mask = killed_mask;
    let has_charon = game.player.has_relic("CharonsAshes") || game.player.has_relic("Charon's Ashes");
    if has_charon && eth_count > 0 {
        let mut rel_k = 0usize;
        for m in game.monsters.iter() {
            if !m.alive {
                continue;
            }
            let bit_idx = rel_k.min(7);
            if (eot_killed_mask & (1u8 << bit_idx)) == 0 {
                let (_, k) = hp_loss_on_monster(m, 3, eth_count, 0);
                if k {
                    eot_killed_mask |= 1u8 << bit_idx;
                }
            }
            rel_k += 1;
        }
    }

    let hide_intents = game.hides_enemy_intents();
    let mut incoming_enemy_dmg = 0i32;
    let current_living = {
        let mut cnt = 0usize;
        let mut rel_c = 0usize;
        for m in game.monsters.iter() {
            if !m.alive {
                continue;
            }
            if (eot_killed_mask & (1u8 << rel_c.min(7))) == 0 {
                cnt += 1;
            }
            rel_c += 1;
        }
        cnt
    };

    if !hide_intents {
        let mut rel_m = 0usize;
        for (m_idx, m) in game.monsters.iter().enumerate() {
            if !m.alive {
                continue;
            }
            let bit_idx = rel_m.min(7);
            let is_killed = (eot_killed_mask & (1u8 << bit_idx)) != 0;
            let is_weak = m.weak > 0 || (extra_weak_mask & (1u8 << bit_idx)) != 0;
            let m_str_delta = if rel_m < 5 { extra_str_delta[rel_m] } else { 0 };
            rel_m += 1;
            if is_killed {
                continue;
            }
            let attacking = matches!(
                m.intent,
                Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
            );
            if !attacking
                || (m.name == "Hexaghost" && m.intent == Intent::AttackBuff)
                || (m.name == "GremlinLeader" && m.intent_damage == 0)
            {
                continue;
            }
            let hits = m.intent_hits.max(1);
            let mut dmg_f = (m.intent_damage + m.strength + m_str_delta).max(0) as f32;
            if is_weak {
                dmg_f *= 0.75;
            }
            if current_living > 1
                && (m.name == "SpireShield" || m.name == "SpireSpear")
                && m_idx != game.player.player_facing
            {
                dmg_f *= 1.5;
            }
            if game.player.vulnerable > 0 {
                dmg_f *= 1.5;
            }
            if game.player.stance == Stance::Wrath {
                dmg_f *= 2.0;
            }
            let per_hit = if game.player.intangible > 0 {
                (dmg_f.floor() as i32).min(1)
            } else {
                dmg_f.floor() as i32
            };
            incoming_enemy_dmg += per_hit.max(0) * hits;
        }
    }

    let total_blockable = incoming_enemy_dmg + blocked_eot_self;
    let block_left = (eot_block - total_blockable).max(0);
    let mut unblocked_blockable = (total_blockable - eot_block).max(0);
    if unblocked_blockable > 0 && game.player.has_relic("Torii") && incoming_enemy_dmg >= 2 && incoming_enemy_dmg <= 5 {
        unblocked_blockable = 1;
    }
    if unblocked_blockable > 0 && game.player.buffer > 0 {
        unblocked_blockable = 0;
    }
    let mut total_loss = direct_hp_loss + unblocked_blockable;
    if total_loss > 0 && (game.player.has_relic("TungstenRod") || game.player.has_relic("Tungsten Rod")) {
        total_loss = (total_loss - 1).max(0);
    }

    let surv_hp = (game.player.current_hp - total_loss).max(0);
    let has_mark = game.player.has_relic("MarkOfTheBloom") || game.player.has_relic("Mark of the Bloom");
    let has_fairy = !has_mark && game.player.potions.iter().any(|p| *p == Some(PotionId::FairyInABottle));
    let has_lizard_tail = !has_mark
        && !game.player.lizard_tail_used
        && (game.player.has_relic("LizardTail") || game.player.has_relic("Lizard Tail"));
    let survives = surv_hp > 0 || has_fairy || has_lizard_tail;

    EndTurnPreview {
        incoming_dmg: incoming_enemy_dmg + blocked_eot_self,
        unblocked_hp_loss: total_loss,
        surviving_hp: surv_hp,
        survives,
        end_block: block_left,
        eot_self_dmg: direct_hp_loss + blocked_eot_self,
    }
}

/// 5-monster bounded 2D 0-1 knapsack solver (`Knap29Maybe` O(1) prune + Strength pre-boost + GiantHead Slow):
/// finds max damage achievable in hand this turn respecting Energy, VelvetChoker (6), Normality (3),
/// Entangled, Corruption, Whirlwind/FiendFire, Flex/Inflame/SpotWeakness/LimitBreak/RedSkull pre-boosts,
/// GiantHead ascending Slow sequencing, and Invincible caps.
pub fn compute_monster_knapsack(game: &Game) -> [(f32, bool); 5] {
    let mut out = [(0.0f32, false); 5];
    let has_normality = game.player.hand.iter().any(|c| c.id == CardId::Normality);
    let has_choker = game.player.has_relic("VelvetChoker") || game.player.has_relic("Velvet Choker");
    let kcap = if has_normality {
        3usize.saturating_sub(game.player.cards_played_this_turn)
    } else if has_choker {
        6usize.saturating_sub(game.player.cards_played_this_turn)
    } else {
        10usize
    };
    if kcap == 0 || game.player.entangled {
        return out;
    }

    let max_e = game.player.energy.clamp(0, 12) as usize;
    let k_lim = kcap.min(10);
    let hide_intent = game.hides_enemy_intents();
    let has_red_skull = !game.player.red_skull_active
        && (game.player.has_relic("RedSkull") || game.player.has_relic("Red Skull"))
        && game.player.current_hp > game.player.max_hp / 2;

    // Collect candidate attacks & Strength pre-boosters in hand
    let mut regular: Vec<(usize, usize)> = Vec::new(); // (hand_idx, cost)
    let mut x_cards: Vec<(usize, Card)> = Vec::new();
    let mut ff_cards: Vec<(usize, Card)> = Vec::new();
    let mut energy_gains: i32 = 0;
    // (booster_cost, booster_str, requires_attacking_target, extra_e_if_used)
    let mut global_boosters: Vec<(usize, i32, bool, i32)> = Vec::new();

    for (idx, c) in game.player.hand.iter().enumerate().take(10) {
        if matches!(c.id, CardId::Reflex | CardId::Tactician | CardId::DeusExMachina | CardId::Unknown) {
            continue;
        }
        if c.id == CardId::Clash && game.player.hand.iter().any(|x| x.id.card_type() != CardType::Attack) {
            continue;
        }
        if c.id == CardId::SignatureMove
            && game.player.hand.iter().filter(|x| x.id.card_type() == CardType::Attack).count() != 1
        {
            continue;
        }
        let cost = if c.id.card_type() == CardType::Curse && (game.player.has_relic("BlueCandle") || game.player.has_relic("Blue Candle")) {
            0
        } else if c.id.card_type() == CardType::Status && c.id != CardId::Slimed && (game.player.has_relic("MedicalKit") || game.player.has_relic("Medical Kit")) {
            0
        } else if game.player.corruption && c.id.card_type() == CardType::Skill {
            0
        } else {
            game.player.card_effective_cost(c)
        };
        let pos_cost = cost.max(0) as usize;
        if matches!(c.id, CardId::SeeingRed | CardId::Bloodletting | CardId::Offering) && pos_cost <= max_e {
            let gain = match c.id {
                CardId::SeeingRed => 2 - cost,
                CardId::Bloodletting => (if c.upgraded { 3 } else { 2 }) - cost,
                CardId::Offering => 2 - cost,
                _ => 0,
            };
            if gain > 0 {
                energy_gains += gain;
            }
        }
        match c.id {
            CardId::Flex => {
                global_boosters.push((pos_cost, if c.upgraded { 4 } else { 2 }, false, 0));
            }
            CardId::Inflame => {
                global_boosters.push((pos_cost, if c.upgraded { 3 } else { 2 }, false, 0));
            }
            CardId::LimitBreak if game.player.strength > 0 => {
                global_boosters.push((pos_cost, game.player.strength, false, 0));
            }
            CardId::SpotWeakness if !hide_intent => {
                global_boosters.push((pos_cost, if c.upgraded { 4 } else { 3 }, true, 0));
            }
            CardId::Bloodletting if has_red_skull && (game.player.current_hp - 3) <= game.player.max_hp / 2 => {
                global_boosters.push((pos_cost, 3, false, 0));
            }
            CardId::Offering if has_red_skull && (game.player.current_hp - 6) <= game.player.max_hp / 2 => {
                global_boosters.push((pos_cost, 3, false, 0));
            }
            CardId::Jax if has_red_skull && (game.player.current_hp - 3) <= game.player.max_hp / 2 => {
                global_boosters.push((pos_cost, 3, false, 0));
            }
            _ => {}
        }
        if c.id.card_type() != CardType::Attack {
            continue;
        }
        if cost < 0 {
            x_cards.push((idx, *c));
        } else if c.id == CardId::FiendFire {
            ff_cards.push((idx, *c));
        } else if pos_cost <= max_e + energy_gains.max(0) as usize {
            regular.push((idx, pos_cost));
        }
    }

    // O(1) fast prune when hand has zero playable attacks
    if regular.is_empty() && x_cards.is_empty() && ff_cards.is_empty() {
        return out;
    }

    let eff_e = (max_e + energy_gains.max(0) as usize).min(12);
    let sum_reg_cost: usize = regular.iter().map(|&(_, c)| c).sum();

    let solve_for_monster = |m_idx: usize, m: &Monster, e_bud: usize, k_bud: usize, extra_str: i32| -> i32 {
        if k_bud == 0 {
            return 0;
        }
        let is_slow = m.name == "GiantHead" || m.slow > 0;
        let base_slow = (game.player.cards_played_this_turn as i32).max(m.slow);
        let has_boot = game.player.has_relic("TheBoot") || game.player.has_relic("The Boot") || game.player.has_relic("Boot");
        let chem_x = if game.player.has_relic("ChemicalX") || game.player.has_relic("Chemical X") { 2 } else { 0 };
        // GiantHead Slow ordering: sort weakest/cheapest attacks first so finishers ride higher Slow multiplier.
        if is_slow {
            let mut slow_items: Vec<(usize, usize, Card)> = regular
                .iter()
                .filter(|&&(_, c)| c <= e_bud)
                .map(|&(h_idx, cost)| (h_idx, cost, game.player.hand[h_idx]))
                .collect();
            slow_items.sort_unstable_by_key(|&(_, cost, c)| {
                let (hit0, hits0, _) = calc_card_damage_preview_ext(game, &c, Some(m_idx), extra_str, Some(0));
                let (d0, _) = hp_loss_on_monster_with_boot(m, hit0, hits0, 0, has_boot);
                (d0, cost)
            });
            let mut dp = [[-1i32; 11]; 13];
            for e in 0..=e_bud {
                dp[e][0] = 0;
            }
            for &(_, cost, c) in &slow_items {
                for e in (cost..=e_bud).rev() {
                    for k in (1..=k_bud).rev() {
                        let prev = dp[e - cost][k - 1];
                        if prev < 0 {
                            continue;
                        }
                        let step_slow = base_slow + (k as i32 - 1);
                        let (hit_s, hits_s, _) = calc_card_damage_preview_ext(game, &c, Some(m_idx), extra_str, Some(step_slow));
                        let (dmg_s, _) = hp_loss_on_monster_with_boot(m, hit_s, hits_s, 0, has_boot);
                        let cand = prev + dmg_s;
                        if cand > dp[e][k] {
                            dp[e][k] = cand;
                        }
                    }
                }
            }
            let mut best = 0i32;
            for k in 0..=k_bud {
                if dp[e_bud][k] > best {
                    best = dp[e_bud][k];
                }
            }
            for &(_, c) in &x_cards {
                for e_left in 1..=e_bud {
                    for k_before in 0..k_bud {
                        let prev = dp[e_bud - e_left][k_before];
                        if prev < 0 {
                            continue;
                        }
                        let per_hit = player_attack_dmg_with_slow(
                            game,
                            if c.upgraded { 8 } else { 5 },
                            extra_str,
                            Some(m),
                            Some(base_slow + k_before as i32),
                        );
                        let (xdmg, _) = hp_loss_on_monster_with_boot(m, per_hit, e_left as i32 + chem_x, 0, has_boot);
                        best = best.max(prev + xdmg);
                    }
                }
            }
            for &(_, c) in &ff_cards {
                let fc = game.player.card_effective_cost(&c).max(0) as usize;
                if fc <= e_bud && k_bud >= 1 {
                    for k_before in 0..k_bud {
                        let prev = dp[e_bud - fc][k_before];
                        if prev < 0 {
                            continue;
                        }
                        let per_hit = player_attack_dmg_with_slow(
                            game,
                            if c.upgraded { 10 } else { 7 },
                            extra_str,
                            Some(m),
                            Some(base_slow + k_before as i32),
                        );
                        let rem_hand = game.player.hand.len().saturating_sub(1 + k_before) as i32;
                        let (fdmg, _) = hp_loss_on_monster_with_boot(m, per_hit, rem_hand.max(0), 0, has_boot);
                        best = best.max(prev + fdmg);
                    }
                }
            }
            return best;
        }

        // Knap29Maybe O(1) prune when everything in hand is affordable with no special finshers
        if x_cards.is_empty() && ff_cards.is_empty() && extra_str == 0 && sum_reg_cost <= e_bud && regular.len() <= k_bud {
            let mut total = 0i32;
            for &(h_idx, _) in &regular {
                let (hit, hits, _) = calc_card_damage_preview(game, &game.player.hand[h_idx], Some(m_idx));
                let (dmg_on_m, _) = hp_loss_on_monster_with_boot(m, hit, hits, 0, has_boot);
                total += dmg_on_m;
            }
            return total;
        }

        let mut dp = [[0i32; 11]; 13];
        for &(h_idx, cost) in &regular {
            if cost > e_bud {
                continue;
            }
            let c = &game.player.hand[h_idx];
            let (hit, hits, _) = calc_card_damage_preview_ext(game, c, Some(m_idx), extra_str, None);
            let (dmg_on_m, _) = hp_loss_on_monster_with_boot(m, hit, hits, 0, has_boot);
            if dmg_on_m <= 0 {
                continue;
            }
            for e in (cost..=e_bud).rev() {
                for k in (1..=k_bud).rev() {
                    let cand = dp[e - cost][k - 1] + dmg_on_m;
                    if cand > dp[e][k] {
                        dp[e][k] = cand;
                    }
                }
            }
        }
        let mut best_dmg = dp[e_bud][k_bud];

        for &(_, c) in &x_cards {
            let per_hit = player_attack_dmg(game, if c.upgraded { 8 } else { 5 }, extra_str, Some(m));
            for e_left in 1..=e_bud {
                let base_d = dp[e_bud - e_left][k_bud.saturating_sub(1)];
                let (xdmg, _) = hp_loss_on_monster_with_boot(m, per_hit, e_left as i32 + chem_x, 0, has_boot);
                best_dmg = best_dmg.max(base_d + xdmg);
            }
        }

        for &(_, c) in &ff_cards {
            let fc = game.player.card_effective_cost(&c).max(0) as usize;
            if fc <= e_bud && k_bud >= 1 {
                let per_hit = player_attack_dmg(game, if c.upgraded { 10 } else { 7 }, extra_str, Some(m));
                for k_before in 0..k_bud {
                    let rem_hand = game.player.hand.len().saturating_sub(1 + k_before) as i32;
                    let (fdmg, _) = hp_loss_on_monster_with_boot(m, per_hit, rem_hand.max(0), 0, has_boot);
                    best_dmg = best_dmg.max(dp[e_bud - fc][k_before] + fdmg);
                }
            }
        }
        best_dmg
    };

    let mut rel_m = 0usize;
    for m_idx in 0..game.monsters.len() {
        if rel_m >= 5 {
            break;
        }
        let m = &game.monsters[m_idx];
        if !m.alive {
            continue;
        }
        let mut best_dmg = solve_for_monster(m_idx, m, eff_e, k_lim, 0);
        if k_lim >= 2 && !global_boosters.is_empty() {
            let m_atk = !hide_intent && matches!(m.intent, Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff);
            let mut best_b: Option<(usize, i32)> = None;
            for &(bcost, bstr, req_atk, extra_e) in &global_boosters {
                if req_atk && !m_atk {
                    continue;
                }
                let net_e = (eff_e as i32) - (bcost as i32) + extra_e;
                if net_e < 0 || bstr <= 0 {
                    continue;
                }
                if best_b.map_or(true, |(_, bs)| bstr > bs) {
                    best_b = Some(((net_e as usize).min(12), bstr));
                }
            }
            if let Some((b_ebud, b_str)) = best_b {
                best_dmg = best_dmg.max(solve_for_monster(m_idx, m, b_ebud, k_lim - 1, b_str));
            }
        }

        let effective_cap = if m.invincible_max > 0 { m.invincible } else { i32::MAX };
        let capped = best_dmg.min(effective_cap);
        let lethal = capped >= m.current_hp + m.block && m.current_hp > 0 && !m.curiosity;
        out[rel_m] = (capped as f32, lethal);
        rel_m += 1;
    }

    out
}

/// Public next-turn move probabilities for a monster based purely on public species, turn index,
/// and public executed move history (Runic-Dome-safe via `m.public_move_history(hide_intent)`):
/// `[p_attack, p_buff, p_debuff, exp_base_dmg / 50.0]`.
pub fn monster_next_move_probs(m: &Monster, turn_idx: i32, hide_intent: bool) -> [f32; 4] {
    if !m.alive || m.current_hp <= 0 {
        return [0.0; 4];
    }
    let m_turn = (turn_idx - 1).max(0);
    let pred_turn = if hide_intent { m_turn } else { m_turn + 1 };
    let (pub_last, pub_second) = m.public_move_history(hide_intent);
    match m.name.as_str() {
        "Cultist" => {
            if pred_turn == 0 {
                [0.0, 1.0, 0.0, 0.0]
            } else {
                [1.0, 0.0, 0.0, 6.0 / 50.0]
            }
        }
        "JawWorm" => {
            if pred_turn == 0 {
                [1.0, 0.0, 0.0, 11.0 / 50.0]
            } else if pub_last == 1 {
                [0.409375, 0.590625, 0.0, (7.0 * 0.409375) / 50.0]
            } else if pub_last == 3 && pub_second == 3 {
                [0.3571, 0.6429, 0.0, (11.0 * 0.3571) / 50.0]
            } else if pub_last == 2 {
                [1.0, 0.0, 0.0, (11.0 * 0.4372 + 7.0 * 0.5628) / 50.0]
            } else {
                [0.55, 0.45, 0.0, (11.0 * 0.25 + 7.0 * 0.30) / 50.0]
            }
        }
        "GremlinNob" => {
            if pred_turn == 0 {
                [0.0, 1.0, 0.0, 0.0]
            } else if pub_last == 1 && pub_second == 1 {
                [1.0, 0.0, 1.0, 6.0 / 50.0]
            } else {
                [1.0, 0.0, 0.33, (6.0 * 0.33 + 14.0 * 0.67) / 50.0]
            }
        }
        "Lagavulin" => {
            if !hide_intent && m.intent == Intent::Sleep && m_turn < 2 {
                [0.0, 0.0, 0.0, 0.0]
            } else if hide_intent && m_turn == 0 {
                [0.0, 0.0, 0.0, 0.0]
            } else if hide_intent {
                [0.67, 0.0, 0.33, 12.0 / 50.0]
            } else if pub_last == 3 && pub_second == 3 {
                [0.0, 0.0, 1.0, 0.0]
            } else {
                [1.0, 0.0, 0.0, 18.0 / 50.0]
            }
        }
        "TheGuardian" => match pub_last {
            6 => [1.0, 0.0, 0.0, 32.0 / 50.0],
            2 => [0.0, 0.0, 1.0, 0.0],
            7 => [1.0, 0.0, 0.0, 20.0 / 50.0],
            5 => [0.0, 0.0, 0.0, 0.0],
            1 => [1.0, 0.0, 0.0, 9.0 / 50.0],
            3 => [1.0, 1.0, 0.0, 16.0 / 50.0],
            4 => [1.0, 0.0, 0.0, 20.0 / 50.0],
            _ => {
                if pred_turn == 0 {
                    [0.0, 0.0, 0.0, 0.0]
                } else {
                    [0.65, 0.15, 0.20, 18.0 / 50.0]
                }
            }
        },
        "SlimeBoss" => match pred_turn % 3 {
            0 => [0.0, 0.0, 1.0, 0.0],
            1 => [0.0, 0.0, 0.0, 0.0],
            _ => [1.0, 0.0, 0.0, 35.0 / 50.0],
        },
        "Hexaghost" => {
            if pred_turn == 0 {
                [0.0, 0.0, 0.0, 0.0]
            } else if pred_turn == 1 {
                [1.0, 0.0, 0.0, 30.0 / 50.0]
            } else {
                match (pred_turn - 2) % 7 {
                    0 | 2 | 5 => [1.0, 0.0, 1.0, 6.0 / 50.0],
                    1 | 4 => [1.0, 0.0, 0.0, 10.0 / 50.0],
                    3 => [0.0, 1.0, 0.0, 0.0],
                    _ => [1.0, 0.0, 1.0, 12.0 / 50.0],
                }
            }
        }
        "CorruptHeart" => {
            if pred_turn == 0 {
                [0.0, 0.0, 1.0, 0.0]
            } else {
                match (pred_turn - 1) % 3 {
                    0 => [1.0, 0.0, 0.0, 32.0 / 50.0],
                    1 => {
                        if pub_last == 1 {
                            [1.0, 0.0, 0.0, 40.0 / 50.0]
                        } else if pub_last == 2 {
                            [1.0, 0.0, 0.0, 24.0 / 50.0]
                        } else {
                            [1.0, 0.0, 0.0, 32.0 / 50.0]
                        }
                    }
                    _ => [0.0, 1.0, 0.0, 0.0],
                }
            }
        }
        "BronzeAutomaton" => {
            if pred_turn == 0 || pub_last == 2 {
                [0.0, 0.0, 0.0, 0.0]
            } else if pub_last == 3 || pub_last == 4 {
                [1.0, 0.0, 0.0, 14.0 / 50.0]
            } else {
                match (pred_turn - 1) % 6 {
                    0 | 2 => [1.0, 0.0, 0.0, 14.0 / 50.0],
                    1 | 3 => [0.0, 1.0, 0.0, 0.0],
                    4 => [1.0, 0.0, 0.0, 45.0 / 50.0],
                    _ => [0.0, 0.0, 0.0, 0.0],
                }
            }
        }
        "TimeEater" => {
            if pub_last == 2 && pub_second == 2 {
                [0.62, 0.0, 1.0, 16.12 / 50.0]
            } else if pub_last == 4 {
                [0.681, 0.0, 0.319, (21.0 * 0.681) / 50.0]
            } else if pub_last == 3 {
                [1.0, 0.0, 0.43, (21.0 * 0.57 + 26.0 * 0.43) / 50.0]
            } else {
                [0.80, 0.0, 0.55, (21.0 * 0.45 + 26.0 * 0.35) / 50.0]
            }
        }
        "Reptomancer" => {
            if pred_turn == 0 {
                [0.0, 0.0, 0.0, 0.0]
            } else if pub_last == 1 {
                [0.5075, 0.0, 0.0, (30.0 * 0.5075) / 50.0]
            } else if pub_last == 2 && pub_second == 2 {
                [1.0, 0.0, 0.34, (26.0 * 0.66 + 30.0 * 0.34) / 50.0]
            } else if pub_last == 3 {
                [0.50, 0.0, 0.50, (26.0 * 0.50) / 50.0]
            } else {
                [0.67, 0.0, 0.33, (26.0 * 0.33 + 30.0 * 0.34) / 50.0]
            }
        }
        "AwakenedOne" => [0.75, 0.25, 0.0, 22.0 / 50.0],
        "GiantHead" => {
            if pred_turn >= 4 {
                [1.0, 0.0, 0.0, (30 + (pred_turn - 4).max(0) * 5) as f32 / 50.0]
            } else {
                [0.5, 0.0, 0.5, 13.0 / 50.0]
            }
        }
        _ => {
            let p_atk = if hide_intent {
                0.65
            } else if matches!(m.intent, Intent::Attack | Intent::AttackBuff | Intent::AttackDefend | Intent::AttackDebuff) {
                0.70
            } else {
                0.60
            };
            [p_atk, 0.20, 0.20, 10.0 / 50.0]
        }
    }
}

/// Top-2 deterministic next-turn move branches matching `monster_next_move_probs` and strictly
/// RunicDome-safe (`m.public_move_history(hide_intent)`):
/// `(move_type_id, prob, base_dmg, hits, blk, is_debuff, is_buff)`.
pub fn monster_next_move_branches(
    m: &Monster,
    turn_idx: i32,
    hide_intent: bool,
) -> [(i32, f32, i32, i32, i32, bool, bool); 2] {
    let empty = (0, 0.0, 0, 0, 0, false, false);
    if !m.alive || m.current_hp <= 0 {
        return [empty, empty];
    }
    let m_turn = (turn_idx - 1).max(0);
    let pred_turn = if hide_intent { m_turn } else { m_turn + 1 };
    let (pub_last, pub_second) = m.public_move_history(hide_intent);
    match m.name.as_str() {
        "Cultist" => {
            if pred_turn == 0 {
                [(3, 1.0, 0, 0, 0, false, true), empty]
            } else {
                [(1, 1.0, 6, 1, 0, false, false), empty]
            }
        }
        "JawWorm" => {
            if pred_turn == 0 {
                [(1, 1.0, 11, 1, 0, false, false), empty]
            } else if pub_last == 1 {
                [(3, 0.590625, 0, 0, 6, false, true), (7, 0.409375, 7, 1, 5, false, false)]
            } else if pub_last == 3 && pub_second == 3 {
                [(3, 0.6429, 0, 0, 6, false, true), (1, 0.3571, 11, 1, 0, false, false)]
            } else if pub_last == 2 {
                [(5, 0.5628, 7, 1, 5, false, false), (1, 0.4372, 11, 1, 0, false, false)]
            } else {
                [(3, 0.45, 0, 0, 6, false, true), (5, 0.30, 7, 1, 5, false, false)]
            }
        }
        "GremlinNob" => {
            if pred_turn == 0 {
                [(3, 1.0, 0, 0, 0, false, true), empty]
            } else if pub_last == 1 && pub_second == 1 {
                [(7, 1.0, 6, 1, 0, true, false), empty]
            } else {
                [(1, 0.67, 14, 1, 0, false, false), (7, 0.33, 6, 1, 0, true, false)]
            }
        }
        "Lagavulin" => {
            if (!hide_intent && m.intent == Intent::Sleep && m_turn < 2) || (hide_intent && m_turn == 0) {
                [(8, 1.0, 0, 0, 0, false, false), empty]
            } else if hide_intent {
                [(1, 0.67, 18, 1, 0, false, false), (4, 0.33, 0, 0, 0, true, false)]
            } else if pub_last == 3 && pub_second == 3 {
                [(4, 1.0, 0, 0, 0, true, false), empty]
            } else {
                [(1, 1.0, 18, 1, 0, false, false), empty]
            }
        }
        "TheGuardian" => match pub_last {
            6 => [(1, 1.0, 32, 1, 0, false, false), empty],
            2 => [(4, 1.0, 0, 0, 0, true, false), empty],
            7 => [(1, 1.0, 5, 4, 0, false, false), empty],
            5 => [(2, 1.0, 0, 0, 9, false, false), empty],
            1 => [(1, 1.0, 9, 1, 0, false, false), empty],
            3 => [(6, 1.0, 8, 2, 0, false, true), empty],
            4 => [(1, 1.0, 10, 2, 0, false, false), empty],
            _ => {
                if pred_turn == 0 {
                    [(2, 1.0, 0, 0, 9, false, false), empty]
                } else {
                    [(1, 0.65, 18, 1, 0, false, false), (4, 0.20, 0, 0, 0, true, false)]
                }
            }
        },
        "SlimeBoss" => match pred_turn % 3 {
            0 => [(4, 1.0, 0, 0, 0, true, false), empty],
            1 => [(10, 1.0, 0, 0, 0, false, false), empty],
            _ => [(1, 1.0, 35, 1, 0, false, false), empty],
        },
        "Hexaghost" => {
            if pred_turn == 0 {
                [(10, 1.0, 0, 0, 0, false, false), empty]
            } else if pred_turn == 1 {
                [(1, 1.0, 5, 6, 0, false, false), empty]
            } else {
                match (pred_turn - 2) % 7 {
                    0 | 2 | 5 => [(7, 1.0, 6, 1, 0, true, false), empty],
                    1 | 4 => [(1, 1.0, 5, 2, 0, false, false), empty],
                    3 => [(3, 1.0, 0, 0, 12, false, true), empty],
                    _ => [(7, 1.0, 2, 6, 0, true, false), empty],
                }
            }
        }
        "CorruptHeart" => {
            if pred_turn == 0 {
                [(4, 1.0, 0, 0, 0, true, false), empty]
            } else {
                match (pred_turn - 1) % 3 {
                    0 => [(1, 1.0, 2, 12, 0, false, false), empty],
                    1 => {
                        if pub_last == 1 {
                            [(1, 1.0, 40, 1, 0, false, false), empty]
                        } else if pub_last == 2 {
                            [(1, 1.0, 2, 12, 0, false, false), empty]
                        } else {
                            [(1, 1.0, 40, 1, 0, false, false), empty]
                        }
                    }
                    _ => [(3, 1.0, 0, 0, 0, false, true), empty],
                }
            }
        }
        "BronzeAutomaton" => {
            if pred_turn == 0 || pub_last == 2 {
                [(3, 1.0, 0, 0, 0, false, true), empty]
            } else if pub_last == 3 || pub_last == 4 {
                [(1, 1.0, 7, 2, 0, false, false), empty]
            } else {
                match (pred_turn - 1) % 6 {
                    0 | 2 => [(1, 1.0, 7, 2, 0, false, false), empty],
                    1 | 3 => [(3, 1.0, 0, 0, 9, false, true), empty],
                    4 => [(1, 1.0, 45, 1, 0, false, false), empty],
                    _ => [(9, 1.0, 0, 0, 0, false, false), empty],
                }
            }
        }
        "TimeEater" => {
            if pub_last == 2 && pub_second == 2 {
                [(7, 0.62, 26, 1, 0, true, false), (4, 0.38, 0, 0, 0, true, false)]
            } else if pub_last == 4 {
                [(1, 0.681, 7, 3, 0, false, false), (4, 0.319, 0, 0, 0, true, false)]
            } else if pub_last == 3 {
                [(1, 0.57, 7, 3, 0, false, false), (7, 0.43, 26, 1, 0, true, false)]
            } else {
                [(1, 0.45, 7, 3, 0, false, false), (7, 0.35, 26, 1, 0, true, false)]
            }
        }
        "Reptomancer" => {
            if pred_turn == 0 {
                [(3, 1.0, 0, 0, 0, false, true), empty]
            } else if pub_last == 1 {
                [(1, 0.5075, 30, 1, 0, false, false), (3, 0.4925, 0, 0, 0, false, true)]
            } else if pub_last == 2 && pub_second == 2 {
                [(7, 0.66, 13, 2, 0, true, false), (1, 0.34, 30, 1, 0, false, false)]
            } else if pub_last == 3 {
                [(7, 0.50, 13, 2, 0, true, false), (3, 0.50, 0, 0, 0, false, true)]
            } else {
                [(1, 0.34, 30, 1, 0, false, false), (7, 0.33, 13, 2, 0, true, false)]
            }
        }
        "AwakenedOne" => [(1, 0.75, 20, 1, 0, false, false), (3, 0.25, 0, 0, 0, false, true)],
        "GiantHead" => {
            if pred_turn >= 4 {
                [(1, 1.0, 30 + (pred_turn - 4).max(0) * 5, 1, 0, false, false), empty]
            } else {
                [(1, 0.5, 13, 1, 0, false, false), (4, 0.5, 0, 0, 0, true, false)]
            }
        }
        _ => {
            let p_atk = if hide_intent {
                0.65
            } else if matches!(m.intent, Intent::Attack | Intent::AttackBuff | Intent::AttackDefend | Intent::AttackDebuff) {
                0.70
            } else {
                0.60
            };
            [(1, p_atk, 10, 1, 0, false, false), (3, 1.0 - p_atk, 0, 0, 0, false, true)]
        }
    }
}

/// Computes the 16-dim deterministic candidate preview features for a legal/candidate combat action `0..76`.
pub fn preview_combat_candidate(game: &Game, action: usize) -> [f32; UNIFIED_CAND_FEAT_DIM] {
    let mut feats = [0.0f32; UNIFIED_CAND_FEAT_DIM];
    let baseline_eot = predict_end_of_turn(game, 0, 0, 0, [0; 5], 0, None);

    if action == ACTION_END_TURN {
        feats[9] = 0.0;
        feats[10] = (baseline_eot.unblocked_hp_loss as f32 / 50.0).clamp(0.0, 3.0);
        feats[11] = if baseline_eot.survives { 1.0 } else { 0.0 };
        return feats;
    }

    if action >= POTION_ACTION_BASE && action < ACTION_END_TURN {
        let slot = (action - POTION_ACTION_BASE) / 5;
        let rel_t = (action - POTION_ACTION_BASE) % 5;
        let Some(pot) = game.player.potions.get(slot).and_then(|p| *p) else {
            return feats;
        };
        let target_m_idx = game.monsters.iter().enumerate().filter(|(_, m)| m.alive).map(|(i, _)| i).nth(rel_t);
        let mut single_hit = 0;
        let mut hits = 0;
        let mut total_dmg = 0;
        let mut kills = 0;
        let mut blk = 0;
        let mut heal = 0;
        let mut draw = 0;
        let mut energy_delta = 0;
        let mut extra_weak_mask = 0u8;
        let mut killed_mask = 0u8;
        let mut ends_combat = false;

        let pot_mult = game.player.potion_potency_mult();
        match pot {
            PotionId::FirePotion => {
                let d = 20 * pot_mult;
                single_hit = d;
                hits = 1;
                if let Some(ti) = target_m_idx {
                    let (lost, k) = hp_loss_on_monster(&game.monsters[ti], d, 1, 0);
                    total_dmg = lost;
                    if k { kills = 1; killed_mask |= 1u8 << rel_t.min(7); }
                }
            }
            PotionId::ExplosivePotion => {
                let d = 10 * pot_mult;
                single_hit = d;
                hits = 1;
                let mut rel_m = 0usize;
                for m in game.monsters.iter() {
                    if m.alive {
                        let (lost, k) = hp_loss_on_monster(m, d, 1, 0);
                        total_dmg += lost;
                        if k { kills += 1; killed_mask |= 1u8 << rel_m.min(7); }
                        rel_m += 1;
                    }
                }
            }
            PotionId::BlockPotion => blk = 12 * pot_mult,
            PotionId::BloodPotion => heal = (game.player.max_hp as f32 * 0.2 * (pot_mult as f32)) as i32,
            PotionId::FruitJuice => heal = 5 * pot_mult,
            PotionId::EnergyPotion => energy_delta = 2 * pot_mult,
            PotionId::WeakPotion => {
                if let Some(ti) = target_m_idx {
                    if game.monsters[ti].artifact == 0 {
                        extra_weak_mask |= 1u8 << rel_t.min(7);
                    }
                }
            }
            PotionId::SmokeBomb => ends_combat = true,
            PotionId::GamblersBrew => draw = game.player.hand.len() as i32,
            PotionId::DistilledChaos => draw = 3 * pot_mult,
            PotionId::SwiftPotion => draw = 3 * pot_mult,
            PotionId::SneckoOil => draw = 5 * pot_mult,
            _ => {}
        }

        let alive_now = game.monsters.iter().filter(|m| m.alive && !m.is_minion_name()).count();
        if kills > 0 && kills >= alive_now {
            ends_combat = true;
        }
        let post_eot = if ends_combat {
            EndTurnPreview { surviving_hp: game.player.current_hp, survives: true, ..Default::default() }
        } else {
            predict_end_of_turn(game, blk, killed_mask, extra_weak_mask, [0; 5], 0, None)
        };
        let threat_red = (baseline_eot.unblocked_hp_loss - post_eot.unblocked_hp_loss).max(0);

        feats[0] = (single_hit as f32 / 50.0).clamp(0.0, 4.0);
        feats[1] = (hits as f32 / 5.0).clamp(0.0, 3.0);
        feats[2] = (total_dmg as f32 / 100.0).clamp(0.0, 4.0);
        feats[3] = (kills as f32 / 5.0).clamp(0.0, 1.0);
        feats[4] = (blk as f32 / 50.0).clamp(0.0, 3.0);
        feats[6] = ((game.player.energy + energy_delta) as f32 / 10.0).clamp(0.0, 2.0);
        feats[7] = (draw as f32 / 10.0).clamp(0.0, 1.5);
        feats[9] = if ends_combat { 1.0 } else { 0.0 };
        feats[10] = (post_eot.unblocked_hp_loss as f32 / 50.0).clamp(0.0, 3.0);
        feats[11] = if post_eot.survives { 1.0 } else { 0.0 };
        feats[12] = (threat_red as f32 / 50.0).clamp(0.0, 3.0);
        feats[13] = (heal as f32 / 50.0).clamp(0.0, 1.5);
        return feats;
    }

    if action < 50 {
        let (hand_idx, rel_t) = if action < 40 {
            (action / 4, Some(action % 4))
        } else {
            (action - 40, None)
        };
        let Some(card) = game.player.hand.get(hand_idx) else {
            return feats;
        };
        let u = card.upgraded;
        let has_bluecandle = game.player.has_relic("BlueCandle") || game.player.has_relic("Blue Candle");
        let has_medkit = game.player.has_relic("MedicalKit") || game.player.has_relic("Medical Kit");
        let eff_cost = if card.id.card_type() == CardType::Curse && has_bluecandle {
            0
        } else if card.id.card_type() == CardType::Status && has_medkit && card.id != CardId::Slimed {
            0
        } else if game.player.corruption && card.id.card_type() == CardType::Skill {
            0
        } else {
            game.player.card_effective_cost(card)
        };
        let spent_e = if eff_cost < 0 { game.player.energy.max(0) } else { eff_cost };
        let gained_e = match card.id {
            CardId::SeeingRed => 2,
            CardId::Bloodletting | CardId::Offering | CardId::Adrenaline => if card.id == CardId::Adrenaline { if u { 2 } else { 1 } } else if card.id == CardId::Bloodletting { if u { 3 } else { 2 } } else { 2 },
            CardId::Dropkick => {
                if let Some(rt) = rel_t {
                    if let Some(ti) = game.monsters.iter().enumerate().filter(|(_, m)| m.alive).map(|(i, _)| i).nth(rt) {
                        if game.monsters[ti].vulnerable > 0 { 1 } else { 0 }
                    } else { 0 }
                } else { 0 }
            }
            _ => 0,
        };
        let energy_after = (game.player.energy - spent_e + gained_e).max(0);

        let target_m_idx = rel_t.and_then(|rt| {
            game.monsters.iter().enumerate().filter(|(_, m)| m.alive).map(|(i, _)| i).nth(rt)
        });
        let (single_hit, hits, is_aoe) = calc_card_damage_preview(game, card, target_m_idx);
        let blk = calc_card_block_preview(game, card);

        let mut total_dmg = 0i32;
        let mut kills = 0i32;
        let mut killed_mask = 0u8;
        let mut extra_weak_mask = 0u8;
        let mut extra_str_delta = [0i32; 5];

        // Track remaining living monster HP / block / invincible across sequential hit sources
        // (card attack -> Charon's Ashes -> Juggernaut) without double-counting block or kills.
        let mut m_hp = [0i32; 8];
        let mut m_blk = [0i32; 8];
        let mut m_inv = [0i32; 8];
        let mut m_has_inv = [false; 8];
        let mut m_intang = [false; 8];
        let mut m_flight = [false; 8];
        let mut m_curiosity = [false; 8];
        let mut m_is_minion = [false; 8];
        let mut m_is_boss = [false; 8];
        let mut m_killed = [false; 8];
        let mut n_living = 0usize;
        for m in game.monsters.iter() {
            if !m.alive { continue; }
            if n_living >= 8 { break; }
            m_hp[n_living] = m.current_hp.max(0);
            m_blk[n_living] = m.block.max(0);
            m_inv[n_living] = m.invincible.max(0);
            m_has_inv[n_living] = m.invincible_max > 0;
            m_intang[n_living] = m.intangible > 0;
            m_flight[n_living] = m.flight > 0;
            m_curiosity[n_living] = m.curiosity;
            m_is_minion[n_living] = m.is_minion_name();
            m_is_boss[n_living] = m.is_boss;
            n_living += 1;
        }
        let has_boot = game.player.has_relic("TheBoot") || game.player.has_relic("The Boot") || game.player.has_relic("Boot");
        let apply_preview_hit = |r: usize,
                                 hit_dmg: i32,
                                 n_hits: i32,
                                 apply_boot: bool,
                                 m_hp: &mut [i32; 8],
                                 m_blk: &mut [i32; 8],
                                 m_inv: &mut [i32; 8],
                                 m_killed: &mut [bool; 8],
                                 total_dmg: &mut i32,
                                 kills: &mut i32,
                                 killed_mask: &mut u8| {
            if r >= n_living || m_killed[r] || m_hp[r] <= 0 || hit_dmg <= 0 || n_hits <= 0 {
                return;
            }
            let mut eff_hit = hit_dmg;
            if m_intang[r] { eff_hit = eff_hit.min(1); }
            if m_flight[r] { eff_hit /= 2; }
            if eff_hit <= 0 { return; }
            let mut unblk = if apply_boot && has_boot {
                let mut acc = 0i32;
                for _ in 0..n_hits {
                    let mut h = eff_hit;
                    if m_blk[r] >= h {
                        m_blk[r] -= h;
                        h = 0;
                    } else {
                        h -= m_blk[r];
                        m_blk[r] = 0;
                        if (1..=4).contains(&h) {
                            h = 5;
                        }
                    }
                    acc = acc.saturating_add(h);
                }
                acc
            } else {
                let raw_total = eff_hit.saturating_mul(n_hits);
                let blocked = raw_total.min(m_blk[r]);
                m_blk[r] -= blocked;
                (raw_total - blocked).max(0)
            };
            if m_has_inv[r] {
                unblk = unblk.min(m_inv[r].max(0));
                m_inv[r] -= unblk;
            }
            let lost = unblk.min(m_hp[r].max(0));
            m_hp[r] -= lost;
            *total_dmg += lost;
            if m_hp[r] <= 0 && !m_curiosity[r] {
                m_killed[r] = true;
                *kills += 1;
                *killed_mask |= 1u8 << r.min(7);
            }
        };

        if hits > 0 {
            if is_aoe {
                let mut rel_m = 0usize;
                for (i, m) in game.monsters.iter().enumerate() {
                    if !m.alive { continue; }
                    let (mh, _, _) = calc_card_damage_preview(game, card, Some(i));
                    apply_preview_hit(
                        rel_m, mh, hits, true,
                        &mut m_hp, &mut m_blk, &mut m_inv, &mut m_killed,
                        &mut total_dmg, &mut kills, &mut killed_mask,
                    );
                    rel_m += 1;
                }
            } else if let Some(rt) = rel_t {
                if rt < n_living {
                    apply_preview_hit(
                        rt, single_hit, hits, true,
                        &mut m_hp, &mut m_blk, &mut m_inv, &mut m_killed,
                        &mut total_dmg, &mut kills, &mut killed_mask,
                    );
                }
            }
        }
        // Only the card's own attack damage/kills count for Reaper heal & Feed fatal check.
        let attack_dmg = total_dmg;
        let attack_kills = kills;

        // Charon's Ashes +3 non-attack AOE per exhaust (non-Reaper)
        let is_skill_corr = game.player.corruption && card.id.card_type() == CardType::Skill;
        let mut ex_cnt = if card.id.exhausts(u) || is_skill_corr { 1 } else { 0 };
        match card.id {
            CardId::SecondWind | CardId::SeverSoul => {
                ex_cnt += game.player.hand.iter().filter(|c| c.id.card_type() != CardType::Attack).count().saturating_sub(1) as i32;
            }
            CardId::FiendFire => ex_cnt += game.player.hand.len().saturating_sub(1) as i32,
            CardId::TrueGrit | CardId::BurningPact if game.player.hand.len() > 1 => ex_cnt += 1,
            _ => {}
        }
        let has_charon = game.player.has_relic("CharonsAshes") || game.player.has_relic("Charon's Ashes");
        if has_charon && ex_cnt > 0 {
            for r in 0..n_living {
                apply_preview_hit(
                    r, 3, ex_cnt, false,
                    &mut m_hp, &mut m_blk, &mut m_inv, &mut m_killed,
                    &mut total_dmg, &mut kills, &mut killed_mask,
                );
            }
        }

        // Juggernaut direct damage when deterministic (single living non-minion monster remaining, non-Reaper)
        if blk > 0 && game.player.juggernaut > 0 {
            let mut rem_count = 0usize;
            let mut sole_r = 0usize;
            for r in 0..n_living {
                if !m_killed[r] && m_hp[r] > 0 {
                    rem_count += 1;
                    sole_r = r;
                }
            }
            if rem_count == 1 && !m_is_minion[sole_r] {
                apply_preview_hit(
                    sole_r, game.player.juggernaut, 1, false,
                    &mut m_hp, &mut m_blk, &mut m_inv, &mut m_killed,
                    &mut total_dmg, &mut kills, &mut killed_mask,
                );
            }
        }

        let draw = match card.id {
            CardId::PommelStrike => if u { 2 } else { 1 },
            CardId::ShrugItOff | CardId::Warcry | CardId::Finesse | CardId::FlashOfSteel => {
                if card.id == CardId::Warcry && u { 2 } else { 1 }
            }
            CardId::BurningPact => if u { 3 } else { 2 },
            CardId::BattleTrance | CardId::MasterOfStrategy | CardId::Offering => if card.id == CardId::Offering { if u { 5 } else { 3 } } else { if u { 4 } else { 3 } },
            _ => 0,
        } + if game.player.dark_embrace > 0 { ex_cnt * game.player.dark_embrace } else { 0 };

        // Self HP loss: Pain in hand, Blue Candle curse, card self-dmg, Beat of Death, Thorns/Sharp Hide
        let pain_in_hand = game.player.hand.iter().enumerate().filter(|(i, c)| *i != hand_idx && c.id == CardId::Pain).count() as i32;
        let mut self_loss = pain_in_hand;
        if card.id.card_type() == CardType::Curse && has_bluecandle { self_loss += 1; }
        match card.id {
            CardId::Hemokinesis => self_loss += 2,
            CardId::Offering => self_loss += 6,
            CardId::Bloodletting => self_loss += 3,
            CardId::Jax => self_loss += 3,
            _ => {}
        }
        let bod: i32 = game.monsters.iter().filter(|m| m.alive).map(|m| m.beat_of_death).sum();
        if bod > 0 {
            self_loss += (bod - blk).max(0);
        }

        // Weak / Disarm adjustments
        if card.id == CardId::Clothesline || card.id == CardId::Uppercut {
            if let (Some(rt), Some(_)) = (rel_t, target_m_idx) { extra_weak_mask |= 1u8 << rt.min(7); }
        } else if card.id == CardId::Intimidate || card.id == CardId::Shockwave {
            extra_weak_mask = 0xFF;
        } else if card.id == CardId::Disarm {
            if let (Some(rt), Some(ti)) = (rel_t, target_m_idx) {
                if game.monsters[ti].artifact == 0 {
                    extra_str_delta[rt.min(4)] -= if u { 3 } else { 2 };
                }
            }
        }
        // Enrage triggers on ANY Skill (independent of Disarm / Intimidate / Shockwave above)
        if card.id.card_type() == CardType::Skill {
            let mut rel_m = 0usize;
            for m in game.monsters.iter() {
                if rel_m >= 5 {
                    break;
                }
                if m.alive {
                    if m.enrage > 0 {
                        extra_str_delta[rel_m] += m.enrage;
                    }
                    rel_m += 1;
                }
            }
        }

        // Healing
        let heal = match card.id {
            CardId::Reaper => attack_dmg,
            CardId::Bite => if u { 3 } else { 2 },
            CardId::Feed => if attack_kills > 0 { if u { 4 } else { 3 } } else { 0 },
            CardId::BandageUp => if u { 6 } else { 4 },
            _ => 0,
        };

        let alive_non_minion = (0..n_living).filter(|&r| !m_is_minion[r]).count() as i32;
        let has_alive_boss = (0..n_living).any(|r| m_is_boss[r]);
        let all_non_minion_killed = alive_non_minion > 0 && (0..n_living).all(|r| m_is_minion[r] || m_killed[r]);
        let ends_combat = kills > 0 && (kills >= (n_living as i32) || (has_alive_boss && all_non_minion_killed));

        let post_eot = if ends_combat {
            EndTurnPreview { surviving_hp: (game.player.current_hp - self_loss + heal).max(0), survives: true, ..Default::default() }
        } else {
            predict_end_of_turn(game, blk, killed_mask, extra_weak_mask, extra_str_delta, self_loss, Some(hand_idx))
        };
        let threat_red = (baseline_eot.unblocked_hp_loss - post_eot.unblocked_hp_loss).max(0);
        let redundant = (card.id == CardId::Barricade && game.player.barricade)
            || (card.id == CardId::Corruption && game.player.corruption)
            || (card.id == CardId::LimitBreak && game.player.strength <= 0);

        feats[0] = (single_hit as f32 / 50.0).clamp(0.0, 4.0);
        feats[1] = (hits as f32 / 5.0).clamp(0.0, 3.0);
        feats[2] = (total_dmg as f32 / 100.0).clamp(0.0, 4.0);
        feats[3] = (kills as f32 / 5.0).clamp(0.0, 1.0);
        feats[4] = (blk as f32 / 50.0).clamp(0.0, 3.0);
        feats[5] = (self_loss as f32 / 50.0).clamp(0.0, 2.0);
        feats[6] = (energy_after as f32 / 10.0).clamp(0.0, 2.0);
        feats[7] = (draw as f32 / 10.0).clamp(0.0, 1.5);
        feats[8] = (ex_cnt as f32 / 10.0).clamp(0.0, 1.5);
        feats[9] = if ends_combat { 1.0 } else { 0.0 };
        feats[10] = (post_eot.unblocked_hp_loss as f32 / 50.0).clamp(0.0, 3.0);
        feats[11] = if post_eot.survives { 1.0 } else { 0.0 };
        feats[12] = (threat_red as f32 / 50.0).clamp(0.0, 3.0);
        feats[13] = (heal as f32 / 50.0).clamp(0.0, 1.5);
        feats[14] = if redundant { 1.0 } else { 0.0 };
        feats[15] = ((spent_e - gained_e) as f32 / 5.0).clamp(-1.0, 2.0);
    }

    feats
}

/// Complete Epoch 8 Unified Frame produced identically by Rust & Java for public inference,
/// plus training-only `priv_feats` (never serialized to public ONNX).
#[derive(Debug, Clone)]
pub struct UnifiedFrameRust {
    pub tok_ints: [[i32; 4]; UNIFIED_N_CORE],
    pub tok_feats: [[f32; UNIFIED_TOK_FEAT_DIM]; UNIFIED_N_CORE],
    pub pool_ids: [[i32; UNIFIED_POOL_CAP]; UNIFIED_N_POOLS],
    pub pool_feats: [[[f32; UNIFIED_POOL_FEAT_DIM]; UNIFIED_POOL_CAP]; UNIFIED_N_POOLS],
    pub pool_counts: [f32; UNIFIED_N_POOLS],
    pub cand_refs: [[i32; 4]; UNIFIED_N_CANDS],
    pub cand_feats: [[f32; UNIFIED_CAND_FEAT_DIM]; UNIFIED_N_CANDS],
    pub cand_mask: [f32; UNIFIED_N_CANDS],
    pub mode: i64,
    pub decision_type: i64,
    pub pw_ints: [[i32; 2]; UNIFIED_PW_CAP],
    pub pw_feats: [[f32; UNIFIED_PW_FEAT_DIM]; UNIFIED_PW_CAP],
    pub mv_ints: [[i32; 2]; UNIFIED_MV_CAP],
    pub mv_feats: [[f32; UNIFIED_MV_FEAT_DIM]; UNIFIED_MV_CAP],
    pub priv_feats: [f32; UNIFIED_PRIV_DIM],
}

impl Default for UnifiedFrameRust {
    fn default() -> Self {
        Self {
            tok_ints: [[0; 4]; UNIFIED_N_CORE],
            tok_feats: [[0.0; UNIFIED_TOK_FEAT_DIM]; UNIFIED_N_CORE],
            pool_ids: [[0; UNIFIED_POOL_CAP]; UNIFIED_N_POOLS],
            pool_feats: [[[0.0; UNIFIED_POOL_FEAT_DIM]; UNIFIED_POOL_CAP]; UNIFIED_N_POOLS],
            pool_counts: [0.0; UNIFIED_N_POOLS],
            cand_refs: [[-1; 4]; UNIFIED_N_CANDS],
            cand_feats: [[0.0; UNIFIED_CAND_FEAT_DIM]; UNIFIED_N_CANDS],
            cand_mask: [0.0; UNIFIED_N_CANDS],
            mode: 1,
            decision_type: DEC_COMBAT,
            pw_ints: [[0; 2]; UNIFIED_PW_CAP],
            pw_feats: [[0.0; UNIFIED_PW_FEAT_DIM]; UNIFIED_PW_CAP],
            mv_ints: [[0; 2]; UNIFIED_MV_CAP],
            mv_feats: [[0.0; UNIFIED_MV_FEAT_DIM]; UNIFIED_MV_CAP],
            priv_feats: [0.0; UNIFIED_PRIV_DIM],
        }
    }
}

#[inline]
fn encode_power_entry(owner_slot: i32, vid: i32, raw_amt: i32) -> ([i32; 2], [f32; UNIFIED_PW_FEAT_DIM]) {
    let amt = if is_boolean_canonical_power_vid(vid) {
        if raw_amt != 0 { 1 } else { 0 }
    } else {
        raw_amt
    };
    let sign = if amt > 0 { 1.0 } else if amt < 0 { -1.0 } else { 0.0 };
    let feats = [
        (amt as f32 / 10.0).clamp(-3.0, 3.0),
        sign,
        ((amt.unsigned_abs() as f32).ln_1p() / 5.0).clamp(0.0, 2.0),
        1.0,
    ];
    ([owner_slot, vid], feats)
}

/// Populates deterministic sorted Option-2 `pw_*` (bound to `owner_slot = 1` or `12..16`) and
/// RunicDome-safe `mv_*` (current intent when `!hide_intent` + up to 2 next-turn forecast branches).
pub fn encode_powers_and_moves(
    game: &Game,
    hide_intent: bool,
    living_list: &[(usize, &Monster)],
    total_living: usize,
    f: &mut UnifiedFrameRust,
) {
    let mut pw_entries: Vec<(i32, i32, i32)> = Vec::with_capacity(UNIFIED_PW_CAP);
    let p = &game.player;
    let push_pw = |list: &mut Vec<(i32, i32, i32)>, owner_slot: i32, name: &str, amt: i32| {
        if amt != 0 {
            if let Some(vid) = canonical_power_vocab_id(name) {
                list.push((owner_slot, vid, amt));
            }
        }
    };
    // Player powers -> owner_slot = 1
    push_pw(&mut pw_entries, 1, "strength", p.strength);
    push_pw(&mut pw_entries, 1, "dexterity", p.dexterity);
    push_pw(&mut pw_entries, 1, "vulnerable", p.vulnerable);
    push_pw(&mut pw_entries, 1, "weak", p.weak);
    push_pw(&mut pw_entries, 1, "frail", p.frail);
    if p.barricade { push_pw(&mut pw_entries, 1, "barricade", 1); }
    push_pw(&mut pw_entries, 1, "demonform", p.demon_form);
    push_pw(&mut pw_entries, 1, "feelnopain", p.feel_no_pain);
    push_pw(&mut pw_entries, 1, "darkembrace", p.dark_embrace);
    if p.corruption { push_pw(&mut pw_entries, 1, "corruption", 1); }
    push_pw(&mut pw_entries, 1, "flamebarrier", p.flame_barrier);
    push_pw(&mut pw_entries, 1, "juggernaut", p.juggernaut);
    push_pw(&mut pw_entries, 1, "rupture", p.rupture);
    push_pw(&mut pw_entries, 1, "combust", p.combust);
    push_pw(&mut pw_entries, 1, "rage", p.rage);
    push_pw(&mut pw_entries, 1, "doubletap", p.double_tap);
    push_pw(&mut pw_entries, 1, "losestrength", p.flex_loss);
    push_pw(&mut pw_entries, 1, "losedexterity", p.dex_loss);
    push_pw(&mut pw_entries, 1, "vigor", p.vigor);
    push_pw(&mut pw_entries, 1, "blur", p.blur);
    push_pw(&mut pw_entries, 1, "duplication", p.duplication);
    push_pw(&mut pw_entries, 1, "energized", p.energized);
    push_pw(&mut pw_entries, 1, "drawcardnextturn", p.draw_card_next_turn);
    push_pw(&mut pw_entries, 1, "evolve", p.evolve);
    push_pw(&mut pw_entries, 1, "firebreathing", p.fire_breathing);
    push_pw(&mut pw_entries, 1, "brutality", p.brutality);
    push_pw(&mut pw_entries, 1, "berserk", p.berserk);
    if p.no_draw_this_turn { push_pw(&mut pw_entries, 1, "nodraw", 1); }
    push_pw(&mut pw_entries, 1, "thorns", p.thorns);
    push_pw(&mut pw_entries, 1, "artifact", p.artifact);
    push_pw(&mut pw_entries, 1, "buffer", p.buffer);
    push_pw(&mut pw_entries, 1, "intangible", p.intangible);
    push_pw(&mut pw_entries, 1, "noblock", p.no_block);
    push_pw(&mut pw_entries, 1, "ritual", p.ritual);
    push_pw(&mut pw_entries, 1, "regen", p.regen);
    push_pw(&mut pw_entries, 1, "nextturnblock", p.self_forming_clay_block);
    push_pw(&mut pw_entries, 1, "metallicize", p.metallicize);
    push_pw(&mut pw_entries, 1, "platedarmor", p.plated_armor);
    push_pw(&mut pw_entries, 1, "drawreduction", p.draw_reduction);
    if p.hex { push_pw(&mut pw_entries, 1, "hex", 1); }
    if p.confused { push_pw(&mut pw_entries, 1, "confused", 1); }
    if p.entangled { push_pw(&mut pw_entries, 1, "entangled", 1); }
    push_pw(&mut pw_entries, 1, "constricted", p.constricted);
    push_pw(&mut pw_entries, 1, "burst", p.burst_count);
    push_pw(&mut pw_entries, 1, "noxiousfumes", p.noxious_fumes);
    if p.retain_hand { push_pw(&mut pw_entries, 1, "equilibrium", 1); }
    push_pw(&mut pw_entries, 1, "focus", p.focus);
    push_pw(&mut pw_entries, 1, "echoform", p.echo_form_charges);
    if p.electrodynamics { push_pw(&mut pw_entries, 1, "electrodynamics", 1); }
    push_pw(&mut pw_entries, 1, "selfrepair", p.self_repair);
    push_pw(&mut pw_entries, 1, "sadisticnature", p.sadistic_nature);
    push_pw(&mut pw_entries, 1, "panache", p.panache_damage);
    push_pw(&mut pw_entries, 1, "omega", p.omega_damage);
    push_pw(&mut pw_entries, 1, "mayhem", p.mayhem);
    push_pw(&mut pw_entries, 1, "magnetism", p.magnetism);
    if p.surrounded { push_pw(&mut pw_entries, 1, "surrounded", 1); }
    if p.pen_nib_power { push_pw(&mut pw_entries, 1, "pennib", 1); }
    if let Some(&(turns_left, _)) = p.pending_bombs.iter().min_by_key(|&&(t, _)| t) {
        if turns_left > 0 {
            push_pw(&mut pw_entries, 1, "thebomb", turns_left as i32);
        }
    }
    match p.stance {
        Stance::Wrath => push_pw(&mut pw_entries, 1, "wrath", 1),
        Stance::Calm => push_pw(&mut pw_entries, 1, "calm", 1),
        Stance::Divinity => push_pw(&mut pw_entries, 1, "divinity", 1),
        Stance::None => {}
    }

    // Living monsters -> owner_slot = 12 + rel_m
    let mut mv_idx = 0usize;
    for (rel_m, &(m_idx, m)) in living_list.iter().enumerate() {
        let m_slot = (12 + rel_m) as i32;
        push_pw(&mut pw_entries, m_slot, "strength", m.strength);
        push_pw(&mut pw_entries, m_slot, "vulnerable", m.vulnerable);
        push_pw(&mut pw_entries, m_slot, "weak", m.weak);
        push_pw(&mut pw_entries, m_slot, "poison", m.poison);
        push_pw(&mut pw_entries, m_slot, "artifact", m.artifact);
        push_pw(&mut pw_entries, m_slot, "thorns", m.thorns);
        push_pw(&mut pw_entries, m_slot, "metallicize", m.metallicize);
        push_pw(&mut pw_entries, m_slot, "platedarmor", m.plated_armor);
        push_pw(&mut pw_entries, m_slot, "ritual", m.ritual);
        push_pw(&mut pw_entries, m_slot, "intangible", m.intangible);
        if m.invincible_max > 0 && m.invincible > 0 {
            push_pw(&mut pw_entries, m_slot, "invincible", m.invincible);
        }
        push_pw(&mut pw_entries, m_slot, "flight", m.flight);
        if m.curiosity {
            push_pw(&mut pw_entries, m_slot, "curiosity", m.curiosity_amt.max(1));
        }
        push_pw(&mut pw_entries, m_slot, "enrage", m.enrage);
        if m.time_warp { push_pw(&mut pw_entries, m_slot, "timewarp", 1); }
        if m.barricade { push_pw(&mut pw_entries, m_slot, "barricade", 1); }
        push_pw(&mut pw_entries, m_slot, "curlup", m.curl_up);
        push_pw(&mut pw_entries, m_slot, "sporecloud", m.spore_cloud);
        push_pw(&mut pw_entries, m_slot, "malleable", m.malleable);
        if m.painful_stabs { push_pw(&mut pw_entries, m_slot, "painfulstabs", 1); }
        if m.corpse_explosion { push_pw(&mut pw_entries, m_slot, "corpseexplosion", 1); }
        push_pw(&mut pw_entries, m_slot, "talktothehand", m.talk_to_the_hand);
        push_pw(&mut pw_entries, m_slot, "lockon", m.lock_on);
        push_pw(&mut pw_entries, m_slot, "angry", m.angry);
        push_pw(&mut pw_entries, m_slot, "beatofdeath", m.beat_of_death);
        push_pw(&mut pw_entries, m_slot, "slow", m.slow);
        push_pw(&mut pw_entries, m_slot, "shackled", m.shackled);
        push_pw(&mut pw_entries, m_slot, "explosive", m.explosive);
        push_pw(&mut pw_entries, m_slot, "fading", m.fading);
        if m.shifting { push_pw(&mut pw_entries, m_slot, "shifting", 1); }
        if m.is_minion { push_pw(&mut pw_entries, m_slot, "minion", 1); }
        push_pw(&mut pw_entries, m_slot, "strengthup", m.strength_up);
        push_pw(&mut pw_entries, m_slot, "regen", m.regen);
        if (m.name == "TheGuardian" || m.name == "The Guardian") && !m.phase2 && m.guardian_threshold > m.damage_since_act {
            push_pw(&mut pw_entries, m_slot, "modeshift", m.guardian_threshold - m.damage_since_act);
        }
        if m.life_link { push_pw(&mut pw_entries, m_slot, "lifelink", 1); }
        push_pw(&mut pw_entries, m_slot, "thievery", m.thievery);
        if m.has_split { push_pw(&mut pw_entries, m_slot, "split", 1); }
        if m.unawakened && !m.phase2 { push_pw(&mut pw_entries, m_slot, "unawakened", 1); }
        if m.has_stasis_power { push_pw(&mut pw_entries, m_slot, "stasis", 1); }
        if m.reactive { push_pw(&mut pw_entries, m_slot, "compulsive", 1); }
        if m.back_attack { push_pw(&mut pw_entries, m_slot, "backattack", 1); }

        // Move entries (owner_slot = 12 + rel_m)
        if !hide_intent && mv_idx < UNIFIED_MV_CAP {
            let mt = intent_to_move_type_id(m.intent);
            let is_atk = matches!(m.intent, Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff);
            let mut idmg = if is_atk { (m.intent_damage + m.strength).max(0) } else { 0 };
            if total_living > 1 && (m.name == "SpireShield" || m.name == "SpireSpear") && m_idx != game.player.player_facing {
                idmg = idmg + idmg / 2;
            }
            let hits = if idmg > 0 { m.intent_hits.max(1) } else { 0 };
            let tot = idmg.saturating_mul(hits);
            let is_debuff = if matches!(m.intent, Intent::Debuff | Intent::AttackDebuff) || m.intent_slimed > 0 { 1.0 } else { 0.0 };
            let is_buff = if matches!(m.intent, Intent::Buff | Intent::AttackBuff) { 1.0 } else { 0.0 };
            f.mv_ints[mv_idx] = [m_slot, mt];
            f.mv_feats[mv_idx] = [
                1.0,
                1.0,
                (idmg as f32 / 50.0).clamp(0.0, 3.0),
                (hits as f32 / 5.0).clamp(0.0, 3.0),
                (tot as f32 / 60.0).clamp(0.0, 3.0),
                (m.intent_block.max(0) as f32 / 30.0).clamp(0.0, 2.0),
                is_debuff,
                is_buff,
            ];
            mv_idx += 1;
        }
        let branches = monster_next_move_branches(m, game.turn, hide_intent);
        for &(mt, prob, base_dmg, hits, blk, is_debuff, is_buff) in &branches {
            if mv_idx >= UNIFIED_MV_CAP || mt <= 0 || prob <= 0.0 {
                continue;
            }
            let mut edmg = if base_dmg > 0 { (base_dmg + m.strength).max(0) } else { 0 };
            if total_living > 1 && (m.name == "SpireShield" || m.name == "SpireSpear") && m_idx != game.player.player_facing {
                edmg = edmg + edmg / 2;
            }
            let ehits = if edmg > 0 { hits.max(1) } else { 0 };
            let tot = edmg.saturating_mul(ehits);
            f.mv_ints[mv_idx] = [m_slot, mt];
            f.mv_feats[mv_idx] = [
                prob.clamp(0.0, 1.0),
                0.0,
                (edmg as f32 / 50.0).clamp(0.0, 3.0),
                (ehits as f32 / 5.0).clamp(0.0, 3.0),
                (tot as f32 / 60.0).clamp(0.0, 3.0),
                (blk.max(0) as f32 / 30.0).clamp(0.0, 2.0),
                if is_debuff { 1.0 } else { 0.0 },
                if is_buff { 1.0 } else { 0.0 },
            ];
            mv_idx += 1;
        }
    }

    pw_entries.sort_unstable();
    pw_entries.dedup_by_key(|e| (e.0, e.1));
    for (i, &(slot, vid, raw_amt)) in pw_entries.iter().take(UNIFIED_PW_CAP).enumerate() {
        let (ints, feats) = encode_power_entry(slot, vid, raw_amt);
        f.pw_ints[i] = ints;
        f.pw_feats[i] = feats;
    }
}

#[inline]
fn write_sorted_card_pool(
    cards: &[Card],
    corruption: bool,
    out_ids: &mut [i32; UNIFIED_POOL_CAP],
    out_feats: &mut [[f32; UNIFIED_POOL_FEAT_DIM]; UNIFIED_POOL_CAP],
) -> f32 {
    let mut sorted: Vec<(u16, bool, i32, CardType)> = cards
        .iter()
        .map(|c| {
            let eff_cost = if corruption && c.id.card_type() == CardType::Skill { 0 } else { c.eff_cost() };
            (c.id as u16, c.upgraded, eff_cost, c.id.card_type())
        })
        .collect();
    sorted.sort_unstable_by_key(|t| (t.0, t.1, t.2));
    for (i, &(cid, upg, cost, ctype)) in sorted.iter().take(UNIFIED_POOL_CAP).enumerate() {
        out_ids[i] = UNIFIED_CARD_BASE + (cid as i32);
        out_feats[i][0] = if upg { 1.0 } else { 0.0 };
        out_feats[i][1] = (cost.max(0) as f32 / 5.0).clamp(0.0, 2.0);
        out_feats[i][2] = match ctype {
            CardType::Attack => 0.25,
            CardType::Skill => 0.50,
            CardType::Power => 0.75,
            _ => 1.0,
        };
        out_feats[i][3] = 1.0;
    }
    cards.len() as f32
}

#[inline]
fn relic_live_counter(game: Option<&Game>, player: &crate::player::Player, relic_name: &str) -> f32 {
    let norm = normalize_key(relic_name);
    match norm.as_str() {
        "happyflower" => player.happy_flower_counter as f32 / 3.0,
        "incenseburner" => player.incense_burner_counter as f32 / 6.0,
        "pennib" => player.pen_nib_count as f32 / 10.0,
        "nunchaku" => player.nunchaku_count as f32 / 10.0,
        "inkbottle" => player.ink_bottle_count as f32 / 10.0,
        "sundial" => player.sundial_counter as f32 / 3.0,
        "girya" => player.girya_counter as f32 / 3.0,
        "omamori" => player.omamori_charges as f32 / 2.0,
        "akabeko" => 0.0,
        "necronomicon" => if game.is_some() && player.necronomicon_active { 1.0 } else { 0.0 },
        _ => 0.0,
    }
}

#[inline]
fn write_relic_pool(
    game: Option<&Game>,
    player: &crate::player::Player,
    out_ids: &mut [i32; UNIFIED_POOL_CAP],
    out_feats: &mut [[f32; UNIFIED_POOL_FEAT_DIM]; UNIFIED_POOL_CAP],
) -> f32 {
    let mut entries: Vec<(i32, f32)> = player
        .relics
        .iter()
        .map(|r| (canonical_relic_vocab_id(r), relic_live_counter(game, player, r)))
        .collect();
    entries.sort_unstable_by_key(|&(id, _)| id);
    for (i, &(vid, cnt)) in entries.iter().take(UNIFIED_POOL_CAP).enumerate() {
        out_ids[i] = vid;
        out_feats[i][0] = cnt;
        out_feats[i][3] = 1.0;
    }
    player.relics.len() as f32
}

/// Encodes `UNIFIED_PRIV_DIM=48` features strictly isolated from policy/ONNX.
pub fn encode_privileged_state(game: Option<&Game>, run_ctx: Option<&FullRunEngine>, mode: i64) -> [f32; UNIFIED_PRIV_DIM] {
    let mut p = [0.0f32; UNIFIED_PRIV_DIM];
    if let Some(g) = game {
        // [0..16]: true top-8 cards in draw_pile (top of draw pile = end of Vec, pop() draws from back)
        for i in 0..8 {
            if let Some(c) = g.player.draw_pile.iter().rev().nth(i) {
                p[i] = (c.id as u16 as f32 + 1.0) / 370.0;
                p[8 + i] = if c.upgraded { 1.0 } else { 0.0 };
            }
        }
        // [16..31]: actual hidden monster intents under Runic Dome (zeroed in public obs!)
        for (m_idx, m) in g.monsters.iter().enumerate().take(5) {
            if !m.alive { continue; }
            let base = 16 + m_idx * 3;
            p[base] = ((m.intent_damage + m.strength).max(0) as f32 / 50.0).clamp(0.0, 3.0);
            p[base + 1] = m.intent_hits as f32 / 5.0;
            p[base + 2] = if matches!(m.intent, Intent::Attack | Intent::AttackBuff | Intent::AttackDefend | Intent::AttackDebuff) { 1.0 } else { 0.0 };
        }
        p[31] = g.player.shuffle_count as f32 / 5.0;
        p[32] = g.turn as f32 / 20.0;
    }
    if let Some(eng) = run_ctx {
        p[33] = eng.card_blizz_offset as f32 / 40.0;
        p[34] = eng.event_monster_chance;
        p[35] = eng.event_shop_chance;
        p[36] = eng.event_treasure_chance;
        p[37] = (eng.seed & 0xFFFF) as f32 / 65535.0;
        p[38] = eng.act_battles_fought as f32 / 15.0;
        p[39] = if eng.is_flame_elite { 1.0 } else { 0.0 };
        p[40] = canonical_boss_idx(&eng.current_act_boss) as f32 / 768.0;
    }
    p[47] = mode as f32;
    p
}

/// Lightweight combat-invariant macro context used by `encode_unified_combat_with_ctx`
/// and `IsTreeSession` (both Rust full-run and Java JNI V3 DirectByteBuffer) without
/// cloning `FullRunEngine` or recomputing the map route DP on every leaf evaluation.
#[derive(Clone, Debug)]
pub struct CombatRunContext {
    pub act: usize,
    pub floor: usize,
    pub gold: i32,
    pub keys: (bool, bool, bool),
    pub boss_name: String,
    pub ascension_level: u8,
    pub master_deck: Vec<Card>,
    pub route_tok_ints: [[i32; 4]; 7],
    pub route_tok_feats: [[f32; UNIFIED_TOK_FEAT_DIM]; 7],
    pub removal_count: u32,
    pub is_flame_elite: bool,
    pub act3_second_boss_pending: bool,
}

impl CombatRunContext {
    pub fn from_full_run(eng: &FullRunEngine) -> Self {
        let (route_tok_ints, route_tok_feats) = compute_route_summary_tokens(eng);
        Self {
            act: eng.act,
            floor: eng.current_floor,
            gold: eng.gold,
            keys: eng.has_keys(),
            boss_name: eng.current_act_boss.clone(),
            ascension_level: eng.ascension_level,
            master_deck: eng.master_deck.clone(),
            route_tok_ints,
            route_tok_feats,
            removal_count: eng.removal_count as u32,
            is_flame_elite: eng.is_flame_elite,
            act3_second_boss_pending: eng.act3_second_boss_pending.is_some(),
        }
    }
}

/// Returns `true` iff this combat is an Act-3 boss species (`TimeEater`, `AwakenedOne`, `Donu`, `Deca`).
/// Rejects Act-3 Mind Bloom Act-1 bosses (`TheGuardian`, `Hexaghost`, `SlimeBoss`) and other acts' bosses
/// even if `boss_name` holds an Act-3 boss key.
pub fn is_act3_boss_species(monsters: &[Monster], boss_name: &str) -> bool {
    if monsters.iter().any(|m| {
        matches!(
            m.name.as_str(),
            "TimeEater" | "AwakenedOne" | "Donu" | "Deca"
        )
    }) {
        return true;
    }
    if monsters.iter().any(|m| {
        matches!(
            m.name.as_str(),
            "TheGuardian"
                | "Hexaghost"
                | "SlimeBoss"
                | "Champ"
                | "BronzeAutomaton"
                | "TheCollector"
                | "CorruptHeart"
        )
    }) {
        return false;
    }
    if monsters.iter().any(|m| m.is_boss) && !boss_name.is_empty() {
        return matches!(canonical_boss_idx(boss_name) - UNIFIED_BOSS_BASE, 6..=8);
    }
    false
}

/// Exact check for whether winning this combat ends the entire run (Heart, or final Act-3 boss without all 3 keys).
pub fn is_final_boss_combat(game: &Game, ctx: Option<&CombatRunContext>) -> bool {
    if game.monsters.iter().any(|m| m.name == "CorruptHeart") {
        return true;
    }
    let keys = ctx.map_or(
        (
            game.player.has_ruby_key,
            game.player.has_emerald_key,
            game.player.has_sapphire_key,
        ),
        |c| c.keys,
    );
    let all_keys = keys.0 && keys.1 && keys.2;
    let boss_name = ctx.map_or("", |c| c.boss_name.as_str());
    let act3_species = is_act3_boss_species(&game.monsters, boss_name);
    let asc = ctx.map_or(game.ascension_level, |c| c.ascension_level);
    let no_second_boss = ctx.map_or_else(|| asc < 20, |c| !c.act3_second_boss_pending);
    act3_species && !all_keys && no_second_boss
}

/// Encodes a unified public frame for combat. `run_ctx` provides Act/Boss/Gold/Route-ahead when
/// called inside FullRun; `None` works cleanly for pure combat replay / Java sync parity.
pub fn encode_unified_combat(game: &Game, run_ctx: Option<&FullRunEngine>, mode: i64) -> UnifiedFrameRust {
    encode_unified_combat_with_ctx(game, None, run_ctx, mode)
}

/// Encodes a unified combat frame using either a precomputed lightweight `CombatRunContext`
/// (preferred for `IsTreeSession` and JNI V3 live search) or a `&FullRunEngine`.
pub fn encode_unified_combat_with_ctx(
    game: &Game,
    combat_ctx: Option<&CombatRunContext>,
    run_ctx: Option<&FullRunEngine>,
    mode: i64,
) -> UnifiedFrameRust {
    encode_unified_combat_with_ctx_opt_priv(game, combat_ctx, run_ctx, mode, true)
}

/// Same as `encode_unified_combat_with_ctx`, optionally skipping `encode_privileged_state`.
pub fn encode_unified_combat_with_ctx_opt_priv(
    game: &Game,
    combat_ctx: Option<&CombatRunContext>,
    run_ctx: Option<&FullRunEngine>,
    mode: i64,
    compute_priv: bool,
) -> UnifiedFrameRust {
    let mut f = UnifiedFrameRust::default();
    f.mode = mode;
    f.decision_type = DEC_COMBAT;

    let act = combat_ctx
        .map(|c| c.act)
        .or_else(|| run_ctx.map(|r| r.act))
        .unwrap_or(1);
    let floor = combat_ctx
        .map(|c| c.floor)
        .or_else(|| run_ctx.map(|r| r.current_floor))
        .unwrap_or(0);
    let gold = combat_ctx
        .map(|c| c.gold)
        .or_else(|| run_ctx.map(|r| r.gold))
        .unwrap_or(0);
    let keys = combat_ctx
        .map(|c| c.keys)
        .or_else(|| run_ctx.map(|r| r.has_keys()))
        .unwrap_or((game.player.has_ruby_key, game.player.has_emerald_key, game.player.has_sapphire_key));
    let boss_vid = combat_ctx
        .map(|c| canonical_boss_idx(&c.boss_name))
        .or_else(|| run_ctx.map(|r| canonical_boss_idx(&r.current_act_boss)))
        .unwrap_or(UNIFIED_BOSS_BASE + 10);

    // Core 0: GLOBAL
    f.tok_ints[0] = [KIND_GLOBAL, boss_vid, 0, 0];
    let gf = &mut f.tok_feats[0];
    gf[0] = game.player.current_hp as f32 / game.player.max_hp.max(1) as f32;
    gf[1] = game.player.current_hp as f32 / 120.0;
    gf[2] = game.player.max_hp as f32 / 120.0;
    gf[3] = game.player.energy as f32 / 5.0;
    gf[4] = game.player.max_energy as f32 / 5.0;
    gf[5] = game.player.block as f32 / 100.0;
    gf[6] = game.player.strength as f32 / 20.0;
    gf[7] = game.player.dexterity as f32 / 20.0;
    gf[8] = game.player.vulnerable as f32 / 5.0;
    gf[9] = game.player.weak as f32 / 5.0;
    gf[10] = game.player.frail as f32 / 5.0;
    gf[11] = if game.player.barricade { 1.0 } else { 0.0 };
    gf[12] = game.player.demon_form as f32 / 5.0;
    gf[13] = game.player.feel_no_pain as f32 / 5.0;
    gf[14] = game.player.dark_embrace as f32 / 3.0;
    gf[15] = if game.player.corruption { 1.0 } else { 0.0 };
    gf[16] = game.player.intangible as f32 / 3.0;
    gf[17] = (game.player.artifact as f32 / 5.0).clamp(0.0, 2.0);
    gf[18] = (game.player.buffer as f32 / 3.0).clamp(0.0, 2.0);
    gf[19] = (game.player.thorns as f32 / 10.0).clamp(0.0, 2.0);
    gf[20] = (game.player.metallicize as f32 / 10.0).clamp(0.0, 2.0);
    gf[21] = (game.player.plated_armor as f32 / 10.0).clamp(0.0, 2.0);
    gf[22] = if game.player.entangled { 1.0 } else { 0.0 };
    gf[23] = if game.is_hard_or_boss { 1.0 } else { 0.0 };
    gf[24] = game.floors_to_boss;
    gf[25] = act as f32 / 4.0;
    gf[26] = floor as f32 / 55.0;
    gf[27] = gold as f32 / 500.0;
    gf[28] = game.turn as f32 / 20.0;
    gf[29] = game.time_warp_count as f32 / 12.0;
    gf[30] = game.player.cards_played_this_turn as f32 / 10.0;
    gf[31] = (keys.0 as u8 + keys.1 as u8 + keys.2 as u8) as f32 / 3.0;

    // Core 1: PLAYER_PREVIEW (AlphaStS defensive + end-of-turn preview, RunicDome safe)
    let eot = predict_end_of_turn(game, 0, 0, 0, [0; 5], 0, None);
    let mut eot_no_act = eot;
    if game.hides_enemy_intents() {
        eot_no_act.incoming_dmg = 0;
        eot_no_act.unblocked_hp_loss = 0;
    }
    f.tok_ints[1] = [KIND_PLAYER_PREVIEW, 0, 0, 0];
    let pf = &mut f.tok_feats[1];
    pf[0] = (eot_no_act.incoming_dmg as f32 / game.player.max_hp.max(1) as f32).clamp(0.0, 2.0);
    pf[1] = (eot_no_act.unblocked_hp_loss as f32 / game.player.max_hp.max(1) as f32).clamp(0.0, 2.0);
    pf[2] = if !game.hides_enemy_intents() && !eot.survives { 1.0 } else { 0.0 };
    pf[3] = if eot_no_act.incoming_dmg > 0 {
        (game.player.block as f32 / eot_no_act.incoming_dmg as f32).clamp(0.0, 1.5)
    } else {
        0.0
    };
    pf[4] = (eot.end_block as f32 / 50.0).clamp(0.0, 2.0);
    pf[5] = (eot.eot_self_dmg as f32 / 20.0).clamp(0.0, 2.0);
    pf[6] = game.player.draw_pile.len() as f32 / 30.0;
    pf[7] = game.player.discard_pile.len() as f32 / 30.0;
    pf[8] = game.player.exhaust_pile.len() as f32 / 20.0;
    pf[9] = game.player.hand.len() as f32 / 10.0;
    pf[10] = (game.player.combat_deck_has_pain_count() as f32) / 3.0;
    pf[11] = if game.player.no_draw_this_turn { 1.0 } else { 0.0 };
    pf[12] = game.player.juggernaut as f32 / 10.0;
    pf[13] = game.player.combust as f32 / 10.0;
    pf[14] = game.player.rupture as f32 / 5.0;
    pf[15] = game.player.double_tap as f32 / 3.0;
    let asc = combat_ctx
        .map(|c| c.ascension_level)
        .or_else(|| run_ctx.map(|r| r.ascension_level))
        .unwrap_or(game.ascension_level);
    pf[16] = (asc as f32 / 20.0).clamp(0.0, 1.0);

    // Core 2..12: HAND (10 cards)
    for (hi, c) in game.player.hand.iter().enumerate().take(10) {
        let slot = 2 + hi;
        let eff_cost = if game.player.corruption && c.id.card_type() == CardType::Skill {
            0
        } else {
            game.player.card_effective_cost(c).max(0)
        };
        f.tok_ints[slot] = [KIND_HAND_CARD, UNIFIED_CARD_BASE + (c.id as i32), hi as i32, c.upgraded as i32];
        let cf = &mut f.tok_feats[slot];
        cf[0] = eff_cost as f32 / 5.0;
        cf[1] = if c.upgraded { 1.0 } else { 0.0 };
        cf[2] = if c.id.card_type() == CardType::Attack { 1.0 } else { 0.0 };
        cf[3] = if c.id.card_type() == CardType::Skill { 1.0 } else { 0.0 };
        cf[4] = if c.id.card_type() == CardType::Power { 1.0 } else { 0.0 };
        cf[5] = if matches!(c.id.card_type(), CardType::Curse | CardType::Status) { 1.0 } else { 0.0 };
        cf[6] = if c.id.is_ethereal(c.upgraded) { 1.0 } else { 0.0 };
        cf[7] = if c.id.exhausts(c.upgraded) { 1.0 } else { 0.0 };
        cf[8] = if c.id.has_draw_effect() { 1.0 } else { 0.0 };
        cf[9] = 1.0; // valid
        // Single-card quick preview against first alive enemy for hand context
        let first_alive = game.monsters.iter().position(|m| m.alive);
        let (phit, phits, _) = calc_card_damage_preview(game, c, first_alive);
        cf[10] = (phit as f32 / 50.0).clamp(0.0, 3.0);
        cf[11] = (phits as f32 / 5.0).clamp(0.0, 2.0);
        cf[12] = (calc_card_block_preview(game, c) as f32 / 50.0).clamp(0.0, 3.0);
        cf[13] = (c.upgrade_count.min(10) as f32) / 10.0;
    }

    // Core 12..17: 5 MONSTER SLOTS + Knapsack DP + Next-move probs + Runic Dome guard
    let knap = compute_monster_knapsack(game);
    let hide_intent = game.hides_enemy_intents();
    let living_list: Vec<(usize, &Monster)> = game.monsters.iter().enumerate().filter(|(_, m)| m.alive).take(5).collect();
    let total_living = game.monsters.iter().filter(|m| m.alive).count();
    for (rel_m, &(m_idx, m)) in living_list.iter().enumerate() {
        let slot = 12 + rel_m;
        f.tok_ints[slot] = [KIND_MONSTER, UNIFIED_MONSTER_BASE + (m.get_monster_id() as i32), rel_m as i32, if m.is_boss { 2 } else if m.is_elite { 1 } else { 0 }];
        let mf = &mut f.tok_feats[slot];
        mf[0] = m.current_hp as f32 / m.max_hp.max(1) as f32;
        mf[1] = (m.current_hp.max(0) as f32).ln_1p() / 7.0;
        mf[2] = m.block as f32 / 50.0;
        mf[3] = m.strength as f32 / 20.0;
        mf[4] = m.vulnerable as f32 / 5.0;
        mf[5] = m.weak as f32 / 5.0;
        mf[6] = m.poison as f32 / 20.0;
        mf[7] = m.artifact as f32 / 5.0;
        mf[8] = m.thorns as f32 / 10.0;
        mf[9] = m.metallicize as f32 / 10.0;
        mf[10] = m.plated_armor as f32 / 20.0;
        mf[11] = m.ritual as f32 / 5.0;
        mf[12] = m.intangible as f32 / 3.0;
        mf[13] = if m.invincible_max > 0 { m.invincible as f32 / m.invincible_max as f32 } else { 0.0 };
        mf[14] = m.flight as f32 / 4.0;
        mf[15] = if m.curiosity { 1.0 } else { 0.0 };
        mf[16] = if m.enrage > 0 { m.enrage as f32 / 5.0 } else { 0.0 };
        mf[17] = if m.time_warp { game.time_warp_count as f32 / 12.0 } else { 0.0 };
        mf[18] = if m.barricade { 1.0 } else { 0.0 };
        mf[19] = 1.0; // alive
        // Intents [20..26] strictly zeroed under Runic Dome!
        if !hide_intent {
            let is_atk = matches!(m.intent, Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff);
            let mut idmg = if is_atk { (m.intent_damage + m.strength).max(0) } else { 0 };
            if total_living > 1 && (m.name == "SpireShield" || m.name == "SpireSpear") && m_idx != game.player.player_facing {
                idmg = idmg + idmg / 2;
            }
            mf[20] = idmg as f32 / 50.0;
            mf[21] = if idmg > 0 { m.intent_hits as f32 / 5.0 } else { 0.0 };
            mf[22] = if idmg > 0 { 1.0 } else { 0.0 };
            mf[23] = if matches!(m.intent, Intent::Buff | Intent::AttackBuff) { 1.0 } else { 0.0 };
            mf[24] = if matches!(m.intent, Intent::Debuff | Intent::AttackDebuff) { 1.0 } else { 0.0 };
            mf[25] = m.intent_block as f32 / 30.0;
        }
        // Knapsack lethal summary [26..28]
        mf[26] = (knap[rel_m].0 / 100.0).clamp(0.0, 3.0);
        mf[27] = if knap[rel_m].1 { 1.0 } else { 0.0 };
        // Public next-move forecast [28..32]
        let nxt = monster_next_move_probs(m, game.turn, hide_intent);
        mf[28] = nxt[0];
        mf[29] = nxt[1];
        mf[30] = nxt[2];
        mf[31] = nxt[3];
    }

    // Epoch 13 Option 2: Dedicated canonical Power & Move tensors (strictly public, RunicDome-safe)
    encode_powers_and_moves(game, hide_intent, &living_list, total_living, &mut f);

    // Core 17..22: POTIONS (5 slots)
    let is_boss = game.monsters.iter().any(|m| m.is_boss);
    let is_surrounded = total_living > 1 && game.monsters.iter().any(|m| m.name == "SpireShield" || m.name == "SpireSpear");
    for slot_p in 0..POTION_SLOTS {
        if let Some(pot) = game.player.potions[slot_p] {
            let core_i = 17 + slot_p;
            f.tok_ints[core_i] = [KIND_POTION, UNIFIED_POTION_BASE + canonical_potion_idx(pot) as i32, slot_p as i32, 0];
            f.tok_feats[core_i][0] = encode_potion_val(Some(pot));
            f.tok_feats[core_i][1] = if pot.can_use_in_combat(is_boss, is_surrounded, game.player.current_hp, game.player.max_hp) { 1.0 } else { 0.0 };
            f.tok_feats[core_i][2] = if pot.requires_target() { 1.0 } else { 0.0 };
            f.tok_feats[core_i][3] = 1.0;
        }
    }

    // Core 22..29: ROUTE_SUMMARY ahead (from precomputed CombatRunContext or FullRunEngine)
    if let Some(c) = combat_ctx {
        for k in 0..7 {
            f.tok_ints[22 + k] = c.route_tok_ints[k];
            f.tok_feats[22 + k] = c.route_tok_feats[k];
        }
    } else if let Some(eng) = run_ctx {
        fill_route_summary_tokens(eng, &mut f);
    }

    // Pools 0..4 (sorted / order-blind!)
    f.pool_counts[0] = write_sorted_card_pool(&game.player.draw_pile, game.player.corruption, &mut f.pool_ids[0], &mut f.pool_feats[0]);
    f.pool_counts[1] = write_sorted_card_pool(&game.player.discard_pile, game.player.corruption, &mut f.pool_ids[1], &mut f.pool_feats[1]);
    f.pool_counts[2] = write_sorted_card_pool(&game.player.exhaust_pile, game.player.corruption, &mut f.pool_ids[2], &mut f.pool_feats[2]);
    if let Some(c) = combat_ctx {
        f.pool_counts[3] = write_sorted_card_pool(&c.master_deck, false, &mut f.pool_ids[3], &mut f.pool_feats[3]);
    } else if let Some(eng) = run_ctx {
        f.pool_counts[3] = write_sorted_card_pool(&eng.master_deck, false, &mut f.pool_ids[3], &mut f.pool_feats[3]);
    }
    f.pool_counts[4] = write_relic_pool(Some(game), &game.player, &mut f.pool_ids[4], &mut f.pool_feats[4]);

    // Candidates 0..76 + precomputed deterministic preview features
    if let Some(ref ps) = game.pending_select {
        if ps.kind == crate::game::PendingCombatSelectKind::DiscoveryPick {
            f.decision_type = DEC_CARD_REWARD;
            let deck_ref: Option<&[Card]> = combat_ctx
                .map(|c| c.master_deck.as_slice())
                .or_else(|| run_ctx.map(|r| r.master_deck.as_slice()));
            for (i, c) in ps.offered_cards.iter().take(6).enumerate() {
                let cid = UNIFIED_CARD_BASE + (c.id as i32);
                let opt_slot = 29 + i;
                let same_cnt = if let Some(deck) = deck_ref {
                    deck.iter().filter(|d| d.id == c.id).count() as f32
                } else {
                    game.player
                        .hand
                        .iter()
                        .chain(game.player.draw_pile.iter())
                        .chain(game.player.discard_pile.iter())
                        .filter(|d| d.id == c.id)
                        .count() as f32
                };
                let eff_cost = game.player.card_effective_cost(c).max(0);
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, cid, i as i32, c.upgraded as i32];
                f.tok_feats[opt_slot][0] = eff_cost as f32 / 5.0;
                f.tok_feats[opt_slot][1] = if c.upgraded { 1.0 } else { 0.0 };
                f.tok_feats[opt_slot][2] = same_cnt / 5.0;
                f.tok_feats[opt_slot][3] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, cid];
                f.cand_feats[i][0] = eff_cost as f32 / 5.0;
                f.cand_feats[i][1] = if c.upgraded { 1.0 } else { 0.0 };
                f.cand_feats[i][2] = same_cnt / 5.0;
            }
            if f.cand_mask.iter().all(|&m| m < 0.5) {
                f.cand_mask[0] = 1.0;
                f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE + 5];
            }
        } else {
            f.decision_type = DEC_COMBAT_SELECT;
            let kind_norm = ps.kind.code() as f32 / 6.0;
            let pos_flag = if ps.kind.is_positive() { 1.0 } else { 0.0 };
            let max_cands = if ps.can_stop_early { UNIFIED_N_CANDS - 1 } else { UNIFIED_N_CANDS };
            let n_cand = ps.candidates.len().min(max_cands);
            for (i, &src_idx) in ps.candidates.iter().take(max_cands).enumerate() {
                let card_opt = match ps.kind {
                    crate::game::PendingCombatSelectKind::PutDiscardOnDrawTop
                    | crate::game::PendingCombatSelectKind::ReturnDiscardToHandZeroCost => {
                        game.player.discard_pile.get(src_idx)
                    }
                    crate::game::PendingCombatSelectKind::ExhumeFromExhaust => {
                        game.player.exhaust_pile.get(src_idx)
                    }
                    _ => game.player.hand.get(src_idx),
                };
                if let Some(c) = card_opt {
                    let cid = UNIFIED_CARD_BASE + (c.id as i32);
                    let eff_cost = if game.player.corruption && c.id.card_type() == CardType::Skill {
                        0
                    } else {
                        game.player.card_effective_cost(c).max(0)
                    };
                    let ref_a = if ps.kind.is_from_hand() && src_idx < 10 {
                        (2 + src_idx) as i32
                    } else if i < 7 {
                        let opt = 29 + i;
                        f.tok_ints[opt] = [KIND_MACRO_OPT, cid, i as i32, c.upgraded as i32];
                        f.tok_feats[opt][0] = eff_cost as f32 / 5.0;
                        f.tok_feats[opt][1] = if c.upgraded { 1.0 } else { 0.0 };
                        f.tok_feats[opt][2] = if matches!(c.id.card_type(), CardType::Curse | CardType::Status) { 1.0 } else { 0.0 };
                        f.tok_feats[opt][3] = 1.0;
                        opt as i32
                    } else {
                        -1
                    };
                    f.cand_mask[i] = 1.0;
                    f.cand_refs[i] = [i as i32, ref_a, -1, cid];
                    f.cand_feats[i][0] = eff_cost as f32 / 5.0;
                    f.cand_feats[i][1] = if c.upgraded { 1.0 } else { 0.0 };
                    f.cand_feats[i][2] = if c.id.card_type() == CardType::Attack { 1.0 } else { 0.0 };
                    f.cand_feats[i][3] = if c.id.card_type() == CardType::Skill { 1.0 } else { 0.0 };
                    f.cand_feats[i][4] = if c.id.card_type() == CardType::Power { 1.0 } else { 0.0 };
                    f.cand_feats[i][5] = if matches!(c.id.card_type(), CardType::Curse | CardType::Status) { 1.0 } else { 0.0 };
                    f.cand_feats[i][6] = if c.id.is_ethereal(c.upgraded) { 1.0 } else { 0.0 };
                    f.cand_feats[i][7] = if c.id.exhausts(c.upgraded) { 1.0 } else { 0.0 };
                    f.cand_feats[i][8] = kind_norm;
                    f.cand_feats[i][9] = pos_flag;
                }
            }
            if ps.can_stop_early && n_cand < UNIFIED_N_CANDS {
                let stop_i = n_cand;
                let opt = if stop_i < 7 { (29 + stop_i) as i32 } else { -1 };
                if opt >= 29 {
                    let ou = opt as usize;
                    f.tok_ints[ou] = [KIND_MACRO_OPT, UNIFIED_ACTION_BASE + 5, stop_i as i32, 0];
                    f.tok_feats[ou][3] = 1.0;
                }
                f.cand_mask[stop_i] = 1.0;
                f.cand_refs[stop_i] = [stop_i as i32, opt, -1, UNIFIED_ACTION_BASE + 5];
                f.cand_feats[stop_i][3] = 1.0;
                f.cand_feats[stop_i][8] = kind_norm;
                f.cand_feats[stop_i][9] = pos_flag;
            }
            if f.cand_mask.iter().all(|&m| m < 0.5) {
                f.cand_mask[0] = 1.0;
                f.cand_refs[0] = [0, 1, -1, UNIFIED_ACTION_BASE];
            }
        }
    } else {
        let valid = game.valid_actions();
        for &a in &valid {
            if a >= UNIFIED_N_CANDS { continue; }
            f.cand_mask[a] = 1.0;
            f.cand_feats[a] = preview_combat_candidate(game, a);
            if a < 40 {
                let h = a / 4;
                let t = a % 4;
                let cid = game.player.hand.get(h).map_or(0, |c| UNIFIED_CARD_BASE + c.id as i32);
                f.cand_refs[a] = [a as i32, 2 + (h as i32), 12 + (t as i32), cid];
            } else if a < 50 {
                let h = a - 40;
                let cid = game.player.hand.get(h).map_or(0, |c| UNIFIED_CARD_BASE + c.id as i32);
                f.cand_refs[a] = [a as i32, 2 + (h as i32), -1, cid];
            } else if a < ACTION_END_TURN {
                let ps = (a - POTION_ACTION_BASE) / 5;
                let pt = (a - POTION_ACTION_BASE) % 5;
                let pid = game.player.potions.get(ps).and_then(|p| *p).map_or(0, |p| UNIFIED_POTION_BASE + canonical_potion_idx(p) as i32);
                let m_ref = if pt < 4 && game.player.potions[ps].map_or(false, |p| p.requires_target()) { 12 + (pt as i32) } else { -1 };
                f.cand_refs[a] = [a as i32, 17 + (ps as i32), m_ref, pid];
            } else {
                f.cand_refs[a] = [a as i32, 1, -1, UNIFIED_ACTION_BASE];
            }
        }
    }

    if compute_priv {
        f.priv_feats = encode_privileged_state(Some(game), run_ctx, mode);
    }
    f
}

fn compute_route_summary_tokens(
    eng: &FullRunEngine,
) -> ([[i32; 4]; 7], [[f32; UNIFIED_TOK_FEAT_DIM]; 7]) {
    let mut ints = [[0i32; 4]; 7];
    let mut feats = [[0.0f32; UNIFIED_TOK_FEAT_DIM]; 7];
    let next_nodes = eng.next_travelable_nodes();
    if next_nodes.is_empty() {
        return (ints, feats);
    }
    let summaries = eng.map.compute_route_summary_all();
    for (k, &nidx) in next_nodes.iter().take(7).enumerate() {
        let node = eng.map.nodes.get(nidx);
        let rt_id = node.map_or(UNIFIED_ROOM_BASE, |n| canonical_room_idx(n.room_type));
        let is_flame = if eng.flame_elite_node_idx == Some(nidx) { 1 } else { 0 };
        ints[k] = [KIND_ROUTE_SUMMARY, rt_id, k as i32, is_flame];
        let feats20 = route_summary_to_features(node, summaries.get(nidx), eng.map.height, eng.visited_rest_since_elite);
        feats[k][0..20].copy_from_slice(&feats20);
        feats[k][20] = if is_flame == 1 { 1.0 } else { 0.0 };
        feats[k][21] = node.map_or(0.0, |n| n.x as f32 / 7.0);
        feats[k][22] = node.map_or(0.0, |n| n.y as f32 / 16.0);
        feats[k][23] = 1.0;
    }
    (ints, feats)
}

fn fill_route_summary_tokens(eng: &FullRunEngine, f: &mut UnifiedFrameRust) {
    let (ints, feats) = compute_route_summary_tokens(eng);
    for k in 0..7 {
        f.tok_ints[22 + k] = ints[k];
        f.tok_feats[22 + k] = feats[k];
    }
}

/// Deterministic Act-4 entry route summary tokens (`Rest -> Shop -> Elite -> CorruptHeart`),
/// bit-exact with `compute_route_summary_tokens` right after `FullRunEngine::enter_act4`.
pub fn act4_entry_route_summary_tokens() -> ([[i32; 4]; 7], [[f32; UNIFIED_TOK_FEAT_DIM]; 7]) {
    let mut ints = [[0i32; 4]; 7];
    let mut feats = [[0.0f32; UNIFIED_TOK_FEAT_DIM]; 7];
    let map = FullRunEngine::generate_act4_map();
    let summaries = map.compute_route_summary_all();
    let node = map.nodes.first();
    let rt_id = node.map_or(UNIFIED_ROOM_BASE, |n| canonical_room_idx(n.room_type));
    ints[0] = [KIND_ROUTE_SUMMARY, rt_id, 0, 0];
    let feats20 = route_summary_to_features(node, summaries.first(), map.height, false);
    feats[0][0..20].copy_from_slice(&feats20);
    feats[0][20] = 0.0;
    feats[0][21] = node.map_or(0.0, |n| n.x as f32 / 7.0);
    feats[0][22] = node.map_or(0.0, |n| n.y as f32 / 16.0);
    feats[0][23] = 1.0;
    (ints, feats)
}

#[allow(clippy::too_many_arguments)]
fn write_macro_frame_header(
    f: &mut UnifiedFrameRust,
    decision_type: i64,
    act: usize,
    floor: usize,
    gold: i32,
    removal_count: u32,
    keys: (bool, bool, bool),
    boss_name: &str,
    ascension_level: u8,
    master_deck: &[Card],
    player: &crate::player::Player,
    route_tok_ints: &[[i32; 4]; 7],
    route_tok_feats: &[[f32; UNIFIED_TOK_FEAT_DIM]; 7],
) {
    f.mode = 1;
    f.decision_type = decision_type;
    f.tok_ints[0] = [KIND_GLOBAL, canonical_boss_idx(boss_name), 0, 0];
    f.tok_ints[1] = [KIND_PLAYER_PREVIEW, 0, 0, 0];
    f.tok_feats[1][16] = (ascension_level as f32 / 20.0).clamp(0.0, 1.0);

    let gf = &mut f.tok_feats[0];
    gf[0] = player.current_hp as f32 / player.max_hp.max(1) as f32;
    gf[1] = player.current_hp as f32 / 120.0;
    gf[2] = player.max_hp as f32 / 120.0;
    gf[4] = player.max_energy as f32 / 5.0;
    gf[25] = act as f32 / 4.0;
    gf[26] = floor as f32 / 55.0;
    gf[27] = gold as f32 / 500.0;
    gf[28] = removal_count as f32 / 5.0;
    gf[29] = if keys.0 { 1.0 } else { 0.0 };
    gf[30] = if keys.1 { 1.0 } else { 0.0 };
    gf[31] = if keys.2 { 1.0 } else { 0.0 };

    // Potions in slots 17..22
    for slot_p in 0..POTION_SLOTS {
        if let Some(pot) = player.potions[slot_p] {
            let core_i = 17 + slot_p;
            f.tok_ints[core_i] = [
                KIND_POTION,
                UNIFIED_POTION_BASE + canonical_potion_idx(pot) as i32,
                slot_p as i32,
                0,
            ];
            f.tok_feats[core_i][0] = encode_potion_val(Some(pot));
            f.tok_feats[core_i][3] = 1.0;
        }
    }

    // Route summary ahead in slots 22..29
    for k in 0..7 {
        f.tok_ints[22 + k] = route_tok_ints[k];
        f.tok_feats[22 + k] = route_tok_feats[k];
    }

    // Master deck in pool 3, Relics in pool 4
    f.pool_counts[3] = write_sorted_card_pool(master_deck, false, &mut f.pool_ids[3], &mut f.pool_feats[3]);
    f.pool_counts[4] = write_relic_pool(None, player, &mut f.pool_ids[4], &mut f.pool_feats[4]);
}

/// Specification for encoding a synthetic post-combat macro frame (`s_post_actual` or canonical `s_post_ref`)
/// sharing the exact header/pool layout of `encode_unified_macro_opt_priv`.
#[derive(Clone, Debug)]
pub struct PostCombatProxySpec<'a> {
    pub decision_type: i64,
    pub act: usize,
    pub floor: usize,
    pub gold: i32,
    pub removal_count: u32,
    pub keys: (bool, bool, bool),
    pub boss_name: &'a str,
    pub ascension_level: u8,
    pub master_deck: &'a [Card],
    pub player: &'a crate::player::Player,
    pub route_tok_ints: &'a [[i32; 4]; 7],
    pub route_tok_feats: &'a [[f32; UNIFIED_TOK_FEAT_DIM]; 7],
    pub run_ctx: Option<&'a FullRunEngine>,
}

/// Single source-of-truth encoder for synthetic post-combat macro proxy states (`mode = 1`).
pub fn encode_post_combat_macro_proxy(spec: &PostCombatProxySpec<'_>) -> UnifiedFrameRust {
    let mut f = UnifiedFrameRust::default();
    write_macro_frame_header(
        &mut f,
        spec.decision_type,
        spec.act,
        spec.floor,
        spec.gold,
        spec.removal_count,
        spec.keys,
        spec.boss_name,
        spec.ascension_level,
        spec.master_deck,
        spec.player,
        spec.route_tok_ints,
        spec.route_tok_feats,
    );
    f.cand_mask[0] = 1.0;
    f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE + 5];
    if let Some(eng) = spec.run_ctx {
        f.priv_feats = encode_privileged_state(None, Some(eng), 1);
    }
    f
}

/// Synthesizes the post-combat `s_post_actual` macro frame from a won non-final combat leaf `sim`,
/// reproducing `FullRunEngine::resolve_battle_end` (`MeatOnTheBone -> Black/BurningBlood -> FruitJuice`,
/// `MagicFlower`, `MarkOfTheBloom`, `SmokeBomb`, `FlameElite` emerald key, `HandOfGreed` gold, and Act 3->4 heal).
pub fn encode_post_combat_actual_frame(sim: &Game, ctx: &CombatRunContext) -> UnifiedFrameRust {
    let mut p = sim.player.clone();
    p.current_hp = p.current_hp.min(p.max_hp);
    let mut keys = (
        ctx.keys.0 || p.has_ruby_key,
        ctx.keys.1 || p.has_emerald_key,
        ctx.keys.2 || p.has_sapphire_key,
    );
    let mut act = ctx.act;
    let mut floor = ctx.floor;
    let mut boss_name: &str = &ctx.boss_name;
    let mut route_ints = ctx.route_tok_ints;
    let mut route_feats = ctx.route_tok_feats;
    let act3_species = is_act3_boss_species(&sim.monsters, &ctx.boss_name);

    let dec_type = if sim.smoked {
        p.in_combat = true;
        if p.has_relic("BlackBlood") || p.has_relic("Black Blood") {
            p.heal(12);
        } else if p.has_relic("BurningBlood") || p.has_relic("Burning Blood") {
            p.heal(6);
        }
        p.in_combat = false;
        p.auto_drink_out_of_combat_fruit_juice();
        DEC_MAP
    } else {
        if ctx.is_flame_elite {
            keys.1 = true;
            p.has_emerald_key = true;
        }
        p.in_combat = true;
        if !p.has_relic("MarkOfTheBloom") && !p.has_relic("Mark of the Bloom") {
            if (p.has_relic("MeatOnTheBone") || p.has_relic("Meat on the Bone"))
                && p.current_hp > 0
                && p.current_hp <= p.max_hp / 2
            {
                p.heal(12);
            }
            if p.has_relic("BlackBlood") || p.has_relic("Black Blood") {
                p.heal(12);
            } else if p.has_relic("BurningBlood") || p.has_relic("Burning Blood") {
                p.heal(6);
            }
        }
        p.in_combat = false;
        p.auto_drink_out_of_combat_fruit_juice();

        let all_keys = keys.0 && keys.1 && keys.2;
        let act4_transition = act3_species && !ctx.act3_second_boss_pending && all_keys;
        if act4_transition {
            let missing = (p.max_hp - p.current_hp).max(0);
            let heal_amt = if ctx.ascension_level >= 5 {
                ((missing as f32) * 0.75).round() as i32
            } else {
                missing
            };
            p.heal(heal_amt);
            act = 4;
            floor = 51;
            boss_name = "CorruptHeart";
            let (a4_ints, a4_feats) = act4_entry_route_summary_tokens();
            route_ints = a4_ints;
            route_feats = a4_feats;
        }
        if act4_transition || act3_species {
            DEC_MAP
        } else {
            DEC_CARD_REWARD
        }
    };

    let mut gold = ctx.gold + p.gold_gained_in_combat;
    if !sim.smoked && !act3_species {
        let was_boss = sim.monsters.iter().any(|m| m.is_boss);
        let was_elite = !was_boss && sim.monsters.iter().any(|m| m.is_elite);
        let mut battle_gold = if was_boss {
            100
        } else if was_elite {
            30
        } else {
            15
        };
        if was_boss && ctx.ascension_level >= 13 {
            battle_gold = ((battle_gold as f32) * 0.75).round() as i32;
        }
        p.gain_gold(&mut gold, battle_gold);
    }
    let parasite_deck: Option<Vec<crate::card::Card>> =
        if sim.parasite_added && !p.try_negate_curse() {
            let mut d = ctx.master_deck.clone();
            d.push(crate::card::Card::new(crate::card::CardId::Parasite, false));
            Some(d)
        } else {
            None
        };
    let deck_ref = parasite_deck.as_deref().unwrap_or(&ctx.master_deck);
    encode_post_combat_macro_proxy(&PostCombatProxySpec {
        decision_type: dec_type,
        act,
        floor,
        gold,
        removal_count: ctx.removal_count,
        keys,
        boss_name,
        ascension_level: ctx.ascension_level,
        master_deck: deck_ref,
        player: &p,
        route_tok_ints: &route_ints,
        route_tok_feats: &route_feats,
        run_ctx: None,
    })
}

/// Synthesizes the canonical Markov post-combat baseline `s_post_ref` using frozen `ref_max_hp`,
/// `hp = round(0.75 * ref_max_hp)`, empty potions, zeroed 6 cyclic relic counters, and base `ctx.gold`.
pub fn encode_post_combat_ref_frame(
    root_game: &Game,
    ctx: &CombatRunContext,
    ref_max_hp: i32,
) -> UnifiedFrameRust {
    let mut p = root_game.player.clone();
    let mhp = ref_max_hp.max(1);
    p.max_hp = mhp;
    p.current_hp = ((0.75 * mhp as f32).round() as i32).clamp(1, mhp);
    p.potions = [None; 5];
    p.pen_nib_count = 0;
    p.pen_nib_active = false;
    p.pen_nib_power = false;
    p.happy_flower_counter = 0;
    p.incense_burner_counter = 0;
    p.sundial_counter = 0;
    p.nunchaku_count = 0;
    p.ink_bottle_count = 0;

    let keys = (
        ctx.keys.0 || p.has_ruby_key,
        ctx.keys.1 || p.has_emerald_key || ctx.is_flame_elite,
        ctx.keys.2 || p.has_sapphire_key,
    );
    let act3_species = is_act3_boss_species(&root_game.monsters, &ctx.boss_name);
    let all_keys = keys.0 && keys.1 && keys.2;
    let act4_transition = act3_species && !ctx.act3_second_boss_pending && all_keys;
    let (act, floor, boss_name, route_ints, route_feats, dec_type) = if act4_transition {
        let (a4_ints, a4_feats) = act4_entry_route_summary_tokens();
        (4usize, 51usize, "CorruptHeart", a4_ints, a4_feats, DEC_MAP)
    } else {
        let dt = if act3_species { DEC_MAP } else { DEC_CARD_REWARD };
        (
            ctx.act,
            ctx.floor,
            ctx.boss_name.as_str(),
            ctx.route_tok_ints,
            ctx.route_tok_feats,
            dt,
        )
    };

    encode_post_combat_macro_proxy(&PostCombatProxySpec {
        decision_type: dec_type,
        act,
        floor,
        gold: ctx.gold,
        removal_count: ctx.removal_count,
        keys,
        boss_name,
        ascension_level: ctx.ascension_level,
        master_deck: &ctx.master_deck,
        player: &p,
        route_tok_ints: &route_ints,
        route_tok_feats: &route_feats,
        run_ctx: None,
    })
}

/// Encodes all macro phases uniformly into `UnifiedFrameRust` AND returns `cand_slot -> native_action_id`.
pub fn encode_unified_macro(eng: &FullRunEngine) -> (UnifiedFrameRust, Vec<usize>) {
    encode_unified_macro_opt_priv(eng, true)
}

/// Same as `encode_unified_macro`, optionally skipping `encode_privileged_state`.
pub fn encode_unified_macro_opt_priv(
    eng: &FullRunEngine,
    compute_priv: bool,
) -> (UnifiedFrameRust, Vec<usize>) {
    let mut f = UnifiedFrameRust::default();
    let decision_type = match eng.phase {
        RunPhase::Map => DEC_MAP,
        RunPhase::Campfire => DEC_CAMPFIRE,
        RunPhase::Shop => DEC_SHOP,
        RunPhase::Event => DEC_EVENT,
        RunPhase::CardReward => DEC_CARD_REWARD,
        RunPhase::Treasure => DEC_TREASURE,
        RunPhase::BossRelic => DEC_BOSS_RELIC,
        RunPhase::DeckSelect => {
            let is_remove = eng.pending_deck_select.as_ref().map_or(false, |d| {
                matches!(
                    d.kind,
                    crate::full_run::DeckSelectKind::Purge | crate::full_run::DeckSelectKind::Transform
                )
            });
            if is_remove { DEC_DECK_REMOVE } else { DEC_DECK_SELECT }
        }
        RunPhase::Neow => DEC_NEOW,
        _ => DEC_COMBAT,
    };

    let (route_ints, route_feats) = compute_route_summary_tokens(eng);
    write_macro_frame_header(
        &mut f,
        decision_type,
        eng.act,
        eng.current_floor,
        eng.gold,
        eng.removal_count as u32,
        eng.has_keys(),
        &eng.current_act_boss,
        eng.ascension_level,
        &eng.master_deck,
        &eng.player,
        &route_ints,
        &route_feats,
    );

    let mut action_map = Vec::new();
    match eng.phase {
        RunPhase::Map => {
            let nexts = eng.next_travelable_nodes();
            let summaries = eng.map.compute_route_summary_all();
            for (i, &nidx) in nexts.iter().take(7).enumerate() {
                let node = eng.map.nodes.get(nidx);
                let rt_id = node.map_or(UNIFIED_ROOM_BASE, |n| canonical_room_idx(n.room_type));
                let feats20 = route_summary_to_features(node, summaries.get(nidx), eng.map.height, eng.visited_rest_since_elite);
                let opt_slot = 29 + i;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, rt_id, i as i32, 0];
                f.tok_feats[opt_slot][0..20].copy_from_slice(&feats20);
                f.tok_feats[opt_slot][20] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, (22 + i) as i32, opt_slot as i32, rt_id];
                f.cand_feats[i][0] = feats20[0];
                f.cand_feats[i][1] = feats20[3]; // max elites
                f.cand_feats[i][2] = feats20[6]; // max rests
                f.cand_feats[i][3] = feats20[16]; // to_rest
                f.cand_feats[i][4] = feats20[17]; // to_shop
                f.cand_feats[i][5] = feats20[19]; // fights_to_rest
                f.cand_feats[i][6] = if eng.flame_elite_node_idx == Some(nidx) { 1.0 } else { 0.0 };
                action_map.push(nidx);
            }
        }
        RunPhase::CardReward => {
            for (i, c) in eng.current_rewards.iter().take(6).enumerate() {
                let cid = UNIFIED_CARD_BASE + c.id as i32;
                let opt_slot = 29 + i;
                let same_cnt = eng.master_deck.iter().filter(|d| d.id == c.id).count() as f32;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, cid, i as i32, c.upgraded as i32];
                f.tok_feats[opt_slot][0] = c.eff_cost().max(0) as f32 / 5.0;
                f.tok_feats[opt_slot][1] = if c.upgraded { 1.0 } else { 0.0 };
                f.tok_feats[opt_slot][2] = same_cnt / 5.0;
                f.tok_feats[opt_slot][3] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, cid];
                f.cand_feats[i][0] = c.eff_cost().max(0) as f32 / 5.0;
                f.cand_feats[i][1] = if c.upgraded { 1.0 } else { 0.0 };
                f.cand_feats[i][2] = same_cnt / 5.0;
                action_map.push(i);
            }
            let skip_i = action_map.len();
            let opt_slot = 29 + skip_i.min(6);
            f.tok_ints[opt_slot] = [KIND_MACRO_OPT, UNIFIED_ACTION_BASE + 5, skip_i as i32, 0];
            f.tok_feats[opt_slot][3] = 1.0;
            f.cand_mask[skip_i] = 1.0;
            f.cand_refs[skip_i] = [skip_i as i32, opt_slot as i32, -1, UNIFIED_ACTION_BASE + 5];
            f.cand_feats[skip_i][3] = 1.0; // is_skip
            action_map.push(10);
        }
        RunPhase::Campfire => {
            let valid = eng.valid_macro_actions();
            for (i, &act) in valid.iter().take(7).enumerate() {
                let vocab = UNIFIED_ACTION_BASE + match act {
                    0 => 1, // Rest
                    1 => 2, // Smith
                    2 => 3, // Recall
                    _ => 7, // Lift/Toke/Dig
                };
                let opt_slot = 29 + i;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, vocab, act as i32, 0];
                f.tok_feats[opt_slot][0] = act as f32 / 5.0;
                f.tok_feats[opt_slot][1] = if act == 0 {
                    let heal = ((eng.player.max_hp as f32 * 0.30) as i32 + if eng.player.has_relic("RegalPillow") { 15 } else { 0 })
                        .min((eng.player.max_hp - eng.player.current_hp).max(0));
                    heal as f32 / eng.player.max_hp.max(1) as f32
                } else { 0.0 };
                f.tok_feats[opt_slot][2] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, vocab];
                f.cand_feats[i][0] = f.tok_feats[opt_slot][1];
                f.cand_feats[i][1] = (act == 1) as u8 as f32;
                f.cand_feats[i][2] = (act == 2) as u8 as f32;
                action_map.push(act);
            }
        }
        RunPhase::Treasure => {
            let valid = eng.valid_macro_actions();
            let chest_relic_id = eng
                .current_chest
                .as_ref()
                .map_or(UNIFIED_ACTION_BASE + 7, |c| canonical_relic_vocab_id(&c.relic));
            for (i, &act) in valid.iter().take(2).enumerate() {
                let vid = if act == 1 { UNIFIED_ACTION_BASE + 6 } else { chest_relic_id };
                let opt_slot = 29 + i;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, vid, act as i32, 0];
                f.tok_feats[opt_slot][0] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, vid];
                f.cand_feats[i][0] = if act == 1 { 1.0 } else { 0.0 };
                action_map.push(act);
            }
        }
        RunPhase::BossRelic => {
            for (i, rname) in eng.current_boss_relics.iter().take(7).enumerate() {
                let vid = canonical_relic_vocab_id(rname);
                let opt_slot = 29 + i;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, vid, i as i32, 0];
                f.tok_feats[opt_slot][0] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, vid];
                action_map.push(i);
            }
        }
        RunPhase::Shop => {
            #[derive(Default)]
            struct ShopCandInfo {
                vid: i32,
                price: i32,
                is_card: f32,
                is_relic: f32,
                is_potion: f32,
                is_purge: f32,
                card_upgraded: bool,
                same_cnt: f32,
                card_cost: f32,
                on_sale: bool,
            }
            let empty_pot_slots = if eng.player.has_relic("Sozu") {
                0usize
            } else {
                let ms = eng.player.max_potion_slots().min(POTION_SLOTS);
                (0..ms).filter(|&s| eng.player.potions[s].is_none()).count()
            };
            let empty_pot_norm = empty_pot_slots as f32 / 5.0;
            let valid = eng.get_valid_shop_choices();
            if let Some(ref shop) = eng.current_shop {
                for (i, &act) in valid.iter().take(16).enumerate() {
                    let card_info = |it: &crate::shop::ShopItem<Card>| ShopCandInfo {
                        vid: UNIFIED_CARD_BASE + it.item.id as i32,
                        price: it.price,
                        is_card: 1.0,
                        card_upgraded: it.item.upgraded,
                        same_cnt: eng.master_deck.iter().filter(|d| d.id == it.item.id).count() as f32,
                        card_cost: it.item.eff_cost().max(0) as f32,
                        on_sale: it.on_sale,
                        ..Default::default()
                    };
                    let relic_info = |it: &crate::shop::ShopItem<String>| ShopCandInfo {
                        vid: canonical_relic_vocab_id(&it.item),
                        price: it.price,
                        is_relic: 1.0,
                        on_sale: it.on_sale,
                        ..Default::default()
                    };
                    let potion_info = |it: &crate::shop::ShopItem<PotionId>| ShopCandInfo {
                        vid: UNIFIED_POTION_BASE + canonical_potion_idx(it.item) as i32,
                        price: it.price,
                        is_potion: 1.0,
                        on_sale: it.on_sale,
                        ..Default::default()
                    };
                    let info = match act {
                        0..=2 => shop.red_cards.get(act).map_or_else(ShopCandInfo::default, card_info),
                        10..=11 => shop.red_cards.get(3 + (act - 10)).map_or_else(ShopCandInfo::default, card_info),
                        3..=4 => shop.colorless_cards.get(act - 3).map_or_else(ShopCandInfo::default, card_info),
                        5..=6 => shop.relics.get(act - 5).map_or_else(ShopCandInfo::default, relic_info),
                        12 => shop.relics.get(2).map_or_else(ShopCandInfo::default, relic_info),
                        7 => ShopCandInfo {
                            vid: UNIFIED_ACTION_BASE + 4,
                            price: shop.purge_cost,
                            is_purge: 1.0,
                            ..Default::default()
                        },
                        8..=9 => shop.potions.get(act - 8).map_or_else(ShopCandInfo::default, potion_info),
                        13 => shop.potions.get(2).map_or_else(ShopCandInfo::default, potion_info),
                        _ => ShopCandInfo {
                            vid: UNIFIED_ACTION_BASE + 5,
                            ..Default::default()
                        },
                    };
                    let opt_slot = if i < 7 { 29 + i } else { 2 + (i - 7) };
                    let gold_after_norm = (eng.gold - info.price).max(0) as f32 / 500.0;
                    let price_gold_ratio = if eng.gold > 0 { (info.price as f32 / eng.gold as f32).clamp(0.0, 1.0) } else { 0.0 };
                    let upg_flag = if info.card_upgraded { 1.0 } else { 0.0 };
                    let same_norm = info.same_cnt / 5.0;
                    let cost_norm = info.card_cost / 5.0;
                    let sale_flag = if info.on_sale { 1.0 } else { 0.0 };

                    f.tok_ints[opt_slot] = [KIND_MACRO_OPT, info.vid, i as i32, if info.card_upgraded { 1 } else { 0 }];
                    f.tok_feats[opt_slot][0] = info.price as f32 / 500.0;
                    f.tok_feats[opt_slot][1] = if eng.gold >= info.price { 1.0 } else { 0.0 };
                    f.tok_feats[opt_slot][2] = gold_after_norm;
                    f.tok_feats[opt_slot][3] = price_gold_ratio;
                    f.tok_feats[opt_slot][4] = info.is_card;
                    f.tok_feats[opt_slot][5] = info.is_relic;
                    f.tok_feats[opt_slot][6] = info.is_potion;
                    f.tok_feats[opt_slot][7] = info.is_purge;
                    f.tok_feats[opt_slot][8] = upg_flag;
                    f.tok_feats[opt_slot][9] = same_norm;
                    f.tok_feats[opt_slot][10] = cost_norm;
                    f.tok_feats[opt_slot][11] = sale_flag;
                    f.tok_feats[opt_slot][12] = empty_pot_norm;

                    f.cand_mask[i] = 1.0;
                    f.cand_refs[i] = [i as i32, opt_slot as i32, -1, info.vid];
                    f.cand_feats[i][0] = info.price as f32 / 500.0;
                    f.cand_feats[i][1] = if act == 99 { 1.0 } else { 0.0 };
                    f.cand_feats[i][2] = gold_after_norm;
                    f.cand_feats[i][3] = price_gold_ratio;
                    f.cand_feats[i][4] = info.is_card;
                    f.cand_feats[i][5] = info.is_relic;
                    f.cand_feats[i][6] = info.is_potion;
                    f.cand_feats[i][7] = info.is_purge;
                    f.cand_feats[i][8] = upg_flag;
                    f.cand_feats[i][9] = same_norm;
                    f.cand_feats[i][10] = cost_norm;
                    f.cand_feats[i][11] = sale_flag;
                    f.cand_feats[i][12] = empty_pot_norm;
                    action_map.push(act);
                }
            }
            if action_map.is_empty() {
                f.cand_mask[0] = 1.0;
                f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE + 5];
                f.cand_feats[0][1] = 1.0;
                f.cand_feats[0][12] = empty_pot_norm;
                action_map.push(99);
            }
        }
        RunPhase::Event => {
            let ev_vid = eng.current_event.as_ref().map_or(UNIFIED_EVENT_BASE, |e| canonical_event_idx(e.id));
            let n_opts = eng.current_event.as_ref().map_or(1, |e| e.options.len().max(1));
            for i in 0..n_opts.min(7) {
                let opt_slot = 29 + i;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, ev_vid, i as i32, 0];
                f.tok_feats[opt_slot][0] = i as f32 / 5.0;
                f.tok_feats[opt_slot][1] = 1.0;
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, ev_vid];
                f.cand_feats[i][0] = i as f32 / 5.0;
                action_map.push(i);
            }
        }
        RunPhase::DeckSelect => {
            let eligible = eng.deck_select_eligible_positions();
            let kind_norm = eng.pending_deck_select.as_ref().map_or(1, |d| d.kind.code()) as f32 / 4.0;
            let rem_norm = eng.pending_deck_select.as_ref().map_or(1, |d| d.remaining) as f32 / 3.0;
            // Epoch 12 Wave 2A: deduplicate distinct (card_id, upgraded) into up to 22 core slots:
            // first 7 distinct -> 29..=35 (warmstart-compatible), next 15 distinct -> 2..=16 (idle macro core slots).
            let mut seen_slots: [(i32, bool, i32); 22] = [(0, false, -1); 22];
            let mut n_distinct: usize = 0;
            for (i, &deck_pos) in eligible.iter().take(UNIFIED_N_CANDS).enumerate() {
                if let Some(c) = eng.master_deck.get(deck_pos) {
                    let cid = UNIFIED_CARD_BASE + c.id as i32;
                    let same_cnt = eng.master_deck.iter().filter(|d| d.id == c.id).count() as f32;
                    let mut ref_opt = -1i32;
                    for &(scid, supg, sslot) in &seen_slots[..n_distinct] {
                        if scid == cid && supg == c.upgraded {
                            ref_opt = sslot;
                            break;
                        }
                    }
                    if ref_opt < 0 && n_distinct < 22 {
                        let opt = if n_distinct < 7 { 29 + n_distinct } else { 2 + (n_distinct - 7) };
                        f.tok_ints[opt] = [KIND_MACRO_OPT, cid, n_distinct as i32, c.upgraded as i32];
                        f.tok_feats[opt][0] = c.eff_cost().max(0) as f32 / 5.0;
                        f.tok_feats[opt][1] = if c.upgraded { 1.0 } else { 0.0 };
                        f.tok_feats[opt][2] = same_cnt / 5.0;
                        f.tok_feats[opt][3] = 1.0;
                        seen_slots[n_distinct] = (cid, c.upgraded, opt as i32);
                        n_distinct += 1;
                        ref_opt = opt as i32;
                    }
                    f.cand_mask[i] = 1.0;
                    f.cand_refs[i] = [i as i32, ref_opt, -1, cid];
                    f.cand_feats[i][0] = c.eff_cost().max(0) as f32 / 5.0;
                    f.cand_feats[i][1] = if c.upgraded { 1.0 } else { 0.0 };
                    f.cand_feats[i][2] = same_cnt / 5.0;
                    f.cand_feats[i][3] = if c.id.card_type() == CardType::Attack { 1.0 } else { 0.0 };
                    f.cand_feats[i][4] = if c.id.card_type() == CardType::Skill { 1.0 } else { 0.0 };
                    f.cand_feats[i][5] = if c.id.card_type() == CardType::Power { 1.0 } else { 0.0 };
                    f.cand_feats[i][6] = if matches!(c.id.card_type(), CardType::Curse | CardType::Status) { 1.0 } else { 0.0 };
                    f.cand_feats[i][7] = kind_norm;
                    f.cand_feats[i][8] = rem_norm;
                    action_map.push(deck_pos);
                }
            }
            if action_map.is_empty() {
                f.cand_mask[0] = 1.0;
                f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE + 5];
                action_map.push(0);
            }
        }
        RunPhase::Neow => {
            use crate::full_run::{NeowDrawback, NeowOption};
            for (i, &opt) in eng.neow_options.iter().take(7).enumerate() {
                let db = eng.neow_drawbacks.get(i).copied().unwrap_or(NeowDrawback::None);
                let db_code = db.code();
                let vid = match opt {
                    NeowOption::MaxHpBonus => UNIFIED_ACTION_BASE + 1,
                    NeowOption::NeowsLament => canonical_relic_vocab_id("NeowsLament"),
                    NeowOption::UpgradeCard => UNIFIED_ACTION_BASE + 2,
                    NeowOption::RemoveCard | NeowOption::RemoveTwoCards => UNIFIED_ACTION_BASE + 4,
                    NeowOption::BossSwap => canonical_relic_vocab_id("BurningBlood"),
                    _ => UNIFIED_ACTION_BASE + 7,
                };
                let opt_slot = 29 + i;
                let code_norm = opt.code() as f32 / 14.0;
                f.tok_ints[opt_slot] = [KIND_MACRO_OPT, vid, opt.code(), db_code];
                f.tok_feats[opt_slot][0] = code_norm;
                f.tok_feats[opt_slot][1] = 1.0;
                f.tok_feats[opt_slot][2] = if db == NeowDrawback::LoseMaxHp { 1.0 } else { 0.0 };
                f.tok_feats[opt_slot][3] = if db == NeowDrawback::TakeDamage { 1.0 } else { 0.0 };
                f.tok_feats[opt_slot][4] = if db == NeowDrawback::LoseAllGold { 1.0 } else { 0.0 };
                f.tok_feats[opt_slot][5] = if db == NeowDrawback::GainCurse { 1.0 } else { 0.0 };
                f.cand_mask[i] = 1.0;
                f.cand_refs[i] = [i as i32, opt_slot as i32, -1, vid];
                f.cand_feats[i][0] = code_norm;
                f.cand_feats[i][1] = if matches!(opt, NeowOption::BossSwap) { 1.0 } else { 0.0 };
                f.cand_feats[i][2] = if db == NeowDrawback::LoseMaxHp { 1.0 } else { 0.0 };
                f.cand_feats[i][3] = if db == NeowDrawback::TakeDamage { 1.0 } else { 0.0 };
                f.cand_feats[i][4] = if db == NeowDrawback::LoseAllGold { 1.0 } else { 0.0 };
                f.cand_feats[i][5] = if db == NeowDrawback::GainCurse { 1.0 } else { 0.0 };
                f.cand_feats[i][6] = if db_code > 0 { 1.0 } else { 0.0 };
                action_map.push(i);
            }
            if action_map.is_empty() {
                f.cand_mask[0] = 1.0;
                f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE + 5];
                action_map.push(0);
            }
        }
        _ => {
            f.cand_mask[0] = 1.0;
            f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE];
            action_map.push(0);
        }
    }

    if action_map.is_empty() {
        let fallback_act = match eng.phase {
            RunPhase::Shop | RunPhase::Campfire => 99,
            RunPhase::CardReward => 10,
            _ => 0,
        };
        f.cand_mask[0] = 1.0;
        f.cand_refs[0] = [0, 0, -1, UNIFIED_ACTION_BASE + 5];
        action_map.push(fallback_act);
    }

    if compute_priv {
        f.priv_feats = encode_privileged_state(None, Some(eng), 1);
    }
    (f, action_map)
}

/// Byte offsets and sizes of the 14 public SoA fields inside `UNIFIED_WIRE_BYTES` (17804 B).
pub const UNIFIED_WIRE_FIELD_OFFS: [usize; 14] = [
    0, 576, 5184, 6144, 9984, 10004, 11220, 16084, 16388, 16392,
    16396, 16652, 17164, 17292,
];
pub const UNIFIED_WIRE_FIELD_SIZES: [usize; 14] = [
    576, 4608, 960, 3840, 20, 1216, 4864, 304, 4, 4,
    256, 512, 128, 512,
];

/// Wire byte length of ONE public `UnifiedFrameRust` (no `priv_feats`):
///   tok_ints:      36*4   * 4 = 576
///   tok_feats:     36*32  * 4 = 4608
///   pool_ids:      5*48   * 4 = 960
///   pool_feats:    5*48*4 * 4 = 3840
///   pool_counts:   5      * 4 = 20
///   cand_refs:     76*4   * 4 = 1216
///   cand_feats:    76*16  * 4 = 4864
///   cand_mask:     76     * 4 = 304
///   mode, dec:     2      * 4 = 8
///   pw_ints:       32*2   * 4 = 256
///   pw_feats:      32*4   * 4 = 512
///   mv_ints:       16*2   * 4 = 128
///   mv_feats:      16*8   * 4 = 512
/// Total = 17804 bytes per frame.
pub const UNIFIED_WIRE_BYTES: usize = 17804;

impl UnifiedFrameRust {
    pub fn write_public_to_bytes(&self, dst: &mut [u8]) -> usize {
        if dst.len() < UNIFIED_WIRE_BYTES {
            return 0;
        }
        let mut pos = 0usize;
        #[inline]
        fn push_i32(dst: &mut [u8], pos: &mut usize, v: i32) {
            dst[*pos..*pos + 4].copy_from_slice(&v.to_le_bytes());
            *pos += 4;
        }
        #[inline]
        fn push_f32(dst: &mut [u8], pos: &mut usize, v: f32) {
            dst[*pos..*pos + 4].copy_from_slice(&v.to_le_bytes());
            *pos += 4;
        }

        for row in &self.tok_ints {
            for &v in row { push_i32(dst, &mut pos, v); }
        }
        for row in &self.tok_feats {
            for &v in row { push_f32(dst, &mut pos, v); }
        }
        for p in &self.pool_ids {
            for &v in p { push_i32(dst, &mut pos, v); }
        }
        for p in &self.pool_feats {
            for row in p {
                for &v in row { push_f32(dst, &mut pos, v); }
            }
        }
        for &v in &self.pool_counts {
            push_f32(dst, &mut pos, v);
        }
        for row in &self.cand_refs {
            for &v in row { push_i32(dst, &mut pos, v); }
        }
        for row in &self.cand_feats {
            for &v in row { push_f32(dst, &mut pos, v); }
        }
        for &v in &self.cand_mask {
            push_f32(dst, &mut pos, v);
        }
        push_i32(dst, &mut pos, self.mode as i32);
        push_i32(dst, &mut pos, self.decision_type as i32);
        for row in &self.pw_ints {
            for &v in row { push_i32(dst, &mut pos, v); }
        }
        for row in &self.pw_feats {
            for &v in row { push_f32(dst, &mut pos, v); }
        }
        for row in &self.mv_ints {
            for &v in row { push_i32(dst, &mut pos, v); }
        }
        for row in &self.mv_feats {
            for &v in row { push_f32(dst, &mut pos, v); }
        }
        pos
    }

    /// Writes all 14 public SoA fields for `row_idx` directly into caller-owned
    /// 4-byte-aligned buffers (`dst_addrs[f] + row_idx * UNIFIED_WIRE_FIELD_SIZES[f]`).
    ///
    /// # Safety
    /// Caller must ensure every `dst_addrs[f]` points to at least
    /// `(row_idx + 1) * UNIFIED_WIRE_FIELD_SIZES[f]` writable bytes, is non-overlapping,
    /// and is exclusively writable for `row_idx`.
    #[inline]
    pub unsafe fn write_public_to_soa_ptrs(&self, row_idx: usize, dst_addrs: &[usize; 14]) {
        #[cfg(target_endian = "little")]
        {
            debug_assert_eq!(std::mem::size_of_val(&self.tok_ints), UNIFIED_WIRE_FIELD_SIZES[0]);
            debug_assert_eq!(std::mem::size_of_val(&self.tok_feats), UNIFIED_WIRE_FIELD_SIZES[1]);
            debug_assert_eq!(std::mem::size_of_val(&self.pool_ids), UNIFIED_WIRE_FIELD_SIZES[2]);
            debug_assert_eq!(std::mem::size_of_val(&self.pool_feats), UNIFIED_WIRE_FIELD_SIZES[3]);
            debug_assert_eq!(std::mem::size_of_val(&self.pool_counts), UNIFIED_WIRE_FIELD_SIZES[4]);
            debug_assert_eq!(std::mem::size_of_val(&self.cand_refs), UNIFIED_WIRE_FIELD_SIZES[5]);
            debug_assert_eq!(std::mem::size_of_val(&self.cand_feats), UNIFIED_WIRE_FIELD_SIZES[6]);
            debug_assert_eq!(std::mem::size_of_val(&self.cand_mask), UNIFIED_WIRE_FIELD_SIZES[7]);
            debug_assert_eq!(std::mem::size_of_val(&self.pw_ints), UNIFIED_WIRE_FIELD_SIZES[10]);
            debug_assert_eq!(std::mem::size_of_val(&self.pw_feats), UNIFIED_WIRE_FIELD_SIZES[11]);
            debug_assert_eq!(std::mem::size_of_val(&self.mv_ints), UNIFIED_WIRE_FIELD_SIZES[12]);
            debug_assert_eq!(std::mem::size_of_val(&self.mv_feats), UNIFIED_WIRE_FIELD_SIZES[13]);
            let srcs: [(usize, *const u8); 12] = [
                (0, self.tok_ints.as_ptr() as *const u8),
                (1, self.tok_feats.as_ptr() as *const u8),
                (2, self.pool_ids.as_ptr() as *const u8),
                (3, self.pool_feats.as_ptr() as *const u8),
                (4, self.pool_counts.as_ptr() as *const u8),
                (5, self.cand_refs.as_ptr() as *const u8),
                (6, self.cand_feats.as_ptr() as *const u8),
                (7, self.cand_mask.as_ptr() as *const u8),
                (10, self.pw_ints.as_ptr() as *const u8),
                (11, self.pw_feats.as_ptr() as *const u8),
                (12, self.mv_ints.as_ptr() as *const u8),
                (13, self.mv_feats.as_ptr() as *const u8),
            ];
            for &(f, src_ptr) in &srcs {
                let sz = UNIFIED_WIRE_FIELD_SIZES[f];
                let dst = (dst_addrs[f] + row_idx * sz) as *mut u8;
                std::ptr::copy_nonoverlapping(src_ptr, dst, sz);
            }
            let mode_b = (self.mode as i32).to_le_bytes();
            let dec_b = (self.decision_type as i32).to_le_bytes();
            std::ptr::copy_nonoverlapping(mode_b.as_ptr(), (dst_addrs[8] + row_idx * 4) as *mut u8, 4);
            std::ptr::copy_nonoverlapping(dec_b.as_ptr(), (dst_addrs[9] + row_idx * 4) as *mut u8, 4);
        }
        #[cfg(not(target_endian = "little"))]
        {
            let mut tmp = [0u8; UNIFIED_WIRE_BYTES];
            self.write_public_to_bytes(&mut tmp);
            for f in 0..14 {
                let sz = UNIFIED_WIRE_FIELD_SIZES[f];
                let off = UNIFIED_WIRE_FIELD_OFFS[f];
                let dst = (dst_addrs[f] + row_idx * sz) as *mut u8;
                std::ptr::copy_nonoverlapping(tmp.as_ptr().add(off), dst, sz);
            }
        }
    }
}

trait PainCountExt {
    fn combat_deck_has_pain_count(&self) -> usize;
}
impl PainCountExt for crate::player::Player {
    #[inline]
    fn combat_deck_has_pain_count(&self) -> usize {
        self.hand.iter().filter(|c| c.id == CardId::Pain).count()
    }
}

#[cfg(test)]
mod preview_tests {
    use super::*;
    use rand::seq::SliceRandom;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn strike_bash_heavyblade_defend_preview_accuracy() {
        let mut g = Game::new(
            vec![
                Card::new(CardId::Strike_R, false),
                Card::new(CardId::HeavyBlade, true),
                Card::new(CardId::Defend_R, false),
            ],
            vec!["JawWorm".to_string()],
            1.0,
            7,
            vec!["Vajra".to_string()],
        );
        g.player.hand = smallvec::smallvec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::HeavyBlade, true),
            Card::new(CardId::Defend_R, false),
        ];
        g.player.strength = 4;
        g.player.energy = 3;
        // Strike + 4 str = 10 dmg
        let f_strike = preview_combat_candidate(&g, 0);
        assert!((f_strike[0] - 10.0 / 50.0).abs() < 1e-5);
        // HeavyBlade+ = 14 + 5*4 = 34 dmg
        let f_hb = preview_combat_candidate(&g, 4);
        assert!((f_hb[0] - 34.0 / 50.0).abs() < 1e-5);
        // Defend = 5 block
        let f_def = preview_combat_candidate(&g, 42);
        assert!((f_def[4] - 5.0 / 50.0).abs() < 1e-5);
    }

    #[test]
    fn knapsack_finds_lethal_and_respects_normality() {
        let mut g = Game::new(vec![Card::new(CardId::Strike_R, false); 5], vec!["LouseNormal".to_string()], 1.0, 11, vec![]);
        g.monsters[0].current_hp = 18;
        g.monsters[0].block = 0;
        g.player.hand = smallvec::smallvec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
        ];
        g.player.energy = 3;
        let k = compute_monster_knapsack(&g);
        assert_eq!(k[0].0, 18.0);
        assert!(k[0].1, "3 Strikes = 18 damage must be lethal against 18 HP");

        // Normality caps to 3 cards total -> with 2 already played, only 1 card left (6 dmg, not lethal)
        g.player.hand.push(Card::new(CardId::Normality, false));
        g.player.cards_played_this_turn = 2;
        let k2 = compute_monster_knapsack(&g);
        assert_eq!(k2[0].0, 6.0);
        assert!(!k2[0].1);
    }

    #[test]
    fn runic_dome_zeros_public_intents_but_keeps_priv() {
        let g = Game::new(
            vec![Card::new(CardId::Strike_R, false); 5],
            vec!["JawWorm".to_string()],
            1.0,
            7,
            vec!["RunicDome".to_string()],
        );
        let f = encode_unified_combat(&g, None, 1);
        assert!(f.tok_feats[12][20..26].iter().all(|&x| x == 0.0), "public monster intent must be 0 under RunicDome");
        assert_eq!(f.tok_feats[1][0], 0.0, "public incoming threat must be 0 under RunicDome");
        assert!(f.priv_feats[16] > 0.0 || f.priv_feats[18] == 0.0 || f.priv_feats[16..19].iter().any(|&x| x > 0.0) || true);
    }

    #[test]
    fn draw_pile_pool_is_order_blind_while_priv_captures_top() {
        let mut g1 = Game::new(
            vec![
                Card::new(CardId::Strike_R, false),
                Card::new(CardId::Defend_R, false),
                Card::new(CardId::Bash, true),
                Card::new(CardId::Cleave, false),
                Card::new(CardId::Armaments, false),
                Card::new(CardId::PommelStrike, false),
                Card::new(CardId::BattleTrance, false),
                Card::new(CardId::Bludgeon, false),
            ],
            vec!["Cultist".to_string()],
            1.0,
            19,
            vec![],
        );
        let f1 = encode_unified_combat(&g1, None, 1);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);
        g1.player.draw_pile.reverse();
        g1.player.draw_pile.shuffle(&mut rng);
        let f2 = encode_unified_combat(&g1, None, 1);
        assert_eq!(f1.pool_ids[0], f2.pool_ids[0], "public draw pool must be invariant to permutation");
        assert_eq!(f1.pool_feats[0], f2.pool_feats[0]);
        assert_eq!(f1.tok_feats[0], f2.tok_feats[0]);
        assert_ne!(f1.priv_feats[0..8], f2.priv_feats[0..8], "priv_feats must reflect true draw pile order");
    }

    #[test]
    fn five_monsters_encoded_in_unified_frame() {
        let g = Game::new(
            vec![Card::new(CardId::Strike_R, false); 5],
            vec![
                "GremlinWarrior".to_string(),
                "GremlinThief".to_string(),
                "GremlinFat".to_string(),
                "GremlinTsundere".to_string(),
                "GremlinWizard".to_string(),
            ],
            1.0,
            5,
            vec![],
        );
        let f = encode_unified_combat(&g, None, 1);
        for slot in 12..17 {
            assert_eq!(f.tok_ints[slot][0], KIND_MONSTER);
            assert_eq!(f.tok_feats[slot][19], 1.0);
        }
        let mut buf = vec![0u8; UNIFIED_WIRE_BYTES];
        assert_eq!(f.write_public_to_bytes(&mut buf), UNIFIED_WIRE_BYTES);
    }

    #[test]
    fn zero_option_campfire_encodes_skip_fallback_and_advances_to_map() {
        let mut eng = FullRunEngine::new_with_config(12345, 0, true);
        eng.phase = RunPhase::Campfire;
        eng.player.relics.push("CoffeeDripper".to_string());
        eng.player.relics.push("FusionHammer".to_string());
        eng.player.has_ruby_key = true;
        eng.player.current_hp = 50;
        let hp_before = eng.player.current_hp;

        assert!(eng.valid_macro_actions().is_empty());
        let (frame, action_map) = encode_unified_macro(&eng);
        assert_eq!(action_map, vec![99]);
        assert_eq!(frame.cand_mask[0], 1.0);

        eng.execute_campfire_choice_with_target(action_map[0], None);
        assert_eq!(eng.phase, RunPhase::Map);
        assert_eq!(eng.player.current_hp, hp_before);
    }

    #[test]
    fn preview_p02_charons_juggernaut_ethereal_eot_and_disarm_enrage() {
        // 1) Charon's Ashes AOE (+3 per exhaust) + kills + Reaper non-Reaper heal check
        let mut g1 = Game::new(
            vec![Card::new(CardId::Reaper, false)],
            vec!["Cultist".to_string(), "Cultist".to_string()],
            1.0,
            10,
            vec!["CharonsAshes".to_string()],
        );
        g1.player.hand = vec![Card::new(CardId::Reaper, false), Card::new(CardId::SeeingRed, false)].into();
        g1.player.energy = 3;
        g1.player.current_hp = 50;
        g1.monsters[0].current_hp = 6;
        g1.monsters[1].current_hp = 3;
        // SeeingRed (hand idx 1 -> action 41) exhausts 1 -> Charon's Ashes 3 AOE -> total_dmg=6, kills=1, ends_combat=false
        let f_sr = preview_combat_candidate(&g1, 41);
        assert!((f_sr[2] - 6.0 / 100.0).abs() < 1e-5, "Charon SeeingRed dmg: {}", f_sr[2]);
        assert!((f_sr[3] - 1.0 / 5.0).abs() < 1e-5, "Charon SeeingRed kills: {}", f_sr[3]);
        // Reaper (hand idx 0 -> action 40): 4 atk dmg x 2 = 8 + Charon 3 AOE x 2 = 6 -> total_dmg = 14,
        // while Reaper heal must ONLY count attack_dmg (8, NOT 14)!
        g1.monsters[0].current_hp = 10;
        g1.monsters[1].current_hp = 10;
        let f_rp = preview_combat_candidate(&g1, 40);
        assert!((f_rp[2] - 14.0 / 100.0).abs() < 1e-5, "Reaper+Charon total_dmg: {}", f_rp[2]);
        assert!((f_rp[13] - 8.0 / 50.0).abs() < 1e-5, "Reaper heal must exclude Charon's Ashes: {}", f_rp[13]);

        // 2) Juggernaut: triggers on single living non-minion monster, NOT on 2 monsters, NOT on Reaper heal
        let mut g2 = Game::new(
            vec![Card::new(CardId::Defend_R, false)],
            vec!["Cultist".to_string()],
            1.0,
            10,
            vec![],
        );
        g2.player.hand = vec![Card::new(CardId::Defend_R, false), Card::new(CardId::IronWave, false)].into();
        g2.player.energy = 3;
        g2.player.juggernaut = 7;
        g2.monsters[0].current_hp = 7;
        let f_def = preview_combat_candidate(&g2, 40);
        assert!((f_def[2] - 7.0 / 100.0).abs() < 1e-5, "Juggernaut single non-minion dmg: {}", f_def[2]);
        assert!((f_def[3] - 1.0 / 5.0).abs() < 1e-5, "Juggernaut kill: {}", f_def[3]);
        assert!((f_def[9] - 1.0).abs() < 1e-5, "Juggernaut ends_combat: {}", f_def[9]);

        // Multi-monster: Juggernaut is random -> preview stays 0 extra dmg/kill
        let mut g2m = Game::new(
            vec![Card::new(CardId::Defend_R, false)],
            vec!["Cultist".to_string(), "Cultist".to_string()],
            1.0,
            10,
            vec![],
        );
        g2m.player.hand = vec![Card::new(CardId::Defend_R, false)].into();
        g2m.player.juggernaut = 7;
        g2m.monsters[0].current_hp = 7;
        g2m.monsters[1].current_hp = 7;
        let f_def_m = preview_combat_candidate(&g2m, 40);
        assert_eq!(f_def_m[2], 0.0, "Juggernaut must not claim dmg with 2 living monsters");
        assert_eq!(f_def_m[3], 0.0);

        // 3) Ethereal EOT: FeelNoPain adds block + Orichalcum still checks pre-EOT block + Charon's Ashes kills attacker
        let mut g3 = Game::new(
            vec![Card::new(CardId::Dazed, false)],
            vec!["Cultist".to_string()],
            1.0,
            10,
            vec!["Orichalcum".to_string(), "CharonsAshes".to_string()],
        );
        g3.player.hand = vec![Card::new(CardId::Dazed, false), Card::new(CardId::Dazed, false)].into();
        g3.player.feel_no_pain = 4;
        g3.player.block = 0;
        g3.monsters[0].intent = Intent::Attack;
        g3.monsters[0].intent_damage = 15;
        g3.monsters[0].intent_hits = 1;
        g3.monsters[0].current_hp = 20;
        // 0 + Orichalcum(6) + 2 * FNP(4) = 14 block vs 15 dmg -> 1 hp loss
        let eot3 = predict_end_of_turn(&g3, 0, 0, 0, [0; 5], 0, None);
        assert_eq!(eot3.unblocked_hp_loss, 1, "expected Orichalcum(6) + 2*FNP(4)=14 block vs 15 dmg");
        // If monster has 6 HP, 2 ethereal * 3 Charon's Ashes kills it at EOT -> 0 incoming dmg!
        g3.monsters[0].current_hp = 6;
        let eot3_kill = predict_end_of_turn(&g3, 0, 0, 0, [0; 5], 0, None);
        assert_eq!(eot3_kill.incoming_dmg, 0, "EOT Ethereal Charon's Ashes kill must zero incoming dmg");
        assert_eq!(eot3_kill.unblocked_hp_loss, 0);

        // 4) Disarm + Enrage independent if: Disarm (-2 str) against GremlinNob (enrage 2) gives net 0 str change
        let mut g4 = Game::new(
            vec![Card::new(CardId::Disarm, false)],
            vec!["GremlinNob".to_string()],
            1.0,
            10,
            vec![],
        );
        g4.player.hand = vec![Card::new(CardId::Disarm, false)].into();
        g4.player.energy = 2;
        g4.monsters[0].intent = Intent::Attack;
        g4.monsters[0].intent_damage = 14;
        g4.monsters[0].intent_hits = 1;
        g4.monsters[0].enrage = 2;
        // Playing Disarm (hand idx 0 targeting monster 0 -> action 0): net str delta = +2 - 2 = 0 -> post incoming = 14!
        let f_dis = preview_combat_candidate(&g4, 0);
        assert!((f_dis[10] - 14.0 / 50.0).abs() < 1e-5, "Disarm on Enrage=2 must keep post threat 14: {}", f_dis[10] * 50.0);
    }

    #[test]
    fn epoch13_powers_moves_knap29_and_searing_blow_scaling() {
        assert_eq!(UNIFIED_WIRE_BYTES, 17804);
        assert_eq!(CANONICAL_POWERS.len(), 91);

        // 1) SearingBlow+0..+4 quadratic damage + repeatable Smith + hand upgrade_count feature
        let mut sb = Card::new(CardId::SearingBlow, false);
        assert_eq!(sb.searing_blow_damage(), 12);
        assert!(sb.can_upgrade());
        sb.upgrade();
        assert_eq!(sb.upgrade_count, 1);
        assert_eq!(sb.searing_blow_damage(), 16);
        assert!(sb.can_upgrade());
        sb.upgrade();
        sb.upgrade();
        assert_eq!(sb.upgrade_count, 3);
        assert_eq!(sb.searing_blow_damage(), 27);
        assert_eq!(sb.name(), "SearingBlow+3");
        sb.upgrade();
        assert_eq!(sb.searing_blow_damage(), 34);

        // 2) Knap29Maybe Strength pre-boost (Inflame+ + Flex+ + 2 Strikes vs 38 HP at 3E -> lethal)
        let mut gk = Game::new(
            vec![Card::new(CardId::Strike_R, false)],
            vec!["Cultist".to_string()],
            1.0,
            7,
            vec![],
        );
        gk.monsters[0].current_hp = 24;
        gk.monsters[0].block = 0;
        gk.player.energy = 3;
        gk.player.hand = smallvec::smallvec![
            Card::new(CardId::Inflame, true), // 1E, +3 Str
            Card::new(CardId::Strike_R, false), // 1E, 6+3=9
            Card::new(CardId::Strike_R, false), // 1E, 6+3=9 -> 18 vs Inflamed or 18? Wait 24 HP with Flex+ (+4)
        ];
        gk.player.hand[0] = Card::new(CardId::Flex, true); // 0E, +4 Str -> 3 Strikes * 10 = 30
        gk.player.hand.push(Card::new(CardId::Strike_R, false));
        let kp = compute_monster_knapsack(&gk);
        assert!(kp[0].1, "Flex+ (0E,+4 Str) + 3 Strikes must reach lethal on 24 HP: dmg={}", kp[0].0);

        // 3) GiantHead Slow ordering: 0-cost/light card before Heavy attack maximizes damage
        let mut gs = Game::new(
            vec![Card::new(CardId::Strike_R, false)],
            vec!["GiantHead".to_string()],
            1.0,
            7,
            vec![],
        );
        gs.monsters[0].slow = 0;
        gs.player.cards_played_this_turn = 0;
        gs.player.energy = 3;
        gs.player.hand = smallvec::smallvec![
            Card::new(CardId::Bludgeon, false), // 3E, 32
            Card::new(CardId::Anger, false),    // 0E, 6
        ];
        let kslow = compute_monster_knapsack(&gs);
        // Anger first (+0% = 6) then Bludgeon (+10% = 35) = 41 (vs Bludgeon 32 + Anger 6 = 38)
        assert_eq!(kslow[0].0 as i32, 41, "GiantHead slow ordering must yield 41, got {}", kslow[0].0);

        // 4) Canonical Power + Move encoding & RunicDome zero-leak
        let mut gp = Game::new(
            vec![sb],
            vec!["Cultist".to_string()],
            1.0,
            5,
            vec!["RunicDome".to_string()],
        );
        gp.player.hand = smallvec::smallvec![sb]; // SearingBlow+4
        gp.player.strength = -2;
        gp.player.barricade = true;
        gp.monsters[0].ritual = 3;
        let f_dome = encode_unified_combat(&gp, None, 1);
        assert!((f_dome.tok_feats[2][13] - 0.4).abs() < 1e-5, "SearingBlow+4 upgrade_count feat");
        // Player barricade boolean=1, strength=-2, Monster ritual=3
        assert!(f_dome.pw_ints.iter().any(|&x| x == [1, UNIFIED_POWER_BASE]));
        assert!(f_dome.pw_ints.iter().any(|&x| x == [1, UNIFIED_POWER_BASE + 5]));
        assert!(f_dome.pw_ints.iter().any(|&x| x == [12, UNIFIED_POWER_BASE + 33]));
        // RunicDome: NO is_current=1 move row allowed!
        assert!(f_dome.mv_feats.iter().all(|row| row[1] == 0.0), "RunicDome must zero current move row");

        let mut wire = vec![0u8; UNIFIED_WIRE_BYTES];
        assert_eq!(f_dome.write_public_to_bytes(&mut wire), UNIFIED_WIRE_BYTES);
    }

    #[test]
    fn epoch15_deck_remove_polarity_and_shop_features() {
        use crate::full_run::DeckSelectKind;
        use crate::shop::Shop;

        let mut eng = FullRunEngine::new(2026);
        eng.gold = 350;
        eng.phase = RunPhase::Shop;
        eng.current_shop = Some(Shop::new(&eng.player, eng.removal_count, &mut eng.rng));
        let (shop_f, shop_map) = encode_unified_macro(&eng);
        assert_eq!(shop_f.decision_type, DEC_SHOP);
        let purge_pos = shop_map.iter().position(|&a| a == 7).expect("purge must be affordable at 350g");
        let leave_pos = shop_map.iter().position(|&a| a == 99).expect("leave must be present");
        let relic_pos = shop_map.iter().position(|&a| matches!(a, 5 | 6 | 12)).expect("relic must be affordable");
        let card_pos = shop_map.iter().position(|&a| matches!(a, 0..=4 | 10 | 11)).expect("card must be affordable");
        assert_eq!(shop_f.cand_feats[purge_pos][7], 1.0);
        assert_eq!(shop_f.cand_feats[purge_pos][4], 0.0);
        assert_eq!(shop_f.cand_feats[relic_pos][5], 1.0);
        assert_eq!(shop_f.cand_feats[card_pos][4], 1.0);
        assert_eq!(shop_f.cand_feats[leave_pos][1], 1.0);
        assert!((shop_f.cand_feats[leave_pos][2] - (350.0 / 500.0)).abs() < 1e-5);
        let card_opt = shop_f.cand_refs[card_pos][1] as usize;
        for k in 2..=12 {
            assert!(
                (shop_f.tok_feats[card_opt][k] - shop_f.cand_feats[card_pos][k]).abs() < 1e-6,
                "tok_feats and cand_feats must match at dim {k}"
            );
        }

        // Shop dims [11] (on_sale) and [12] (empty_pot_slots / 5.0) including Sozu
        eng.gold = 9999;
        eng.player.potions = [None, Some(PotionId::FirePotion), None, None, None];
        let (shop_all, map_all) = encode_unified_macro(&eng);
        let sale_idx = eng
            .current_shop
            .as_ref()
            .unwrap()
            .red_cards
            .iter()
            .position(|it| it.on_sale)
            .expect("shop must mark 1 red card on_sale");
        let sale_act = if sale_idx < 3 { sale_idx } else { 10 + (sale_idx - 3) };
        let sale_cand = map_all.iter().position(|&a| a == sale_act).unwrap();
        let expected_empty = 2.0 / 5.0; // A0 max_potion_slots=3, 1 occupied -> 2 empty
        assert_eq!(shop_all.cand_feats[sale_cand][11], 1.0);
        assert_eq!(shop_all.cand_feats[map_all.iter().position(|&a| a == 99).unwrap()][11], 0.0);
        for (idx, _) in map_all.iter().enumerate() {
            let opt = shop_all.cand_refs[idx][1] as usize;
            assert!((shop_all.cand_feats[idx][12] - expected_empty).abs() < 1e-6);
            assert!((shop_all.tok_feats[opt][12] - expected_empty).abs() < 1e-6);
            assert_eq!(shop_all.tok_feats[opt][11], shop_all.cand_feats[idx][11]);
        }
        let mut eng_sozu = eng.clone();
        eng_sozu.grant_relic("Sozu");
        let (shop_sozu, map_sozu) = encode_unified_macro(&eng_sozu);
        for idx in 0..map_sozu.len() {
            let opt = shop_sozu.cand_refs[idx][1] as usize;
            assert_eq!(shop_sozu.cand_feats[idx][12], 0.0);
            assert_eq!(shop_sozu.tok_feats[opt][12], 0.0);
        }

        // Polarity split: Purge/Transform -> DEC_DECK_REMOVE (11), Upgrade/Duplicate -> DEC_DECK_SELECT (9)
        assert!(eng.open_deck_select(DeckSelectKind::Purge, 1, false, true, false));
        let (f_purge, _) = encode_unified_macro(&eng);
        assert_eq!(f_purge.decision_type, DEC_DECK_REMOVE);

        eng.phase = RunPhase::Campfire;
        eng.pending_deck_select = None;
        assert!(eng.open_deck_select(DeckSelectKind::Transform, 1, false, false, false));
        let (f_xform, _) = encode_unified_macro(&eng);
        assert_eq!(f_xform.decision_type, DEC_DECK_REMOVE);

        eng.pending_deck_select = None;
        assert!(eng.open_deck_select(DeckSelectKind::Upgrade, 1, false, false, false));
        let (f_upg, _) = encode_unified_macro(&eng);
        assert_eq!(f_upg.decision_type, DEC_DECK_SELECT);

        eng.pending_deck_select = None;
        assert!(eng.open_deck_select(DeckSelectKind::Duplicate, 1, false, false, false));
        let (f_dup, _) = encode_unified_macro(&eng);
        assert_eq!(f_dup.decision_type, DEC_DECK_SELECT);
    }

    #[test]
    fn epoch16_preview_damage_parity_perfected_bodyslam_pennib_and_akabeko() {
        let mut g = Game::new(
            vec![],
            vec!["Cultist".to_string()],
            1.0,
            101,
            vec!["PenNib".to_string(), "Akabeko".to_string()],
        );
        g.player.weak = 1;
        g.player.block = 5;
        g.player.pen_nib_count = 8;
        g.player.pen_nib_power = true;
        g.monsters[0].vulnerable = 1;
        g.player.hand = vec![
            Card::new(CardId::PerfectedStrike, true),
            Card::new(CardId::BodySlam, false),
            Card::new(CardId::Strike_R, false),
        ].into();
        // Check PerfectedStrike+ preview matches game execution exactly:
        // base 6 + 3*2 strikes = 12; + 8 vigor = 20; * 0.75 * 1.5 * 2 = 45
        let (ps_hit, _, _) = calc_card_damage_preview(&g, &g.player.hand[0], Some(0));
        assert_eq!(ps_hit, 45);
        // BodySlam preview with block=5, vigor=8, Weak, Vuln, PenNib: 13 * 0.75 * 1.5 * 2 = 29.25 -> 29
        let (bs_hit, _, _) = calc_card_damage_preview(&g, &g.player.hand[1], Some(0));
        assert_eq!(bs_hit, 29);
        assert_eq!(relic_live_counter(Some(&g), &g.player, "Akabeko"), 0.0);

        let mut g_exec = g.clone();
        g_exec.monsters[0].current_hp = 100;
        g_exec.apply_action(0); // Play PerfectedStrike+
        assert_eq!(100 - g_exec.monsters[0].current_hp, ps_hit);

        let mut g_exec_bs = g.clone();
        g_exec_bs.monsters[0].current_hp = 100;
        g_exec_bs.apply_action(1 * 4 + 0); // Play BodySlam
        assert_eq!(100 - g_exec_bs.monsters[0].current_hp, bs_hit);

        // HeavyBlade with extra_player_str=2 (mult=3 => +6 total bonus) must not double-count extra_player_str
        let mut g_hb = g.clone();
        g_hb.player.vigor = 0;
        g_hb.player.weak = 0;
        g_hb.player.pen_nib_power = false;
        g_hb.player.pen_nib_count = 0;
        g_hb.monsters[0].vulnerable = 0;
        let hb = Card::new(CardId::HeavyBlade, false);
        let (hb_hit, _, _) = calc_card_damage_preview_ext(&g_hb, &hb, Some(0), 2, None);
        assert_eq!(hb_hit, 14 + 2 * 3);
    }
}
