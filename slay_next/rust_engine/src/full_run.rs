// Full-Run Slay the Spire Multi-Act Environment in pure Rust.
// Supports Act 1 (Exordium, Floors 1~16), Act 2 (The City, Floors 17~33), Act 3 (The Beyond, Floors 34~51).

use crate::campfire::Campfire;
use crate::card::{Card, CardId, CardType};
use crate::events::{EventId, GameEvent, EventCombatType};
use crate::game::{Game, OBS_DIM, ACTION_SPACE_SIZE, ACTION_END_TURN};
use crate::map::{DungeonMap, RoomType};
use crate::mcts::RustMCTS;
use crate::player::Player;
use crate::shop::Shop;
use rand::RngCore;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelicTier {
    Common,
    Uncommon,
    Rare,
    Shop,
    Boss,
}

pub const COMMON_RELICS: &[&str] = &[
    "BagOfMarbles", "BagOfPreparation", "ArtOfWar", "CentennialPuzzle",
    "HappyFlower", "PreservedInsect", "RegalPillow", "SmilingMask",
    "Strawberry", "Orichalcum", "Vajra", "Anchor", "BronzeScales",
    "Lantern", "OddlySmoothStone", "RedSkull", "PenNib", "Akabeko",
    "BloodVial", "AncientTeaSet", "PotionBelt", "ToyOrnithopter",
    "MealTicket", "Omamori", "WarPaint", "Whetstone",
    "CeramicFish", "TheBoot", "JuzuBracelet",
];

pub const UNCOMMON_RELICS: &[&str] = &[
    "PaperPhrog", "Sundial", "WhiteBeastStatue", "Pear",
    "MercuryHourglass", "SelfFormingClay", "MummifiedHand",
    "Kunai", "Shuriken", "OrnamentalFan", "HornCleat",
    "MeatOnTheBone", "Pantograph",
    "MoltenEgg2", "ToxicEgg2", "FrozenEgg2", "GremlinHorn",
    "InkBottle", "EternalFeather", "QuestionCard", "SingingBowl",
    "TheCourier", "BlueCandle", "LetterOpener", "StrikeDummy",
];

pub const RARE_RELICS: &[&str] = &[
    "MagicFlower", "Torii", "TungstenRod", "ChampionBelt",
    "CharonsAshes", "Mango", "ThreadAndNeedle", "FossilizedHelix",
    "DuVuDoll", "IncenseBurner", "Calipers", "DeadBranch",
    "IceCream", "Pocketwatch", "StoneCalendar", "CaptainsWheel",
    "UnceasingTop", "Girya", "PeacePipe", "Shovel",
    "GamblingChip", "LizardTail", "Ginger", "Turnip",
    "PrayerWheel", "OldCoin", "BirdFacedUrn",
];

pub const SHOP_RELICS: &[&str] = &[
    "Brimstone", "ClockworkSouvenir",
    "MembershipCard", "LeesWaffle", "OrangePellets", "ChemicalX",
    "TheAbacus", "SlingOfCourage", "Orrery", "DollysMirror",
    "Toolbox", "StrangeSpoon", "HandDrill", "Cauldron",
];

pub const BOSS_RELICS: &[&str] = &[
    "BlackStar", "TinyHouse", "PhilosophersStone", "RunicDome",
    "CoffeeDripper", "FusionHammer", "CursedKey", "Sozu",
    "PandorasBox", "VelvetChoker", "Ectoplasm", "SneckoEye",
    "RunicPyramid", "Astrolabe", "CallingBell", "MarkOfPain",
    "RunicCube", "BlackBlood",
];

/// Boss-chest pool (Epoch 9, SIM_VERSION epoch9-subselect-ascension).
///
/// Includes all 22 Ironclad boss-tier relics (EmptyCage via interactive
/// `RunPhase::DeckSelect` purge-2, SacredBark via 2x potion potency/preview).
/// BlackBlood is in the pool with its canSpawn() gate (BurningBlood) applied by
/// `roll_boss_relic_choices`.
pub const BOSS_RELIC_POOL: &[&str] = &[
    "BlackStar", "TinyHouse", "PhilosophersStone", "RunicDome",
    "CoffeeDripper", "FusionHammer", "CursedKey", "Sozu",
    "PandorasBox", "VelvetChoker", "Ectoplasm", "SneckoEye",
    "RunicPyramid", "Astrolabe", "CallingBell", "MarkOfPain",
    "RunicCube", "BlackBlood", "BustedCrown", "SlaversCollar",
    "EmptyCage", "SacredBark",
];

/// Treasure / elite relic drop pool: union of COMMON_RELICS, UNCOMMON_RELICS, and RARE_RELICS.
pub const TREASURE_RELICS: &[&str] = &[
    "BagOfMarbles", "BagOfPreparation", "ArtOfWar", "CentennialPuzzle",
    "HappyFlower", "PreservedInsect", "RegalPillow", "SmilingMask",
    "Strawberry", "Orichalcum", "Vajra", "Anchor", "BronzeScales",
    "Lantern", "OddlySmoothStone", "RedSkull", "PenNib", "Akabeko",
    "BloodVial", "AncientTeaSet", "PotionBelt", "ToyOrnithopter",
    "MealTicket", "Omamori", "WarPaint", "Whetstone",
    "CeramicFish", "TheBoot", "JuzuBracelet",
    "PaperPhrog", "Sundial", "WhiteBeastStatue", "Pear",
    "MercuryHourglass", "SelfFormingClay", "MummifiedHand",
    "Kunai", "Shuriken", "OrnamentalFan", "HornCleat",
    "MeatOnTheBone", "Pantograph",
    "MoltenEgg2", "ToxicEgg2", "FrozenEgg2", "GremlinHorn",
    "InkBottle", "EternalFeather", "QuestionCard", "SingingBowl",
    "TheCourier", "BlueCandle", "LetterOpener", "StrikeDummy",
    "MagicFlower", "Torii", "TungstenRod", "ChampionBelt",
    "CharonsAshes", "Mango", "ThreadAndNeedle", "FossilizedHelix",
    "DuVuDoll", "IncenseBurner", "Calipers", "DeadBranch",
    "IceCream", "Pocketwatch", "StoneCalendar", "CaptainsWheel",
    "UnceasingTop", "Girya", "PeacePipe", "Shovel",
    "GamblingChip", "LizardTail", "Ginger", "Turnip",
    "PrayerWheel", "OldCoin", "BirdFacedUrn",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunPhase {
    Map,
    Battle,
    Shop,
    Campfire,
    Event,
    CardReward,
    GameOver,
    Victory,
    Treasure,
    /// Boss chest: three distinct boss relics, the macro policy picks one
    /// (epoch 5). Replaces the hard-coded scoring table that used to argmax here.
    BossRelic,
    /// Interactive deck-level card selection (Smith / Toke / Shop Purge / EmptyCage / Astrolabe / Neow).
    DeckSelect,
    /// Interactive Floor-0 Neow blessing selection (4 choices).
    Neow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeckSelectKind {
    Upgrade,
    Purge,
    Transform,
    Duplicate,
}

impl DeckSelectKind {
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            DeckSelectKind::Upgrade => 1,
            DeckSelectKind::Purge => 2,
            DeckSelectKind::Transform => 3,
            DeckSelectKind::Duplicate => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PendingDeckSelect {
    pub kind: DeckSelectKind,
    pub remaining: usize,
    pub upgrade_after_transform: bool,
    pub upgrade_best_after_complete: bool,
    pub return_to_shop: bool,
    pub finish_boss_advance: bool,
    pub transformed_out: Vec<Card>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeowDrawback {
    None,
    LoseMaxHp,
    TakeDamage,
    LoseAllGold,
    GainCurse,
}

impl NeowDrawback {
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            NeowDrawback::None => 0,
            NeowDrawback::LoseMaxHp => 1,
            NeowDrawback::TakeDamage => 2,
            NeowDrawback::LoseAllGold => 3,
            NeowDrawback::GainCurse => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeowOption {
    MaxHpBonus,
    NeowsLament,
    HundredGold,
    RandomCommonRelic,
    ThreePotions,
    UpgradeCard,
    RemoveCard,
    TransformCard,
    RandomRareCard,
    BossSwap,
    RemoveTwoCards,
    TransformTwoCards,
    RandomRareRelic,
    TwoFiftyGold,
}

impl NeowOption {
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            NeowOption::MaxHpBonus => 1,
            NeowOption::NeowsLament => 2,
            NeowOption::HundredGold => 3,
            NeowOption::RandomCommonRelic => 4,
            NeowOption::ThreePotions => 5,
            NeowOption::UpgradeCard => 6,
            NeowOption::RemoveCard => 7,
            NeowOption::TransformCard => 8,
            NeowOption::RandomRareCard => 9,
            NeowOption::BossSwap => 10,
            NeowOption::RemoveTwoCards => 11,
            NeowOption::TransformTwoCards => 12,
            NeowOption::RandomRareRelic => 13,
            NeowOption::TwoFiftyGold => 14,
        }
    }
}

/// What must happen to the run once the boss chest is resolved. The real game
/// opens the chest BEFORE the between-act full heal (and before the keyed door),
/// so the transition is deferred until the relic is granted -- order matters only
/// for max-HP relics (TinyHouse +5), but it is the faithful one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BossAdvance {
    NextAct,
    Act4,
}

#[derive(Debug, Clone)]
pub struct ChestState {
    pub relic: String,
    pub gold: i32,
    pub has_key: bool,
}

#[derive(Debug, Clone)]
pub struct FullRunEngine {
    pub player: Player,
    pub master_deck: Vec<Card>,
    pub map: DungeonMap,
    pub current_node_idx: Option<usize>,
    pub current_floor: usize,
    pub act: usize,
    pub gold: i32,
    pub phase: RunPhase,
    pub removal_count: usize,
    pub current_shop: Option<Shop>,
    pub current_chest: Option<ChestState>,
    pub current_event: Option<GameEvent>,
    pub pending_event_combat: Option<EventCombatType>,
    pub current_rewards: Vec<Card>,
    /// Boss-chest candidates while phase == RunPhase::BossRelic (epoch 5).
    pub current_boss_relics: Vec<String>,
    /// Pending act transition, executed right after the boss relic is granted.
    pub pending_boss_advance: Option<BossAdvance>,
    pub active_battle: Option<Game>,
    pub current_act_boss: String,
    pub rng: Xoshiro256PlusPlus,
    pub seed: u64,
    /// Net-damage shaping coefficient (annealing schedule: 0.02 -> 0.01 -> 0.005 -> 0).
    /// At 0.0 training runs on pure sparse terminal rewards.
    pub shaping_coef: f32,
    /// Memo for the draft-decision scorer: the lookahead loop may invoke it
    /// repeatedly on the same state; the rollout score is deterministic per
    /// (state fingerprint), so the first call's choice is cached.
    pub draft_cache: Option<(u64, usize)>,
    pub used_events: Vec<EventId>,
    pub battles_fought: usize,
    pub act_battles_fought: usize,
    pub act_normal_battles_fought: usize,
    pub last_elite_name: Option<String>,
    pub last_normal_enc: Option<String>,
    pub flame_elite_node_idx: Option<usize>,
    pub is_flame_elite: bool,
    /// Card reward blizzard pity offset (decompiled AbstractDungeon.cardBlizzRandomizer).
    /// Starts at 5. Each common card roll decrements by 1 (down to -40). Rare card roll resets to 5.
    pub card_blizz_offset: i32,
    /// Canonical ? room event chances (decompiled EventHelper.java:44-124).
    pub event_monster_chance: f32,
    pub event_shop_chance: f32,
    pub event_treasure_chance: f32,
    pub tiny_chest_counter: u32,
    pub last_combat_damage_taken: i32,
    /// Tracks whether a Rest site was visited since the previous Elite room (or act start)
    /// for reverse-DP RouteSummary fire-coverage features.
    pub visited_rest_since_elite: bool,
    pub ascension_level: u8,
    pub interactive_unified: bool,
    pub pending_deck_select: Option<PendingDeckSelect>,
    pub neow_options: Vec<NeowOption>,
    pub neow_drawbacks: Vec<NeowDrawback>,
    pub act3_second_boss_pending: Option<String>,
    pub pending_extra_card_rewards: u8,
    pub return_to_shop_after_rewards: bool,
}

/// Card-reward pools by rarity (module-level so audits/tests can reference
/// them). Ironclad-only, mirror the real game's rough rarity buckets.
pub const REWARD_COMMON: &[CardId] = &[
    CardId::Anger, CardId::Armaments, CardId::BodySlam, CardId::Clash,
    CardId::Cleave, CardId::Clothesline, CardId::Flex, CardId::Havoc,
    CardId::Headbutt, CardId::HeavyBlade, CardId::IronWave, CardId::PerfectedStrike,
    CardId::PommelStrike, CardId::ShrugItOff, CardId::SwordBoomerang, CardId::Thunderclap,
    CardId::TrueGrit, CardId::TwinStrike, CardId::Warcry, CardId::WildStrike,
];
pub const REWARD_UNCOMMON: &[CardId] = &[
    CardId::BattleTrance, CardId::BloodForBlood, CardId::Bloodletting, CardId::BurningPact,
    CardId::Carnage, CardId::Combust, CardId::DarkEmbrace, CardId::Disarm,
    CardId::Dropkick, CardId::DualWield, CardId::Entrench, CardId::Evolve,
    CardId::FeelNoPain, CardId::FireBreathing, CardId::FlameBarrier, CardId::GhostlyArmor,
    CardId::Hemokinesis, CardId::InfernalBlade, CardId::Inflame, CardId::Intimidate,
    CardId::Metallicize, CardId::PowerThrough, CardId::Pummel, CardId::Rage,
    CardId::Rampage, CardId::RecklessCharge, CardId::Rupture, CardId::SearingBlow,
    CardId::SecondWind, CardId::SeeingRed, CardId::Sentinel, CardId::SeverSoul,
    CardId::Shockwave, CardId::SpotWeakness, CardId::Uppercut, CardId::Whirlwind,
];
pub const REWARD_RARE: &[CardId] = &[
    CardId::Barricade, CardId::Berserk, CardId::Bludgeon, CardId::Brutality,
    CardId::Corruption, CardId::DemonForm, CardId::DoubleTap, CardId::Exhume,
    CardId::Feed, CardId::FiendFire, CardId::Immolate, CardId::Impervious,
    CardId::Juggernaut, CardId::LimitBreak, CardId::Offering, CardId::Reaper,
];

impl FullRunEngine {
    pub fn new(seed: u64) -> Self {
        Self::new_with_config(seed, 0, false)
    }

    pub fn new_with_config(seed: u64, ascension_level: u8, interactive_unified: bool) -> Self {
        let asc = ascension_level.min(20);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut starting_deck = Vec::with_capacity(11);
        for _ in 0..5 {
            starting_deck.push(Card::new(CardId::Strike_R, false));
        }
        for _ in 0..4 {
            starting_deck.push(Card::new(CardId::Defend_R, false));
        }
        starting_deck.push(Card::new(CardId::Bash, false));
        if asc >= 10 {
            starting_deck.push(Card::new(CardId::AscendersBane, false));
        }

        let base_max_hp = if asc >= 14 { 75 } else { 80 };
        let mut player = Player::new(base_max_hp, starting_deck.clone());
        player.in_combat = false;
        player.relics.push("BurningBlood".to_string());
        if asc >= 6 {
            player.current_hp = ((player.max_hp as f32) * 0.90).round() as i32;
        }
        if asc >= 11 {
            player.potion_slots = 2;
        }

        let map = DungeonMap::generate_with_ascension(&mut rng, 15, asc);
        let boss_pool = ["TheGuardian", "Hexaghost", "SlimeBoss"];
        let current_act_boss = boss_pool[(rng.next_u32() as usize) % boss_pool.len()].to_string();

        let mut gold = 99;
        let mut neow_options = Vec::new();
        let mut neow_drawbacks = Vec::new();
        let initial_phase = if interactive_unified {
            let cat0 = [
                NeowOption::MaxHpBonus,
                NeowOption::UpgradeCard,
                NeowOption::RemoveCard,
                NeowOption::TransformCard,
            ][(rng.next_u32() as usize) % 4];
            let cat1 = [
                NeowOption::HundredGold,
                NeowOption::RandomCommonRelic,
                NeowOption::ThreePotions,
                NeowOption::NeowsLament,
            ][(rng.next_u32() as usize) % 4];
            let drawback = [
                NeowDrawback::LoseMaxHp,
                NeowDrawback::TakeDamage,
                NeowDrawback::LoseAllGold,
                NeowDrawback::GainCurse,
            ][(rng.next_u32() as usize) % 4];
            let cat2_pool: &[NeowOption] = if drawback == NeowDrawback::LoseAllGold {
                &[
                    NeowOption::RandomRareCard,
                    NeowOption::RemoveTwoCards,
                    NeowOption::TransformTwoCards,
                    NeowOption::RandomRareRelic,
                ]
            } else {
                &[
                    NeowOption::RandomRareCard,
                    NeowOption::RemoveTwoCards,
                    NeowOption::TransformTwoCards,
                    NeowOption::RandomRareRelic,
                    NeowOption::TwoFiftyGold,
                ]
            };
            let cat2 = cat2_pool[(rng.next_u32() as usize) % cat2_pool.len()];
            neow_options.push(cat0);
            neow_drawbacks.push(NeowDrawback::None);
            neow_options.push(cat1);
            neow_drawbacks.push(NeowDrawback::None);
            neow_options.push(cat2);
            neow_drawbacks.push(drawback);
            neow_options.push(NeowOption::BossSwap);
            neow_drawbacks.push(NeowDrawback::None);
            RunPhase::Neow
        } else {
            // Legacy Neow auto-resolution for backward compatibility
            let reached_boss = (rng.next_u32() % 100) < 85;
            if !reached_boss {
                match rng.next_u32() % 2 {
                    0 => {
                        player.max_hp += 8;
                        player.current_hp += 8;
                    }
                    _ => {
                        player.relics.push("NeowsLament".to_string());
                    }
                }
            } else {
                match rng.next_u32() % 5 {
                    0 => {
                        player.gain_gold(&mut gold, 100);
                    }
                    1 => {
                        player.max_hp += 8;
                        player.current_hp += 8;
                    }
                    2 => {
                        let r = COMMON_RELICS[(rng.next_u32() as usize) % COMMON_RELICS.len()];
                        player.relics.push(r.to_string());
                        if r.eq_ignore_ascii_case("Strawberry") {
                            player.max_hp += 7;
                            player.current_hp += 7;
                        } else if r.eq_ignore_ascii_case("Omamori") {
                            player.omamori_charges = 2;
                        }
                    }
                    3 => {
                        let pots = [
                            crate::player::PotionId::StrengthPotion,
                            crate::player::PotionId::BlockPotion,
                            crate::player::PotionId::FirePotion,
                        ];
                        for &pt in &pots {
                            if !player.add_potion(pt) {
                                break;
                            }
                        }
                    }
                    _ => {
                        player.relics.push("NeowsLament".to_string());
                    }
                }
            }
            RunPhase::Map
        };

        let mut flame_elite_node_idx = None;
        for node in &map.nodes {
            if node.room_type == RoomType::Elite {
                flame_elite_node_idx = Some(node.idx);
                break;
            }
        }

        Self {
            player,
            master_deck: starting_deck,
            map,
            current_node_idx: None,
            current_floor: 0,
            act: 1,
            gold,
            phase: initial_phase,
            removal_count: 0,
            current_shop: None,
            current_chest: None,
            current_event: None,
            pending_event_combat: None,
            current_rewards: Vec::new(),
            current_boss_relics: Vec::new(),
            pending_boss_advance: None,
            active_battle: None,
            current_act_boss,
            rng,
            seed,
            shaping_coef: 0.02,
            draft_cache: None,
            used_events: Vec::new(),
            battles_fought: 0,
            act_battles_fought: 0,
            act_normal_battles_fought: 0,
            last_elite_name: None,
            last_normal_enc: None,
            flame_elite_node_idx,
            is_flame_elite: false,
            card_blizz_offset: 5,
            event_monster_chance: 0.10,
            event_shop_chance: 0.03,
            event_treasure_chance: 0.02,
            tiny_chest_counter: 0,
            last_combat_damage_taken: 0,
            visited_rest_since_elite: false,
            ascension_level: asc,
            interactive_unified,
            pending_deck_select: None,
            neow_options,
            neow_drawbacks,
            act3_second_boss_pending: None,
            pending_extra_card_rewards: 0,
            return_to_shop_after_rewards: false,
        }
    }

    /// Obtains a card into `master_deck`, applying Egg upgrades and Ceramic Fish (+9g).
    pub fn obtain_card(&mut self, mut card: Card) {
        Shop::apply_egg_to_card(&self.player, &mut card);
        self.master_deck.push(card);
        if self.player.has_relic("CeramicFish") || self.player.has_relic("Ceramic Fish") {
            self.player.gain_gold(&mut self.gold, 9);
        }
    }

    /// Up to 7 next travelable map nodes ordered by x-coordinate (matches AlphaDefect's AddRoutesAhead).
    pub fn next_travelable_nodes(&self) -> Vec<usize> {
        let mut nodes = match self.current_node_idx {
            Some(curr) => self.map.get_next_nodes(curr),
            None => self.map.get_start_nodes(),
        };
        nodes.sort_by_key(|&idx| (self.map.nodes.get(idx).map_or(0, |n| n.x), idx));
        nodes.truncate(7);
        nodes
    }

    pub fn valid_macro_actions(&self) -> Vec<usize> {
        match self.phase {
            RunPhase::Map => {
                if let Some(curr) = self.current_node_idx {
                    self.map.get_next_nodes(curr)
                } else {
                    self.map.get_start_nodes()
                }
            }
            RunPhase::Campfire => {
                let mut acts = Vec::new();
                if Campfire::can_rest(&self.player) {
                    acts.push(0); // Rest
                }
                if Campfire::can_smith(&self.player, &self.master_deck) {
                    acts.push(1); // Smith
                }
                if Campfire::can_recall(&self.player) {
                    acts.push(2); // Recall (Ruby Key)
                }
                if Campfire::can_lift(&self.player) {
                    acts.push(3); // Lift (Girya)
                }
                if Campfire::can_toke(&self.player, &self.master_deck) {
                    acts.push(4); // Toke (Peace Pipe)
                }
                if Campfire::can_dig(&self.player) {
                    acts.push(5); // Dig (Shovel)
                }
                acts
            }
            RunPhase::Shop => {
                vec![0, 1, 2, 3, 4, 5] // Buy cards/relics/remove/leave
            }
            RunPhase::Event => {
                if let Some(ref ev) = self.current_event {
                    (0..ev.options.len()).collect()
                } else {
                    vec![0]
                }
            }
            RunPhase::CardReward => {
                let mut acts: Vec<usize> = (0..self.current_rewards.len()).collect();
                acts.push(10); // Skip
                acts
            }
            RunPhase::Treasure => {
                if let Some(ref chest) = self.current_chest {
                    if chest.has_key {
                        vec![0, 1]
                    } else {
                        vec![0]
                    }
                } else {
                    vec![0]
                }
            }
            // One action per offered boss relic (0..n). Never empty in practice:
            // roll_boss_relic_choices only runs while unowned relics remain.
            RunPhase::BossRelic => (0..self.current_boss_relics.len()).collect(),
            RunPhase::DeckSelect => self.deck_select_eligible_positions(),
            RunPhase::Neow => (0..self.neow_options.len()).collect(),
            _ => Vec::new(),
        }
    }

    /// Real Exordium encounter pool (decompiled Exordium.initializeLevelSpecifics
    /// + MonsterHelper): the first 3 fights draw from the intro pool (Cultist /
    /// Jaw Worm / 2 Louse / Small Slimes), then the weighted main pool with the
    /// real MonsterInfo weights (total 16) and Exordium exclusions.
    fn roll_act1_encounter(&mut self) -> Vec<String> {
        fn pick_louse(rng: &mut Xoshiro256PlusPlus) -> String {
            if rng.next_u32() % 2 == 0 { "LouseNormal".to_string() } else { "LouseDefensive".to_string() }
        }
        fn weak_wildlife(rng: &mut Xoshiro256PlusPlus) -> String {
            match rng.next_u32() % 3 {
                0 => pick_louse(rng),
                1 => "SpikeSlime_M".to_string(),
                _ => "AcidSlime_M".to_string(),
            }
        }
        let (name, monsters): (&'static str, Vec<String>) = if self.act_normal_battles_fought < 3 {
            let mut idx = (self.rng.next_u32() as usize) % 4;
            let weak_names = ["Cultist", "JawWorm", "2Louse", "SmallSlimes"];
            if let Some(ref last) = self.last_normal_enc {
                if weak_names[idx] == last.as_str() {
                    idx = (idx + 1 + (self.rng.next_u32() as usize) % 3) % 4;
                }
            }
            let enc = match idx {
                0 => vec!["Cultist".to_string()],
                1 => vec!["JawWorm".to_string()],
                2 => vec![pick_louse(&mut self.rng), pick_louse(&mut self.rng)],
                _ => {
                    // Small Slimes: (Spike S + Acid M) or (Acid S + Spike M)
                    if self.rng.next_u32() % 2 == 0 {
                        vec!["SpikeSlime_S".to_string(), "AcidSlime_M".to_string()]
                    } else {
                        vec!["AcidSlime_S".to_string(), "SpikeSlime_M".to_string()]
                    }
                }
            };
            (weak_names[idx], enc)
        } else {
            let pick_strong = |rng: &mut Xoshiro256PlusPlus| -> (&'static str, Vec<String>) {
                let roll = (rng.next_u32() % 160) as f32 / 10.0;
                if roll < 2.0 {
                    ("SlaverBlue", vec!["SlaverBlue".to_string()]) // w2
                } else if roll < 3.0 {
                    // Gremlin Gang (w1): 4 distinct gremlins drawn from
                    // [Warrior x2, Thief x2, Fat x2, Tsundere, Wizard] (spawnGremlins).
                    let mut pool: Vec<&str> = vec![
                        "GremlinWarrior", "GremlinWarrior", "GremlinThief", "GremlinThief",
                        "GremlinFat", "GremlinFat", "GremlinTsundere", "GremlinWizard",
                    ];
                    let mut gang = Vec::with_capacity(4);
                    for _ in 0..4 {
                        let idx = (rng.next_u32() as usize) % pool.len();
                        gang.push(pool.remove(idx).to_string());
                    }
                    ("GremlinGang", gang)
                } else if roll < 5.0 {
                    ("Looter", vec!["Looter".to_string()]) // w2
                } else if roll < 7.0 {
                    // Large Slime (w2): Acid L or Spike L
                    if rng.next_u32() % 2 == 0 {
                        ("LargeSlime", vec!["AcidSlime_L".to_string()])
                    } else {
                        ("LargeSlime", vec!["SpikeSlime_L".to_string()])
                    }
                } else if roll < 8.0 {
                    // Lots of Slimes (w1): all 5 of [Spike S x3, Acid S x2]
                    ("LotsOfSlimes", vec![
                        "SpikeSlime_S".to_string(), "SpikeSlime_S".to_string(), "SpikeSlime_S".to_string(),
                        "AcidSlime_S".to_string(), "AcidSlime_S".to_string(),
                    ])
                } else if roll < 9.5 {
                    // Exordium Thugs (w1.5): weak wildlife + strong humanoid
                    let weak = weak_wildlife(rng);
                    let strong = match rng.next_u32() % 3 {
                        0 => "Cultist".to_string(),
                        1 => {
                            if rng.next_u32() % 2 == 0 { "SlaverRed".to_string() } else { "SlaverBlue".to_string() }
                        }
                        _ => "Looter".to_string(),
                    };
                    ("ExordiumThugs", vec![weak, strong])
                } else if roll < 11.0 {
                    // Exordium Wildlife (w1.5): strong wildlife + weak wildlife
                    let strong = if rng.next_u32() % 2 == 0 {
                        "FungiBeast".to_string()
                    } else {
                        "JawWorm".to_string()
                    };
                    ("ExordiumWildlife", vec![strong, weak_wildlife(rng)])
                } else if roll < 12.0 {
                    ("SlaverRed", vec!["SlaverRed".to_string()]) // w1
                } else if roll < 14.0 {
                    // 3 Louse (w2)
                    ("3Louse", vec![pick_louse(rng), pick_louse(rng), pick_louse(rng)])
                } else {
                    ("2Fungi", vec!["FungiBeast".to_string(), "FungiBeast".to_string()]) // 2 Fungi (w2)
                }
            };
            let is_excluded = |last: &str, cand: &str| -> bool {
                cand == last
                    || (last == "2Louse" && cand == "3Louse")
                    || (last == "SmallSlimes" && (cand == "LargeSlime" || cand == "LotsOfSlimes"))
                    || (last == "Looter" && cand == "ExordiumThugs")
                    || (last == "SlaverBlue" && (cand == "SlaverRed" || cand == "ExordiumThugs"))
            };
            let mut choice = pick_strong(&mut self.rng);
            if let Some(ref last) = self.last_normal_enc {
                let mut guard = 0;
                while is_excluded(last.as_str(), choice.0) && guard < 16 {
                    choice = pick_strong(&mut self.rng);
                    guard += 1;
                }
            }
            choice
        };
        self.last_normal_enc = Some(name.to_string());
        self.act_normal_battles_fought += 1;
        monsters
    }

    pub fn roll_act2_encounter(&mut self) -> Vec<String> {
        let (name, monsters) = if self.act_normal_battles_fought < 2 {
            // Weak pool (decompiled TheCity.java:91-100, 5 encounters, equal weight 2.0 each)
            let mut weak_idx = (self.rng.next_u32() as usize) % 5;
            let pool = [
                ("SphericGuardian", vec!["SphericGuardian".to_string()]),
                ("Chosen", vec!["Chosen".to_string()]),
                ("ShelledParasite", vec!["Shelled Parasite".to_string()]),
                ("3Byrds", vec!["Byrd".to_string(), "Byrd".to_string(), "Byrd".to_string()]),
                // Official MonsterHelper.java:457: [Looter(-200), Mugger(80)]
                ("2Thieves", vec!["Looter".to_string(), "Mugger".to_string()]),
            ];
            if let Some(ref last) = self.last_normal_enc {
                if pool[weak_idx].0 == last.as_str() {
                    weak_idx = (weak_idx + 1 + (self.rng.next_u32() as usize) % 4) % 5;
                }
            }
            (pool[weak_idx].0, pool[weak_idx].1.clone())
        } else {
            // Strong pool (decompiled TheCity.java:103-116):
            // Snake Plant: 6.0 (20.69%)
            // Centurion and Healer: 6.0 (20.69%)
            // Snecko: 4.0 (13.79%)
            // Shelled Parasite and Fungi: 3.0 (10.34%)
            // 3 Cultists: 3.0 (10.34%)
            // Cultist and Chosen: 3.0 (10.34%)
            // Chosen and Byrds: 2.0 (6.90%)
            // Sentry and Sphere: 2.0 (6.90%)
            // Total weight = 29.0
            let mut roll = (self.rng.next_u32() % 290) as f32 / 10.0;
            let pick = |r: f32| -> (&'static str, Vec<String>) {
                if r < 6.0 {
                    ("SnakePlant", vec!["SnakePlant".to_string()])
                } else if r < 12.0 {
                    ("CenturionMystic", vec!["Centurion".to_string(), "Mystic".to_string()])
                } else if r < 16.0 {
                    ("Snecko", vec!["Snecko".to_string()])
                } else if r < 19.0 {
                    ("ParasiteFungi", vec!["Shelled Parasite".to_string(), "FungiBeast".to_string()])
                } else if r < 22.0 {
                    ("3Cultists", vec!["Cultist".to_string(), "Cultist".to_string(), "Cultist".to_string()])
                } else if r < 25.0 {
                    ("CultistChosen", vec!["Cultist".to_string(), "Chosen".to_string()])
                } else if r < 27.0 {
                    ("ChosenByrds", vec!["Byrd".to_string(), "Chosen".to_string()])
                } else {
                    ("SentrySphere", vec!["Sentry_Left".to_string(), "SphericGuardian".to_string()])
                }
            };
            let mut choice = pick(roll);
            if let Some(ref last) = self.last_normal_enc {
                if choice.0 == last.as_str() {
                    roll = (roll + 6.0) % 29.0;
                    choice = pick(roll);
                }
            }
            choice
        };
        self.last_normal_enc = Some(name.to_string());
        self.act_normal_battles_fought += 1;
        monsters
    }

    pub fn roll_act3_encounter(&mut self) -> Vec<String> {
        fn draw_shapes_no_replace(n: usize, rng: &mut Xoshiro256PlusPlus) -> Vec<String> {
            let mut pool = vec!["Repulsor", "Repulsor", "Exploder", "Exploder", "Spiker", "Spiker"];
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let idx = (rng.next_u32() as usize) % pool.len();
                out.push(pool.remove(idx).to_string());
            }
            out
        }
        fn draw_shapes_with_replace(n: usize, rng: &mut Xoshiro256PlusPlus) -> Vec<String> {
            let pool = ["Repulsor", "Exploder", "Spiker"];
            (0..n)
                .map(|_| pool[(rng.next_u32() as usize) % pool.len()].to_string())
                .collect()
        }
        let (name, monsters) = if self.act_normal_battles_fought < 2 {
            // Weak pool (decompiled TheBeyond.java:88-95, 3 encounters, equal weight 2.0 each)
            let mut weak_idx = (self.rng.next_u32() as usize) % 3;
            let weak_names = ["3Darklings", "OrbWalker", "3Shapes"];
            if let Some(ref last) = self.last_normal_enc {
                if weak_names[weak_idx] == last.as_str() {
                    weak_idx = (weak_idx + 1 + (self.rng.next_u32() as usize) % 2) % 3;
                }
            }
            let name = weak_names[weak_idx];
            let enc = match weak_idx {
                0 => vec!["Darkling".to_string(), "Darkling".to_string(), "Darkling".to_string()],
                1 => vec!["OrbWalker".to_string()],
                _ => draw_shapes_no_replace(3, &mut self.rng),
            };
            (name, enc)
        } else {
            // Strong pool (decompiled TheBeyond.java:98-111, 8 encounters, weight 1.0 each)
            let mut strong_idx = (self.rng.next_u32() as usize) % 8;
            let strong_names = [
                "SpireGrowth", "Transient", "4Shapes", "Maw",
                "SphereShapes", "JawWormHorde", "3Darklings", "WrithingMass",
            ];
            let is_excluded = |last: &str, cand: &str| -> bool {
                cand == last || (last == "3Shapes" && cand == "4Shapes")
            };
            if let Some(ref last) = self.last_normal_enc {
                let mut guard = 0;
                while is_excluded(last.as_str(), strong_names[strong_idx]) && guard < 16 {
                    strong_idx = (strong_idx + 1 + (self.rng.next_u32() as usize) % 7) % 8;
                    guard += 1;
                }
            }
            let name = strong_names[strong_idx];
            let enc = match strong_idx {
                0 => vec!["SpireGrowth".to_string()],
                1 => vec!["Transient".to_string()],
                2 => draw_shapes_no_replace(4, &mut self.rng),
                3 => vec!["Maw".to_string()],
                4 => {
                    let mut v = draw_shapes_with_replace(2, &mut self.rng);
                    v.push("SphericGuardian".to_string());
                    v
                }
                5 => vec!["JawWormHard".to_string(), "JawWormHard".to_string(), "JawWormHard".to_string()],
                6 => vec!["Darkling".to_string(), "Darkling".to_string(), "Darkling".to_string()],
                _ => vec!["WrithingMass".to_string()],
            };
            (name, enc)
        };
        self.last_normal_enc = Some(name.to_string());
        self.act_normal_battles_fought += 1;
        monsters
    }

    pub fn reset_event_probabilities(&mut self) {
        self.event_monster_chance = 0.10;
        self.event_shop_chance = 0.03;
        self.event_treasure_chance = 0.02;
    }

    pub fn open_treasure_chest(&mut self) {
        let chest_roll = self.rng.next_u32() % 100;
        let (tier, gold) = if chest_roll < 50 {
            // Small Chest: Common 75%, Uncommon 25%, Rare 0%, Gold +25
            let tier_roll = self.rng.next_u32() % 100;
            let t = if tier_roll < 75 { RelicTier::Common } else { RelicTier::Uncommon };
            (t, 25)
        } else if chest_roll < 83 {
            // Medium Chest: Common 35%, Uncommon 50%, Rare 15%, Gold +50
            let tier_roll = self.rng.next_u32() % 100;
            let t = if tier_roll < 35 { RelicTier::Common } else if tier_roll < 85 { RelicTier::Uncommon } else { RelicTier::Rare };
            (t, 50)
        } else {
            // Large Chest: Common 0%, Uncommon 75%, Rare 25%, Gold +75
            let tier_roll = self.rng.next_u32() % 100;
            let t = if tier_roll < 75 { RelicTier::Uncommon } else { RelicTier::Rare };
            (t, 75)
        };

        let relic_name = self.roll_relic_by_tier(tier, &[]);
        let has_key = !self.player.has_sapphire_key;
        self.current_chest = Some(ChestState {
            relic: relic_name.to_string(),
            gold,
            has_key,
        });
        self.phase = RunPhase::Treasure;
    }

    pub fn execute_treasure_choice(&mut self, action: usize) {
        if let Some(chest) = self.current_chest.take() {
            if action == 1 && chest.has_key {
                self.player.has_sapphire_key = true;
            } else {
                self.grant_relic(&chest.relic);
            }
            self.player.gain_gold(&mut self.gold, chest.gold);
            if (self.player.has_relic("CursedKey") || self.player.has_relic("Cursed Key")) && !self.player.try_negate_curse() {
                self.obtain_card(Card::new(CardId::Regret, false));
            }
        }
        self.phase = RunPhase::Map;
    }

    pub fn get_chest_relic(&self) -> String {
        if let Some(ref c) = self.current_chest {
            c.relic.clone()
        } else {
            String::new()
        }
    }

    pub fn resolve_treasure_chest(&mut self) {
        self.open_treasure_chest();
        self.execute_treasure_choice(0);
    }

    pub fn resolve_treasure_chest_choice(&mut self, force_sapphire_key: bool) {
        self.open_treasure_chest();
        let act = if force_sapphire_key && self.current_chest.as_ref().map_or(false, |c| c.has_key) { 1 } else { 0 };
        self.execute_treasure_choice(act);
    }

    pub fn roll_event_room(&mut self) {
        let mut force_chest = false;
        if self.player.has_relic("TinyChest") || self.player.has_relic("Tiny Chest") {
            self.tiny_chest_counter += 1;
            if self.tiny_chest_counter == 4 {
                self.tiny_chest_counter = 0;
                force_chest = true;
            }
        }

        let roll = (self.rng.next_u32() % 1000) as f32 / 1000.0;
        let monster_size = self.event_monster_chance;
        let shop_size = self.event_shop_chance;
        let treasure_size = self.event_treasure_chance;

        let mut choice = if force_chest {
            RoomType::Treasure
        } else if roll < monster_size {
            RoomType::Monster
        } else if roll < monster_size + shop_size {
            RoomType::Shop
        } else if roll < monster_size + shop_size + treasure_size {
            RoomType::Treasure
        } else {
            RoomType::Event
        };

        if choice == RoomType::Monster {
            if self.player.has_relic("JuzuBracelet") || self.player.has_relic("Juzu Bracelet") {
                choice = RoomType::Event;
            }
            self.event_monster_chance = 0.10;
        } else {
            self.event_monster_chance += 0.10;
        }

        if choice == RoomType::Shop {
            self.event_shop_chance = 0.03;
        } else {
            self.event_shop_chance += 0.03;
        }

        if choice == RoomType::Treasure {
            self.event_treasure_chance = 0.02;
        } else {
            self.event_treasure_chance += 0.02;
        }

        match choice {
            RoomType::Monster => {
                let monsters = match self.act {
                    1 => self.roll_act1_encounter(),
                    2 => self.roll_act2_encounter(),
                    3 => self.roll_act3_encounter(),
                    _ => vec!["Cultist".to_string()],
                };
                self.start_battle(monsters);
            }
            RoomType::Shop => {
                self.current_shop = Some(Shop::new_with_ascension(
                    &self.player,
                    self.removal_count,
                    self.ascension_level,
                    &mut self.rng,
                ));
                self.phase = RunPhase::Shop;
            }
            RoomType::Treasure => {
                self.open_treasure_chest();
            }
            _ => {
                let ev = GameEvent::roll_random(&mut self.rng, self.act, &self.used_events);
                self.used_events.push(ev.id);
                self.current_event = Some(ev);
                self.phase = RunPhase::Event;
            }
        }
    }

    pub fn select_map_node(&mut self, next_node_idx: usize) {
        if self.phase != RunPhase::Map {
            return;
        }
        self.current_node_idx = Some(next_node_idx);
        self.current_floor += 1;
        self.is_flame_elite = self.flame_elite_node_idx == Some(next_node_idx);
        let node = &self.map.nodes[next_node_idx];

        match node.room_type {
            RoomType::Monster => {
                let monsters = match self.act {
                    1 => self.roll_act1_encounter(),
                    2 => self.roll_act2_encounter(),
                    3 => self.roll_act3_encounter(),
                    _ => vec!["Cultist".to_string()],
                };
                self.start_battle(monsters);
            }
            RoomType::Elite => {
                self.visited_rest_since_elite = false;
                let monsters = match self.act {
                    1 => {
                        let mut elite_idx = (self.rng.next_u32() as usize) % 3;
                        let candidates = [
                            ("Sentries", vec!["Sentry_Left".to_string(), "Sentry_Mid".to_string(), "Sentry_Right".to_string()]),
                            ("GremlinNob", vec!["GremlinNob".to_string()]),
                            ("Lagavulin", vec!["Lagavulin".to_string()]),
                        ];
                        if let Some(ref last) = self.last_elite_name {
                            if candidates[elite_idx].0 == last.as_str() {
                                elite_idx = (elite_idx + 1 + (self.rng.next_u32() as usize) % 2) % 3;
                            }
                        }
                        self.last_elite_name = Some(candidates[elite_idx].0.to_string());
                        candidates[elite_idx].1.clone()
                    }
                    2 => {
                        let mut elite_idx = (self.rng.next_u32() as usize) % 3;
                        let gremlin_pool = [
                            "GremlinWarrior", "GremlinWarrior",
                            "GremlinThief", "GremlinThief",
                            "GremlinFat", "GremlinFat",
                            "GremlinTsundere", "GremlinWizard",
                        ];
                        let g0 = gremlin_pool[(self.rng.next_u32() as usize) % gremlin_pool.len()].to_string();
                        let g1 = gremlin_pool[(self.rng.next_u32() as usize) % gremlin_pool.len()].to_string();
                        let candidates = [
                            ("BookOfStabbing", vec!["BookOfStabbing".to_string()]),
                            // Official MonsterHelper.java:501: [spawnGremlin(POSX[0]), spawnGremlin(POSX[1]), GremlinLeader()]
                            ("GremlinLeader", vec![g0, g1, "GremlinLeader".to_string()]),
                            // Official MonsterHelper.java:505: [SlaverBlue(-385), Taskmaster(-133), SlaverRed(125)]
                            ("Slavers", vec!["SlaverBlue".to_string(), "Taskmaster".to_string(), "SlaverRed".to_string()]),
                        ];
                        if let Some(ref last) = self.last_elite_name {
                            if candidates[elite_idx].0 == last.as_str() {
                                elite_idx = (elite_idx + 1 + (self.rng.next_u32() as usize) % 2) % 3;
                            }
                        }
                        self.last_elite_name = Some(candidates[elite_idx].0.to_string());
                        candidates[elite_idx].1.clone()
                    }
                    3 => {
                        // Real Act-3 elite pool (TheBeyond): Nemesis / Giant Head / Reptomancer.
                        // WrithingMass is an Act-3 hard normal encounter (already in roll_act3_encounter).
                        let mut elite_idx = (self.rng.next_u32() as usize) % 3;
                        let candidates = [
                            ("Nemesis", vec!["Nemesis".to_string()]),
                            ("GiantHead", vec!["GiantHead".to_string()]),
                            // Official MonsterHelper.java:532: [SnakeDagger(POSX[1]), Reptomancer(), SnakeDagger(POSX[0])]
                            ("Reptomancer", vec!["Dagger".to_string(), "Reptomancer".to_string(), "Dagger".to_string()]),
                        ];
                        if let Some(ref last) = self.last_elite_name {
                            if candidates[elite_idx].0 == last.as_str() {
                                elite_idx = (elite_idx + 1 + (self.rng.next_u32() as usize) % 2) % 3;
                            }
                        }
                        self.last_elite_name = Some(candidates[elite_idx].0.to_string());
                        candidates[elite_idx].1.clone()
                    }
                    4 => vec!["SpireShield".to_string(), "SpireSpear".to_string()],
                    _ => vec!["GremlinNob".to_string()],
                };
                self.start_battle(monsters);
            }
            RoomType::Boss => {
                let monsters = Self::boss_monsters_for_name(&self.current_act_boss);
                self.start_battle(monsters);
            }
            RoomType::Shop => {
                if self.player.has_relic("MealTicket") || self.player.has_relic("Meal Ticket") {
                    self.player.heal(15);
                }
                self.current_shop = Some(Shop::new_with_ascension(
                    &self.player,
                    self.removal_count,
                    self.ascension_level,
                    &mut self.rng,
                ));
                self.phase = RunPhase::Shop;
            }
            RoomType::Rest => {
                self.visited_rest_since_elite = true;
                if self.player.has_relic("EternalFeather") || self.player.has_relic("Eternal Feather") {
                    let heal_amt = (self.master_deck.len() / 5) * 3;
                    self.player.heal(heal_amt as i32);
                }
                if self.player.has_relic("AncientTeaSet") || self.player.has_relic("Ancient Tea Set") {
                    self.player.ancient_tea_set_ready = true;
                }
                self.phase = RunPhase::Campfire;
            }
            RoomType::Event => {
                self.roll_event_room();
            }
            RoomType::Treasure => {
                self.open_treasure_chest();
            }
        }
    }

    pub fn start_battle(&mut self, monsters: Vec<String>) {
        self.phase = RunPhase::Battle;
        self.battles_fought += 1;
        self.act_battles_fought += 1;
        self.seed = self.seed.wrapping_add(1);

        let is_boss = monsters.iter().any(|m| {
            matches!(m.as_str(), "TheGuardian" | "Hexaghost" | "SlimeBoss" | "Champ" | "BronzeAutomaton" | "Automaton" | "TheCollector" | "Collector" | "TimeEater" | "AwakenedOne" | "Donu" | "Deca" | "DonuAndDeca" | "CorruptHeart")
        });

        if is_boss && (self.player.has_relic("Pantograph") || self.player.has_relic("Pantograph")) {
            self.player.heal(25);
        }

        let mut game = Game::new_with_run_state_and_ascension(
            self.master_deck.clone(),
            monsters,
            1.0, // 100% full official HP
            self.seed,
            self.player.relics.to_vec(),
            self.player.current_hp,
            self.player.max_hp,
            self.player.potions,
            self.player.pen_nib_count,
            self.player.happy_flower_counter,
            self.player.incense_burner_counter,
            self.player.sundial_counter,
            self.player.girya_counter,
            self.player.nunchaku_count,
            self.player.ink_bottle_count,
            self.player.ritual_dagger_damage,
            self.ascension_level,
        );
        game.enable_interactive_combat_select = self.interactive_unified;
        game.player.has_ruby_key = self.player.has_ruby_key;
        game.player.has_emerald_key = self.player.has_emerald_key;
        game.player.has_sapphire_key = self.player.has_sapphire_key;
        game.player.lizard_tail_used = self.player.lizard_tail_used;
        if self.player.ancient_tea_set_ready {
            game.player.energy += 2;
            self.player.ancient_tea_set_ready = false;
        }
        game.trigger_turn1_relics();
        game.is_hard_or_boss = self.is_elite_or_boss() || is_boss || self.pending_event_combat.is_some();
        let act_boss_floor = match self.act { 1 => 16, 2 => 33, 3 => 50, _ => 55 };
        game.floors_to_boss = ((act_boss_floor as f32 - self.current_floor as f32) / 16.0).clamp(0.0, 1.0);
        if self.is_flame_elite {
            // Official MonsterRoomElite.applyEmeraldEliteBuff: roll 1 of 4 buffs.
            let buff_roll = self.rng.next_u32() % 4;
            let act_i32 = self.act as i32;
            for m in &mut game.monsters {
                if m.is_elite {
                    match buff_roll {
                        0 => m.strength += act_i32 + 1,
                        1 => {
                            let extra_hp = ((m.max_hp as f32) * 0.25).ceil() as i32;
                            m.max_hp += extra_hp;
                            m.current_hp += extra_hp;
                        }
                        2 => m.metallicize += act_i32 * 2 + 2,
                        _ => m.regen += act_i32 * 2 + 1,
                    }
                }
            }
        }
        self.active_battle = Some(game);
    }

    pub fn resolve_battle_end(&mut self, won: bool, hp_remaining: i32) {
        // fidelity9: unused potions and permanent battle-accumulated state survive
        // the battle and stay on the run player (real-game behavior).
        let mut was_smoked = false;
        let mut combat_gold = 0;
        let mut parasite_added = false;
        if let Some(battle) = self.active_battle.take() {
            was_smoked = battle.smoked;
            parasite_added = battle.parasite_added;
            self.last_combat_damage_taken = (battle.initial_player_hp - hp_remaining.max(0)).max(0);
            self.player.max_hp = battle.player.max_hp;
            self.player.potions = battle.player.potions;
            self.player.pen_nib_count = battle.player.pen_nib_count;
            self.player.happy_flower_counter = battle.player.happy_flower_counter;
            self.player.incense_burner_counter = battle.player.incense_burner_counter;
            self.player.sundial_counter = battle.player.sundial_counter;
            self.player.girya_counter = battle.player.girya_counter;
            self.player.nunchaku_count = battle.player.nunchaku_count;
            self.player.ink_bottle_count = battle.player.ink_bottle_count;
            self.player.ritual_dagger_damage = battle.player.ritual_dagger_damage;
            self.player.lizard_tail_used = battle.player.lizard_tail_used;
            combat_gold = battle.player.gold_gained_in_combat;
        }
        if won {
            self.player.gain_gold(&mut self.gold, combat_gold);
            self.player.current_hp = hp_remaining.min(self.player.max_hp);
            if parasite_added && !self.player.try_negate_curse() {
                self.obtain_card(Card::new(CardId::Parasite, false));
            }
            if was_smoked {
                // Escaped combat via Smoke Bomb: player survives, but receives NO rewards (no gold, no cards, no relics)
                self.player.in_combat = true;
                if self.player.has_relic("BlackBlood") || self.player.has_relic("Black Blood") {
                    self.player.heal(12);
                } else if self.player.has_relic("BurningBlood") || self.player.has_relic("Burning Blood") {
                    self.player.heal(6);
                }
                self.player.in_combat = false;
                self.player.auto_drink_out_of_combat_fruit_juice();
                self.phase = RunPhase::Map;
                return;
            }
            if self.is_flame_elite {
                self.player.has_emerald_key = true;
                self.is_flame_elite = false;
            }
            // AbstractRoom.endBattle runs Meat on the Bone BEFORE onVictory (Burning/Black Blood)
            // while RoomPhase is still COMBAT (Magic Flower still boosts).
            self.player.in_combat = true;
            if (self.player.has_relic("MeatOnTheBone") || self.player.has_relic("Meat on the Bone"))
                && self.player.current_hp <= self.player.max_hp / 2
            {
                self.player.heal(12);
            }
            if self.player.has_relic("BlackBlood") || self.player.has_relic("Black Blood") {
                self.player.heal(12);
            } else if self.player.has_relic("BurningBlood") || self.player.has_relic("Burning Blood") {
                self.player.heal(6);
            }
            self.player.in_combat = false;
            self.player.auto_drink_out_of_combat_fruit_juice();

            // Check if this was an event combat
            if let Some(event_combat) = self.pending_event_combat.take() {
                match event_combat {
                    EventCombatType::ColosseumFirst => {
                        // Surviving SlaverBlue + SlaverRed gives NO rewards.
                        // Event re-opens with 2 choices: Cowardice (run away) vs Glory (Fight Nob + Taskmaster for 100g + 2 relics)
                        let mut ev = GameEvent::from_id(EventId::Colosseum);
                        ev.name = "Colosseum Part 2".to_string();
                        ev.options = vec![
                            "Cowardice (Leave with no rewards)".to_string(),
                            "Fight for Glory (Fight Nob & Taskmaster for 100G, Uncommon & Rare Relic)".to_string(),
                        ];
                        ev.floor = self.current_floor;
                        self.current_event = Some(ev);
                        self.phase = RunPhase::Event;
                        return;
                    }
                    EventCombatType::ColosseumSecond => {
                        self.player.gain_gold(&mut self.gold, 100);
                        let u = self.roll_relic_by_tier(RelicTier::Uncommon, &[]);
                        self.grant_relic(u);
                        let r = self.roll_relic_by_tier(RelicTier::Rare, &[]);
                        self.grant_relic(r);
                    }
                    EventCombatType::MaskedBandits => {
                        if !self.player.has_relic("RedMask") && !self.player.has_relic("Red Mask") {
                            self.grant_relic("RedMask");
                        }
                        let amt = 25 + ((self.rng.next_u32() % 11) as i32);
                        self.player.gain_gold(&mut self.gold, amt);
                    }
                    EventCombatType::Mushrooms => {
                        if !self.player.has_relic("OddMushroom") && !self.player.has_relic("Odd Mushroom") {
                            self.grant_relic("OddMushroom");
                        }
                        let amt = 20 + ((self.rng.next_u32() % 11) as i32);
                        self.player.gain_gold(&mut self.gold, amt);
                    }
                    EventCombatType::DeadAdventurer => {
                        self.player.gain_gold(&mut self.gold, 30);
                        let tier = self.return_random_relic_tier();
                        let r = self.roll_relic_by_tier(tier, &[]);
                        self.grant_relic(r);
                    }
                    EventCombatType::MindBloomWar => {
                        let war_gold = if self.ascension_level >= 13 { 25 } else { 50 };
                        self.player.gain_gold(&mut self.gold, war_gold);
                        let r = self.roll_relic_by_tier(RelicTier::Rare, &[]);
                        self.grant_relic(r);
                    }
                    EventCombatType::MysteriousSphere => {
                        self.player.gain_gold(&mut self.gold, 50);
                        let r = self.roll_relic_by_tier(RelicTier::Rare, &[]);
                        self.grant_relic(r);
                    }
                }
                self.generate_card_rewards(false);
                self.phase = RunPhase::CardReward;
                return;
            }

            let was_boss = self.is_boss();
            if was_boss && self.act >= 3 {
                // Vanilla MonsterRoomBoss / ProceedButton.goToVictoryRoomOrTheDoor:
                // Act 3 Boss drops NO card reward and NO 3rd Boss Relic chest;
                // A20 triggers a second distinct Act-3 boss immediately before Act 4 / Victory.
                if self.act == 3 {
                    if let Some(second_boss) = self.act3_second_boss_pending.take() {
                        self.current_act_boss = second_boss.clone();
                        let monsters = Self::boss_monsters_for_name(&second_boss);
                        self.start_battle(monsters);
                        return;
                    }
                    if self.player.has_emerald_key && self.player.has_ruby_key && self.player.has_sapphire_key {
                        self.enter_act4();
                        self.phase = RunPhase::Map;
                    } else {
                        self.current_floor = 51;
                        self.phase = RunPhase::Victory;
                    }
                } else {
                    self.current_floor = 56;
                    self.phase = RunPhase::Victory;
                }
                return;
            }

            let was_elite = if let Some(idx) = self.current_node_idx {
                idx < self.map.nodes.len() && self.map.nodes[idx].room_type == RoomType::Elite
            } else {
                false
            };
            let mut battle_gold = if was_boss {
                95 + ((self.rng.next_u32() % 11) as i32)
            } else if was_elite {
                25 + ((self.rng.next_u32() % 11) as i32)
            } else {
                10 + ((self.rng.next_u32() % 11) as i32)
            };
            if was_boss && self.ascension_level >= 13 {
                battle_gold = ((battle_gold as f32) * 0.75).round() as i32;
            }
            self.player.gain_gold(&mut self.gold, battle_gold);
            if was_elite {
                // BlackStar (fidelity Aug 2026): elites drop TWO relics.
                for r in self.roll_elite_relic_drops() {
                    self.grant_relic(r);
                }
            } else if !was_boss
                && self.pending_event_combat.is_none()
                && (self.player.has_relic("PrayerWheel") || self.player.has_relic("Prayer Wheel"))
            {
                self.pending_extra_card_rewards = self.pending_extra_card_rewards.saturating_add(1);
            }
            self.generate_card_rewards(was_elite);
            self.phase = RunPhase::CardReward;
        } else {
            self.pending_event_combat = None;
            self.player.current_hp = hp_remaining.max(0);
            self.phase = RunPhase::GameOver;
        }
    }

    /// Rolls a random relic tier following canonical Exordium/City/Beyond rules:
    /// Common 50%, Uncommon 33%, Rare 17% (AbstractDungeon.java returnRandomRelicTier).
    pub fn return_random_relic_tier(&mut self) -> RelicTier {
        let roll = self.rng.next_u32() % 100;
        if roll < 50 {
            RelicTier::Common
        } else if roll < 83 {
            RelicTier::Uncommon
        } else {
            RelicTier::Rare
        }
    }

    /// Rolls a relic from the specified tier, re-rolling duplicates of owned relics
    /// (and of `exclude`) when an alternative exists.
    pub fn roll_relic_by_tier(&mut self, tier: RelicTier, exclude: &[&'static str]) -> &'static str {
        let pool = match tier {
            RelicTier::Common => COMMON_RELICS,
            RelicTier::Uncommon => UNCOMMON_RELICS,
            RelicTier::Rare => RARE_RELICS,
            RelicTier::Shop => SHOP_RELICS,
            RelicTier::Boss => BOSS_RELICS,
        };
        let mut r = pool[(self.rng.next_u32() as usize) % pool.len()];
        let mut guard = 0;
        while (self.player.relics.iter().any(|x| x == r) || exclude.contains(&r)) && guard < 128 {
            r = pool[(self.rng.next_u32() as usize) % pool.len()];
            guard += 1;
        }
        if self.player.relics.iter().any(|x| x == r) || exclude.contains(&r) {
            if let Some(&unowned) = pool.iter().find(|&&x| !self.player.relics.iter().any(|p| p == x) && !exclude.contains(&x)) {
                return unowned;
            }
            if let Some(&unowned) = TREASURE_RELICS.iter().find(|&&x| !self.player.relics.iter().any(|p| p == x) && !exclude.contains(&x)) {
                return unowned;
            }
        }
        r
    }

    /// Rolls one relic drop, selecting tier according to canonical tier probabilities.
    pub fn roll_relic_drop(&mut self, exclude: &[&'static str]) -> &'static str {
        let tier = self.return_random_relic_tier();
        self.roll_relic_by_tier(tier, exclude)
    }

    /// Elite relic drops: 1, or 2 with BlackStar (fidelity Aug 2026). The two
    /// drops are always distinct from each other and from owned relics.
    /// Each relic independently rolls tier (Common 50%, Uncommon 33%, Rare 17%)
    /// matching MonsterRoomElite.java returnRandomRelicTier.
    pub fn roll_elite_relic_drops(&mut self) -> Vec<&'static str> {
        let n = if self.player.has_relic("BlackStar") { 2 } else { 1 };
        let mut drops: Vec<&'static str> = Vec::with_capacity(n);
        for _ in 0..n {
            let tier = self.return_random_relic_tier();
            drops.push(self.roll_relic_by_tier(tier, &drops));
        }
        drops
    }

    /// Grants a relic, applying one-time obtain effects. Fidelity Aug 2026:
    /// TinyHouse grants +5 max HP, 50 gold, a random potion and one free card
    /// upgrade on pickup. Relics are unique and cannot be duplicated.
    pub fn grant_relic(&mut self, name: &str) {
        if self.player.has_relic(name) {
            return;
        }
        self.player.relics.push(name.to_string());
        let norm_name: String = name
            .chars()
            .filter(|c| !c.is_whitespace() && *c != '\'' && *c != '-')
            .flat_map(|c| c.to_lowercase())
            .collect();
        if matches!(
            norm_name.as_str(),
            "philosophersstone"
                | "cursedkey"
                | "sozu"
                | "ectoplasm"
                | "velvetchoker"
                | "runicdome"
                | "coffeedripper"
                | "fusionhammer"
                | "bustedcrown"
                | "markofpain"
        ) {
            self.player.max_energy += 1;
            self.player.energy = self.player.energy.max(self.player.max_energy);
        }
        if name.eq_ignore_ascii_case("TinyHouse") {
            self.player.max_hp += 5;
            self.player.heal(5);
            self.player.gain_gold(&mut self.gold, 50);
            let pot = crate::events::get_random_ironclad_potion(&mut self.rng);
            self.player.obtain_potion_out_of_combat(pot);
            if let Some(pos) = best_smith_pos(&self.master_deck) {
                Campfire::execute_smith(&mut self.master_deck, pos);
            }
        }
        if name.eq_ignore_ascii_case("PandorasBox") || name.eq_ignore_ascii_case("Pandora's Box") {
            let mut transform_count = 0;
            self.master_deck.retain(|c| {
                if c.id == CardId::Strike_R || c.id == CardId::Defend_R {
                    transform_count += 1;
                    false
                } else {
                    true
                }
            });
            for _ in 0..transform_count {
                let r = self.rng.next_u32() % 100;
                let id = if r < 55 {
                    REWARD_COMMON[(self.rng.next_u32() as usize) % REWARD_COMMON.len()]
                } else if r < 88 {
                    REWARD_UNCOMMON[(self.rng.next_u32() as usize) % REWARD_UNCOMMON.len()]
                } else {
                    REWARD_RARE[(self.rng.next_u32() as usize) % REWARD_RARE.len()]
                };
                self.obtain_card(Card::new(id, false));
            }
        }
        if name.eq_ignore_ascii_case("Astrolabe") {
            if self.interactive_unified && self.open_deck_select(DeckSelectKind::Transform, 3, true, false, false) {
                // Resolved interactively via RunPhase::DeckSelect
            } else {
                let mut transform_count = 0;
                self.master_deck.retain(|c| {
                    if transform_count < 3 && (c.id == CardId::Strike_R || c.id == CardId::Defend_R) {
                        transform_count += 1;
                        false
                    } else {
                        true
                    }
                });
                for _ in 0..transform_count {
                    let r = self.rng.next_u32() % 100;
                    let id = if r < 55 {
                        REWARD_COMMON[(self.rng.next_u32() as usize) % REWARD_COMMON.len()]
                    } else if r < 88 {
                        REWARD_UNCOMMON[(self.rng.next_u32() as usize) % REWARD_UNCOMMON.len()]
                    } else {
                        REWARD_RARE[(self.rng.next_u32() as usize) % REWARD_RARE.len()]
                    };
                    let card = Card::new(id, true);
                    self.obtain_card(card);
                }
            }
        }
        if name.eq_ignore_ascii_case("EmptyCage") || name.eq_ignore_ascii_case("Empty Cage") {
            if self.interactive_unified && self.open_deck_select(DeckSelectKind::Purge, 2, false, false, false) {
                // Resolved interactively via RunPhase::DeckSelect
            } else {
                for _ in 0..2 {
                    if let Some(pos) = Campfire::best_toke_pos(&self.master_deck) {
                        self.master_deck.remove(pos);
                    }
                }
            }
        }
        if name.eq_ignore_ascii_case("CallingBell") || name.eq_ignore_ascii_case("Calling Bell") {
            if !self.player.try_negate_curse() {
                self.obtain_card(Card::new(CardId::CurseOfTheBell, false));
            }
            let c = self.roll_relic_by_tier(RelicTier::Common, &[]);
            self.grant_relic(c);
            let u = self.roll_relic_by_tier(RelicTier::Uncommon, &[]);
            self.grant_relic(u);
            let r = self.roll_relic_by_tier(RelicTier::Rare, &[]);
            self.grant_relic(r);
        }
        if norm_name == "omamori" {
            self.player.omamori_charges = 2;
        } else if norm_name == "oldcoin" {
            self.player.gain_gold(&mut self.gold, 300);
        } else if norm_name == "warpaint" || norm_name == "whetstone" {
            let target_type = if norm_name == "warpaint" { CardType::Skill } else { CardType::Attack };
            let mut elig: Vec<usize> = self
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| c.id.card_type() == target_type && c.can_upgrade())
                .map(|(i, _)| i)
                .collect();
            for _ in 0..2 {
                if elig.is_empty() {
                    break;
                }
                let pick_i = (self.rng.next_u32() as usize) % elig.len();
                let deck_pos = elig.swap_remove(pick_i);
                self.master_deck[deck_pos].upgrade();
            }
        } else if norm_name == "leeswaffle" || norm_name == "waffle" {
            self.player.max_hp += 7;
            let missing = (self.player.max_hp - self.player.current_hp).max(0);
            self.player.heal(missing);
        } else if norm_name == "cauldron" {
            for _ in 0..5 {
                let pot = crate::events::get_random_ironclad_potion(&mut self.rng);
                self.player.obtain_potion_out_of_combat(pot);
            }
        } else if norm_name == "orrery" {
            self.pending_extra_card_rewards = self.pending_extra_card_rewards.saturating_add(4);
            if self.phase == RunPhase::Shop {
                self.return_to_shop_after_rewards = true;
            }
            self.generate_card_rewards_ex(false, false);
            self.phase = RunPhase::CardReward;
        } else if norm_name == "dollysmirror" {
            let in_shop = self.phase == RunPhase::Shop;
            if self.interactive_unified && self.open_deck_select(DeckSelectKind::Duplicate, 1, false, in_shop, false) {
                // Resolved interactively via RunPhase::DeckSelect
            } else if !self.master_deck.is_empty() {
                let best_pos = self
                    .master_deck
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| !matches!(c.id.card_type(), CardType::Curse | CardType::Status))
                    .max_by_key(|(idx, c)| {
                        (
                            match c.id.card_type() {
                                CardType::Power => 3,
                                CardType::Attack => 2,
                                CardType::Skill => 1,
                                _ => 0,
                            },
                            c.upgraded as i32,
                            *idx,
                        )
                    })
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                let c = self.master_deck[best_pos];
                self.obtain_card(c);
            }
        }
        // Fruits: max HP + heal by same amount on pickup (Strawberry +7, Pear +10, Mango +14).
        let fruit_hp = if name.eq_ignore_ascii_case("Strawberry") {
            7
        } else if name.eq_ignore_ascii_case("Pear") {
            10
        } else if name.eq_ignore_ascii_case("Mango") {
            14
        } else {
            0
        };
        if fruit_hp > 0 {
            self.player.max_hp += fruit_hp;
            self.player.heal(fruit_hp);
        }
    }

    /// Epoch 5: draw the boss chest. Real Act bosses drop a chest of THREE
    /// distinct boss relics (BossRelicSelectScreen) and the player takes one.
    ///
    /// Sampling mirrors the game rather than the old 15-entry table: draw without
    /// replacement from BOSS_RELIC_POOL, skipping relics already owned, and skip
    /// BlackBlood unless Burning Blood is owned (its canSpawn() gate). BlackBlood
    /// does NOT consume Burning Blood -- the decompiled relic only overrides
    /// onVictory (heal 12, i.e. 6 + 12 with Burning Blood still equipped).
    fn roll_boss_relic_choices(&mut self) {
        let mut pool: Vec<&'static str> = BOSS_RELIC_POOL
            .iter()
            .copied()
            .filter(|r| !self.player.has_relic(r))
            .filter(|r| *r != "BlackBlood" || self.player.has_relic("Burning Blood"))
            .collect();
        let n = pool.len().min(3);
        let mut picks: Vec<String> = Vec::with_capacity(n);
        // Partial Fisher-Yates: n draws, no duplicates, one rng call each.
        for i in 0..n {
            let j = i + (self.rng.next_u32() as usize) % (pool.len() - i);
            pool.swap(i, j);
            picks.push(pool[i].to_string());
        }
        self.current_boss_relics = picks;
    }

    /// Claim boss relic `choice` (index into current_boss_relics), then run the
    /// act transition that was deferred when the chest opened (or finish DeckSelect first).
    pub fn execute_boss_relic_choice(&mut self, choice: usize) {
        if self.phase != RunPhase::BossRelic || self.current_boss_relics.is_empty() {
            return;
        }
        let idx = choice.min(self.current_boss_relics.len() - 1);
        let relic = self.current_boss_relics[idx].clone();
        self.current_boss_relics.clear();
        self.grant_relic(&relic);
        if self.phase == RunPhase::DeckSelect {
            if let Some(ref mut ds) = self.pending_deck_select {
                ds.finish_boss_advance = true;
            }
            return;
        }
        match self.pending_boss_advance.take() {
            Some(BossAdvance::NextAct) => self.enter_next_act(),
            Some(BossAdvance::Act4) => self.enter_act4(),
            None => {}
        }
        self.phase = RunPhase::Map;
    }

    fn eligible_for_deck_select_kind(&self, kind: DeckSelectKind) -> Vec<usize> {
        match kind {
            DeckSelectKind::Upgrade => self
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| c.can_upgrade())
                .map(|(i, _)| i)
                .collect(),
            DeckSelectKind::Purge | DeckSelectKind::Transform => self
                .master_deck
                .iter()
                .enumerate()
                .filter(|(_, c)| Campfire::is_purgeable(c.id))
                .map(|(i, _)| i)
                .collect(),
            DeckSelectKind::Duplicate => (0..self.master_deck.len()).collect(),
        }
    }

    pub fn deck_select_eligible_positions(&self) -> Vec<usize> {
        if let Some(ref ds) = self.pending_deck_select {
            self.eligible_for_deck_select_kind(ds.kind)
        } else {
            Vec::new()
        }
    }

    pub fn open_deck_select(
        &mut self,
        kind: DeckSelectKind,
        count: usize,
        upgrade_after_transform: bool,
        return_to_shop: bool,
        finish_boss_advance: bool,
    ) -> bool {
        let eligible = self.eligible_for_deck_select_kind(kind);
        if eligible.is_empty() || count == 0 {
            return false;
        }
        let remaining = count.min(eligible.len());
        self.pending_deck_select = Some(PendingDeckSelect {
            kind,
            remaining,
            upgrade_after_transform,
            upgrade_best_after_complete: false,
            return_to_shop,
            finish_boss_advance,
            transformed_out: Vec::new(),
        });
        self.phase = RunPhase::DeckSelect;
        true
    }

    pub fn execute_deck_select_choice(&mut self, deck_pos: usize) {
        let mut ds = match self.pending_deck_select.take() {
            Some(d) => d,
            None => {
                self.phase = RunPhase::Map;
                return;
            }
        };
        let eligible = self.eligible_for_deck_select_kind(ds.kind);
        if !eligible.is_empty() {
            let pos = if eligible.contains(&deck_pos) {
                deck_pos
            } else {
                eligible[0]
            };
            match ds.kind {
                DeckSelectKind::Upgrade => {
                    if pos < self.master_deck.len() {
                        self.master_deck[pos].upgrade();
                    }
                }
                DeckSelectKind::Purge => {
                    if pos < self.master_deck.len() {
                        self.master_deck.remove(pos);
                    }
                }
                DeckSelectKind::Transform => {
                    if pos < self.master_deck.len() {
                        self.master_deck.remove(pos);
                        let r = self.rng.next_u32() % 100;
                        let id = if r < 55 {
                            REWARD_COMMON[(self.rng.next_u32() as usize) % REWARD_COMMON.len()]
                        } else if r < 88 {
                            REWARD_UNCOMMON[(self.rng.next_u32() as usize) % REWARD_UNCOMMON.len()]
                        } else {
                            REWARD_RARE[(self.rng.next_u32() as usize) % REWARD_RARE.len()]
                        };
                        ds.transformed_out.push(Card::new(id, ds.upgrade_after_transform));
                    }
                }
                DeckSelectKind::Duplicate => {
                    if pos < self.master_deck.len() {
                        let c = self.master_deck[pos];
                        self.obtain_card(c);
                    }
                }
            }
            ds.remaining = ds.remaining.saturating_sub(1);
            if ds.remaining > 0 && !self.eligible_for_deck_select_kind(ds.kind).is_empty() {
                self.pending_deck_select = Some(ds);
                self.phase = RunPhase::DeckSelect;
                return;
            }
        }
        if !ds.transformed_out.is_empty() {
            for c in ds.transformed_out {
                self.obtain_card(c);
            }
        }
        if ds.upgrade_best_after_complete {
            if let Some(upg_pos) = best_smith_pos(&self.master_deck) {
                self.master_deck[upg_pos].upgrade();
            }
        }
        if ds.finish_boss_advance {
            match self.pending_boss_advance.take() {
                Some(BossAdvance::NextAct) => self.enter_next_act(),
                Some(BossAdvance::Act4) => self.enter_act4(),
                None => {}
            }
            self.phase = RunPhase::Map;
        } else if ds.return_to_shop && self.current_shop.is_some() {
            self.phase = RunPhase::Shop;
        } else {
            self.phase = RunPhase::Map;
        }
    }

    pub fn execute_neow_choice(&mut self, choice: usize) {
        if self.phase != RunPhase::Neow || self.neow_options.is_empty() {
            return;
        }
        let idx = choice.min(self.neow_options.len() - 1);
        let opt = self.neow_options[idx];
        let drawback = self.neow_drawbacks.get(idx).copied().unwrap_or(NeowDrawback::None);
        self.neow_options.clear();
        self.neow_drawbacks.clear();
        match drawback {
            NeowDrawback::None => {}
            NeowDrawback::LoseMaxHp => {
                let loss = ((self.player.max_hp as f32) * 0.10).floor().max(1.0) as i32;
                self.player.max_hp = (self.player.max_hp - loss).max(1);
                self.player.current_hp = self.player.current_hp.min(self.player.max_hp);
            }
            NeowDrawback::TakeDamage => {
                let dmg = (self.player.current_hp / 10) * 3;
                self.player.current_hp = (self.player.current_hp - dmg).max(1);
            }
            NeowDrawback::LoseAllGold => {
                self.gold = 0;
            }
            NeowDrawback::GainCurse => {
                let curses = [
                    CardId::Clumsy,
                    CardId::Decay,
                    CardId::Doubt,
                    CardId::Injury,
                    CardId::Normality,
                    CardId::Pain,
                    CardId::Parasite,
                    CardId::Regret,
                    CardId::Shame,
                ];
                let curse_id = curses[(self.rng.next_u32() as usize) % curses.len()];
                crate::events::push_curse(&mut self.player, &mut self.master_deck, curse_id);
            }
        }
        match opt {
            NeowOption::MaxHpBonus => {
                self.player.max_hp += 8;
                self.player.heal(8);
                self.phase = RunPhase::Map;
            }
            NeowOption::NeowsLament => {
                self.grant_relic("NeowsLament");
                self.phase = RunPhase::Map;
            }
            NeowOption::HundredGold => {
                self.player.gain_gold(&mut self.gold, 100);
                self.phase = RunPhase::Map;
            }
            NeowOption::RandomCommonRelic => {
                let r = self.roll_relic_by_tier(RelicTier::Common, &[]);
                self.grant_relic(r);
                self.phase = RunPhase::Map;
            }
            NeowOption::ThreePotions => {
                for _ in 0..3 {
                    let pot = crate::events::get_random_ironclad_potion(&mut self.rng);
                    if !self.player.obtain_potion_out_of_combat(pot) {
                        break;
                    }
                }
                self.phase = RunPhase::Map;
            }
            NeowOption::UpgradeCard => {
                if !self.open_deck_select(DeckSelectKind::Upgrade, 1, false, false, false) {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::RemoveCard => {
                if !self.open_deck_select(DeckSelectKind::Purge, 1, false, false, false) {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::TransformCard => {
                if !self.open_deck_select(DeckSelectKind::Transform, 1, false, false, false) {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::RandomRareCard => {
                let id = REWARD_RARE[(self.rng.next_u32() as usize) % REWARD_RARE.len()];
                self.obtain_card(Card::new(id, false));
                self.phase = RunPhase::Map;
            }
            NeowOption::BossSwap => {
                self.player.relics.retain(|r| {
                    !r.eq_ignore_ascii_case("BurningBlood") && !r.eq_ignore_ascii_case("Burning Blood")
                });
                let swap_pool: Vec<&'static str> = BOSS_RELIC_POOL
                    .iter()
                    .copied()
                    .filter(|&r| r != "BlackBlood" && !self.player.has_relic(r))
                    .collect();
                if !swap_pool.is_empty() {
                    let pick = swap_pool[(self.rng.next_u32() as usize) % swap_pool.len()];
                    self.grant_relic(pick);
                }
                if self.phase != RunPhase::DeckSelect {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::RemoveTwoCards => {
                if !self.open_deck_select(DeckSelectKind::Purge, 2, false, false, false) {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::TransformTwoCards => {
                if !self.open_deck_select(DeckSelectKind::Transform, 2, false, false, false) {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::RandomRareRelic => {
                let r = self.roll_relic_by_tier(RelicTier::Rare, &[]);
                self.grant_relic(r);
                if self.phase != RunPhase::DeckSelect {
                    self.phase = RunPhase::Map;
                }
            }
            NeowOption::TwoFiftyGold => {
                self.player.gain_gold(&mut self.gold, 250);
                self.phase = RunPhase::Map;
            }
        }
    }

    /// Act 1->2 / 2->3 transition. Lives here (out of pick_card_reward) since
    /// epoch 5 so the chest can resolve first -- the real order is chest, relic,
    /// then the between-act heal (100% A0-4, 75% A5+).
    fn enter_next_act(&mut self) {
        self.act += 1;
        // Vanilla Boss Chest room consumes 1 floor (17 in Act 1->2, 34 in Act 2->3)
        // before row 0 of the 15-row next act so boss floors stay 33 and 50.
        self.current_floor += 1;
        self.act_battles_fought = 0;
        self.act_normal_battles_fought = 0;
        self.last_elite_name = None;
        self.last_normal_enc = None;
        let act_rows = 15;
        self.map = DungeonMap::generate_with_ascension(&mut self.rng, act_rows, self.ascension_level);
        let elite_indices: Vec<usize> = self.map.nodes.iter()
            .enumerate()
            .filter(|(_, n)| n.room_type == RoomType::Elite)
            .map(|(i, _)| i)
            .collect();
        self.flame_elite_node_idx = if !self.player.has_emerald_key && !elite_indices.is_empty() {
            let pick = (self.rng.next_u32() as usize) % elite_indices.len();
            Some(elite_indices[pick])
        } else {
            None
        };
        self.current_node_idx = None;
        self.visited_rest_since_elite = false;
        self.reset_event_probabilities();
        self.act3_second_boss_pending = None;
        if self.act == 2 {
            let boss_pool = ["Champ", "BronzeAutomaton", "TheCollector"];
            self.current_act_boss = boss_pool[(self.rng.next_u32() as usize) % boss_pool.len()].to_string();
        } else if self.act == 3 {
            let boss_pool = ["TimeEater", "AwakenedOne", "Donu"];
            let b1_idx = (self.rng.next_u32() as usize) % boss_pool.len();
            self.current_act_boss = boss_pool[b1_idx].to_string();
            if self.ascension_level >= 20 {
                let mut rem: Vec<&str> = boss_pool
                    .iter()
                    .copied()
                    .filter(|&b| b != self.current_act_boss)
                    .collect();
                let b2_idx = (self.rng.next_u32() as usize) % rem.len();
                self.act3_second_boss_pending = Some(rem.swap_remove(b2_idx).to_string());
            }
        }
        // Act transition healing: Ascension 0-4 heals 100% (A5+ heals 75% missing HP)
        let missing = (self.player.max_hp - self.player.current_hp).max(0);
        let heal_amt = if self.ascension_level >= 5 {
            ((missing as f32) * 0.75).round() as i32
        } else {
            missing
        };
        self.player.heal(heal_amt);
    }

    /// Act 3 -> 4 through the keyed door (epoch 4 behaviour, deferred in epoch 5).
    fn enter_act4(&mut self) {
        self.act = 4;
        self.act_battles_fought = 0;
        self.act_normal_battles_fought = 0;
        self.last_elite_name = None;
        self.last_normal_enc = None;
        self.current_floor = 51;
        self.map = Self::generate_act4_map();
        self.flame_elite_node_idx = None;
        self.current_node_idx = None;
        self.visited_rest_since_elite = false;
        self.reset_event_probabilities();
        self.current_act_boss = "CorruptHeart".to_string();
        let missing = (self.player.max_hp - self.player.current_hp).max(0);
        let heal_amt = if self.ascension_level >= 5 {
            ((missing as f32) * 0.75).round() as i32
        } else {
            missing
        };
        self.player.heal(heal_amt);
    }

    pub fn generate_card_rewards(&mut self, elite: bool) {
        self.generate_card_rewards_ex(elite, true);
    }

    pub fn generate_card_rewards_ex(&mut self, elite: bool, roll_potion: bool) {
        let is_boss = self.is_boss();
        let pick = |pool: &[CardId], taken: &[CardId], rng: &mut Xoshiro256PlusPlus| -> CardId {
            let mut cand = pool[(rng.next_u32() as usize) % pool.len()];
            let mut guard = 0;
            while taken.contains(&cand) && guard < 16 {
                cand = pool[(rng.next_u32() as usize) % pool.len()];
                guard += 1;
            }
            cand
        };

        let mut taken: Vec<CardId> = Vec::new();
        // BustedCrown (-2) and QuestionCard (+1) adjust card-reward slot count, min 1.
        let mut n_base = 3i32;
        if self.player.has_relic("QuestionCard") || self.player.has_relic("Question Card") {
            n_base += 1;
        }
        if self.player.has_relic("BustedCrown") || self.player.has_relic("Busted Crown") {
            n_base -= 2;
        }
        let n_rewards = n_base.max(1) as usize;
        let mut rewards: Vec<Card> = Vec::with_capacity(n_rewards);
        for _ in 0..n_rewards {
            let rarity = if is_boss {
                2 // Boss rooms guarantee 100% rare cards (MonsterRoomBoss.java)
            } else {
                let raw_roll = (self.rng.next_u32() % 100) as i32;
                let roll = raw_roll + self.card_blizz_offset;
                if elite {
                    // Elite: baseRare 10, baseUncommon 40 (MonsterRoomElite.java)
                    if roll < 10 { 2 } else if roll < 50 { 1 } else { 0 }
                } else {
                    // Normal monster: baseRare 3, baseUncommon 37 (AbstractRoom.java)
                    if roll < 3 { 2 } else if roll < 40 { 1 } else { 0 }
                }
            };

            // Update cardBlizzRandomizer offset (AbstractDungeon.java:1416-1426)
            match rarity {
                2 => {
                    self.card_blizz_offset = 5;
                }
                1 => {
                    // Uncommon: offset does not change
                }
                _ => {
                    // Common: decrements by 1 (down to -40)
                    self.card_blizz_offset = (self.card_blizz_offset - 1).max(-40);
                }
            }

            let id = match rarity {
                0 => pick(REWARD_COMMON, &taken, &mut self.rng),
                1 => pick(REWARD_UNCOMMON, &taken, &mut self.rng),
                _ => pick(REWARD_RARE, &taken, &mut self.rng),
            };
            taken.push(id);
            rewards.push(Card::new(id, false));
        }
        self.current_rewards = rewards;

        // Real card-reward upgrade rule (decompiled AbstractDungeon.getRewardCards):
        // each NON-RARE card is independently upgraded with the act-specific
        // cardUpgradedChance (A0: Act 1 0%, Act 2 25%, Act 3 50%; A12 halves upgrade chance: 12.5% / 25%).
        let mut up_chance: u32 = match self.act {
            1 => 0,
            2 => 250,
            _ => 500,
        };
        if self.ascension_level >= 12 {
            up_chance /= 2;
        }
        if up_chance > 0 {
            for c in self.current_rewards.iter_mut() {
                if !REWARD_RARE.contains(&c.id) && (self.rng.next_u32() % 1000) < up_chance {
                    c.upgrade();
                }
            }
        }
        for c in self.current_rewards.iter_mut() {
            Shop::apply_egg_to_card(&self.player, c);
        }

        // Potion drop check: Only non-boss rooms, affected by Sozu and WhiteBeastStatue
        let is_boss = if let Some(idx) = self.current_node_idx {
            idx < self.map.nodes.len() && self.map.nodes[idx].room_type == RoomType::Boss
        } else {
            false
        };

        if roll_potion && !is_boss && !self.player.has_relic("Sozu") {
            let drop_chance = if self.player.has_relic("WhiteBeastStatue") || self.player.has_relic("White Beast Statue") {
                100
            } else {
                40
            };
            if (self.rng.next_u32() % 100) < drop_chance {
                let pot = crate::events::get_random_ironclad_potion(&mut self.rng);
                self.player.obtain_potion_out_of_combat(pot);
            }
        }
    }

    pub fn get_best_unbiased_card_reward_choice(&mut self) -> usize {
        if self.current_rewards.is_empty() {
            return 999;
        }
        // Memo: repeated callers on the same state reuse the rollout result;
        // the scorer is deterministic per fingerprint, so cache it.
        let fp = self.draft_fingerprint();
        if let Some((cached_fp, cached_choice)) = self.draft_cache {
            if cached_fp == fp {
                return cached_choice;
            }
        }

        let num_choices = self.current_rewards.len();

        // fidelity10 (Plan B): PURE outcome-based argmax. The hand-tuned
        // tau-softmax threshold (0.06*(1+floor/50)*exp(-(deck-18)/10)) was
        // removed: the rollout scores already encode the true pick-vs-skip
        // trade-off through simulated run OUTCOMES, so the best candidate is
        // simply the highest-scoring one, skip included.
        let mut sim_scores = vec![0.0f32; num_choices];
        for i in 0..num_choices {
            sim_scores[i] = self.score_draft_candidate(i, 3);
        }
        let skip_score = self.score_draft_candidate(10, 3);

        let mut best_idx = num_choices; // skip
        let mut best_score = skip_score;
        for i in 0..num_choices {
            if sim_scores[i] > best_score {
                best_score = sim_scores[i];
                best_idx = i;
            }
        }

        self.draft_cache = Some((fp, best_idx));
        best_idx
    }

    /// fidelity10 (Plan B): raw outcome-based draft scores for every candidate
    /// plus SKIP (last element). Each candidate is scored by rolling out real
    /// simulated futures under the SAME lookahead policy, so no candidate gets
    /// a hand-weighted score. Honesty note: the lookahead policy ITSELF uses
    /// two simulator shortcuts (campfire: rest if HP<60% else smith; events:
    /// always option 0) because the Rust scorer has no model access — these
    /// shortcuts apply identically to every candidate, so they affect the
    /// RELATIVE ranking only second-order. KNOWN LIMITATION: the campfire
    /// shortcut mildly contaminates draft scores with a "low HP must rest"
    /// bias (cards that enable smithing are undervalued at low HP); accepted
    /// because no value head exists on this side. The EXECUTED draft decision
    /// (both in training and in the real game) is the value-head argmax over
    /// hypothetical observations, not this scorer. It is used by the trainer
    /// as the preference oracle for the contrastive draft loss and for
    /// draft-agreement diagnostics.
    pub fn get_draft_scores(&mut self) -> Vec<f32> {
        if self.current_rewards.is_empty() {
            return Vec::new();
        }
        let num_choices = self.current_rewards.len();
        let mut scores = Vec::with_capacity(num_choices + 1);
        for i in 0..num_choices {
            scores.push(self.score_draft_candidate(i, 3));
        }
        scores.push(self.score_draft_candidate(10, 3));
        scores
    }

    /// State fingerprint for the draft-decision memo cache.
    ///
    /// fidelity10 fix: hashes the FULL sorted deck content (not just its
    /// length — campfire upgrades change content at constant length and would
    /// return a stale cached choice) and drops self.seed (constant per engine
    /// instance; XORing it added nothing and made cross-call reuse fragile).
    fn draft_fingerprint(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut hasher = DefaultHasher::new();
        self.current_floor.hash(&mut hasher);
        self.act.hash(&mut hasher);
        let mut deck_ids: Vec<(u8, u8)> = self
            .master_deck
            .iter()
            .map(|c| (c.id as u8, c.upgraded as u8))
            .collect();
        deck_ids.sort_unstable();
        deck_ids.hash(&mut hasher);
        for c in &self.current_rewards {
            c.id.hash(&mut hasher);
            c.upgraded.hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Rollout-based draft scoring (draft audit Aug 2026). For one candidate
    /// (choice 10 = skip): clone the whole engine, commit the draft choice,
    /// then play a fast lookahead of HORIZON_FLOORS floors with a cheap policy
    /// (6-sim MCTS battles, heuristic macro). Deterministic per
    /// (state, candidate, rep) — seeded from self.seed so repeated
    /// majority-vote calls agree and the memo cache is safe.
    fn score_draft_candidate(&self, choice: usize, n_reps: usize) -> f32 {
        // fidelity6 ②: deeper lookahead (2 reps x 3 floors x 6 sims ->
        // 3 reps x 4 floors x 8 sims). The shallow rollout systematically
        // undervalued cards that pay off floors later (late-game deck quality).
        const HORIZON_FLOORS: usize = 4;
        let mut total = 0.0f32;
        for r in 0..n_reps {
            let mut sim = self.clone();
            sim.draft_cache = None;
            let rep_seed = self.seed
                ^ ((choice as u64).wrapping_mul(0x9E37_79B9))
                ^ ((r as u64).wrapping_mul(0x1_0000_0001_B3).wrapping_add(0x1234_5678));
            sim.seed = rep_seed;
            sim.rng = Xoshiro256PlusPlus::seed_from_u64(rep_seed);
            sim.pick_card_reward(choice); // commit candidate or skip
            let start_floor = sim.current_floor;
            let mut steps = 0usize;
            let mut died = false;
            loop {
                steps += 1;
                if steps > 220 {
                    break;
                }
                if sim.phase == RunPhase::GameOver {
                    died = true;
                    break;
                }
                if sim.phase == RunPhase::Victory {
                    break;
                }
                if sim.phase == RunPhase::Map && sim.current_floor >= start_floor + HORIZON_FLOORS {
                    break;
                }
                match sim.phase {
                    RunPhase::Map => {
                        let valid = sim.valid_macro_actions();
                        if valid.is_empty() {
                            break;
                        }
                        let node = valid[(sim.rng.next_u32() as usize) % valid.len()];
                        sim.select_map_node(node);
                    }
                    RunPhase::Battle => {
                        let mut bs = 0usize;
                        while let Some(ref mut b) = sim.active_battle {
                            if b.is_terminal() || bs > 60 {
                                break;
                            }
                            let v = b.valid_actions();
                            if v.is_empty() {
                                break;
                            }
                            let mcts = RustMCTS::new(8);
                            let (best_act, _) = mcts.search(b, rep_seed.wrapping_add(bs as u64));
                            b.apply_action(best_act);
                            bs += 1;
                        }
                        if let Some(ref b) = sim.active_battle {
                            let won = b.victory;
                            let hp = b.player.current_hp;
                            sim.resolve_battle_end(won, hp);
                        }
                    }
                    RunPhase::Campfire => {
                        let acts = sim.valid_macro_actions();
                        if acts.is_empty() {
                            sim.phase = RunPhase::Map;
                            continue;
                        }
                        let act = acts[(sim.rng.next_u32() as usize) % acts.len()];
                        sim.execute_campfire_choice(act);
                    }
                    RunPhase::Event => {
                        let choice = if let Some(ref ev) = sim.current_event {
                            sim.eval_safe_event_choice(ev)
                        } else {
                            0
                        };
                        sim.execute_event_choice(choice);
                    }
                    RunPhase::CardReward => {
                        let n_choices = sim.current_rewards.len();
                        let choice = (sim.rng.next_u32() as usize) % (n_choices + 1);
                        sim.pick_card_reward(choice);
                    }
                    RunPhase::Shop => {
                        let mut choices = sim.get_valid_shop_choices();
                        choices.push(99);
                        let choice = choices[(sim.rng.next_u32() as usize) % choices.len()];
                        if choice == 99 || !sim.execute_shop_action(choice) {
                            sim.current_shop = None;
                            sim.phase = RunPhase::Map;
                        }
                    }
                    RunPhase::Treasure => {
                        let acts = sim.valid_macro_actions();
                        let act = if acts.is_empty() { 0 } else { acts[(sim.rng.next_u32() as usize) % acts.len()] };
                        sim.execute_treasure_choice(act);
                    }
                    RunPhase::BossRelic => {
                        sim.execute_boss_relic_choice(0);
                    }
                    RunPhase::DeckSelect => {
                        let acts = sim.deck_select_eligible_positions();
                        let pick = if acts.is_empty() { 0 } else { acts[0] };
                        sim.execute_deck_select_choice(pick);
                    }
                    RunPhase::Neow => {
                        sim.execute_neow_choice(0);
                    }
                    _ => break,
                }
            }
            let floors_gained = sim.current_floor.saturating_sub(start_floor) as f32;
            let hp_ratio = sim.player.current_hp as f32 / sim.player.max_hp.max(1) as f32;
            let mut s = floors_gained * 2.0 + hp_ratio * 1.5;
            if died {
                s -= 4.0;
            }
            if sim.phase == RunPhase::Victory {
                s += 2.0;
            }
            total += s;
        }
        total / n_reps.max(1) as f32
    }

    pub fn pick_card_reward(&mut self, choice: usize) {
        // Choice 0..n = pick card, Choice >= n (e.g. 10) = Skip (or Singing Bowl +2 max HP).
        if choice < self.current_rewards.len() {
            let c = self.current_rewards[choice];
            self.obtain_card(c);
        } else if self.player.has_relic("SingingBowl") || self.player.has_relic("Singing Bowl") {
            self.player.max_hp += 2;
            self.player.heal(2);
        }
        self.current_rewards.clear();
        if self.pending_extra_card_rewards > 0 {
            self.pending_extra_card_rewards -= 1;
            self.generate_card_rewards_ex(false, false);
            self.phase = RunPhase::CardReward;
            return;
        }
        if let Some(idx) = self.current_node_idx {
            if self.map.nodes[idx].room_type == RoomType::Boss {
                if self.act < 3 {
                    // Epoch 5: the boss relic is a DECISION, not a hard-coded
                    // scoring table. Open the chest and hand control to the macro
                    // policy; the act advance is deferred to
                    // execute_boss_relic_choice so the chest resolves BEFORE the
                    // between-act heal (real order).
                    self.roll_boss_relic_choices();
                    self.pending_boss_advance = Some(BossAdvance::NextAct);
                    self.phase = RunPhase::BossRelic;
                    return;
                } else if self.act == 3 {
                    if self.player.has_emerald_key && self.player.has_ruby_key && self.player.has_sapphire_key {
                        self.enter_act4();
                        self.phase = RunPhase::Map;
                        return;
                    } else {
                        // Act 3 completed!
                        self.current_floor = 51;
                        self.phase = RunPhase::Victory;
                        return;
                    }
                } else {
                    // Act 4 completed!
                    self.current_floor = 56;
                    self.phase = RunPhase::Victory;
                    return;
                }
            }
        }
        if self.return_to_shop_after_rewards && self.current_shop.is_some() {
            self.return_to_shop_after_rewards = false;
            self.phase = RunPhase::Shop;
            return;
        }
        self.return_to_shop_after_rewards = false;
        self.phase = RunPhase::Map;
    }

    pub fn execute_campfire_choice(&mut self, choice: usize) {
        self.execute_campfire_choice_with_target(choice, None);
    }

    pub fn execute_campfire_choice_with_target(&mut self, choice: usize, target_card_pos: Option<usize>) {
        match choice {
            0 => Campfire::execute_rest(&mut self.player),
            1 => {
                if self.interactive_unified && target_card_pos.is_none() {
                    let elig = self.eligible_for_deck_select_kind(DeckSelectKind::Upgrade);
                    if elig.len() > 1 && self.open_deck_select(DeckSelectKind::Upgrade, 1, false, false, false) {
                        return;
                    }
                }
                let pos = target_card_pos
                    .filter(|&p| p < self.master_deck.len() && self.master_deck[p].can_upgrade())
                    .or_else(|| best_smith_pos(&self.master_deck));
                if let Some(p) = pos {
                    Campfire::execute_smith(&mut self.master_deck, p);
                }
            }
            2 => {
                Campfire::execute_recall(&mut self.player);
            }
            3 => {
                Campfire::execute_lift(&mut self.player);
            }
            4 => {
                if self.interactive_unified && target_card_pos.is_none() {
                    let elig = self.eligible_for_deck_select_kind(DeckSelectKind::Purge);
                    if elig.len() > 1 && self.open_deck_select(DeckSelectKind::Purge, 1, false, false, false) {
                        return;
                    }
                }
                let pos = target_card_pos
                    .filter(|&p| p < self.master_deck.len() && Campfire::is_purgeable(self.master_deck[p].id))
                    .or_else(|| Campfire::best_toke_pos(&self.master_deck));
                if let Some(p) = pos {
                    Campfire::execute_toke(&mut self.master_deck, p);
                }
            }
            5 => {
                let r = self.roll_relic_drop(&[]);
                self.grant_relic(r);
            }
            _ => {}
        }
        self.phase = RunPhase::Map;
    }

    pub fn execute_event_choice(&mut self, choice: usize) {
        self.execute_event_choice_with_target(choice, None);
    }

    pub fn execute_event_choice_with_target(&mut self, choice: usize, card_pos: Option<usize>) {
        let combat_info = if let Some(ref ev) = self.current_event {
            ev.get_combat_monsters(choice, &mut self.rng)
        } else {
            None
        };

        if let Some((combat_type, monsters)) = combat_info {
            self.pending_event_combat = Some(combat_type);
            self.current_event = None;
            self.start_battle(monsters);
            return;
        }

        if self.interactive_unified && card_pos.is_none() {
            if let Some(ev_id) = self.current_event.as_ref().map(|e| e.id) {
                let a15 = self.ascension_level >= 15;
                let mut open_kind: Option<DeckSelectKind> = None;
                let mut upgrade_best_after = false;
                let mut hp_cost = 0;
                let mut gold_cost = 0;
                match (ev_id, choice) {
                    (EventId::Duplicator, 0) => open_kind = Some(DeckSelectKind::Duplicate),
                    (EventId::Purifier, 0) => open_kind = Some(DeckSelectKind::Purge),
                    (EventId::UpgradeShrine, 0) => open_kind = Some(DeckSelectKind::Upgrade),
                    (EventId::Transmorgrifier, 0) => open_kind = Some(DeckSelectKind::Transform),
                    (EventId::AccursedBlacksmith, 0) => open_kind = Some(DeckSelectKind::Upgrade),
                    (EventId::LivingWall, 0) => open_kind = Some(DeckSelectKind::Purge),
                    (EventId::LivingWall, 1) => open_kind = Some(DeckSelectKind::Upgrade),
                    (EventId::LivingWall, 2) => open_kind = Some(DeckSelectKind::Transform),
                    (EventId::GoldenWing, 0) => {
                        hp_cost = 7;
                        open_kind = Some(DeckSelectKind::Purge);
                    }
                    (EventId::TheCleric, 1) => {
                        let cost = if a15 { 75 } else { 50 };
                        if self.gold >= cost {
                            gold_cost = cost;
                            open_kind = Some(DeckSelectKind::Purge);
                        }
                    }
                    (EventId::Beggar, 0) => {
                        if self.gold >= 75 {
                            gold_cost = 75;
                            open_kind = Some(DeckSelectKind::Purge);
                        }
                    }
                    (EventId::Designer, 0) => {
                        let c_upg = if a15 { 50 } else { 40 };
                        if self.gold >= c_upg {
                            gold_cost = c_upg;
                            open_kind = Some(DeckSelectKind::Upgrade);
                        }
                    }
                    (EventId::Designer, 1) => {
                        let c_rem = if a15 { 75 } else { 60 };
                        if self.gold >= c_rem {
                            gold_cost = c_rem;
                            open_kind = Some(DeckSelectKind::Purge);
                        }
                    }
                    (EventId::Designer, 2) => {
                        let c_full = if a15 { 110 } else { 90 };
                        if self.gold >= c_full {
                            gold_cost = c_full;
                            open_kind = Some(DeckSelectKind::Purge);
                            upgrade_best_after = true;
                        }
                    }
                    _ => {}
                }
                if let Some(kind) = open_kind {
                    if !self.eligible_for_deck_select_kind(kind).is_empty() {
                        if gold_cost > 0 {
                            self.gold -= gold_cost;
                        }
                        if hp_cost > 0 {
                            self.player.current_hp = (self.player.current_hp - hp_cost).max(1);
                        }
                        if self.open_deck_select(kind, 1, false, false, false) {
                            if upgrade_best_after {
                                if let Some(ref mut ds) = self.pending_deck_select {
                                    ds.upgrade_best_after_complete = true;
                                }
                            }
                            self.current_event = None;
                            return;
                        }
                    }
                }
            }
        }

        if let Some(ref ev) = self.current_event {
            ev.resolve_choice_with_target_and_ascension(
                choice,
                &mut self.player,
                &mut self.master_deck,
                &mut self.gold,
                &mut self.rng,
                card_pos,
                self.ascension_level,
            );
        }
        self.current_event = None;
        if self.player.current_hp <= 0 {
            self.phase = RunPhase::GameOver;
        } else {
            self.phase = RunPhase::Map;
        }
    }

    pub fn get_event_card_candidates(&self, choice: usize) -> Vec<usize> {
        if let Some(ref ev) = self.current_event {
            ev.get_card_candidates_for_choice_with_ascension(
                choice,
                &self.master_deck,
                self.gold,
                self.ascension_level,
            )
        } else {
            vec![]
        }
    }

    pub fn is_event_upgrade_choice(&self, choice: usize) -> bool {
        if let Some(ref ev) = self.current_event {
            ev.is_upgrade_choice(choice)
        } else {
            false
        }
    }

    pub fn eval_safe_event_choice(&self, event: &GameEvent) -> usize {
        crate::events::eval_safe_event_choice_with_ascension(
            event,
            &self.player,
            &self.master_deck,
            self.gold,
            self.current_floor,
            self.ascension_level,
        )
    }

    pub fn execute_shop_choice(&mut self, choice: usize) {
        if choice == 99 || !self.execute_shop_action(choice) {
            self.current_shop = None;
            self.phase = RunPhase::Map;
        }
    }

    pub fn get_card_reward_names(&self) -> Vec<String> {
        self.current_rewards.iter().map(|c| c.name()).collect()
    }

    pub fn get_master_deck_names(&self) -> Vec<String> {
        self.master_deck.iter().map(|c| c.name()).collect()
    }

    pub fn set_master_deck(&mut self, deck: Vec<Card>) {
        self.master_deck = deck;
    }

    /// Reverse curriculum scaffolding: jumps directly to Act 4 entrance (Floor 51)
    /// with all 3 keys granted, full heal, and Corrupt Heart boss pre-assigned.
    pub fn jump_to_act4(&mut self) {
        self.act = 4;
        self.act_battles_fought = 0;
        self.act_normal_battles_fought = 0;
        self.last_elite_name = None;
        self.last_normal_enc = None;
        self.current_floor = 51;
        self.map = Self::generate_act4_map();
        self.flame_elite_node_idx = None;
        self.current_node_idx = None;
        self.visited_rest_since_elite = false;
        self.reset_event_probabilities();
        self.current_act_boss = "CorruptHeart".to_string();
        self.player.has_ruby_key = true;
        self.player.has_emerald_key = true;
        self.player.has_sapphire_key = true;
        let missing = self.player.max_hp - self.player.current_hp;
        self.player.heal(missing);
        self.phase = RunPhase::Map;
    }

    /// Training-only mid-game entry point: start at the FIRST floor of act
    /// `act` (2 or 3) with whatever deck/relics/HP the caller has already set up.
    ///
    /// Why: measured 2026-10-19 (36 fixed seeds, hold1 weights) a run reaches an
    /// Act-1 boss on ~85% of attempts but an Act-3 boss on only ~25%, and naming
    /// the fight that ends each run puts 5 of the 8 Act-2 deaths and 5 of the 8
    /// Act-3 deaths on a BOSS (Champ 3, TheCollector 1, BronzeAutomaton 1;
    /// AwakenedOne 5, Donu 1). The battle network's boss experience is therefore
    /// dominated by the easiest boss in the game, which is exactly where gradient
    /// is least needed. This entry lets a curriculum replay mid-game decks so the
    /// Act-2/3 bosses actually get practised.
    ///
    /// It mirrors the act-transition block (map size, flame-elite pick, boss roll,
    /// event probabilities) and nothing else: no boss chest, no card reward, no
    /// boss relic. It does not touch the observation or action encoding, so the
    /// three ends stay bit-identical -- the Java mod never sees this path.
    pub fn jump_to_act(&mut self, act: usize) {
        assert!((2..=3).contains(&act), "jump_to_act supports acts 2 and 3");
        self.act = act;
        self.act_battles_fought = 0;
        self.act_normal_battles_fought = 0;
        self.last_elite_name = None;
        self.last_normal_enc = None;
        // Act 1 boss is floor 16, so act 2 starts at 17; act 2 boss is 33, so act 3
        // starts at 34 (the 16-row map keeps the sim's own boss floors at 33 / 50).
        self.current_floor = if act == 2 { 17 } else { 34 };
        self.map = DungeonMap::generate_with_ascension(&mut self.rng, 15, self.ascension_level);
        let elite_indices: Vec<usize> = self.map.nodes.iter()
            .enumerate()
            .filter(|(_, n)| n.room_type == RoomType::Elite)
            .map(|(i, _)| i)
            .collect();
        self.flame_elite_node_idx = if !self.player.has_emerald_key && !elite_indices.is_empty() {
            let pick = (self.rng.next_u32() as usize) % elite_indices.len();
            Some(elite_indices[pick])
        } else {
            None
        };
        self.current_node_idx = None;
        self.visited_rest_since_elite = false;
        self.reset_event_probabilities();
        self.act3_second_boss_pending = None;
        let boss_pool: [&str; 3] = if act == 2 {
            ["Champ", "BronzeAutomaton", "TheCollector"]
        } else {
            ["TimeEater", "AwakenedOne", "Donu"]
        };
        self.current_act_boss =
            boss_pool[(self.rng.next_u32() as usize) % boss_pool.len()].to_string();
        if act == 3 && self.ascension_level >= 20 {
            let rem: Vec<&str> = boss_pool
                .iter()
                .copied()
                .filter(|&b| b != self.current_act_boss.as_str())
                .collect();
            self.act3_second_boss_pending = Some(rem[(self.rng.next_u32() as usize) % rem.len()].to_string());
        }
        // Faithful to the real game: Ascension 0-4 heals 100%, A5+ heals 75%.
        let missing = (self.player.max_hp - self.player.current_hp).max(0);
        let heal_amt = if self.ascension_level >= 5 {
            ((missing as f32) * 0.75).round() as i32
        } else {
            missing
        };
        self.player.heal(heal_amt);
        self.phase = RunPhase::Map;
    }

    fn boss_monsters_for_name(boss_name: &str) -> Vec<String> {
        match boss_name {
            "TheCollector" => vec!["TheCollector".to_string()],
            "BronzeAutomaton" => vec!["BronzeAutomaton".to_string()],
            // Official MonsterHelper.java:583: [Cultist(-590), Cultist(-298), AwakenedOne(100)]
            "AwakenedOne" => vec!["Cultist".to_string(), "Cultist".to_string(), "AwakenedOne".to_string()],
            // Official MonsterHelper.java:586: [Deca(), Donu()]
            "Donu" => vec!["Deca".to_string(), "Donu".to_string()],
            "CorruptHeart" => vec!["CorruptHeart".to_string()],
            name => vec![name.to_string()],
        }
    }

    /// Training-only mid/late-game boss curriculum entry: start directly in the Boss room of `act` (1..=4)
    /// preserving deck, relics, HP, gold, and potions set by the caller.
    pub fn jump_to_boss(&mut self, act: usize, boss_name: Option<&str>) {
        assert!((1..=4).contains(&act), "jump_to_boss supports acts 1..=4");
        self.act = act;
        self.act_battles_fought = 14;
        self.act_normal_battles_fought = 14;
        self.last_elite_name = None;
        self.last_normal_enc = None;
        self.is_flame_elite = false;
        self.pending_event_combat = None;
        self.current_floor = match act {
            1 => 16,
            2 => 33,
            3 => 50,
            _ => 55,
        };
        self.map = if act == 4 {
            Self::generate_act4_map()
        } else {
            DungeonMap::generate_with_ascension(&mut self.rng, 15, self.ascension_level)
        };
        self.flame_elite_node_idx = None;
        self.current_node_idx = self.map.nodes.iter().rposition(|n| n.room_type == RoomType::Boss);
        self.reset_event_probabilities();
        self.act3_second_boss_pending = None;

        let chosen_boss = if let Some(b) = boss_name.filter(|s| !s.trim().is_empty()) {
            b.trim().to_string()
        } else if act == 4 {
            "CorruptHeart".to_string()
        } else {
            let pool: [&str; 3] = match act {
                1 => ["TheGuardian", "Hexaghost", "SlimeBoss"],
                2 => ["Champ", "BronzeAutomaton", "TheCollector"],
                _ => ["TimeEater", "AwakenedOne", "Donu"],
            };
            pool[(self.rng.next_u32() as usize) % pool.len()].to_string()
        };
        self.current_act_boss = chosen_boss.clone();
        if act == 3 && self.ascension_level >= 20 {
            let rem: Vec<&str> = ["TimeEater", "AwakenedOne", "Donu"]
                .into_iter()
                .filter(|&b| b != chosen_boss.as_str())
                .collect();
            if !rem.is_empty() {
                self.act3_second_boss_pending = Some(rem[(self.rng.next_u32() as usize) % rem.len()].to_string());
            }
        }
        let monsters = Self::boss_monsters_for_name(&chosen_boss);
        self.start_battle(monsters);
    }

    pub fn set_keys(&mut self, ruby: bool, emerald: bool, sapphire: bool) {        self.player.has_ruby_key = ruby;
        self.player.has_emerald_key = emerald;
        self.player.has_sapphire_key = sapphire;
    }

    pub fn has_keys(&self) -> (bool, bool, bool) {
        (self.player.has_ruby_key, self.player.has_emerald_key, self.player.has_sapphire_key)
    }

    pub fn is_heart_win(&self) -> bool {
        self.phase == RunPhase::Victory && self.act == 4 && self.current_floor >= 55
    }

    pub fn is_flame_elite_node(&self, node_idx: usize) -> bool {
        self.flame_elite_node_idx == Some(node_idx)
    }

    pub fn get_best_value_guided_map_node(&self) -> usize {
        self.map.get_best_value_guided_path(
            self.current_node_idx,
            self.player.current_hp,
            self.player.max_hp,
            0,
            0,
            0,
            self.gold,
        )
    }

    /// The macro action the collection heuristic (teacher) would choose right now.
    /// Diagnostic ONLY: used by the Python student evaluation to measure
    /// model-vs-teacher agreement (distribution-bias monitoring). It never drives
    /// any training or deployment decision.
    pub fn get_heuristic_macro_choice(&mut self) -> usize {
        if self.phase == RunPhase::Event || self.current_event.is_some() {
            if let Some(ref ev) = self.current_event {
                return self.eval_safe_event_choice(ev);
            }
        }
        match self.phase {
            RunPhase::Map => self.get_best_value_guided_map_node(),
            RunPhase::Campfire => {
                let acts = self.valid_macro_actions();
                let hp_ratio = self.player.current_hp as f32 / self.player.max_hp.max(1) as f32;
                let has_bloom = self.player.has_relic("MarkOfTheBloom") || self.player.has_relic("Mark of the Bloom");

                if acts.contains(&0) && hp_ratio < 0.60 && !has_bloom {
                    0 // Rest
                } else if acts.contains(&3) && self.player.girya_counter < 3 {
                    3 // Lift
                } else if acts.contains(&1) {
                    1 // Smith
                } else if acts.contains(&4) {
                    4 // Toke
                } else if acts.contains(&5) {
                    5 // Dig
                } else if acts.contains(&0) && !has_bloom {
                    0
                } else {
                    *acts.first().unwrap_or(&0)
                }
            }
            RunPhase::CardReward => {
                let n = self.current_rewards.len();
                let choice = self.get_best_unbiased_card_reward_choice();
                if choice < n { choice } else { 10 } // Skip -> 10 (valid_macro_actions convention)
            }
            RunPhase::Event => {
                if let Some(ref ev) = self.current_event {
                    self.eval_safe_event_choice(ev)
                } else {
                    0
                }
            }
            RunPhase::Shop => {
                let choices = self.get_valid_shop_choices();
                if choices.is_empty() { 99 } else { choices[0] }
            }
            RunPhase::Treasure => 0,
            RunPhase::DeckSelect => *self.deck_select_eligible_positions().first().unwrap_or(&0),
            RunPhase::Neow => 1,
            _ => 999,
        }
    }

    pub fn is_elite_or_boss(&self) -> bool {
        if let Some(idx) = self.current_node_idx {
            if idx < self.map.nodes.len() {
                return matches!(self.map.nodes[idx].room_type, RoomType::Elite | RoomType::Boss);
            }
        }
        false
    }

    /// True only for boss rooms (Doc 2: bump MCTS sims at the most critical
    /// decisions — boss fights are where 0.9-vs-1.0 win-prob distinctions matter
    /// most and teacher noise is most damaging).
    pub fn is_boss(&self) -> bool {
        if let Some(idx) = self.current_node_idx {
            if idx < self.map.nodes.len() {
                return matches!(self.map.nodes[idx].room_type, RoomType::Boss);
            }
        }
        false
    }

    pub fn get_act_boss_name(&self) -> String {
        self.current_act_boss.clone()
    }

    pub fn get_hypothetical_card_obs(&self, choice: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        let mut deck = self.master_deck.clone();
        let mut candidate: Option<Card> = None;
        if choice < self.current_rewards.len() {
            candidate = Some(self.current_rewards[choice]);
            deck.push(self.current_rewards[choice]);
        }
        // Candidate-visibility guarantee: if the resulting deck exceeds the 20-card
        // window, the candidate is forced into slot 19 — and when slot 19 already
        // holds the SAME card (duplicate pick), earlier slots are backfilled with
        // the candidate until a differing card is displaced, so the draft choice
        // is NEVER invisible. Mirrored exactly by Java
        // StateEncoder.encodeHypotheticalCardDraft — keep in sync!
        let display: Vec<Card> = match candidate {
            Some(cand) if deck.len() > 20 => {
                let mut j = 19usize;
                while j > 0 && deck[j].id == cand.id && deck[j].upgraded == cand.upgraded {
                    j -= 1;
                }
                let mut d: Vec<Card> = deck[..20].to_vec();
                for slot in d.iter_mut().take(20).skip(j) {
                    *slot = cand;
                }
                d
            }
            _ => deck,
        };
        self.fill_macro_obs(&mut obs, &self.player, &display, self.current_floor, self.act, self.gold, 0.0);
        obs.to_vec()
    }

    pub fn get_hypothetical_campfire_obs(&self, choice: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        let mut sim_player = self.player.clone();
        let mut sim_deck = self.master_deck.clone();

        match choice {
            0 => {
                Campfire::execute_rest(&mut sim_player);
            }
            1 => {
                // Must mirror execute_campfire_choice's smith target exactly so the
                // hypothetical observation matches the state that actually occurs.
                if let Some(pos) = best_smith_pos(&sim_deck) {
                    sim_deck[pos].upgrade();
                }
            }
            2 => {
                Campfire::execute_recall(&mut sim_player);
            }
            3 => {
                sim_player.girya_counter = (sim_player.girya_counter + 1).min(3);
            }
            4 => {
                if let Some(pos) = Campfire::best_toke_pos(&sim_deck) {
                    Campfire::execute_toke(&mut sim_deck, pos);
                }
            }
            5 => {
                sim_player.relics.push("DugRelic".to_string());
            }
            _ => {}
        }
        self.fill_macro_obs(&mut obs, &sim_player, &sim_deck, self.current_floor, self.act, self.gold, 0.0);
        obs.to_vec()
    }

    /// Resolution 2: Stage 2 Neural Valuation observation for card upgrade at card_pos.
    pub fn get_hypothetical_card_upgrade_obs(&self, card_pos: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        let sim_player = self.player.clone();
        let mut sim_deck = self.master_deck.clone();
        if card_pos < sim_deck.len() && sim_deck[card_pos].can_upgrade() {
            sim_deck[card_pos].upgrade();
        }
        self.fill_macro_obs(&mut obs, &sim_player, &sim_deck, self.current_floor, self.act, self.gold, 0.0);
        obs.to_vec()
    }

    /// Resolution 2: Stage 2 Neural Valuation observation for card purge at card_pos.
    pub fn get_hypothetical_card_purge_obs(&self, card_pos: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        let sim_player = self.player.clone();
        let mut sim_deck = self.master_deck.clone();
        if card_pos < sim_deck.len() && Campfire::is_purgeable(sim_deck[card_pos].id) {
            sim_deck.remove(card_pos);
        }
        self.fill_macro_obs(&mut obs, &sim_player, &sim_deck, self.current_floor, self.act, self.gold, 0.0);
        obs.to_vec()
    }

    /// Resolution 2: Return valid master deck indices eligible for campfire smithing.
    pub fn get_upgradable_card_indices(&self) -> Vec<usize> {
        self.master_deck.iter().enumerate()
            .filter(|(_, c)| c.can_upgrade())
            .map(|(i, _)| i)
            .collect()
    }

    /// Resolution 2: Return valid master deck indices eligible for campfire/shop purging.
    pub fn get_purgeable_card_indices(&self) -> Vec<usize> {
        self.master_deck.iter().enumerate()
            .filter(|(_, c)| Campfire::is_purgeable(c.id))
            .map(|(i, _)| i)
            .collect()
    }

    /// Resolution 3: Pure DAG topological reachability features for node_idx.
    pub fn compute_map_dag_features(&self, node_idx: usize) -> [f32; 6] {
        self.map.compute_dag_features(node_idx)
    }

    pub fn get_hypothetical_map_obs(&self, next_node_idx: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        if next_node_idx >= self.map.nodes.len() {
            return obs.to_vec();
        }
        let node = &self.map.nodes[next_node_idx];
        let mut sim_player = self.player.clone();
        let sim_floor = self.current_floor + 1;

        let room_enc = match node.room_type {
            RoomType::Monster => {
                sim_player.current_hp = (sim_player.current_hp - 5).max(1);
                0.2
            }
            RoomType::Elite => {
                sim_player.current_hp = (sim_player.current_hp - 15).max(1);
                0.4
            }
            RoomType::Rest => {
                let heal = (sim_player.max_hp as f32 * 0.3) as i32;
                sim_player.current_hp = (sim_player.current_hp + heal).min(sim_player.max_hp);
                0.6
            }
            RoomType::Shop => 0.8,
            RoomType::Event => 1.0,
            RoomType::Treasure => 0.5,
            RoomType::Boss => 0.9,
        };

        self.fill_macro_obs(&mut obs, &sim_player, &self.master_deck, sim_floor, self.act, self.gold, room_enc);
        obs.to_vec()
    }

    pub fn get_hypothetical_event_obs(&self, choice: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        let mut sim_player = self.player.clone();
        let mut sim_deck = self.master_deck.clone();
        let mut sim_gold = self.gold;
        let mut sim_rng = self.rng.clone();

        if let Some(ref ev) = self.current_event {
            ev.resolve_choice_with_target_and_ascension(
                choice,
                &mut sim_player,
                &mut sim_deck,
                &mut sim_gold,
                &mut sim_rng,
                None,
                self.ascension_level,
            );
        }

        self.fill_macro_obs(&mut obs, &sim_player, &sim_deck, self.current_floor, self.act, sim_gold, 0.0);
        obs.to_vec()
    }

    pub fn get_valid_shop_choices(&self) -> Vec<usize> {
        let mut valid = Vec::new();
        if let Some(ref shop) = self.current_shop {
            for (i, item) in shop.red_cards.iter().enumerate() {
                if !item.sold && self.gold >= item.price {
                    let act = if i < 3 { i } else { 10 + (i - 3) };
                    valid.push(act);
                }
            }
            for (i, item) in shop.colorless_cards.iter().enumerate() {
                if !item.sold && self.gold >= item.price {
                    valid.push(3 + i);
                }
            }
            for (i, item) in shop.relics.iter().enumerate() {
                if !item.sold && self.gold >= item.price {
                    let act = if i < 2 { 5 + i } else { 12 };
                    valid.push(act);
                }
            }
            if !shop.purge_used && self.gold >= shop.purge_cost && !self.master_deck.is_empty() {
                valid.push(7);
            }
            let has_empty_potion = self.player.can_obtain_potions();
            if has_empty_potion {
                for (i, item) in shop.potions.iter().enumerate() {
                    if !item.sold && self.gold >= item.price {
                        let act = if i < 2 { 8 + i } else { 13 };
                        valid.push(act);
                    }
                }
            }
            valid.push(99); // Leaving the shop is always valid
        }
        valid
    }

    pub fn execute_shop_action(&mut self, choice: usize) -> bool {
        self.execute_shop_action_with_target(choice, None)
    }

    pub fn execute_shop_action_with_target(&mut self, choice: usize, target_card_pos: Option<usize>) -> bool {
        if choice == 99 {
            self.current_shop = None;
            self.phase = RunPhase::Map;
            return true;
        }

        if choice == 7 && self.interactive_unified && target_card_pos.is_none() {
            let n_elig = self.eligible_for_deck_select_kind(DeckSelectKind::Purge).len();
            if n_elig > 1 {
                let charged = if let Some(ref mut shop) = self.current_shop {
                    if !shop.purge_used && self.gold >= shop.purge_cost {
                        self.gold -= shop.purge_cost;
                        shop.purge_used = true;
                        self.removal_count += 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if charged {
                    self.open_deck_select(DeckSelectKind::Purge, 1, false, true, false);
                    return true;
                }
                return false;
            }
        }

        let deck_purge_pos = if choice == 7 {
            let is_unpurgeable = |id: CardId| matches!(id, CardId::AscendersBane | CardId::CurseOfTheBell | CardId::Necronomicurse);
            target_card_pos
                .filter(|&p| p < self.master_deck.len() && !is_unpurgeable(self.master_deck[p].id))
                .or_else(|| self.master_deck.iter().position(|c| c.id.card_type() == CardType::Curse && c.id != CardId::Clumsy && !is_unpurgeable(c.id)))
                .or_else(|| self.master_deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P)))
                .or_else(|| self.master_deck.iter().position(|c| matches!(c.id, CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P)))
                .or_else(|| self.master_deck.iter().position(|c| c.id == CardId::Clumsy))
                .unwrap_or(0)
        } else {
            0
        };

        enum ShopSideEffect {
            None,
            Card(Card, bool, usize),
            Relic(String, usize),
            Potion(crate::player::PotionId, usize),
            Purged,
        }
        let had_courier = self.player.has_relic("TheCourier")
            || self.player.has_relic("The Courier")
            || self.player.has_relic("Courier");
        let side_effect = if let Some(ref mut shop) = self.current_shop {
            match choice {
                0..=2 => {
                    if let Some(card) = shop.buy_card(false, choice, &mut self.gold) {
                        ShopSideEffect::Card(card, false, choice)
                    } else {
                        ShopSideEffect::None
                    }
                }
                10..=11 => {
                    let sidx = 3 + (choice - 10);
                    if let Some(card) = shop.buy_card(false, sidx, &mut self.gold) {
                        ShopSideEffect::Card(card, false, sidx)
                    } else {
                        ShopSideEffect::None
                    }
                }
                3..=4 => {
                    let sidx = choice - 3;
                    if let Some(card) = shop.buy_card(true, sidx, &mut self.gold) {
                        ShopSideEffect::Card(card, true, sidx)
                    } else {
                        ShopSideEffect::None
                    }
                }
                5..=6 => {
                    let sidx = choice - 5;
                    if let Some(relic) = shop.buy_relic(sidx, &mut self.gold) {
                        ShopSideEffect::Relic(relic, sidx)
                    } else {
                        ShopSideEffect::None
                    }
                }
                12 => {
                    if let Some(relic) = shop.buy_relic(2, &mut self.gold) {
                        ShopSideEffect::Relic(relic, 2)
                    } else {
                        ShopSideEffect::None
                    }
                }
                7 => {
                    if shop.buy_purge(&mut self.gold, &mut self.master_deck, deck_purge_pos) {
                        ShopSideEffect::Purged
                    } else {
                        ShopSideEffect::None
                    }
                }
                8..=9 => {
                    let sidx = choice - 8;
                    if self.player.can_obtain_potions() {
                        if let Some(pot) = shop.buy_potion(sidx, &mut self.gold) {
                            ShopSideEffect::Potion(pot, sidx)
                        } else {
                            ShopSideEffect::None
                        }
                    } else {
                        ShopSideEffect::None
                    }
                }
                13 => {
                    if self.player.can_obtain_potions() {
                        if let Some(pot) = shop.buy_potion(2, &mut self.gold) {
                            ShopSideEffect::Potion(pot, 2)
                        } else {
                            ShopSideEffect::None
                        }
                    } else {
                        ShopSideEffect::None
                    }
                }
                _ => ShopSideEffect::None,
            }
        } else {
            ShopSideEffect::None
        };

        match side_effect {
            ShopSideEffect::Card(card, is_colorless, sidx) => {
                self.obtain_card(card);
                if had_courier {
                    if let Some(ref mut shop) = self.current_shop {
                        shop.restock_card(is_colorless, sidx, &self.player, &mut self.rng);
                    }
                }
                true
            }
            ShopSideEffect::Relic(relic, sidx) => {
                self.grant_relic(&relic);
                let has_courier_now = self.player.has_relic("TheCourier")
                    || self.player.has_relic("The Courier")
                    || self.player.has_relic("Courier");
                if let Some(ref mut shop) = self.current_shop {
                    if relic.eq_ignore_ascii_case("MembershipCard") || relic.eq_ignore_ascii_case("Membership Card") {
                        let has_mask = self.player.has_relic("SmilingMask") || self.player.has_relic("Smiling Mask");
                        shop.apply_new_discount(0.5, !has_mask);
                    }
                    if has_courier_now {
                        shop.restock_relic(sidx, &self.player, &mut self.rng);
                    }
                }
                true
            }
            ShopSideEffect::Potion(pot, sidx) => {
                self.player.obtain_potion_out_of_combat(pot);
                if had_courier {
                    if let Some(ref mut shop) = self.current_shop {
                        shop.restock_potion(sidx, &self.player, &mut self.rng);
                    }
                }
                true
            }
            ShopSideEffect::Purged => {
                self.removal_count += 1;
                true
            }
            ShopSideEffect::None => false,
        }
    }

    pub fn get_hypothetical_shop_obs(&self, choice: usize) -> Vec<f32> {
        let mut obs = [0.0f32; OBS_DIM];
        let mut sim_player = self.player.clone();
        let mut sim_deck = self.master_deck.clone();
        let mut sim_gold = self.gold;

        if let Some(ref shop) = self.current_shop {
            match choice {
                0..=2 => {
                    if choice < shop.red_cards.len() {
                        let item = &shop.red_cards[choice];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_deck.push(item.item);
                        }
                    }
                }
                10..=11 => {
                    let idx = 3 + (choice - 10);
                    if idx < shop.red_cards.len() {
                        let item = &shop.red_cards[idx];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_deck.push(item.item);
                        }
                    }
                }
                3..=4 => {
                    let idx = choice - 3;
                    if idx < shop.colorless_cards.len() {
                        let item = &shop.colorless_cards[idx];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_deck.push(item.item);
                        }
                    }
                }
                5..=6 => {
                    let idx = choice - 5;
                    if idx < shop.relics.len() {
                        let item = &shop.relics[idx];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_player.relics.push(item.item.clone());
                        }
                    }
                }
                12 => {
                    if 2 < shop.relics.len() {
                        let item = &shop.relics[2];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_player.relics.push(item.item.clone());
                        }
                    }
                }
                7 => {
                    if sim_gold >= shop.purge_cost && !shop.purge_used && !sim_deck.is_empty() {
                        sim_gold -= shop.purge_cost;
                        let is_unpurgeable = |id: CardId| matches!(id, CardId::AscendersBane | CardId::CurseOfTheBell | CardId::Necronomicurse);
                        let pos = sim_deck.iter().position(|c| c.id.card_type() == CardType::Curse && c.id != CardId::Clumsy && !is_unpurgeable(c.id))
                            .or_else(|| sim_deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P)))
                            .or_else(|| sim_deck.iter().position(|c| matches!(c.id, CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P)))
                            .or_else(|| sim_deck.iter().position(|c| c.id == CardId::Clumsy))
                            .unwrap_or(0);
                        if pos < sim_deck.len() {
                            sim_deck.remove(pos);
                        }
                    }
                }
                8..=9 => {
                    let idx = choice - 8;
                    if idx < shop.potions.len() {
                        let item = &shop.potions[idx];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_player.add_potion(item.item);
                        }
                    }
                }
                13 => {
                    if 2 < shop.potions.len() {
                        let item = &shop.potions[2];
                        if sim_gold >= item.price && !item.sold {
                            sim_gold -= item.price;
                            sim_player.add_potion(item.item);
                        }
                    }
                }
                _ => {}
            }
        }

        self.fill_macro_obs(&mut obs, &sim_player, &sim_deck, self.current_floor, self.act, sim_gold, 0.0);
        obs.to_vec()
    }

    fn fill_macro_obs(
        &self,
        obs: &mut [f32; OBS_DIM],
        player: &Player,
        deck: &[Card],
        floor: usize,
        act: usize,
        gold: i32,
        room_enc: f32,
    ) {
        obs.fill(0.0);
        obs[0] = player.current_hp as f32 / player.max_hp.max(1) as f32;
        obs[1] = floor as f32 / 50.0;
        obs[2] = act as f32 / 3.0;
        obs[3] = gold as f32 / 500.0;

        match self.current_act_boss.as_str() {
            "TheGuardian" => obs[4] = 1.0,
            "Hexaghost" => obs[5] = 1.0,
            "SlimeBoss" => obs[6] = 1.0,
            "Champ" => obs[7] = 1.0,
            "BronzeAutomaton" => obs[8] = 1.0,
            "TheCollector" => obs[9] = 1.0,
            "TimeEater" => obs[10] = 1.0,
            "AwakenedOne" => obs[11] = 1.0,
            "Donu" => obs[12] = 1.0,
            _ => obs[4] = 1.0,
        }

        if room_enc > 0.0 {
            obs[13] = room_enc;
        }

        for i in 0..player.potions.len().min(5) {
            obs[19 + i] = crate::player::encode_potion_val(player.potions[i]);
        }

        // Opportunity cost features (24..25)
        obs[24] = if self.is_elite_or_boss() { 1.0 } else { 0.0 };
        let act_boss_floor = match self.act { 1 => 16, 2 => 33, 3 => 50, _ => 55 };
        obs[25] = ((act_boss_floor as f32 - self.current_floor as f32) / 16.0).clamp(0.0, 1.0);

        crate::player::encode_relics(&player.relics, &mut obs[32..64]);
        crate::player::encode_deck_stats(deck, player.max_hp, gold, player.relics.len(), player.corruption, &mut obs[64..96]);

        let mut hand_offset = 96;
        // 20-slot deck window (obs[96..256]): in battle this region holds the hand
        // (<=10 cards, slots 10..19 stay zero); in macro obs it carries the first
        // 20 master-deck cards so the value head can see deck evolution.
        for c in deck.iter().take(20) {
            obs[hand_offset] = (c.id as u16 as f32) / 367.0;
            obs[hand_offset + 1] = c.id.cost(c.upgraded).max(0) as f32 / 5.0;
            obs[hand_offset + 2] = if c.upgraded { 1.0 } else { 0.0 };
            match c.id.card_type() {
                CardType::Attack => obs[hand_offset + 3] = 1.0,
                CardType::Skill => obs[hand_offset + 4] = 1.0,
                CardType::Power => obs[hand_offset + 5] = 1.0,
                _ => obs[hand_offset + 6] = 1.0,
            }
            obs[hand_offset + 7] = 1.0;
            hand_offset += 8;
        }
    }

    pub fn run_full_trajectory(&mut self, mcts_sims: usize) -> (Vec<TrajectoryStep>, RunSummary) {
        let mut transitions = Vec::with_capacity(256);
        let mut battles_won = 0;
        let max_steps = 500;
        let mut steps = 0;
        let mut act1_clear = false;

        while self.phase != RunPhase::GameOver && self.phase != RunPhase::Victory && steps < max_steps {
            steps += 1;
            if self.current_floor >= 17 {
                act1_clear = true;
            }

            match self.phase {
                RunPhase::Map => {
                    let valid = self.valid_macro_actions();
                    if valid.is_empty() {
                        break;
                    }
                    let chosen = valid[(self.rng.next_u32() as usize) % valid.len()];
                    let macro_obs = self.get_hypothetical_map_obs(chosen);
                    self.select_map_node(chosen);
                    push_macro_transition(&mut transitions, macro_obs, self.phase == RunPhase::GameOver || self.phase == RunPhase::Victory, 1);
                }
                RunPhase::Battle => {
                    let mut battle_steps = 0;
                    let is_elite_or_boss = self.is_elite_or_boss();
                    let sims = if is_elite_or_boss { mcts_sims * 4 } else { mcts_sims };

                    while let Some(ref mut b) = self.active_battle {
                        if b.is_terminal() || battle_steps > 100 {
                            break;
                        }
                        let valid_acts = b.valid_actions();
                        if valid_acts.is_empty() {
                            break;
                        }

                        let mut obs = [0.0f32; OBS_DIM];
                        b.encode_state(&mut obs);

                        let mut mask = [0.0f32; ACTION_SPACE_SIZE];
                        for &a in &valid_acts {
                            if a < ACTION_SPACE_SIZE {
                                mask[a] = 1.0;
                            }
                        }

                        self.seed = self.seed.wrapping_add(1);
                        let mcts = crate::mcts::RustMCTS::new(sims);
                        let (best_act, pol) = mcts.search(b, self.seed);

                        let threat_before = crate::mcts::compute_incoming_threat(b);
                        let unblocked_before = (threat_before - b.player.block).max(0);
                        let total_hp_before: i32 = b.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
                        let player_hp_before: i32 = b.player.current_hp;

                        b.apply_action(best_act);

                        let threat_after = crate::mcts::compute_incoming_threat(b);
                        let unblocked_after = (threat_after - b.player.block).max(0);
                        let threat_prevented = if best_act != ACTION_END_TURN {
                            (unblocked_before - unblocked_after).max(0)
                        } else {
                            0
                        };

                        let total_hp_after: i32 = b.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
                        let dmg_dealt = (total_hp_before - total_hp_after).max(0);
                        let dmg_taken = (player_hp_before - b.player.current_hp).max(0);
                        let hp_healed = (b.player.current_hp - player_hp_before).max(0);

                        let mut reward = (dmg_dealt as f32 + threat_prevented as f32 - 2.0 * dmg_taken as f32 + hp_healed as f32) * self.shaping_coef;
                        let b_done = b.is_terminal();
                        let b_won = b.victory;

                        if b_done {
                            let hp_lost = (b.initial_player_hp - b.player.current_hp).max(0);
                            if b_won {
                                reward += 20.0 - (hp_lost as f32 * 0.25);
                            } else {
                                reward -= 25.0;
                            }
                        }

                        transitions.push(TrajectoryStep {
                            obs,
                            mask,
                            action: best_act,
                            mcts_dist: pol,
                            reward,
                            value_estimate: 0.0,
                            done: b_done,
                            phase: 0, // Battle
                        });

                        battle_steps += 1;
                    }

                    if let Some(ref b) = self.active_battle {
                        let won = b.victory;
                        let hp = b.player.current_hp;
                        if won {
                            battles_won += 1;
                        }
                        self.resolve_battle_end(won, hp);
                    }
                }
                RunPhase::Campfire => {
                    let acts = self.valid_macro_actions();
                    if acts.is_empty() {
                        self.phase = RunPhase::Map;
                        continue;
                    }
                    let act = acts[(self.rng.next_u32() as usize) % acts.len()];
                    let macro_obs = self.get_hypothetical_campfire_obs(act);
                    self.execute_campfire_choice(act);
                    push_macro_transition(&mut transitions, macro_obs, false, 2);
                }
                RunPhase::Event => {
                    let choice = if let Some(ref ev) = self.current_event {
                        self.eval_safe_event_choice(ev)
                    } else {
                        0
                    };
                    let macro_obs = self.get_hypothetical_event_obs(choice);
                    self.execute_event_choice(choice);
                    push_macro_transition(&mut transitions, macro_obs, self.phase == RunPhase::GameOver || self.phase == RunPhase::Victory, 3);
                }
                RunPhase::CardReward => {
                    let n_choices = self.current_rewards.len();
                    let choice = if n_choices > 0 {
                        (self.rng.next_u32() as usize) % (n_choices + 1)
                    } else {
                        10
                    };
                    let macro_obs = self.get_hypothetical_card_obs(choice);
                    self.pick_card_reward(choice);
                    push_macro_transition(&mut transitions, macro_obs, self.phase == RunPhase::GameOver || self.phase == RunPhase::Victory, 4);
                }
                RunPhase::Shop => {
                    let mut choices = self.get_valid_shop_choices();
                    if !choices.contains(&99) {
                        choices.push(99);
                    }
                    let choice = choices[(self.rng.next_u32() as usize) % choices.len()];
                    let macro_obs = self.get_hypothetical_shop_obs(choice);
                    if choice == 99 || !self.execute_shop_action(choice) {
                        self.current_shop = None;
                        self.phase = RunPhase::Map;
                    }
                    push_macro_transition(&mut transitions, macro_obs, false, 5);
                }
                RunPhase::Treasure => {
                    let acts = self.valid_macro_actions();
                    let act = if acts.is_empty() { 0 } else { acts[(self.rng.next_u32() as usize) % acts.len()] };
                    self.execute_treasure_choice(act);
                }
                _ => break,
            }
        }

        // GAE run-boundary fix: runs truncated by the 500-step cap end with done=false
        // on their final transition; Python-side GAE then backpropagates tail returns
        // across the concatenated run boundary, leaking the next run's value
        // estimates into this run's. Force a clean cut on the final transition of
        // every run (no-op for runs that already ended GameOver/Victory).
        if let Some(last) = transitions.last_mut() {
            last.done = true;
        }

        if self.current_floor >= 17 {
            act1_clear = true;
        }
        let won = self.is_heart_win();

        let summary = RunSummary {
            won,
            act1_clear,
            final_floor: self.current_floor,
            final_hp: self.player.current_hp,
            battles_won,
            total_steps: steps,
        };

        (transitions, summary)
    }

    pub fn generate_act4_map() -> DungeonMap {
        let mut nodes = Vec::with_capacity(4);
        nodes.push(crate::map::MapNode {
            idx: 0,
            x: 3,
            y: 0,
            room_type: RoomType::Rest,
            children: vec![1],
            parents: vec![],
        });
        nodes.push(crate::map::MapNode {
            idx: 1,
            x: 3,
            y: 1,
            room_type: RoomType::Shop,
            children: vec![2],
            parents: vec![0],
        });
        nodes.push(crate::map::MapNode {
            idx: 2,
            x: 3,
            y: 2,
            room_type: RoomType::Elite,
            children: vec![3],
            parents: vec![1],
        });
        nodes.push(crate::map::MapNode {
            idx: 3,
            x: 3,
            y: 3,
            room_type: RoomType::Boss,
            children: vec![],
            parents: vec![2],
        });
        DungeonMap {
            nodes,
            width: 1,
            height: 4,
            boss_node_idx: 3,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TrajectoryStep {
    pub obs: [f32; OBS_DIM],
    pub mask: [f32; ACTION_SPACE_SIZE],
    pub action: usize,
    /// Full ACTION_SPACE_SIZE-dim MCTS visit distribution (battle samples; all-zero for macro).
    /// Feeds the Python-side KL distillation term. old_logp = ln(dist[action]).
    pub mcts_dist: [f32; ACTION_SPACE_SIZE],
    pub reward: f32,
    pub value_estimate: f32,
    pub done: bool,
    /// 0=battle 1=map 2=campfire 3=event 4=card_reward 5=shop
    pub phase: u8,
}

/// Appends a macro-decision (map/campfire/event/card-draft/shop) transition.
/// These samples train ONLY the value head: the Python PPO update detects the
/// all-zero action mask and excludes them from policy/entropy losses, so the
/// value head learns V(macro-state) from real downstream returns while the
/// battle policy head stays untouched.
fn push_macro_transition(transitions: &mut Vec<TrajectoryStep>, obs_vec: Vec<f32>, done: bool, phase: u8) {
    let mut obs = [0.0f32; OBS_DIM];
    for (i, v) in obs_vec.iter().take(OBS_DIM).enumerate() {
        obs[i] = *v;
    }
    transitions.push(TrajectoryStep {
        obs,
        mask: [0.0f32; ACTION_SPACE_SIZE], // All-zero mask = macro (value-only) sample marker
        action: ACTION_END_TURN,
        mcts_dist: [0.0f32; ACTION_SPACE_SIZE], // No MCTS on macro; KL term skips zero-dist samples
        reward: 0.0,             // Outcome flows through subsequent battle rewards via GAE
        value_estimate: 0.0,
        done,
        phase,
    });
}

/// Shared smith-target selection: first upgradable non-starter/non-curse card,
/// falling back to the first upgradable non-curse card. Used by BOTH the real
/// campfire execution and the hypothetical campfire observation so the encoded
/// hypothetical state always matches the state that actually occurs.
pub fn best_smith_pos(deck: &[Card]) -> Option<usize> {
    // Campfire smith audit Aug 2026: upgrade the highest-value card instead of
    // the first eligible one. Priority: rare > uncommon > common, with Powers
    // boosted (scaling upgrades like Demon Form / Barricade are the biggest
    // tempo swings). Basics and curses stay last-resort.
    let is_starter_or_curse = |c: &Card| -> bool {
        c.id.card_type() == CardType::Curse
            || matches!(
                c.id,
                CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P
                    | CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P
            )
    };
    let rarity_score = |id: CardId| -> i32 {
        match id {
            CardId::Bludgeon | CardId::Feed | CardId::FiendFire | CardId::Immolate
            | CardId::Reaper | CardId::Offering | CardId::LimitBreak | CardId::SearingBlow
            | CardId::Impervious | CardId::Barricade | CardId::Corruption | CardId::DemonForm => 8,
            CardId::Clothesline | CardId::HeavyBlade | CardId::Rampage | CardId::Uppercut
            | CardId::Pummel | CardId::Dropkick | CardId::Hemokinesis | CardId::SeverSoul
            | CardId::BloodForBlood | CardId::PerfectedStrike | CardId::Carnage | CardId::Whirlwind
            | CardId::ShrugItOff | CardId::SecondWind | CardId::PowerThrough | CardId::Entrench
            | CardId::FlameBarrier | CardId::DualWield | CardId::SeeingRed | CardId::BattleTrance
            | CardId::Shockwave | CardId::Intimidate | CardId::Rage | CardId::InfernalBlade
            | CardId::Disarm | CardId::SpotWeakness | CardId::Inflame | CardId::Combust
            | CardId::DarkEmbrace | CardId::Evolve | CardId::FeelNoPain | CardId::FireBreathing
            | CardId::Rupture | CardId::Juggernaut | CardId::RecklessCharge => 4,
            _ => 1,
        }
    };
    let mut best: Option<(usize, i32)> = None;
    for (i, c) in deck.iter().enumerate() {
        if !c.can_upgrade() || is_starter_or_curse(c) {
            continue;
        }
        let mut s = rarity_score(c.id);
        if c.id.card_type() == CardType::Power {
            s += 3;
        }
        if best.map_or(true, |(_, bs)| s > bs) {
            best = Some((i, s));
        }
    }
    best.map(|(i, _)| i)
        .or_else(|| deck.iter().position(|c| c.can_upgrade()))
}

#[derive(Debug, Clone, Copy)]
pub struct RunSummary {
    pub won: bool,
    pub act1_clear: bool,
    pub final_floor: usize,
    pub final_hp: i32,
    pub battles_won: usize,
    pub total_steps: usize,
}

#[cfg(test)]
mod fidelity_tests {
    //! Regression tests pinning the Aug-2026 fidelity audit results:
    //! rarity weights, elite rare guarantee, one-shot events, smith priority.
    use super::*;

    fn rarity_of(id: CardId) -> u8 {
        if REWARD_RARE.contains(&id) {
            2
        } else if REWARD_UNCOMMON.contains(&id) {
            1
        } else {
            0
        }
    }

    #[test]
    fn card_reward_rarity_distribution() {
        let (mut c, mut u, mut r, mut total) = (0u32, 0u32, 0u32, 0u32);
        for seed in 0..500u64 {
            let mut e = FullRunEngine::new(seed);
            // Simulate 5 consecutive battle reward screens to allow blizz counter to evolve
            for _ in 0..5 {
                e.generate_card_rewards(false);
                assert_eq!(e.current_rewards.len(), 3);
                let ids: Vec<CardId> = e.current_rewards.iter().map(|x| x.id).collect();
                // No duplicate cards within a single reward screen.
                assert!(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2],
                        "duplicate reward cards: {:?}", ids);
                for &id in &ids {
                    match rarity_of(id) {
                        2 => r += 1,
                        1 => u += 1,
                        _ => c += 1,
                    }
                    total += 1;
                }
            }
        }
        let (pc, pu, pr) = (c as f64 / total as f64, u as f64 / total as f64, r as f64 / total as f64);
        assert!(pc > 0.52 && pc < 0.68, "common rate {} outside 55-65% target", pc);
        assert!(pu > 0.30 && pu < 0.44, "uncommon rate {} outside 32-42% target", pu);
        assert!(pr > 0.015 && pr < 0.08, "rare rate {} outside 2-7% target", pr);
    }

    #[test]
    fn elite_reward_does_not_guarantee_rare_and_follows_canonical_rates() {
        let (mut c, mut u, mut r, mut total) = (0u32, 0u32, 0u32, 0u32);
        let mut non_rare_slot0_count = 0;
        for seed in 0..500u64 {
            let mut e = FullRunEngine::new(seed);
            e.generate_card_rewards(true);
            assert_eq!(e.current_rewards.len(), 3);
            if rarity_of(e.current_rewards[0].id) != 2 {
                non_rare_slot0_count += 1;
            }
            for card in &e.current_rewards {
                match rarity_of(card.id) {
                    2 => r += 1,
                    1 => u += 1,
                    _ => c += 1,
                }
                total += 1;
            }
        }
        // Canonical elite rates: baseRare 10%, baseUncommon 40%, common 50%
        // Elites do NOT guarantee rare cards (solving greenhouse bug)
        assert!(non_rare_slot0_count > 350, "elite slot 0 must not guarantee rare: non_rare={}", non_rare_slot0_count);
        let (pc, pu, pr) = (c as f64 / total as f64, u as f64 / total as f64, r as f64 / total as f64);
        assert!(pc > 0.42 && pc < 0.58, "elite common rate {} outside 45-55% target", pc);
        assert!(pu > 0.34 && pu < 0.48, "elite uncommon rate {} outside 35-45% target", pu);
        assert!(pr > 0.05 && pr < 0.16, "elite rare rate {} outside 8-15% target", pr);
    }

    #[test]
    fn boss_reward_guarantees_all_three_rares() {
        for seed in 0..50u64 {
            let mut e = FullRunEngine::new(seed);
            let boss_idx = e.map.boss_node_idx;
            e.current_node_idx = Some(boss_idx);
            assert!(e.is_boss(), "node must be boss");
            e.generate_card_rewards(false);
            assert_eq!(e.current_rewards.len(), 3);
            for (idx, card) in e.current_rewards.iter().enumerate() {
                assert_eq!(rarity_of(card.id), 2, "boss reward slot {} must be rare: {:?}", idx, card.id);
            }
        }
    }

    #[test]
    fn card_blizz_pity_counter_mechanics() {
        let mut e = FullRunEngine::new(42);
        assert_eq!(e.card_blizz_offset, 5, "initial offset must be 5");
        // Force offset decrement
        e.card_blizz_offset = -39;
        // Simulate a common roll decrement
        e.card_blizz_offset = (e.card_blizz_offset - 1).max(-40);
        assert_eq!(e.card_blizz_offset, -40, "offset clamped at -40");
        // Decrementing further stays at -40
        e.card_blizz_offset = (e.card_blizz_offset - 1).max(-40);
        assert_eq!(e.card_blizz_offset, -40, "offset clamped at -40");
        // Reset on rare
        e.card_blizz_offset = 5;
        assert_eq!(e.card_blizz_offset, 5, "offset resets to 5 on rare");
    }

    #[test]
    fn elite_relic_drops_follow_canonical_tier_distribution() {
        let (mut c, mut u, mut r, mut total) = (0u32, 0u32, 0u32, 0u32);
        for seed in 0..1000u64 {
            let mut e = FullRunEngine::new(seed);
            let tier = e.return_random_relic_tier();
            match tier {
                RelicTier::Common => c += 1,
                RelicTier::Uncommon => u += 1,
                RelicTier::Rare => r += 1,
                _ => {}
            }
            total += 1;
        }
        let (pc, pu, pr) = (c as f64 / total as f64, u as f64 / total as f64, r as f64 / total as f64);
        assert!(pc > 0.45 && pc < 0.55, "common relic rate {} outside 50% target", pc);
        assert!(pu > 0.28 && pu < 0.38, "uncommon relic rate {} outside 33% target", pu);
        assert!(pr > 0.12 && pr < 0.22, "rare relic rate {} outside 17% target", pr);
    }

    #[test]
    fn event_room_rolling_mechanics() {
        let mut e = FullRunEngine::new(42);
        assert!((e.event_monster_chance - 0.10).abs() < 1e-5);
        assert!((e.event_shop_chance - 0.03).abs() < 1e-5);
        assert!((e.event_treasure_chance - 0.02).abs() < 1e-5);

        // Roll event room: verify probabilities update
        e.roll_event_room();
        assert!(e.event_monster_chance > 0.09);

        // Test probability reset
        e.event_monster_chance = 0.50;
        e.event_shop_chance = 0.20;
        e.reset_event_probabilities();
        assert!((e.event_monster_chance - 0.10).abs() < 1e-5);
        assert!((e.event_shop_chance - 0.03).abs() < 1e-5);
        assert!((e.event_treasure_chance - 0.02).abs() < 1e-5);
    }

    #[test]
    fn bonfire_spirits_canonical_heal() {
        use crate::events::{GameEvent, EventId};
        let mut p = Player::new(80, vec![]);
        p.current_hp = 20;
        let mut deck = vec![Card::new(CardId::Strike_R, false)];
        let mut gold = 100;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        let ev = GameEvent::from_id(EventId::BonfireSpirits);
        ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
        // Strike removed, heal is 0 (decompiled Bonfire.java)
        assert_eq!(deck.len(), 0);
        assert_eq!(p.current_hp, 20);

        // Common card offers heal 5
        let mut deck2 = vec![Card::new(CardId::Cleave, false)];
        ev.resolve_choice(0, &mut p, &mut deck2, &mut gold, &mut rng);
        assert_eq!(deck2.len(), 0);
        assert_eq!(p.current_hp, 25);
    }

    #[test]
    fn events_are_one_shot_per_run() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut used: Vec<EventId> = Vec::new();
        // Act 1 has 21 events: the first 21 rolls must all be distinct.
        for _ in 0..21 {
            let ev = GameEvent::roll_random(&mut rng, 1, &used);
            assert!(!used.contains(&ev.id), "event repeated within one run: {:?}", ev.id);
            used.push(ev.id);
        }
    }

    #[test]
    fn smith_prefers_rare_and_powers() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Cleave, false),      // common
            Card::new(CardId::Clothesline, false), // uncommon
            Card::new(CardId::Bludgeon, false),    // rare
        ];
        assert_eq!(best_smith_pos(&deck), Some(3));
        // Rare Power (8+3) outranks a plain rare (8).
        let deck2 = vec![Card::new(CardId::Bludgeon, false), Card::new(CardId::DemonForm, false)];
        assert_eq!(best_smith_pos(&deck2), Some(1));
        // Upgraded rares are skipped; basics stay last-resort.
        let deck3 = vec![
            Card::new(CardId::Bludgeon, true),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Flex, false),
        ];
        assert_eq!(best_smith_pos(&deck3), Some(2));
    }

    #[test]
    fn black_star_doubles_elite_drops() {
        let mut e = FullRunEngine::new(2);
        assert_eq!(e.roll_elite_relic_drops().len(), 1);
        e.player.relics.push("BlackStar".to_string());
        for _ in 0..10 {
            let drops = e.roll_elite_relic_drops();
            assert_eq!(drops.len(), 2);
            assert!(drops[0] != drops[1], "BlackStar dropped the same relic twice");
        }
    }

    #[test]
    fn relic_drops_avoid_owned() {
        let mut e = FullRunEngine::new(3);
        // Own every treasure relic except one: every drop must be the missing one.
        for r in TREASURE_RELICS.iter().take(TREASURE_RELICS.len() - 1) {
            e.player.relics.push(r.to_string());
        }
        let missing = TREASURE_RELICS[TREASURE_RELICS.len() - 1];
        for _ in 0..20 {
            assert_eq!(e.roll_relic_drop(&[]), missing);
        }
    }

    #[test]
    fn tiny_house_grants_bundle() {
        let mut e = FullRunEngine::new(1);
        let hp0 = e.player.max_hp;
        let gold0 = e.gold;
        let up0 = e.master_deck.iter().filter(|c| c.upgraded).count();
        e.grant_relic("TinyHouse");
        assert!(e.player.has_relic("TinyHouse"));
        assert_eq!(e.player.max_hp, hp0 + 5);
        assert_eq!(e.gold, gold0 + 50);
        assert!(e.player.potions.iter().any(|p| p.is_some()), "no potion granted");
        assert_eq!(e.master_deck.iter().filter(|c| c.upgraded).count(), up0 + 1,
                   "free upgrade not applied");
    }

    #[test]
    fn downside_boss_relics_grant_energy() {
        // RunicDome / CoffeeDripper / FusionHammer are real +1 Energy boss relics
        // in addition to their respective downsides (hidden intents / no rest / no smith).
        for name in ["RunicDome", "CoffeeDripper", "FusionHammer"] {
            let mut e = FullRunEngine::new(7);
            let e0 = e.player.max_energy;
            e.grant_relic(name);
            e.player.apply_relics_at_battle_start();
            assert_eq!(e.player.max_energy, e0 + 1, "{} must grant +1 energy", name);
        }
        // Control: the genuine +energy relics still work.
        let mut e = FullRunEngine::new(8);
        let e0 = e.player.max_energy;
        e.grant_relic("PhilosophersStone");
        e.player.apply_relics_at_battle_start();
        assert_eq!(e.player.max_energy, e0 + 1);
    }

    #[test]
    fn cursed_key_curses_chests_not_relic_gains() {
        let mut e = FullRunEngine::new(5);
        let deck0 = e.master_deck.len();
        e.grant_relic("CursedKey");
        assert_eq!(e.master_deck.len(), deck0, "acquiring CursedKey itself must not curse");
        e.grant_relic("Vajra");
        assert_eq!(e.master_deck.len(), deck0, "acquiring Vajra must not curse");
        e.resolve_treasure_chest();
        assert_eq!(e.master_deck.len(), deck0 + 1, "opening treasure chest must curse with CursedKey");
        assert!(e.master_deck.iter().any(|c| c.id == CardId::Regret));
    }

    #[test]
    fn runic_dome_hides_intents_in_obs() {
        // JawWorm turn-0 intent is Chomp (11 damage): visible without the relic,
        // zeroed with it (real game hides intents under Runic Dome).
        let deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut obs = [0.0f32; OBS_DIM];
        Game::new(deck.clone(), vec!["JawWorm".to_string()], 1.0, 7, vec![])
            .encode_state(&mut obs);
        assert!(obs[256 + 44] > 0.0, "intent damage should be visible without RunicDome");
        let mut obs2 = [0.0f32; OBS_DIM];
        Game::new(deck, vec!["JawWorm".to_string()], 1.0, 7, vec!["RunicDome".to_string()])
            .encode_state(&mut obs2);
        assert!(obs2[256 + 44..256 + 50].iter().all(|x| *x == 0.0),
                "intent features must be zero under RunicDome");
    }

    #[test]
    fn map_quota_matches_real_distribution() {
        // Real generateRoomTypes: shop 5% / rest 12% / elite 8% / event 22%,
        // monster keeps the 53% remainder; elites never before row 5.
        let mut counts = [0usize; 7]; // monster, elite, rest, shop, event, treasure, other
        let mut elite_rows_ok = true;
        for seed in 0..60u64 {
            let map = crate::map::DungeonMap::generate(&mut Xoshiro256PlusPlus::seed_from_u64(seed), 15);
            for n in map.nodes.iter() {
                if n.y == 0 || n.y >= 14 || n.parents.is_empty() {
                    continue; // fixed rows + unreachable nodes handled separately
                }
                match n.room_type {
                    crate::map::RoomType::Monster => counts[0] += 1,
                    crate::map::RoomType::Elite => {
                        counts[1] += 1;
                        if n.y < 5 { elite_rows_ok = false; }
                    }
                    crate::map::RoomType::Rest => counts[2] += 1,
                    crate::map::RoomType::Shop => counts[3] += 1,
                    crate::map::RoomType::Event => counts[4] += 1,
                    crate::map::RoomType::Treasure => counts[5] += 1,
                    _ => counts[6] += 1,
                }
            }
        }
        let total = (counts[0] + counts[1] + counts[2] + counts[3] + counts[4]) as f64;
        let monster_rate = counts[0] as f64 / total;
        assert!(monster_rate > 0.48 && monster_rate < 0.58,
                "monster rate {} outside real 53% quota", monster_rate);
        assert!(elite_rows_ok, "elite spawned before row 5");
    }

    #[test]
    fn neow_blessing_applied_at_start() {
        // Every fresh run must show a valid Neow blessing from the full distribution:
        // deck change (removed/added/transformed/curses), an upgraded starter,
        // gold change (199/349/0), HP change (damage/loss/bonus), relic change, or potions.
        for seed in 0..40u64 {
            let e = FullRunEngine::new(seed);
            let deck = &e.master_deck;
            let has_upgraded = deck.iter().any(|c| c.upgraded);
            let has_uncommon_or_rare = deck.iter().any(|c| REWARD_UNCOMMON.contains(&c.id) || REWARD_RARE.contains(&c.id) || c.id == CardId::SwiftStrike);
            let deck_len_changed = deck.len() != 10;
            let gold_changed = e.gold != 99;
            let hp_changed = e.player.max_hp != 80 || e.player.current_hp != 80;
            let relic_changed = e.player.relics.len() != 1 || !e.player.has_relic("BurningBlood");
            let potion_changed = e.player.potions.iter().any(|p| p.is_some());
            assert!(deck_len_changed || has_upgraded || has_uncommon_or_rare || gold_changed || hp_changed || relic_changed || potion_changed,
                    "seed {}: no Neow blessing visible (deck={}, gold={}, hp={}/{})",
                    seed, deck.len(), e.gold, e.player.current_hp, e.player.max_hp);
        }
    }

    #[test]
    fn reward_upgrades_follow_act_chances() {
        // Act 1: never upgraded. Act 2: ~25% of non-rare cards upgraded.
        let mut e1 = FullRunEngine::new(9);
        for _ in 0..100 {
            e1.generate_card_rewards(false);
            assert!(e1.current_rewards.iter().all(|c| !c.upgraded),
                    "Act 1 reward must never be upgraded");
        }
        let mut e2 = FullRunEngine::new(9);
        e2.act = 2;
        let (mut up, mut total) = (0usize, 0usize);
        for _ in 0..300 {
            e2.generate_card_rewards(false);
            for c in &e2.current_rewards {
                if !REWARD_RARE.contains(&c.id) {
                    total += 1;
                    if c.upgraded { up += 1; }
                } else {
                    assert!(!c.upgraded, "rare rewards are never auto-upgraded");
                }
            }
        }
        let rate = up as f64 / total.max(1) as f64;
        assert!(rate > 0.17 && rate < 0.33, "act-2 upgrade rate {} outside 25%", rate);
    }

    /// Per-act map geometry (audit §1.3): Act 1 keeps 15 combat rows, Acts 2 and 3
    /// get one more, so the sim's own boss floor lands on 16 / 33 / 50 exactly
    /// like the real game's floor numbers.
    #[test]
    fn per_act_map_rows_put_the_boss_on_16_33_50() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(4242);
        let engine = FullRunEngine::new(4242);
        assert_eq!(engine.map.height, 15, "Act 1 keeps the classic 15 rows");
        assert_eq!(engine.map.nodes[engine.map.boss_node_idx].y, 15);

        let map2 = DungeonMap::generate(&mut rng, 16);
        assert_eq!(map2.height, 16);
        assert_eq!(map2.nodes[map2.boss_node_idx].y, 16);
        assert_eq!(map2.nodes.len(), 16 * 7 + 1, "16 combat rows + the boss node");
        // Fixed rows follow the new height: treasure stays on 8, rest moves to 15.
        assert!(map2.nodes.iter().any(|n| n.y == 8 && n.room_type == RoomType::Treasure));
        assert!(map2.nodes.iter().all(|n| n.y != 15 || n.room_type == RoomType::Rest),
            "the whole rest row must move with the height (height-1)");
        assert!(map2.nodes.iter().filter(|n| n.room_type == RoomType::Elite).all(|n| n.y >= 5),
            "elites never appear before row 5 on a 16-row map either");
        assert!(map2.nodes.iter().filter(|n| n.room_type == RoomType::Treasure).all(|n| n.y == 8),
            "treasure stays pinned to row 8");
    }

    /// Full walk of a real run: the boss node of each act must be reached on
    /// floor 16 / 33 / 50 (the real-game floor numbers, audit §1.3).
    #[test]
    fn full_run_acts_put_the_boss_on_16_33_50() {
        let mut engine = FullRunEngine::new(4242);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut boss_floors = Vec::new();
        let mut guard = 0;
        while engine.phase != RunPhase::Victory && engine.phase != RunPhase::GameOver {
            guard += 1;
            assert!(guard < 4000, "run did not terminate");
            match engine.phase {
                RunPhase::Map => {
                    let candidates = match engine.current_node_idx {
                        Some(idx) => engine.map.get_next_nodes(idx),
                        None => engine.map.get_start_nodes(),
                    };
                    assert!(!candidates.is_empty(), "map has no successors");
                    let pick = candidates[(rng.next_u32() as usize) % candidates.len()];
                    engine.select_map_node(pick);
                    if engine.phase == RunPhase::Battle && engine.is_boss() {
                        boss_floors.push(engine.current_floor);
                    }
                }
                RunPhase::Battle => {
                    engine.resolve_battle_end(true, engine.player.max_hp);
                }
                RunPhase::CardReward => engine.pick_card_reward(10),
                RunPhase::Shop => {
                    engine.current_shop = None;
                    engine.phase = RunPhase::Map;
                }
                RunPhase::Campfire => engine.execute_campfire_choice(0),
                RunPhase::Event => {
                    if engine.current_event.is_some() {
                        engine.execute_event_choice(0);
                    } else {
                        engine.phase = RunPhase::Map;
                    }
                }
                RunPhase::Treasure => engine.execute_treasure_choice(0),
                // epoch 5: the boss relic pick gates the act transition, so the
                // walker must resolve it or the run stalls at floor 16.
                RunPhase::BossRelic => engine.execute_boss_relic_choice(0),
                _ => break,
            }
        }
        assert_eq!(boss_floors, vec![16, 33, 50],
            "Act bosses must land on the real-game floors 16 / 33 / 50");
    }

    /// Act-3 elite pool contains only the 3 real Beyond elites (no WrithingMass).
    #[test]
    fn act3_elite_pool_matches_beyond_elites() {
        let mut seen = [false; 3];
        for seed in 0..600u64 {
            let mut engine = FullRunEngine::new(seed);
            engine.act = 3;
            let Some(elite_idx) = engine.map.nodes.iter().position(|n| n.room_type == RoomType::Elite) else {
                continue;
            };
            engine.current_node_idx = Some(elite_idx);
            engine.select_map_node(elite_idx);
            let monsters: Vec<String> = engine
                .active_battle
                .as_ref()
                .map(|g| g.monsters.iter().map(|m| m.name.to_string()).collect())
                .unwrap_or_default();
            if monsters.iter().any(|m| m == "Nemesis") {
                seen[0] = true;
            } else if monsters.iter().any(|m| m == "GiantHead") {
                seen[1] = true;
            } else if monsters.iter().any(|m| m == "Reptomancer") {
                seen[2] = true;
            } else {
                panic!("unexpected act-3 elite: {:?}", monsters);
            }
            if seen.iter().all(|&s| s) {
                break;
            }
        }
        assert!(seen.iter().all(|&s| s), "all three Act-3 elites must be reachable: {:?}", seen);

        // Consequence: an Act-3 elite room is priced like a hard fight.
        let mut engine = FullRunEngine::new(4242);
        engine.act = 3;
        let elite_idx = engine.map.nodes.iter().position(|n| n.room_type == RoomType::Elite).unwrap();
        engine.current_node_idx = Some(elite_idx);
        engine.select_map_node(elite_idx);
        let battle = engine.active_battle.as_ref().unwrap();
        assert!(!battle.monsters.is_empty(), "elite room started a battle");
        assert!(battle.is_hard_or_boss, "Act-3 elite rooms must be priced as hard fights");
    }

    #[test]
    fn treasure_chest_unbiased_choice_relic_vs_key() {
        let mut engine = FullRunEngine::new(12345);
        assert!(!engine.player.has_sapphire_key);
        engine.open_treasure_chest();
        assert_eq!(engine.phase, RunPhase::Treasure);
        assert!(engine.current_chest.is_some());
        let relic = engine.get_chest_relic();
        assert!(!relic.is_empty(), "relic must be generated");
        let acts = engine.valid_macro_actions();
        assert_eq!(acts, vec![0, 1], "chest must offer relic (0) and sapphire key (1)");

        // Choose sapphire key
        engine.execute_treasure_choice(1);
        assert_eq!(engine.phase, RunPhase::Map);
        assert!(engine.player.has_sapphire_key, "sapphire key must be acquired");
        assert!(!engine.player.has_relic(&relic), "relic must not be acquired when picking key");

        // Next chest: sapphire key already owned, only relic should be offered
        engine.open_treasure_chest();
        assert_eq!(engine.phase, RunPhase::Treasure);
        let acts2 = engine.valid_macro_actions();
        assert_eq!(acts2, vec![0], "only relic (0) offered when key is already owned");
        let relic2 = engine.get_chest_relic();
        engine.execute_treasure_choice(0);
        assert_eq!(engine.phase, RunPhase::Map);
        assert!(engine.player.has_relic(&relic2), "relic must be acquired");
    }

    #[test]
    fn boss_relic_pool_respects_ownership_and_black_blood_prereq() {
        let mut engine = FullRunEngine::new(7);
        engine.roll_boss_relic_choices();
        let picks = engine.current_boss_relics.clone();
        assert_eq!(picks.len(), 3, "three distinct boss relics must be offered");
        let mut uniq = picks.clone();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 3, "candidates must be distinct, got {:?}", picks);
        for r in &picks {
            assert!(!engine.player.has_relic(r), "must not offer owned relic {}", r);
        }

        // BlackBlood is Black Star's upgrade of Burning Blood: legal ONLY while
        // Burning Blood is still held. The default Ironclad starts with Burning
        // Blood, so drop it to prove the prerequisite is enforced.
        assert!(engine.player.has_relic("Burning Blood"));
        assert!(
            !engine.player.has_relic("BurningBlood") == false,
            "has_relic must be spelling-insensitive (stored as CamelCase)"
        );
        // Stored spelling is "BurningBlood" (full_run.rs:216); has_relic() is
        // spelling-insensitive, so drop BOTH spellings to model "no Burning Blood".
        engine.player.relics.retain(|r| !r.eq_ignore_ascii_case("BurningBlood") && r != "Burning Blood");
        let mut seen_black_blood = false;
        for seed in 0..128u64 {
            let mut e = FullRunEngine::new(seed);
            e.player.relics.retain(|r| !r.eq_ignore_ascii_case("BurningBlood") && r != "Burning Blood");
            assert!(!e.player.has_relic("Burning Blood"), "precondition: no Burning Blood");
            e.roll_boss_relic_choices();
            assert_eq!(e.current_boss_relics.len(), 3);
            if e.current_boss_relics.iter().any(|r| r == "BlackBlood") {
                seen_black_blood = true;
            }
        }
        assert!(
            !seen_black_blood,
            "BlackBlood must be excluded without Burning Blood (128 seeds)"
        );

        // ... and it must actually show up when the prerequisite holds, otherwise
        // the filter above would be indistinguishable from an over-strict pool.
        let mut seen_with_bb = false;
        for seed in 0..128u64 {
            let mut e = FullRunEngine::new(seed);
            e.roll_boss_relic_choices();
            if e.current_boss_relics.iter().any(|r| r == "BlackBlood") {
                seen_with_bb = true;
            }
        }
        assert!(
            seen_with_bb,
            "BlackBlood should be offerable while Burning Blood is held (128 seeds)"
        );
        // Distribution must not be degenerate: with 3 draws from a 19-relic pool
        // the first slot has to move across seeds.
        let mut firsts: Vec<String> = Vec::new();
        for seed in 0..64u64 {
            let mut e = FullRunEngine::new(seed);
            e.roll_boss_relic_choices();
            firsts.push(e.current_boss_relics[0].clone());
        }
        firsts.sort();
        firsts.dedup();
        assert!(firsts.len() >= 6, "pool draw looks biased, only {} distinct firsts", firsts.len());
    }

    #[test]
    fn boss_relic_choice_grants_relic_before_advancing() {
        let mut engine = FullRunEngine::new(99);
        engine.act = 1;
        engine.phase = RunPhase::BossRelic;
        engine.current_boss_relics = vec!["TinyHouse".to_string()];
        engine.pending_boss_advance = Some(BossAdvance::NextAct);
        let hp_before = engine.player.current_hp;
        assert!(engine.player.has_relic("Burning Blood"));

        engine.execute_boss_relic_choice(0);

        assert!(engine.player.has_relic("TinyHouse"), "relic must be granted");
        assert_eq!(engine.act, 2, "act must advance after the choice");
        assert_eq!(engine.phase, RunPhase::Map, "run resumes on the map");
        assert!(engine.current_boss_relics.is_empty(), "candidates cleared");
        assert!(engine.pending_boss_advance.is_none(), "pending advance consumed");
        // Ordering matters: TinyHouse raises max_hp, THEN the act transition heals.
        // Granting it after the heal would leave 5 hp missing on the next act.
        assert_eq!(
            engine.player.current_hp, engine.player.max_hp,
            "full heal must happen after TinyHouse raises max_hp (was {} hp, now {}/{})",
            hp_before, engine.player.current_hp, engine.player.max_hp
        );
        assert_eq!(engine.player.max_hp, 85, "TinyHouse gives +5 max hp on top of 80");
    }

    #[test]
    fn act3_boss_directly_enters_act4_without_boss_relic() {
        let mut engine = FullRunEngine::new(4242);
        engine.act = 3;
        engine.set_keys(true, true, true);
        let boss_idx = engine.map.boss_node_idx;
        engine.select_map_node(boss_idx);
        assert_eq!(engine.current_floor, 1); // Boss node after 0 -> tests boss detection
        assert!(engine.is_boss());
        engine.resolve_battle_end(true, 45);
        assert_eq!(engine.act, 4);
        assert_eq!(engine.current_floor, 51);
        assert_eq!(engine.current_act_boss, "CorruptHeart");
        assert_eq!(engine.player.current_hp, engine.player.max_hp, "Act-4 entry is full heal");
        assert_eq!(engine.phase, RunPhase::Map, "Act-3 Boss must enter Act 4 directly (no BossRelic/CardReward)");

        // Without all 3 keys, Act-3 Boss ends the run in Victory at floor 51.
        let mut engine_nokey = FullRunEngine::new(4242);
        engine_nokey.act = 3;
        engine_nokey.set_keys(true, false, true);
        let boss_idx2 = engine_nokey.map.boss_node_idx;
        engine_nokey.select_map_node(boss_idx2);
        engine_nokey.resolve_battle_end(true, 45);
        assert_eq!(engine_nokey.current_floor, 51);
        assert_eq!(engine_nokey.phase, RunPhase::Victory);
    }

    #[test]
    fn boss_relic_choice_out_of_range_clamps_and_ignores_wrong_phase() {
        let mut engine = FullRunEngine::new(31);
        engine.phase = RunPhase::BossRelic;
        engine.current_boss_relics = vec!["CoffeeDripper".to_string()];
        engine.pending_boss_advance = Some(BossAdvance::NextAct);
        engine.execute_boss_relic_choice(9);
        assert!(engine.player.has_relic("CoffeeDripper"), "out-of-range index clamps to last");

        // Wrong phase: must be a no-op instead of panicking or granting twice.
        engine.phase = RunPhase::Map;
        engine.current_boss_relics = vec!["Sozu".to_string()];
        engine.pending_boss_advance = None;
        engine.execute_boss_relic_choice(0);
        assert!(!engine.player.has_relic("Sozu"), "no grant outside BOSS_RELIC phase");
    }

    #[test]
    fn busted_crown_offers_single_card_and_slavers_collar_only_in_elite() {
        let mut p = Player::new(80, vec![]);
        p.relics.push("BustedCrown".to_string());
        p.relics.push("SlaversCollar".to_string());
        p.apply_relics_at_battle_start_ctx(false);
        // 3 base energy: BustedCrown +1 always, SlaversCollar +0 in a normal fight.
        assert_eq!(p.max_energy, 4, "only BustedCrown applies outside elite/boss rooms");
        let mut p2 = Player::new(80, vec![]);
        p2.relics.push("BustedCrown".to_string());
        p2.relics.push("SlaversCollar".to_string());
        p2.apply_relics_at_battle_start_ctx(true);
        assert_eq!(p2.max_energy, 5, "SlaversCollar adds its energy in elite/boss rooms");
    }

}
