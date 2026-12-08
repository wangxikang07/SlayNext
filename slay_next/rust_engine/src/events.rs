use crate::card::{Card, CardId, CardType};
use crate::player::{Player, PotionId};
use crate::campfire::Campfire;
use rand::{RngCore, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EventId {
    // Act 1 Events & Shrines
    ScrapOoze,
    GoldenWing,
    WorldOfGoop,
    LivingWall,
    BigFish,
    ShiningLight,
    TheCleric,
    Mushrooms,
    DeadAdventurer,
    MatchAndKeep,
    WomanInBlue,
    GoldenIdol,
    FaceTrader,
    SsserpentHead,
    AccursedBlacksmith,
    BonfireSpirits,
    Duplicator,
    Purifier,
    UpgradeShrine,
    WheelOfChange,
    TheLab,

    // Act 2 Events
    CouncilOfGhosts,
    Vampires,
    DrugDealer,
    Nest,
    TheLibrary,
    TheMausoleum,
    Colosseum,
    TheJoust,
    MaskedBandits,
    ForgottenAltar,
    CursedTome,
    BackToBasics,
    KnowingSkull,

    // Act 3 Events
    MindBloom,
    SensoryStone,
    Falling,
    WindingHalls,
    MoaiHead,
    TheMysteriousSphere,

    // Missing Shrines & Canonical Events (M3)
    TombRedMask,
    SecretPortal,
    Transmorgrifier,
    FountainOfCleansing,
    Designer,
    Nloth,
    Beggar,
    WeMeetAgain,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventCombatType {
    ColosseumFirst,
    ColosseumSecond,
    MaskedBandits,
    Mushrooms,
    DeadAdventurer,
    MindBloomWar,
    MysteriousSphere,
}

#[inline]
pub fn push_curse(player: &mut Player, deck: &mut Vec<Card>, id: CardId) {
    if !player.try_negate_curse() {
        deck.push(Card::new(id, false));
    }
}

fn apply_event_relic_only(player: &mut Player, relic: &str) {
    if player.has_relic(relic) {
        return;
    }
    player.relics.push(relic.to_string());
    if relic.eq_ignore_ascii_case("Strawberry") {
        player.max_hp += 7;
        player.heal(7);
    } else if relic.eq_ignore_ascii_case("Pear") {
        player.max_hp += 10;
        player.heal(10);
    } else if relic.eq_ignore_ascii_case("Mango") {
        player.max_hp += 14;
        player.heal(14);
    } else if relic.eq_ignore_ascii_case("Omamori") {
        player.omamori_charges = 2;
    }
}

fn grant_event_relic(player: &mut Player, deck: &mut Vec<Card>, gold: &mut i32, relic: &str) {
    if player.has_relic(relic) {
        return;
    }
    apply_event_relic_only(player, relic);
    if relic.eq_ignore_ascii_case("OldCoin") || relic.eq_ignore_ascii_case("Old Coin") {
        player.gain_gold(gold, 300);
    } else if relic.eq_ignore_ascii_case("Necronomicon") {
        push_curse(player, deck, CardId::Necronomicurse);
    }
}

pub fn grant_random_relic(player: &mut Player, pool: &[&str], rng: &mut Xoshiro256PlusPlus) {
    let unowned: Vec<&str> = pool
        .iter()
        .copied()
        .filter(|&r| !player.has_relic(r))
        .collect();
    let relic = if !unowned.is_empty() {
        unowned[(rng.next_u32() as usize) % unowned.len()]
    } else if !pool.is_empty() {
        pool[(rng.next_u32() as usize) % pool.len()]
    } else {
        return;
    };
    apply_event_relic_only(player, relic);
}

pub fn grant_random_tiered_relic(player: &mut Player, rng: &mut Xoshiro256PlusPlus) {
    let roll = rng.next_u32() % 100;
    let pool = if roll < 50 {
        crate::full_run::COMMON_RELICS
    } else if roll < 83 {
        crate::full_run::UNCOMMON_RELICS
    } else {
        crate::full_run::RARE_RELICS
    };
    grant_random_relic(player, pool, rng);
}

#[derive(Debug, Clone)]
pub struct GameEvent {
    pub id: EventId,
    pub name: String,
    pub options: Vec<String>,
    pub floor: usize,
}

impl GameEvent {
    pub fn roll_random(rng: &mut Xoshiro256PlusPlus, act: usize, used: &[EventId]) -> Self {
        let events = match act {
            1 => vec![
                EventId::ScrapOoze,
                EventId::GoldenWing,
                EventId::WorldOfGoop,
                EventId::LivingWall,
                EventId::BigFish,
                EventId::ShiningLight,
                EventId::TheCleric,
                EventId::Mushrooms,
                EventId::DeadAdventurer,
                EventId::MatchAndKeep,
                EventId::WomanInBlue,
                EventId::GoldenIdol,
                EventId::FaceTrader,
                EventId::SsserpentHead,
                EventId::AccursedBlacksmith,
                EventId::BonfireSpirits,
                EventId::Duplicator,
                EventId::Purifier,
                EventId::UpgradeShrine,
                EventId::WheelOfChange,
                EventId::TheLab,
                EventId::Transmorgrifier,
                EventId::FountainOfCleansing,
                EventId::WeMeetAgain,
            ],
            2 => vec![
                EventId::CouncilOfGhosts,
                EventId::Vampires,
                EventId::DrugDealer,
                EventId::Nest,
                EventId::TheLibrary,
                EventId::TheMausoleum,
                EventId::Colosseum,
                EventId::TheJoust,
                EventId::MaskedBandits,
                EventId::ForgottenAltar,
                EventId::CursedTome,
                EventId::BackToBasics,
                EventId::KnowingSkull,
                EventId::Beggar,
                EventId::Designer,
                EventId::Nloth,
                EventId::Duplicator,
                EventId::Purifier,
                EventId::UpgradeShrine,
                EventId::WheelOfChange,
                EventId::TheLab,
                EventId::Transmorgrifier,
                EventId::FountainOfCleansing,
                EventId::WeMeetAgain,
            ],
            _ => vec![
                EventId::Falling,
                EventId::MindBloom,
                EventId::MoaiHead,
                EventId::TheMysteriousSphere,
                EventId::SensoryStone,
                EventId::TombRedMask,
                EventId::WindingHalls,
                EventId::SecretPortal,
                EventId::Designer,
                EventId::Duplicator,
                EventId::Purifier,
                EventId::UpgradeShrine,
                EventId::WheelOfChange,
                EventId::TheLab,
                EventId::Transmorgrifier,
                EventId::FountainOfCleansing,
                EventId::WeMeetAgain,
            ],
        };

        // Fidelity audit Aug 2026: the real game shows each (non-shrine)
        // event at most once per run. Draw from the not-yet-seen subset;
        // fall back to the full pool only when everything was consumed.
        let filtered: Vec<EventId> = events.iter().copied().filter(|e| !used.contains(e)).collect();
        let events = if filtered.is_empty() { events } else { filtered };

        let id = events[(rng.next_u32() as usize) % events.len()];
        let default_floor = match act {
            1 => 10,
            2 => 25,
            _ => 38,
        };
        let mut ev = Self::from_id(id);
        ev.floor = default_floor;
        ev
    }

    pub fn with_floor(mut self, floor: usize) -> Self {
        self.floor = floor;
        if self.id == EventId::MindBloom {
            if floor <= 40 {
                self.options[2] = "I am Rich (Gain 999 Gold, Gain 2 Normalities)".to_string();
            } else {
                self.options[2] = "I am Healthy (Heal to Full, Gain Doubt Curse)".to_string();
            }
        }
        self
    }

    pub fn from_id(id: EventId) -> Self {
        match id {
            // === Act 1 ===
            EventId::ScrapOoze => Self {
                id,
                name: "Scrap Ooze".to_string(),
                options: vec!["Reach Inside (Lose 3 HP, 25% Gain Relic)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::GoldenWing => Self {
                id,
                name: "Golden Wing".to_string(),
                options: vec!["Card Removal (Lose 7 HP, Remove Strike)".to_string(), "Gather Gold (Gain 65G)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::WorldOfGoop => Self {
                id,
                name: "World of Goop".to_string(),
                options: vec!["Gather Gold (Gain 150G, Lose 10 HP)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::LivingWall => Self {
                id,
                name: "Living Wall".to_string(),
                options: vec!["Forget (Remove a Card)".to_string(), "Grow (Upgrade a Card)".to_string(), "Change (Transform a Card)".to_string()],
                floor: 10,
            },
            EventId::BigFish => Self {
                id,
                name: "Big Fish".to_string(),
                options: vec!["Banana (Heal 33% Max HP)".to_string(), "Donut (Gain 5 Max HP)".to_string(), "Box (Gain Relic, Regret Curse)".to_string()],
                floor: 10,
            },
            EventId::ShiningLight => Self {
                id,
                name: "Shining Light".to_string(),
                options: vec!["Enter (Upgrade 2 Random Cards, Lose 20% HP)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::TheCleric => Self {
                id,
                name: "The Cleric".to_string(),
                options: vec!["Heal (Heal 25% HP for 35G)".to_string(), "Purify (Remove Card for 50G)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::Mushrooms => Self {
                id,
                name: "Mushrooms".to_string(),
                options: vec![
                    "Stomp (Fight for Odd Mushroom Relic)".to_string(),
                    "Eat (Heal 25% Max HP, Gain Parasite Curse)".to_string(),
                ],
                floor: 10,
            },
            EventId::DeadAdventurer => Self {
                id,
                name: "Dead Adventurer".to_string(),
                options: vec!["Search (Gain 30G and Relic)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::MatchAndKeep => Self {
                id,
                name: "Match and Keep".to_string(),
                options: vec!["Play Game (0 Cards)".to_string()],
                floor: 10,
            },
            EventId::WomanInBlue => Self {
                id,
                name: "Woman in Blue".to_string(),
                options: vec!["Buy 1 Potion (20G)".to_string(), "Buy 2 Potions (30G)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::GoldenIdol => Self {
                id,
                name: "Golden Idol".to_string(),
                options: vec!["Take Idol (Lose 25% HP, Gain Golden Idol)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::FaceTrader => Self {
                id,
                name: "Face Trader".to_string(),
                options: vec![
                    "Touch (Lose 10% HP, Gain 75G)".to_string(),
                    "Trade (Lose 10% HP, Gain Face Relic)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 10,
            },
            EventId::SsserpentHead => Self {
                id,
                name: "Ssserpent".to_string(),
                options: vec!["Agree (Gain 175G, Gain Doubt Curse)".to_string(), "Refuse".to_string()],
                floor: 10,
            },
            EventId::AccursedBlacksmith => Self {
                id,
                name: "Accursed Blacksmith".to_string(),
                options: vec!["Forge (Upgrade Card)".to_string(), "Rummage (Gain Warped Tongs Relic, Gain Pain Curse)".to_string(), "Leave".to_string()],
                floor: 10,
            },
            EventId::BonfireSpirits => Self {
                id,
                name: "Bonfire Spirits".to_string(),
                options: vec!["Offer Strike".to_string(), "Offer Defend".to_string()],
                floor: 10,
            },
            EventId::Duplicator => Self {
                id,
                name: "Duplicator".to_string(),
                options: vec!["Duplicate Best Card".to_string()],
                floor: 10,
            },
            EventId::Purifier => Self {
                id,
                name: "Purifier".to_string(),
                options: vec!["Remove 1 Strike".to_string()],
                floor: 10,
            },
            EventId::UpgradeShrine => Self {
                id,
                name: "Upgrade Shrine".to_string(),
                options: vec!["Upgrade 1 Card".to_string()],
                floor: 10,
            },
            EventId::WheelOfChange => Self {
                id,
                name: "Wheel of Change".to_string(),
                options: vec!["Spin Wheel (Gain 100G)".to_string()],
                floor: 10,
            },
            EventId::TheLab => Self {
                id,
                name: "The Lab".to_string(),
                options: vec!["Search (Gain 3 Potions)".to_string()],
                floor: 10,
            },

            // === Act 2 ===
            EventId::CouncilOfGhosts => Self {
                id,
                name: "Council of Ghosts".to_string(),
                options: vec!["Accept (Lose 50% Max HP, Gain 5 Apparitions)".to_string(), "Refuse".to_string()],
                floor: 25,
            },
            EventId::Vampires => Self {
                id,
                name: "Vampires(?)".to_string(),
                options: vec!["Accept (Lose 30% Max HP, Replace Strikes with 5 Bites)".to_string(), "Refuse".to_string()],
                floor: 25,
            },
            EventId::DrugDealer => Self {
                id,
                name: "Drug Dealer".to_string(),
                options: vec![
                    "Test J.A.X. (Gain J.A.X. Card)".to_string(),
                    "Become Test Subject (Transform 2 Cards)".to_string(),
                    "Ingest Mutagens (Gain Mutagenic Strength Relic)".to_string(),
                ],
                floor: 25,
            },
            EventId::Nest => Self {
                id,
                name: "Nest".to_string(),
                options: vec!["Steal Gold (Gain 99G)".to_string(), "Obtain Ritual Dagger (Take 6 Damage)".to_string()],
                floor: 25,
            },
            EventId::TheLibrary => Self {
                id,
                name: "The Library".to_string(),
                options: vec!["Read (Choose 1 of 20 Cards)".to_string(), "Sleep (Heal 20 HP)".to_string()],
                floor: 25,
            },
            EventId::TheMausoleum => Self {
                id,
                name: "The Mausoleum".to_string(),
                options: vec!["Open Coffin (Gain Relic, Gain Writhe Curse)".to_string(), "Leave".to_string()],
                floor: 25,
            },
            EventId::Colosseum => Self {
                id,
                name: "Colosseum".to_string(),
                options: vec!["Cowardice (Leave)".to_string(), "Fight for Glory (Gain 100G and Relic)".to_string()],
                floor: 25,
            },
            EventId::TheJoust => Self {
                id,
                name: "The Joust".to_string(),
                options: vec!["Bet on Murderer (Gain 250G)".to_string(), "Leave".to_string()],
                floor: 25,
            },
            EventId::MaskedBandits => Self {
                id,
                name: "Masked Bandits".to_string(),
                options: vec!["Pay Gold".to_string(), "Fight for Red Mask (Gain Red Mask Relic)".to_string()],
                floor: 25,
            },
            EventId::ForgottenAltar => Self {
                id,
                name: "Forgotten Altar".to_string(),
                options: vec![
                    "Offer Golden Idol (Gain Bloody Idol)".to_string(),
                    "Offer Blood (Gain 5 Max HP, Lose 25% HP)".to_string(),
                    "Desecrate (Gain Decay Curse)".to_string(),
                ],
                floor: 25,
            },
            EventId::CursedTome => Self {
                id,
                name: "Cursed Tome".to_string(),
                options: vec!["Read On (Lose 16 HP, Gain Necronomicon / Enchiridion)".to_string(), "Leave".to_string()],
                floor: 25,
            },
            EventId::BackToBasics => Self {
                id,
                name: "Back to Basics".to_string(),
                options: vec!["Elegance (Remove 1 Card)".to_string(), "Simplicity (Upgrade All Strikes & Defends)".to_string()],
                floor: 25,
            },
            EventId::KnowingSkull => Self {
                id,
                name: "Knowing Skull".to_string(),
                options: vec!["Wish for Success (Gain 90G, Lose 6 HP)".to_string(), "Wish for Potion (Gain Potion, Lose 5 HP)".to_string(), "Leave".to_string()],
                floor: 25,
            },

            // === Act 3 ===
            EventId::MindBloom => Self {
                id,
                name: "Mind Bloom".to_string(),
                options: vec![
                    "I am War (Fight Boss, Gain Rare Relic)".to_string(),
                    "I am Awake (Upgrade All Cards, Gain Mark of the Bloom)".to_string(),
                    "I am Rich (Gain 999 Gold, Gain 2 Normalities)".to_string(),
                ],
                floor: 38,
            },
            EventId::SensoryStone => Self {
                id,
                name: "Sensory Stone".to_string(),
                options: vec!["Recall 1 Colorless Card (0 HP)".to_string(), "Recall 2 Colorless Cards (5 HP)".to_string(), "Recall 3 Colorless Cards (10 HP)".to_string()],
                floor: 38,
            },
            EventId::Falling => Self {
                id,
                name: "Falling".to_string(),
                options: vec![
                    "Land on Skill (Lose 1 Skill)".to_string(),
                    "Land on Power (Lose 1 Power)".to_string(),
                    "Land on Attack (Lose 1 Attack)".to_string(),
                ],
                floor: 38,
            },
            EventId::WindingHalls => Self {
                id,
                name: "Winding Halls".to_string(),
                options: vec![
                    "Embrace Madness (Gain 2 Madness, Lose 12.5% Max HP)".to_string(),
                    "Focus (Heal 25% Max HP, Gain Writhe Curse)".to_string(),
                    "Retrace Steps (Lose 5% Max HP)".to_string(),
                ],
                floor: 38,
            },
            EventId::MoaiHead => Self {
                id,
                name: "The Moai Head".to_string(),
                options: vec![
                    "Jump Inside (Lose 12.5% Max HP, Heal to Full)".to_string(),
                    "Offer Golden Idol (Gain 333 Gold)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 38,
            },
            EventId::TheMysteriousSphere => Self {
                id,
                name: "The Mysterious Sphere".to_string(),
                options: vec![
                    "Open Sphere (Fight 2 Orb Walkers, Gain Rare Relic)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 38,
            },

            // === Canonical Missing Events & Shrines ===
            EventId::TombRedMask => Self {
                id,
                name: "Tomb of Lord Red Mask".to_string(),
                options: vec![
                    "Don Mask (Gain 222 Gold)".to_string(),
                    "Offer All Gold (Gain Red Mask)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 42,
            },
            EventId::SecretPortal => Self {
                id,
                name: "Secret Portal".to_string(),
                options: vec![
                    "Enter Portal (Skip to Boss)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 42,
            },
            EventId::Transmorgrifier => Self {
                id,
                name: "Transmorgrifier".to_string(),
                options: vec![
                    "Transform a Card".to_string(),
                    "Leave".to_string(),
                ],
                floor: 10,
            },
            EventId::FountainOfCleansing => Self {
                id,
                name: "Fountain of Cleansing".to_string(),
                options: vec![
                    "Drink (Remove all Removable Curses)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 10,
            },
            EventId::Designer => Self {
                id,
                name: "Designer".to_string(),
                options: vec![
                    "Adjustments (Upgrade a Card for 40G)".to_string(),
                    "Clean Up (Remove a Card for 60G)".to_string(),
                    "Full Service (Remove & Upgrade for 90G)".to_string(),
                    "Punch (Lose 3 HP)".to_string(),
                ],
                floor: 25,
            },
            EventId::Nloth => Self {
                id,
                name: "N'loth".to_string(),
                options: vec![
                    "Offer Relic (Gain Nloth's Gift)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 25,
            },
            EventId::Beggar => Self {
                id,
                name: "Beggar".to_string(),
                options: vec![
                    "Offer Gold (Lose 75G, Remove a Card)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 20,
            },
            EventId::WeMeetAgain => Self {
                id,
                name: "We Meet Again!".to_string(),
                options: vec![
                    "Give Potion (Gain Relic)".to_string(),
                    "Give Gold (Pay 50G, Gain Relic)".to_string(),
                    "Leave".to_string(),
                ],
                floor: 15,
            },
        }
    }

    pub fn get_combat_monsters(&self, choice: usize, rng: &mut Xoshiro256PlusPlus) -> Option<(EventCombatType, Vec<String>)> {
        match self.id {
            EventId::Colosseum => {
                if self.name.contains("Part 2") {
                    if choice == 1 {
                        Some((EventCombatType::ColosseumSecond, vec!["Taskmaster".to_string(), "GremlinNob".to_string()]))
                    } else {
                        None
                    }
                } else {
                    if choice == 1 {
                        Some((EventCombatType::ColosseumFirst, vec!["SlaverBlue".to_string(), "SlaverRed".to_string()]))
                    } else {
                        None
                    }
                }
            }
            EventId::MaskedBandits => {
                if choice == 1 {
                    Some((EventCombatType::MaskedBandits, vec!["BanditPointy".to_string(), "BanditLeader".to_string(), "BanditBear".to_string()]))
                } else {
                    None
                }
            }
            EventId::Mushrooms => {
                if choice == 0 {
                    Some((EventCombatType::Mushrooms, vec!["FungiBeast".to_string(), "FungiBeast".to_string(), "FungiBeast".to_string()]))
                } else {
                    None
                }
            }
            EventId::DeadAdventurer => {
                if choice == 0 {
                    Some((EventCombatType::DeadAdventurer, vec!["GremlinNob".to_string()]))
                } else {
                    None
                }
            }
            EventId::MindBloom => {
                if choice == 0 {
                    let boss = match rng.next_u32() % 3 {
                        0 => "TheGuardian",
                        1 => "Hexaghost",
                        _ => "SlimeBoss",
                    };
                    Some((EventCombatType::MindBloomWar, vec![boss.to_string()]))
                } else {
                    None
                }
            }
            EventId::TheMysteriousSphere => {
                if choice == 0 {
                    Some((EventCombatType::MysteriousSphere, vec!["OrbWalker".to_string(), "OrbWalker".to_string()]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn resolve_choice(
        &self,
        choice: usize,
        player: &mut Player,
        deck: &mut Vec<Card>,
        gold: &mut i32,
        rng: &mut Xoshiro256PlusPlus,
    ) {
        self.resolve_choice_with_target(choice, player, deck, gold, rng, None);
    }

    pub fn resolve_choice_with_target(
        &self,
        choice: usize,
        player: &mut Player,
        deck: &mut Vec<Card>,
        gold: &mut i32,
        rng: &mut Xoshiro256PlusPlus,
        card_pos: Option<usize>,
    ) {
        self.resolve_choice_with_target_and_ascension(choice, player, deck, gold, rng, card_pos, 0);
    }

    pub fn resolve_choice_with_target_and_ascension(
        &self,
        choice: usize,
        player: &mut Player,
        deck: &mut Vec<Card>,
        gold: &mut i32,
        rng: &mut Xoshiro256PlusPlus,
        card_pos: Option<usize>,
        ascension_level: u8,
    ) {
        let a15 = ascension_level >= 15;
        match self.id {
            // === Act 1 ===
            EventId::ScrapOoze => {
                if choice == 0 {
                    // Fidelity audit Aug 2026 (decompiled ScrapOoze): A0 dmg=3 (A15=5),
                    // 25% relic chance per search.
                    let dmg = if a15 { 5 } else { 3 };
                    player.current_hp = (player.current_hp - dmg).max(1);
                    if rng.next_u32() % 100 < 25 {
                        grant_random_tiered_relic(player, rng);
                    }
                }
            }
            EventId::GoldenWing => {
                if choice == 0 {
                    player.current_hp = (player.current_hp - 7).max(1);
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| Campfire::best_toke_pos(deck));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                } else if choice == 1 {
                    player.gain_gold(gold, 65);
                }
            }
            EventId::WorldOfGoop => {
                // GoopPuddle.java: Gather is ALWAYS 75g & 11 dmg across A0-A20;
                // Leave loses random(20, 50)g (<A15) or random(35, 75)g (A15+).
                if choice == 0 {
                    player.gain_gold(gold, 75);
                    player.current_hp = (player.current_hp - 11).max(1);
                } else {
                    let (lo, hi): (u32, u32) = if a15 { (35, 75) } else { (20, 50) };
                    let loss = ((lo + (rng.next_u32() % (hi - lo + 1))) as i32).min(*gold);
                    *gold -= loss;
                }
            }
            EventId::LivingWall => {
                if choice == 0 {
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| Campfire::best_toke_pos(deck));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                } else if choice == 1 {
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && deck[p].can_upgrade())
                        .or_else(|| crate::full_run::best_smith_pos(deck));
                    if let Some(p) = pos {
                        deck[p].upgrade();
                    }
                } else if choice == 2 {
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| Campfire::best_toke_pos(deck));
                    if let Some(p) = pos {
                        deck.remove(p);
                        let pool = [
                            CardId::IronWave, CardId::PommelStrike, CardId::ShrugItOff,
                            CardId::Cleave, CardId::TrueGrit, CardId::Uppercut,
                        ];
                        let c = pool[(rng.next_u32() as usize) % pool.len()];
                        deck.push(Card::new(c, false));
                    }
                }
            }
            EventId::BigFish => {
                if choice == 0 {
                    player.heal(player.max_hp / 3);
                } else if choice == 1 {
                    player.max_hp += 5;
                    player.heal(5);
                } else if choice == 2 {
                    grant_random_tiered_relic(player, rng);
                    push_curse(player, deck, CardId::Regret);
                }
            }
            EventId::ShiningLight => {
                if choice == 0 {
                    let frac = if a15 { 0.30 } else { 0.20 };
                    let hp_loss = (player.max_hp as f32 * frac) as i32;
                    player.current_hp = (player.current_hp - hp_loss).max(1);
                    let mut count = 0;
                    for c in deck.iter_mut() {
                        if c.can_upgrade() && count < 2 {
                            c.upgrade();
                            count += 1;
                        }
                    }
                }
            }
            EventId::TheCleric => {
                let purge_cost = if a15 { 75 } else { 50 };
                if choice == 0 && *gold >= 35 {
                    *gold -= 35;
                    player.heal((player.max_hp as f32 * 0.25) as i32);
                } else if choice == 1 && *gold >= purge_cost {
                    *gold -= purge_cost;
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P)))
                        .or_else(|| deck.iter().position(|c| Campfire::is_purgeable(c.id)));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                }
            }
            EventId::Mushrooms => {
                if choice == 0 {
                    grant_event_relic(player, deck, gold, "OddMushroom");
                } else if choice == 1 {
                    let heal = (player.max_hp as f32 * 0.25) as i32;
                    player.heal(heal);
                    push_curse(player, deck, CardId::Parasite);
                }
            }
            EventId::DeadAdventurer => {
                if choice == 0 {
                    player.gain_gold(gold, 30);
                    grant_event_relic(player, deck, gold, "Vajra");
                }
            }
            EventId::MatchAndKeep => {
                // In real game (GremlinMatchGame), the minigame is skipped / unsupported in AI controller,
                // yielding 0 cards. We align simulation to award 0 cards rather than guaranteed Apotheosis.
            }
            EventId::WomanInBlue => {
                if choice == 0 && *gold >= 20 {
                    *gold -= 20;
                    let pot = get_random_ironclad_potion(rng);
                    player.obtain_potion_out_of_combat(pot);
                } else if choice == 1 && *gold >= 30 {
                    *gold -= 30;
                    let pot1 = get_random_ironclad_potion(rng);
                    let pot2 = get_random_ironclad_potion(rng);
                    player.obtain_potion_out_of_combat(pot1);
                    player.obtain_potion_out_of_combat(pot2);
                } else if a15 {
                    let dmg = ((player.max_hp as f32) * 0.05).ceil() as i32;
                    player.take_damage(dmg, rng);
                }
            }
            EventId::GoldenIdol => {
                if choice == 0 {
                    let frac = if a15 { 0.35 } else { 0.25 };
                    let hp_loss = (player.max_hp as f32 * frac) as i32;
                    player.current_hp = (player.current_hp - hp_loss).max(1);
                    grant_event_relic(player, deck, gold, "GoldenIdol");
                }
            }
            EventId::FaceTrader => {
                if choice == 0 {
                    let hp_loss = ((player.max_hp as f32) * 0.10).max(1.0) as i32;
                    player.current_hp = (player.current_hp - hp_loss).max(1);
                    player.gain_gold(gold, if a15 { 50 } else { 75 });
                } else if choice == 1 {
                    grant_event_relic(player, deck, gold, "CultistHead");
                }
            }
            EventId::SsserpentHead => {
                if choice == 0 {
                    player.gain_gold(gold, if a15 { 150 } else { 175 });
                    push_curse(player, deck, CardId::Doubt);
                }
            }
            EventId::AccursedBlacksmith => {
                if choice == 0 {
                    // Canonical Slay the Spire (AccursedBlacksmith.java:73-80):
                    // Forge upgrades 1 card with NO curse.
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && deck[p].can_upgrade())
                        .or_else(|| crate::full_run::best_smith_pos(deck));
                    if let Some(p) = pos {
                        deck[p].upgrade();
                    }
                } else if choice == 1 {
                    // Rummage obtains Warped Tongs and Pain curse.
                    grant_event_relic(player, deck, gold, "WarpedTongs");
                    push_curse(player, deck, CardId::Pain);
                }
            }
            EventId::BonfireSpirits => {
                let pos = if choice == 0 {
                    card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| deck.iter().position(|c| c.id.card_type() == CardType::Curse))
                        .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P)))
                        .or_else(|| deck.iter().position(|c| Campfire::is_purgeable(c.id)))
                } else {
                    card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P)))
                        .or_else(|| deck.iter().position(|c| Campfire::is_purgeable(c.id)))
                };
                if let Some(p) = pos {
                    let card = deck.remove(p);
                    // Fidelity canonical (decompiled Bonfire.java:123-143):
                    // BASIC (Strike/Defend): heal 0 (spirits are bored)
                    // CURSE: heal 0, obtain Spirit Poop relic
                    // COMMON / SPECIAL: heal 5
                    // UNCOMMON: heal to full
                    // RARE: +10 max HP, heal to full
                    if matches!(card.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P | CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P) {
                        // Basic: 0 heal
                    } else if card.id.card_type() == CardType::Curse {
                        if !player.has_relic("SpiritPoop") && !player.has_relic("Spirit Poop") {
                            grant_event_relic(player, deck, gold, "SpiritPoop");
                        }
                    } else if crate::full_run::REWARD_RARE.contains(&card.id) {
                        player.max_hp += 10;
                        let missing = player.max_hp - player.current_hp;
                        player.heal(missing);
                    } else if crate::full_run::REWARD_UNCOMMON.contains(&card.id) {
                        let missing = player.max_hp - player.current_hp;
                        player.heal(missing);
                    } else {
                        // Common / special: heal 5
                        player.heal(5);
                    }
                }
            }
            EventId::Duplicator => {
                let pos = card_pos
                    .filter(|&p| p < deck.len())
                    .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::DemonForm | CardId::Immolate | CardId::Whirlwind | CardId::Offering | CardId::Impervious)))
                    .or_else(|| if !deck.is_empty() { Some(0) } else { None });
                if let Some(p) = pos {
                    let c = deck[p];
                    deck.push(c);
                }
            }
            EventId::Purifier => {
                if choice == 0 {
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| Campfire::best_toke_pos(deck));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                }
            }
            EventId::UpgradeShrine => {
                if choice == 0 {
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && deck[p].can_upgrade())
                        .or_else(|| crate::full_run::best_smith_pos(deck));
                    if let Some(p) = pos {
                        deck[p].upgrade();
                    }
                }
            }
            EventId::WheelOfChange => {
                // Fidelity audit: real wheel has 6 outcomes (100g / 10 dmg / remove /
                // heal 15% / gold loss / 15% max HP loss). +25 approximates the EV.
                if choice == 0 {
                    player.gain_gold(gold, 25);
                }
            }
            EventId::TheLab => {
                if choice == 0 {
                    let count = if a15 { 2 } else { 3 };
                    for _ in 0..count {
                        let pot = get_random_ironclad_potion(rng);
                        player.obtain_potion_out_of_combat(pot);
                    }
                }
            }

            // === Act 2 ===
            EventId::CouncilOfGhosts => {
                if choice == 0 {
                    player.max_hp = (player.max_hp / 2).max(1);
                    player.current_hp = player.current_hp.min(player.max_hp);
                    let count = if a15 { 3 } else { 5 };
                    for _ in 0..count {
                        deck.push(Card::new(CardId::Apparition, false));
                    }
                }
            }
            EventId::Vampires => {
                if choice == 0 {
                    player.max_hp = ((player.max_hp as f32 * 0.70) as i32).max(1);
                    player.current_hp = player.current_hp.min(player.max_hp);
                    deck.retain(|c| c.id != CardId::Strike_R && c.id != CardId::Strike_G && c.id != CardId::Strike_B && c.id != CardId::Strike_P);
                    for _ in 0..5 {
                        deck.push(Card::new(CardId::Bite, false));
                    }
                }
            }
            EventId::DrugDealer => {
                if choice == 0 {
                    deck.push(Card::new(CardId::Jax, false));
                } else if choice == 1 {
                    let pool = [
                        CardId::IronWave, CardId::PommelStrike, CardId::ShrugItOff,
                        CardId::Cleave, CardId::TrueGrit, CardId::Uppercut,
                        CardId::Whirlwind, CardId::FlameBarrier, CardId::Carnage,
                    ];
                    for _ in 0..2 {
                        let pos = deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P));
                        if let Some(p) = pos {
                            deck.remove(p);
                            let c = pool[(rng.next_u32() as usize) % pool.len()];
                            deck.push(Card::new(c, false));
                        }
                    }
                } else if choice == 2 {
                    grant_event_relic(player, deck, gold, "MutagenicStrength");
                }
            }
            EventId::Nest => {
                if choice == 0 {
                    player.gain_gold(gold, if a15 { 50 } else { 99 });
                } else if choice == 1 {
                    let unblocked = player.take_damage(6, rng);
                    let _ = unblocked;
                    deck.push(Card::new(CardId::RitualDagger, false));
                }
            }
            EventId::TheLibrary => {
                if choice == 0 {
                    // Canonical decompiled TheLibrary.java: generate 20 random Ironclad
                    // cards using standard card drop rates: 60% Common, 37% Uncommon, 3% Rare.
                    // Player picks 1 card among the 20 offered.
                    let mut candidates = Vec::with_capacity(20);
                    for _ in 0..20 {
                        let roll = rng.next_u32() % 100;
                        let pool = if roll < 60 {
                            crate::full_run::REWARD_COMMON
                        } else if roll < 97 {
                            crate::full_run::REWARD_UNCOMMON
                        } else {
                            crate::full_run::REWARD_RARE
                        };
                        candidates.push(pool[(rng.next_u32() as usize) % pool.len()]);
                    }
                    let best_card = candidates.iter().copied()
                        .max_by_key(|&c| {
                            if crate::full_run::REWARD_RARE.contains(&c) { 2 }
                            else if crate::full_run::REWARD_UNCOMMON.contains(&c) { 1 }
                            else { 0 }
                        })
                        .unwrap_or(CardId::IronWave);
                    deck.push(Card::new(best_card, false));
                } else if choice == 1 {
                    let frac = if a15 { 0.20 } else { 0.33 };
                    player.heal(((player.max_hp as f32) * frac).round() as i32);
                }
            }
            EventId::TheMausoleum => {
                if choice == 0 {
                    grant_random_tiered_relic(player, rng);
                    if a15 || (rng.next_u32() % 100) < 50 {
                        push_curse(player, deck, CardId::Writhe);
                    }
                }
            }
            EventId::Colosseum => {
                if choice == 1 {
                    player.take_damage(36, rng);
                    player.gain_gold(gold, 100);
                    grant_random_tiered_relic(player, rng);
                }
            }
            EventId::TheJoust => {
                // Fidelity audit (decompiled TheJoust): bet 50g, 70% chance +250g,
                // 30% chance lose the bet. +125 is the expected value.
                if choice == 0 {
                    player.gain_gold(gold, 125);
                }
            }
            EventId::MaskedBandits => {
                if choice == 0 {
                    *gold = 0;
                } else if choice == 1 {
                    grant_event_relic(player, deck, gold, "RedMask");
                    player.take_damage(12, rng);
                }
            }
            EventId::ForgottenAltar => {
                if choice == 0 {
                    if let Some(pos) = player.relics.iter().position(|r| r == "GoldenIdol" || r == "Golden Idol") {
                        player.relics.remove(pos);
                        grant_event_relic(player, deck, gold, "BloodyIdol");
                    }
                } else if choice == 1 {
                    let frac = if a15 { 0.35 } else { 0.25 };
                    let loss = ((player.max_hp as f32) * frac).round() as i32;
                    player.max_hp += 5;
                    player.take_damage(loss, rng);
                } else if choice == 2 {
                    push_curse(player, deck, CardId::Decay);
                }
            }
            EventId::CursedTome => {
                if choice == 0 {
                    player.take_damage(if a15 { 21 } else { 16 }, rng);
                    if player.current_hp > 0 {
                        let book_roll = rng.next_u32() % 3;
                        if book_roll == 0 {
                            grant_event_relic(player, deck, gold, "Necronomicon");
                        } else if book_roll == 1 {
                            grant_event_relic(player, deck, gold, "Enchiridion");
                        } else {
                            grant_event_relic(player, deck, gold, "NilrysCodex");
                        }
                    }
                }
            }
            EventId::BackToBasics => {
                if choice == 1 {
                    for c in deck.iter_mut() {
                        if matches!(c.id, CardId::Strike_R | CardId::Defend_R | CardId::Strike_G | CardId::Defend_G | CardId::Strike_B | CardId::Defend_B | CardId::Strike_P | CardId::Defend_P) {
                            c.upgraded = true;
                        }
                    }
                } else if choice == 0 {
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P)))
                        .or_else(|| deck.iter().position(|c| Campfire::is_purgeable(c.id)));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                }
            }
            EventId::KnowingSkull => {
                // KnowingSkull.java has NO A15 cost scaling in STS bytecode.
                if choice == 0 {
                    player.gain_gold(gold, 90);
                    player.take_damage(6, rng);
                } else if choice == 1 {
                    let pot = get_random_ironclad_potion(rng);
                    player.take_damage(5, rng);
                    player.obtain_potion_out_of_combat(pot);
                }
            }

            // === Act 3 ===
            EventId::MindBloom => {
                if choice == 0 {
                    // Hypothetical lookahead placeholder matching EventOutcomeModel.java:282
                    // (real runs enter MindBloomWar combat and call full_run::grant_relic).
                    if !player.has_relic("Pear") {
                        player.relics.push("Pear".to_string());
                    }
                    player.gain_gold(gold, if ascension_level >= 13 { 25 } else { 50 });
                } else if choice == 1 {
                    // "I am Awake": Upgrade all upgradable cards in deck and gain Mark of the Bloom.
                    for c in deck.iter_mut() {
                        if c.can_upgrade() {
                            c.upgrade();
                        }
                    }
                    grant_event_relic(player, deck, gold, "MarkOfTheBloom");
                } else if choice == 2 {
                    // "I am Rich" on floor <= 40 vs "I am Healthy" on floor > 40.
                    if self.floor <= 40 {
                        player.gain_gold(gold, 999);
                        push_curse(player, deck, CardId::Normality);
                        push_curse(player, deck, CardId::Normality);
                    } else {
                        player.heal(player.max_hp);
                        push_curse(player, deck, CardId::Doubt);
                    }
                }
            }
            EventId::SensoryStone => {
                let colorless_pool = [
                    CardId::Apotheosis,
                    CardId::HandOfGreed,
                    CardId::MasterOfStrategy,
                    CardId::ThinkingAhead,
                    CardId::TheBomb,
                    CardId::SecretTechnique,
                    CardId::SecretWeapon,
                    CardId::Panacea,
                    CardId::Mayhem,
                    CardId::Chrysalis,
                    CardId::Metamorphosis,
                    CardId::SadisticNature,
                    CardId::Panache,
                    CardId::Finesse,
                    CardId::FlashOfSteel,
                    CardId::BandageUp,
                ];
                let count = match choice {
                    0 => 1,
                    1 => {
                        player.take_damage(5, rng);
                        2
                    }
                    2 => {
                        player.take_damage(10, rng);
                        3
                    }
                    _ => 1,
                };
                for _ in 0..count {
                    let c = colorless_pool[(rng.next_u32() as usize) % colorless_pool.len()];
                    deck.push(Card::new(c, false));
                }
            }
            EventId::Falling => {
                // Canonical order: 0: Skill, 1: Power, 2: Attack
                let target_type = match choice {
                    0 => Some(CardType::Skill),
                    1 => Some(CardType::Power),
                    2 => Some(CardType::Attack),
                    _ => None,
                };
                if let Some(tt) = target_type {
                    let matching_indices: Vec<usize> = deck
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.id.card_type() == tt && Campfire::is_purgeable(c.id))
                        .map(|(i, _)| i)
                        .collect();
                    if !matching_indices.is_empty() {
                        let idx = if let Some(p) = card_pos.filter(|&p| matching_indices.contains(&p)) {
                            p
                        } else {
                            matching_indices[(rng.next_u32() as usize) % matching_indices.len()]
                        };
                        deck.remove(idx);
                    }
                }
            }
            EventId::WindingHalls => {
                if choice == 0 {
                    // Option 0: Embrace Madness - Lose 12.5% (A15: 18%) max HP damage, gain 2 Madness.
                    let frac = if a15 { 0.18 } else { 0.125 };
                    let loss = (player.max_hp as f32 * frac) as i32;
                    player.take_damage(loss, rng);
                    deck.push(Card::new(CardId::Madness, false));
                    deck.push(Card::new(CardId::Madness, false));
                } else if choice == 1 {
                    // Option 1: Focus - Heal 25% (A15: 20%) max HP, gain Writhe.
                    let heal_frac = if a15 { 0.20 } else { 0.25 };
                    player.heal((player.max_hp as f32 * heal_frac) as i32);
                    push_curse(player, deck, CardId::Writhe);
                } else if choice == 2 {
                    // Option 2: Retrace Steps - Lose 5% max HP, no curse.
                    let max_loss = ((player.max_hp as f32 * 0.05) as i32).max(1);
                    player.max_hp = (player.max_hp - max_loss).max(1);
                    player.current_hp = player.current_hp.min(player.max_hp);
                }
            }
            EventId::MoaiHead => {
                if choice == 0 {
                    // Option 0: Jump Inside - Lose 12.5% (A15: 18%) max HP, heal to full HP!
                    let frac = if a15 { 0.18 } else { 0.125 };
                    let loss = (player.max_hp as f32 * frac) as i32;
                    player.max_hp = (player.max_hp - loss).max(1);
                    let missing = player.max_hp - player.current_hp;
                    if missing > 0 {
                        player.heal(missing);
                    }
                } else if choice == 1 {
                    // Option 1: Offer Golden Idol - Trade Golden Idol for 333 gold.
                    if let Some(pos) = player.relics.iter().position(|r| r == "GoldenIdol" || r == "Golden Idol") {
                        player.relics.remove(pos);
                        player.gain_gold(gold, 333);
                    }
                }
            }
            EventId::TheMysteriousSphere => {
                if choice == 0 {
                    // 2 Orb Walkers fight outcome: take 18 damage, gain 50 Gold & Rare Relic.
                    player.take_damage(18, rng);
                    if player.current_hp > 0 {
                        player.gain_gold(gold, 50);
                        grant_random_relic(player, crate::full_run::RARE_RELICS, rng);
                    }
                }
            }

            // === Canonical Missing Events & Shrines ===
            EventId::TombRedMask => {
                if choice == 0 {
                    // Don Mask: if player holds Red Mask, gain 222 gold.
                    if player.has_relic("RedMask") || player.has_relic("Red Mask") {
                        player.gain_gold(gold, 222);
                    }
                } else if choice == 1 {
                    // Offer All Gold: player loses all gold, receives Red Mask.
                    *gold = 0;
                    if !player.has_relic("RedMask") && !player.has_relic("Red Mask") {
                        grant_event_relic(player, deck, gold, "RedMask");
                    }
                }
            }
            EventId::SecretPortal => {
                // Option 0: Teleport directly to Act 3 Boss in full run simulation.
                // Option 1: Leave.
            }
            EventId::Transmorgrifier => {
                if choice == 0 {
                    // Transform a card: remove basic card, replace with Ironclad card.
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Defend_R | CardId::Strike_G | CardId::Defend_G | CardId::Strike_B | CardId::Defend_B | CardId::Strike_P | CardId::Defend_P)))
                        .or_else(|| deck.iter().position(|c| Campfire::is_purgeable(c.id)));
                    if let Some(p) = pos {
                        deck.remove(p);
                        let pool = [
                            CardId::IronWave, CardId::PommelStrike, CardId::ShrugItOff,
                            CardId::Cleave, CardId::TrueGrit, CardId::Uppercut,
                            CardId::Whirlwind, CardId::FlameBarrier, CardId::Carnage,
                        ];
                        let c = pool[(rng.next_u32() as usize) % pool.len()];
                        deck.push(Card::new(c, false));
                    }
                }
            }
            EventId::FountainOfCleansing => {
                if choice == 0 {
                    // Remove all removable curses from deck.
                    deck.retain(|c| {
                        if c.id.card_type() == CardType::Curse {
                            matches!(c.id, CardId::AscendersBane | CardId::CurseOfTheBell | CardId::Necronomicurse)
                        } else {
                            true
                        }
                    });
                }
            }
            EventId::Designer => {
                let c_upg = if a15 { 50 } else { 40 };
                let c_rem = if a15 { 75 } else { 60 };
                let c_full = if a15 { 110 } else { 90 };
                if choice == 0 && *gold >= c_upg {
                    *gold -= c_upg;
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && deck[p].can_upgrade())
                        .or_else(|| crate::full_run::best_smith_pos(deck));
                    if let Some(p) = pos {
                        deck[p].upgrade();
                    }
                } else if choice == 1 && *gold >= c_rem {
                    *gold -= c_rem;
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| Campfire::best_toke_pos(deck));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                } else if choice == 2 && *gold >= c_full {
                    *gold -= c_full;
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| Campfire::best_toke_pos(deck));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                    if let Some(upg_pos) = crate::full_run::best_smith_pos(deck) {
                        deck[upg_pos].upgrade();
                    }
                } else if choice == 3 {
                    player.take_damage(if a15 { 5 } else { 3 }, rng);
                }
            }
            EventId::Nloth => {
                if choice == 0 {
                    if !player.relics.is_empty() {
                        player.relics.remove(0);
                    }
                    grant_event_relic(player, deck, gold, "NlothsGift");
                }
            }
            EventId::Beggar => {
                if choice == 0 && *gold >= 75 {
                    *gold -= 75;
                    let pos = card_pos
                        .filter(|&p| p < deck.len() && Campfire::is_purgeable(deck[p].id))
                        .or_else(|| deck.iter().position(|c| matches!(c.id, CardId::Strike_R | CardId::Defend_R | CardId::Strike_G | CardId::Defend_G | CardId::Strike_B | CardId::Defend_B | CardId::Strike_P | CardId::Defend_P)))
                        .or_else(|| deck.iter().position(|c| Campfire::is_purgeable(c.id)));
                    if let Some(p) = pos {
                        deck.remove(p);
                    }
                }
            }
            EventId::WeMeetAgain => {
                if choice == 0 {
                    if let Some(slot) = player.potions.iter_mut().find(|s| s.is_some()) {
                        *slot = None;
                        let pool = if rng.next_u32() % 2 == 0 {
                            crate::full_run::COMMON_RELICS
                        } else {
                            crate::full_run::UNCOMMON_RELICS
                        };
                        grant_random_relic(player, pool, rng);
                    }
                } else if choice == 1 && *gold >= 50 {
                    *gold -= 50;
                    grant_random_tiered_relic(player, rng);
                }
            }
        }
    }

    pub fn get_card_candidates_for_choice(
        &self,
        choice: usize,
        deck: &[Card],
        gold: i32,
    ) -> Vec<usize> {
        self.get_card_candidates_for_choice_with_ascension(choice, deck, gold, 0)
    }

    pub fn get_card_candidates_for_choice_with_ascension(
        &self,
        choice: usize,
        deck: &[Card],
        gold: i32,
        ascension_level: u8,
    ) -> Vec<usize> {
        let a15 = ascension_level >= 15;
        match self.id {
            EventId::GoldenWing => {
                if choice == 0 {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::LivingWall => {
                if choice == 0 || choice == 2 {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else if choice == 1 {
                    deck.iter().enumerate().filter(|(_, c)| c.can_upgrade()).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::TheCleric => {
                let purge_cost = if a15 { 75 } else { 50 };
                if choice == 1 && gold >= purge_cost {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::AccursedBlacksmith => {
                if choice == 0 {
                    deck.iter().enumerate().filter(|(_, c)| c.can_upgrade()).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::Duplicator => {
                (0..deck.len()).collect()
            }
            EventId::Purifier => {
                if choice == 0 {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::UpgradeShrine => {
                if choice == 0 {
                    deck.iter().enumerate().filter(|(_, c)| c.can_upgrade()).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::BackToBasics => {
                if choice == 0 {
                    deck.iter().enumerate().filter(|(_, c)| matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::Falling => {
                let target_type = match choice {
                    0 => Some(CardType::Skill),
                    1 => Some(CardType::Power),
                    2 => Some(CardType::Attack),
                    _ => None,
                };
                if let Some(tt) = target_type {
                    deck.iter().enumerate().filter(|(_, c)| c.id.card_type() == tt && Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::Transmorgrifier => {
                if choice == 0 {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::Designer => {
                let c_upg = if a15 { 50 } else { 40 };
                let c_rem = if a15 { 75 } else { 60 };
                let c_full = if a15 { 110 } else { 90 };
                if choice == 0 && gold >= c_upg {
                    deck.iter().enumerate().filter(|(_, c)| c.can_upgrade()).map(|(i, _)| i).collect()
                } else if (choice == 1 && gold >= c_rem) || (choice == 2 && gold >= c_full) {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            EventId::Beggar => {
                if choice == 0 && gold >= 75 {
                    deck.iter().enumerate().filter(|(_, c)| Campfire::is_purgeable(c.id)).map(|(i, _)| i).collect()
                } else {
                    vec![]
                }
            }
            _ => vec![],
        }
    }

    pub fn is_upgrade_choice(&self, choice: usize) -> bool {
        match self.id {
            EventId::LivingWall => choice == 1,
            EventId::Designer => choice == 0,
            EventId::AccursedBlacksmith => choice == 0,
            EventId::UpgradeShrine => choice == 0,
            _ => false,
        }
    }
}

/// 3-Tier Macro Event Decision Engine.
/// Evaluates candidate options across survival hard vetoes (Tier 1),
/// synergy overrides (Tier 2), and multi-attribute utility scoring (Tier 3).
pub fn eval_safe_event_choice(
    event: &GameEvent,
    player: &Player,
    deck: &[Card],
    gold: i32,
    floor: usize,
) -> usize {
    eval_safe_event_choice_with_ascension(event, player, deck, gold, floor, 0)
}

pub fn eval_safe_event_choice_with_ascension(
    event: &GameEvent,
    player: &Player,
    deck: &[Card],
    gold: i32,
    floor: usize,
    ascension_level: u8,
) -> usize {
    let n_opts = event.options.len();
    if n_opts <= 1 {
        return 0;
    }

    let a15 = ascension_level >= 15;
    let a13 = ascension_level >= 13;
    let scrap_ooze_dmg = if a15 { 5 } else { 3 };
    let shining_light_frac = if a15 { 0.30 } else { 0.20 };
    let cleric_purge_cost = if a15 { 75 } else { 50 };
    let golden_idol_frac = if a15 { 0.35 } else { 0.25 };
    let face_trader_gold = if a15 { 50 } else { 75 };
    let ssserpent_gold = if a15 { 150 } else { 175 };
    let ghosts_card_val = if a15 { 72.0 } else { 120.0 };
    let nest_gold = if a15 { 50 } else { 99 };
    let library_heal_frac = if a15 { 0.20 } else { 0.33 };
    let mausoleum_curse_cost = if a15 { 100.0 } else { 50.0 };
    let altar_sac_frac = if a15 { 0.35 } else { 0.25 };
    let cursed_tome_dmg = if a15 { 21 } else { 16 };
    let mind_bloom_war_gold = if a13 { 25 } else { 50 };
    let winding_halls_dmg_frac = if a15 { 0.18 } else { 0.125 };
    let winding_halls_heal_frac = if a15 { 0.20 } else { 0.25 };
    let moai_frac = if a15 { 0.18 } else { 0.125 };
    let designer_adj_cost = if a15 { 50 } else { 40 };
    let designer_clean_cost = if a15 { 75 } else { 60 };
    let designer_full_cost = if a15 { 110 } else { 90 };
    let designer_punch_dmg = if a15 { 5 } else { 3 };
    let goop_leave_gold_loss = if a15 { -55 } else { -35 };

    let cur_hp = player.current_hp;
    let max_hp = player.max_hp.max(1);
    let hp_ratio = cur_hp as f32 / max_hp as f32;
    let woman_leave_dmg = if a15 {
        -((max_hp as f32 * 0.05).ceil() as i32)
    } else {
        0
    };
    let has_omamori = player.has_relic("Omamori");
    let has_bloom = player.has_relic("MarkOfTheBloom") || player.has_relic("Mark of the Bloom");
    let has_golden_idol = player.has_relic("GoldenIdol") || player.has_relic("Golden Idol");
    let has_red_mask = player.has_relic("RedMask") || player.has_relic("Red Mask");

    let has_basic_strike = deck.iter().any(|c| {
        matches!(
            c.id,
            CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P
        )
    });
    let has_basic_defend = deck.iter().any(|c| {
        matches!(
            c.id,
            CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P
        )
    });
    let has_removable_curse = deck.iter().any(|c| {
        c.id.card_type() == CardType::Curse
            && !matches!(
                c.id,
                CardId::AscendersBane | CardId::CurseOfTheBell | CardId::Necronomicurse
            )
    });
    let unupgraded_basics = deck
        .iter()
        .filter(|c| {
            !c.upgraded
                && matches!(
                    c.id,
                    CardId::Strike_R
                        | CardId::Defend_R
                        | CardId::Strike_G
                        | CardId::Defend_G
                        | CardId::Strike_B
                        | CardId::Defend_B
                        | CardId::Strike_P
                        | CardId::Defend_P
                )
        })
        .count();
    let strikes_count = deck
        .iter()
        .filter(|c| {
            matches!(
                c.id,
                CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P
            )
        })
        .count();

    // =========================================================================
    // Tier 2: Synergy Overrides (Deterministic High-Value Plays)
    // =========================================================================
    match event.id {
        EventId::BigFish => {
            if cur_hp >= (max_hp * 90 / 100) {
                return 1; // Donut: permanent +5 Max HP when already healthy
            } else if cur_hp <= (max_hp * 65 / 100) {
                return 0; // Banana: heal 33% max HP when injured
            }
        }
        EventId::MoaiHead => {
            if has_golden_idol {
                return 1; // Offer Golden Idol: +333 Gold with zero penalty
            } else if ((max_hp - cur_hp) > 35 || cur_hp <= (max_hp as f32 * 0.35) as i32) && !has_bloom {
                return 0; // Jump Inside: massive survival turnaround (heal to 100% full)
            } else {
                return 2; // Leave safely
            }
        }
        EventId::ForgottenAltar => {
            if has_golden_idol {
                return 0; // Transform Golden Idol into Bloody Idol (5 HP heal on gold pickup)
            }
        }
        EventId::TombRedMask => {
            if has_red_mask {
                return 0; // Don Mask: free +222 Gold
            } else if gold <= 50 {
                return 1; // Bargain trade: get Red Mask for <=50 gold
            } else {
                return 2; // Leave: preserve large gold stash
            }
        }
        EventId::FountainOfCleansing => {
            if has_removable_curse {
                return 0; // Drink: purge all removable curses
            } else {
                return 1; // Leave: no curses to clean
            }
        }
        EventId::BonfireSpirits => {
            if has_basic_strike {
                return 0; // Offer Strike: remove strike (0 heal)
            } else if has_basic_defend {
                return 1; // Offer Defend: remove defend (0 heal)
            } else {
                return 0;
            }
        }
        EventId::WeMeetAgain => {
            if player.potions.iter().any(|p| p.is_some()) {
                return 0; // Give potion -> gain Rare Relic Pen Nib
            } else if gold >= 50 {
                return 1; // 50 Gold -> gain Uncommon Relic Happy Flower
            } else {
                return 2; // Leave
            }
        }
        EventId::Designer => {
            if gold >= designer_full_cost && (has_basic_strike || has_basic_defend) {
                return 2; // Full service: purge basic card & upgrade a card
            } else if gold >= designer_clean_cost && (has_basic_strike || has_basic_defend) {
                return 1; // Clean up: purge basic card
            } else if gold >= designer_adj_cost {
                return 0; // Adjustments: upgrade a card
            } else if cur_hp > designer_punch_dmg {
                return 3; // Punch (-3 / -5 HP)
            } else {
                return 0;
            }
        }
        EventId::BackToBasics => {
            if unupgraded_basics >= 3 {
                return 1; // Simplicity: upgrade all basic cards simultaneously
            } else {
                return 0; // Elegance: remove 1 basic card
            }
        }
        EventId::Beggar => {
            if gold >= 75 && (has_basic_strike || has_basic_defend || has_removable_curse) {
                return 0; // Offer gold: purge card
            } else {
                return 1; // Leave
            }
        }
        EventId::TheLibrary => {
            if cur_hp <= (max_hp as f32 * (if a15 { 0.30 } else { 0.40 })) as i32 && !has_bloom {
                return 1; // Sleep: heal 33% / 20% max HP
            } else {
                return 0; // Read: card draft
            }
        }
        EventId::WindingHalls => {
            if cur_hp >= (max_hp as f32 * 0.70) as i32 && !has_omamori {
                return 2; // Retrace Steps: lose 5% max HP, avoid curses
            }
        }
        EventId::Falling => {
            // Options: 0: Skill (Defend), 1: Power, 2: Attack (Strike)
            if has_basic_strike {
                return 2; // Purge basic Strike
            } else if has_basic_defend {
                return 0; // Purge basic Defend
            } else if deck.iter().any(|c| c.id.card_type() == CardType::Skill) {
                return 0;
            } else if deck.iter().any(|c| c.id.card_type() == CardType::Attack) {
                return 2;
            } else {
                return 1;
            }
        }
        EventId::MindBloom => {
            if floor <= 40 {
                if !has_omamori {
                    if cur_hp >= (max_hp * 90 / 100) && !has_bloom {
                        return 1; // I am Awake: Upgrade all cards
                    } else {
                        return 0; // I am War: Rare relic + 50G (A13: 25G)
                    }
                }
            } else {
                if cur_hp <= (max_hp * 50 / 100) && !has_bloom {
                    return 2; // I am Healthy: Full heal + Doubt
                } else if cur_hp >= (max_hp * 90 / 100) && !has_bloom {
                    return 1; // I am Awake
                } else {
                    return 0; // I am War
                }
            }
        }
        _ => {}
    }

    // =========================================================================
    // Tier 1: Survival Hard Veto
    // =========================================================================
    let is_vetoed = |choice: usize| -> bool {
        match event.id {
            EventId::ScrapOoze => {
                choice == 0 && (cur_hp <= scrap_ooze_dmg || cur_hp <= 6)
            }
            EventId::GoldenWing => {
                choice == 0 && (cur_hp <= 7 || cur_hp <= 18 || hp_ratio <= 0.25)
            }
            EventId::WorldOfGoop => {
                choice == 0 && (cur_hp <= 11 || cur_hp <= 18 || hp_ratio <= 0.25)
            }
            EventId::ShiningLight => {
                let dmg = (max_hp as f32 * shining_light_frac).round() as i32;
                choice == 0 && (cur_hp <= dmg || cur_hp <= 18 || hp_ratio <= 0.25)
            }
            EventId::TheCleric => {
                (choice == 0 && gold < 35) || (choice == 1 && gold < cleric_purge_cost)
            }
            EventId::GoldenIdol => {
                let dmg = (max_hp as f32 * golden_idol_frac) as i32;
                choice == 0 && (cur_hp <= dmg || cur_hp <= 18 || hp_ratio <= 0.25)
            }
            EventId::FaceTrader => {
                let dmg = (max_hp / 10).max(1);
                choice == 0 && (cur_hp <= dmg || cur_hp <= 12)
            }
            EventId::WomanInBlue => {
                let can_take_pot = player.can_obtain_potions() || player.can_auto_free_potion_slot();
                (choice == 0 && (gold < 20 || !can_take_pot))
                    || (choice == 1 && (gold < 30 || !can_take_pot))
            }
            EventId::AccursedBlacksmith => {
                choice == 1 && !has_omamori
            }
            EventId::CouncilOfGhosts => {
                choice == 0 && max_hp <= 50
            }
            EventId::Vampires => {
                choice == 0 && strikes_count <= 1
            }
            EventId::Nest => {
                choice == 1 && (cur_hp <= 6 || cur_hp <= 15)
            }
            EventId::Colosseum => {
                choice == 1 && (cur_hp <= 38 || cur_hp <= 40)
            }
            EventId::MaskedBandits => {
                (choice == 1 && cur_hp <= 12) || (choice == 0 && gold >= 150 && cur_hp > 12)
            }
            EventId::ForgottenAltar => {
                let dmg = (max_hp as f32 * altar_sac_frac).round() as i32;
                choice == 1 && (cur_hp <= dmg || cur_hp <= 18)
            }
            EventId::CursedTome => {
                choice == 0 && (cur_hp <= cursed_tome_dmg || cur_hp <= 20)
            }
            EventId::KnowingSkull => {
                (choice == 0 && (cur_hp <= 6 || cur_hp <= 12))
                    || (choice == 1 && (cur_hp <= 5 || cur_hp <= 12))
            }
            EventId::MindBloom => {
                (choice == 1 && cur_hp < (max_hp * 90 / 100))
                    || (choice == 2 && floor <= 40 && !has_omamori)
            }
            EventId::SensoryStone => {
                (choice == 1 && cur_hp <= 5) || (choice == 2 && cur_hp <= 10)
            }
            EventId::WindingHalls => {
                let dmg = (max_hp as f32 * winding_halls_dmg_frac).round() as i32;
                choice == 0 && cur_hp <= dmg
            }
            EventId::MoaiHead => {
                choice == 0 && has_bloom
            }
            EventId::TheMysteriousSphere => {
                choice == 0 && (cur_hp <= 18 || cur_hp <= 22)
            }
            EventId::Designer => {
                (choice == 0 && gold < designer_adj_cost)
                    || (choice == 1 && gold < designer_clean_cost)
                    || (choice == 2 && gold < designer_full_cost)
                    || (choice == 3 && cur_hp <= designer_punch_dmg)
            }
            EventId::Beggar => {
                choice == 0 && gold < 75
            }
            EventId::WeMeetAgain => {
                (choice == 0 && !player.potions.iter().any(|p| p.is_some()))
                    || (choice == 1 && gold < 50)
            }
            _ => false,
        }
    };

    let valid_choices: Vec<usize> = (0..n_opts).filter(|&i| !is_vetoed(i)).collect();

    // If all options were vetoed, fallback to the least damaging option (or Leave)
    if valid_choices.is_empty() {
        if n_opts > 1 {
            return n_opts - 1; // Leave / Refuse is typically the final option
        }
        return 0;
    }
    if valid_choices.len() == 1 {
        return valid_choices[0];
    }

    // =========================================================================
    // Tier 3: Multi-Attribute Utility Scoring
    // =========================================================================
    let score_option = |choice: usize| -> f32 {
        let (delta_hp, delta_max_hp, delta_gold, card_val, relic_val, curse_cost): (
            i32,
            i32,
            i32,
            f32,
            f32,
            f32,
        ) = match event.id {
            EventId::ScrapOoze => match choice {
                0 => (-scrap_ooze_dmg, 0, 0, 0.0, 20.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::GoldenWing => match choice {
                0 => (-7, 0, 0, 60.0, 0.0, 0.0),
                1 => (0, 0, 65, 0.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::WorldOfGoop => match choice {
                0 => (-11, 0, 75, 0.0, 0.0, 0.0),
                _ => (0, 0, goop_leave_gold_loss, 0.0, 0.0, 0.0),
            },
            EventId::LivingWall => match choice {
                0 => (0, 0, 0, 60.0, 0.0, 0.0),
                1 => (0, 0, 0, 40.0, 0.0, 0.0),
                _ => (0, 0, 0, 35.0, 0.0, 0.0),
            },
            EventId::BigFish => match choice {
                0 => (max_hp / 3, 0, 0, 0.0, 0.0, 0.0),
                1 => (5, 5, 0, 0.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 80.0, 100.0),
            },
            EventId::ShiningLight => match choice {
                0 => (-((max_hp as f32 * shining_light_frac).round() as i32), 0, 0, 80.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::TheCleric => match choice {
                0 => ((max_hp as f32 * 0.25) as i32, 0, -35, 0.0, 0.0, 0.0),
                1 => (0, 0, -cleric_purge_cost, 60.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Mushrooms => match choice {
                0 => (0, 0, 0, 0.0, 80.0, 0.0),
                _ => ((max_hp as f32 * 0.25) as i32, 0, 0, 0.0, 0.0, 60.0),
            },
            EventId::DeadAdventurer => match choice {
                0 => (0, 0, 30, 0.0, 100.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::WomanInBlue => match choice {
                0 => (0, 0, -20, 25.0, 0.0, 0.0),
                1 => (0, 0, -30, 45.0, 0.0, 0.0),
                _ => (woman_leave_dmg, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::GoldenIdol => match choice {
                0 => (-((max_hp as f32 * golden_idol_frac) as i32), 0, 0, 0.0, 150.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::FaceTrader => match choice {
                0 => (-((max_hp / 10).max(1)), 0, face_trader_gold, 0.0, 0.0, 0.0),
                1 => (0, 0, 0, 0.0, 60.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::SsserpentHead => match choice {
                0 => (0, 0, ssserpent_gold, 0.0, 0.0, 100.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::AccursedBlacksmith => match choice {
                0 => (0, 0, 0, 50.0, 0.0, 0.0),
                1 => (0, 0, 0, 0.0, 80.0, 250.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::CouncilOfGhosts => match choice {
                0 => (0, -(max_hp / 2), 0, ghosts_card_val, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Vampires => match choice {
                0 => (0, -((max_hp as f32 * 0.30) as i32), 0, 50.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::DrugDealer => match choice {
                0 => (0, 0, 0, 50.0, 0.0, 0.0),
                1 => (0, 0, 0, 40.0, 0.0, 0.0),
                2 => (0, 0, 0, 0.0, 120.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Nest => match choice {
                0 => (0, 0, nest_gold, 0.0, 0.0, 0.0),
                _ => (-6, 0, 0, 75.0, 0.0, 0.0),
            },
            EventId::TheLibrary => match choice {
                0 => (0, 0, 0, 50.0, 0.0, 0.0),
                _ => ((max_hp as f32 * library_heal_frac).round() as i32, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::TheMausoleum => match choice {
                0 => (0, 0, 0, 0.0, 80.0, mausoleum_curse_cost),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Colosseum => match choice {
                1 => (-38, 0, 100, 0.0, 160.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::TheJoust => match choice {
                0 => (0, 0, 125, 0.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::MaskedBandits => match choice {
                0 => (0, 0, -gold, 0.0, 0.0, 0.0),
                _ => (-12, 0, 0, 0.0, 150.0, 0.0),
            },
            EventId::ForgottenAltar => match choice {
                0 => (0, 0, 0, 0.0, 180.0, 0.0),
                1 => (-((max_hp as f32 * altar_sac_frac).round() as i32), 5, 0, 0.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 100.0),
            },
            EventId::CursedTome => match choice {
                0 => (-cursed_tome_dmg, 0, 0, 0.0, 180.0, 33.3),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::BackToBasics => match choice {
                0 => (0, 0, 0, 60.0, 0.0, 0.0),
                _ => (0, 0, 0, (unupgraded_basics as f32 * 25.0), 0.0, 0.0),
            },
            EventId::KnowingSkull => match choice {
                0 => (-6, 0, 90, 0.0, 0.0, 0.0),
                1 => (-5, 0, 0, 30.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::MindBloom => match choice {
                0 => (0, 10, mind_bloom_war_gold, 0.0, 100.0, 0.0),
                1 => (0, 0, 0, 150.0, 0.0, 0.0),
                _ => {
                    if floor <= 40 {
                        (0, 0, 999, 0.0, 0.0, 500.0)
                    } else {
                        (max_hp - cur_hp, 0, 0, 0.0, 0.0, 100.0)
                    }
                }
            },
            EventId::SensoryStone => match choice {
                0 => (0, 0, 0, 35.0, 0.0, 0.0),
                1 => (-5, 0, 0, 65.0, 0.0, 0.0),
                _ => (-10, 0, 0, 90.0, 0.0, 0.0),
            },
            EventId::Falling => match choice {
                0 => (0, 0, 0, 50.0, 0.0, 0.0),
                1 => (0, 0, 0, -50.0, 0.0, 0.0),
                _ => (0, 0, 0, 60.0, 0.0, 0.0),
            },
            EventId::WindingHalls => match choice {
                0 => (-((max_hp as f32 * winding_halls_dmg_frac).round() as i32), 0, 0, 30.0, 0.0, 0.0),
                1 => ((max_hp as f32 * winding_halls_heal_frac).round() as i32, 0, 0, 0.0, 0.0, 100.0),
                _ => (0, -(((max_hp as f32 * 0.05) as i32).max(1)), 0, 0.0, 0.0, 0.0),
            },
            EventId::MoaiHead => match choice {
                0 => (max_hp - cur_hp, -((max_hp as f32 * moai_frac).round() as i32), 0, 0.0, 0.0, 0.0),
                1 => (0, 0, 333, 0.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::TheMysteriousSphere => match choice {
                0 => (-18, 0, 50, 0.0, 160.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::TombRedMask => match choice {
                0 => (0, 0, 222, 0.0, 0.0, 0.0),
                1 => (0, 0, -gold, 0.0, 150.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::SecretPortal => match choice {
                0 => (0, 0, 0, 0.0, 0.0, 0.0),
                _ => (0, 0, 0, 10.0, 0.0, 0.0),
            },
            EventId::Transmorgrifier => match choice {
                0 => (0, 0, 0, 35.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::FountainOfCleansing => match choice {
                0 => (0, 0, 0, 100.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Designer => match choice {
                0 => (0, 0, -designer_adj_cost, 40.0, 0.0, 0.0),
                1 => (0, 0, -designer_clean_cost, 60.0, 0.0, 0.0),
                2 => (0, 0, -designer_full_cost, 100.0, 0.0, 0.0),
                _ => (-designer_punch_dmg, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Nloth => match choice {
                0 => (0, 0, 0, 0.0, 30.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::Beggar => match choice {
                0 => (0, 0, -75, 60.0, 0.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            EventId::WeMeetAgain => match choice {
                0 => (0, 0, 0, 0.0, 150.0, 0.0),
                1 => (0, 0, -50, 0.0, 120.0, 0.0),
                _ => (0, 0, 0, 0.0, 0.0, 0.0),
            },
            _ => (0, 0, 0, 0.0, 0.0, 0.0),
        };

        let effective_curse = if has_omamori { 0.0 } else { curse_cost };

        let penalty_mult = 1.0 + 3.5 * (1.0 - hp_ratio) * (1.0 - hp_ratio);
        let u_hp = if delta_hp < 0 {
            delta_hp as f32 * penalty_mult * 2.0
        } else if delta_hp > 0 {
            let eff_heal = (delta_hp as f32).min((max_hp - cur_hp) as f32).max(0.0);
            eff_heal * (1.5 * (1.0 - hp_ratio) + 0.5)
        } else {
            0.0
        };

        let u_max_hp = if delta_max_hp > 0 {
            delta_max_hp as f32 * 8.0
        } else {
            delta_max_hp as f32 * 12.0
        };

        let gold_mult = if floor <= 16 {
            1.0
        } else if floor <= 33 {
            0.8
        } else {
            0.5
        };
        let u_gold = delta_gold as f32 * gold_mult * 0.6;

        u_hp + u_max_hp + u_gold + card_val + relic_val - effective_curse
    };

    let mut best_choice = valid_choices[0];
    let mut best_score = -1e9f32;
    for &choice in &valid_choices {
        let s = score_option(choice);
        if s > best_score {
            best_score = s;
            best_choice = choice;
        }
    }

    best_choice
}

/// fidelity10 parity harness: resolve one event choice against a synthetic
/// primitive state and return the resulting primitives (hp, max_hp, gold,
/// deck as (name, upgraded), relics_added). Lets tools/test_encoding_parity.py
/// cross-check the Rust event outcomes against the Java EventOutcomeModel
/// without spinning up a full run engine. Returns None for unknown events.
pub fn event_outcome(
    event_name: &str,
    choice: usize,
    hp: i32,
    max_hp: i32,
    gold: i32,
    deck_names: &[String],
    seed: u64,
) -> Option<(i32, i32, i32, Vec<(String, bool)>, Vec<String>)> {
    event_outcome_with_ascension(event_name, choice, hp, max_hp, gold, deck_names, seed, 0)
}

pub fn event_outcome_with_ascension(
    event_name: &str,
    choice: usize,
    hp: i32,
    max_hp: i32,
    gold: i32,
    deck_names: &[String],
    seed: u64,
    ascension_level: u8,
) -> Option<(i32, i32, i32, Vec<(String, bool)>, Vec<String>)> {
    const ALL_IDS: &[EventId] = &[
        EventId::ScrapOoze, EventId::GoldenWing, EventId::WorldOfGoop, EventId::LivingWall,
        EventId::BigFish, EventId::ShiningLight, EventId::TheCleric, EventId::Mushrooms,
        EventId::DeadAdventurer, EventId::MatchAndKeep, EventId::WomanInBlue, EventId::GoldenIdol,
        EventId::FaceTrader, EventId::SsserpentHead, EventId::AccursedBlacksmith,
        EventId::BonfireSpirits, EventId::Duplicator, EventId::Purifier, EventId::UpgradeShrine,
        EventId::WheelOfChange, EventId::TheLab,
        EventId::CouncilOfGhosts, EventId::Vampires, EventId::DrugDealer, EventId::Nest,
        EventId::TheLibrary, EventId::TheMausoleum, EventId::Colosseum, EventId::TheJoust,
        EventId::MaskedBandits, EventId::ForgottenAltar, EventId::CursedTome, EventId::BackToBasics,
        EventId::KnowingSkull,
        EventId::MindBloom, EventId::SensoryStone, EventId::Falling, EventId::WindingHalls,
        EventId::MoaiHead, EventId::TheMysteriousSphere,
        EventId::TombRedMask, EventId::SecretPortal, EventId::Transmorgrifier, EventId::FountainOfCleansing,
        EventId::Designer, EventId::Nloth, EventId::Beggar, EventId::WeMeetAgain,
    ];
    let id = ALL_IDS
        .iter()
        .copied()
        .find(|&id| {
            let n = GameEvent::from_id(id).name;
            n == event_name
                || n.eq_ignore_ascii_case(event_name)
                || (n == "The Moai Head" && event_name == "Moai Head")
                || (n == "Moai Head" && event_name == "The Moai Head")
                || (n == "The Mysterious Sphere" && event_name == "Mysterious Sphere")
                || (n == "Mysterious Sphere" && event_name == "The Mysterious Sphere")
        })?;
    let ev = GameEvent::from_id(id);
    let mut player = Player::new(max_hp, Vec::new());
    player.current_hp = hp;
    let mut deck: Vec<Card> = deck_names
        .iter()
        .map(|n| {
            let upgraded = n.ends_with('+');
            Card::new(CardId::from_str(n.trim_end_matches('+')), upgraded)
        })
        .collect();
    let mut gold_mut = gold;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    ev.resolve_choice_with_target_and_ascension(
        choice,
        &mut player,
        &mut deck,
        &mut gold_mut,
        &mut rng,
        None,
        ascension_level,
    );
    let deck_out: Vec<(String, bool)> = deck
        .iter()
        .map(|c| (c.name().trim_end_matches('+').to_string(), c.upgraded))
        .collect();
    Some((player.current_hp, player.max_hp, gold_mut, deck_out, player.relics.to_vec()))
}

/// Rarity-weighted Ironclad potion drop matching `decompiled/helpers/PotionHelper.java`:
/// 65% Common / 25% Uncommon / 10% Rare (`HeartOfIron` is Rare, `ElixirPotion` is Uncommon, `BloodPotion` is Common).
pub fn get_random_ironclad_potion(rng: &mut Xoshiro256PlusPlus) -> PotionId {
    const COMMON: [PotionId; 17] = [
        PotionId::BloodPotion,
        PotionId::FirePotion,
        PotionId::BlockPotion,
        PotionId::StrengthPotion,
        PotionId::SpeedPotion,
        PotionId::DexterityPotion,
        PotionId::SwiftPotion,
        PotionId::FlexPotion,
        PotionId::BlessingOfTheForge,
        PotionId::EnergyPotion,
        PotionId::ExplosivePotion,
        PotionId::WeakPotion,
        PotionId::FearPotion,
        PotionId::AttackPotion,
        PotionId::SkillPotion,
        PotionId::PowerPotion,
        PotionId::ColorlessPotion,
    ];
    const UNCOMMON: [PotionId; 9] = [
        PotionId::ElixirPotion,
        PotionId::RegenPotion,
        PotionId::DuplicationPotion,
        PotionId::DistilledChaos,
        PotionId::LiquidBronze,
        PotionId::GamblersBrew,
        PotionId::EssenceOfSteel,
        PotionId::AncientPotion,
        PotionId::LiquidMemories,
    ];
    const RARE: [PotionId; 7] = [
        PotionId::HeartOfIron,
        PotionId::CultistPotion,
        PotionId::FairyInABottle,
        PotionId::FruitJuice,
        PotionId::EntropicBrew,
        PotionId::SmokeBomb,
        PotionId::SneckoOil,
    ];
    let roll = rng.next_u32() % 100;
    if roll < 65 {
        COMMON[(rng.next_u32() as usize) % COMMON.len()]
    } else if roll < 90 {
        UNCOMMON[(rng.next_u32() as usize) % UNCOMMON.len()]
    } else {
        RARE[(rng.next_u32() as usize) % RARE.len()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_test_player(hp: i32, max_hp: i32) -> Player {
        let mut p = Player::new(max_hp, Vec::new());
        p.current_hp = hp;
        p
    }

    fn make_starter_deck() -> Vec<Card> {
        vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
        ]
    }

    const ALL_48_EVENTS: [EventId; 48] = [
        EventId::ScrapOoze,
        EventId::GoldenWing,
        EventId::WorldOfGoop,
        EventId::LivingWall,
        EventId::BigFish,
        EventId::ShiningLight,
        EventId::TheCleric,
        EventId::Mushrooms,
        EventId::DeadAdventurer,
        EventId::MatchAndKeep,
        EventId::WomanInBlue,
        EventId::GoldenIdol,
        EventId::FaceTrader,
        EventId::SsserpentHead,
        EventId::AccursedBlacksmith,
        EventId::BonfireSpirits,
        EventId::Duplicator,
        EventId::Purifier,
        EventId::UpgradeShrine,
        EventId::WheelOfChange,
        EventId::TheLab,
        EventId::CouncilOfGhosts,
        EventId::Vampires,
        EventId::DrugDealer,
        EventId::Nest,
        EventId::TheLibrary,
        EventId::TheMausoleum,
        EventId::Colosseum,
        EventId::TheJoust,
        EventId::MaskedBandits,
        EventId::ForgottenAltar,
        EventId::CursedTome,
        EventId::BackToBasics,
        EventId::KnowingSkull,
        EventId::MindBloom,
        EventId::SensoryStone,
        EventId::Falling,
        EventId::WindingHalls,
        EventId::MoaiHead,
        EventId::TheMysteriousSphere,
        EventId::TombRedMask,
        EventId::SecretPortal,
        EventId::Transmorgrifier,
        EventId::FountainOfCleansing,
        EventId::Designer,
        EventId::Nloth,
        EventId::Beggar,
        EventId::WeMeetAgain,
    ];

    #[test]
    fn test_act3_pool_removes_act2_intrusions_and_adds_canonical_events() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
        let mut observed_ids = std::collections::HashSet::new();

        for _ in 0..2000 {
            let ev = GameEvent::roll_random(&mut rng, 3, &[]);
            observed_ids.insert(ev.id);
        }

        assert!(!observed_ids.contains(&EventId::CouncilOfGhosts));
        assert!(!observed_ids.contains(&EventId::TheLibrary));
        assert!(observed_ids.contains(&EventId::TombRedMask));
        assert!(observed_ids.contains(&EventId::SecretPortal));
        assert!(observed_ids.contains(&EventId::Transmorgrifier));
        assert!(observed_ids.contains(&EventId::FountainOfCleansing));
        assert!(observed_ids.contains(&EventId::Falling));
        assert!(observed_ids.contains(&EventId::MindBloom));
        assert!(observed_ids.contains(&EventId::MoaiHead));
        assert!(observed_ids.contains(&EventId::TheMysteriousSphere));
        assert!(observed_ids.contains(&EventId::SensoryStone));
        assert!(observed_ids.contains(&EventId::WindingHalls));
    }

    #[test]
    fn test_act1_and_act2_pool_integrity() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(54321);
        let mut act1_ids = std::collections::HashSet::new();
        let mut act2_ids = std::collections::HashSet::new();

        for _ in 0..2000 {
            act1_ids.insert(GameEvent::roll_random(&mut rng, 1, &[]).id);
            act2_ids.insert(GameEvent::roll_random(&mut rng, 2, &[]).id);
        }

        assert!(act1_ids.contains(&EventId::BigFish));
        assert!(act1_ids.contains(&EventId::GoldenIdol));
        assert!(act1_ids.contains(&EventId::Transmorgrifier));
        assert!(act1_ids.contains(&EventId::FountainOfCleansing));
        assert!(act1_ids.contains(&EventId::WeMeetAgain));

        assert!(act2_ids.contains(&EventId::CouncilOfGhosts));
        assert!(act2_ids.contains(&EventId::TheLibrary));
        assert!(act2_ids.contains(&EventId::Beggar));
        assert!(act2_ids.contains(&EventId::Designer));
        assert!(act2_ids.contains(&EventId::Nloth));
    }

    #[test]
    fn test_semantic_fix_moai_head() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let ev = GameEvent::from_id(EventId::MoaiHead);
        assert_eq!(ev.options.len(), 3);

        // Option 0: Jump Inside -> Lose 12.5% max HP, HEAL TO FULL HP!
        let mut p = make_test_player(20, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(p.max_hp, 70, "80 - 12.5% (10) = 70 max HP");
        assert_eq!(p.current_hp, 70, "Must heal to full max HP (70)!");
        assert_eq!(gold, 100, "Option 0 must NOT grant gold!");

        // Option 1: Offer Golden Idol (holding idol) -> Consumes Golden Idol, gains 333 gold
        let mut p2 = make_test_player(50, 80);
        p2.relics.push("GoldenIdol".to_string());
        let mut deck2 = make_starter_deck();
        let mut gold2 = 50;
        ev.resolve_choice(1, &mut p2, &mut deck2, &mut gold2, &mut rng);
        assert_eq!(gold2, 383, "50 + 333 = 383 gold");
        assert!(!p2.has_relic("GoldenIdol"), "Golden Idol must be consumed!");

        // Option 1: Offer Golden Idol (without idol) -> No gold, no panic
        let mut p3 = make_test_player(50, 80);
        let mut deck3 = make_starter_deck();
        let mut gold3 = 50;
        ev.resolve_choice(1, &mut p3, &mut deck3, &mut gold3, &mut rng);
        assert_eq!(gold3, 50);

        // Option 2: Leave -> No-op
        let mut p4 = make_test_player(50, 80);
        let mut deck4 = make_starter_deck();
        let mut gold4 = 50;
        ev.resolve_choice(2, &mut p4, &mut deck4, &mut gold4, &mut rng);
        assert_eq!(p4.current_hp, 50);
        assert_eq!(p4.max_hp, 80);
        assert_eq!(gold4, 50);
    }

    #[test]
    fn test_semantic_fix_falling() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let ev = GameEvent::from_id(EventId::Falling);
        assert_eq!(ev.options.len(), 3);
        assert!(ev.options[0].to_lowercase().contains("skill"));
        assert!(ev.options[1].to_lowercase().contains("power"));
        assert!(ev.options[2].to_lowercase().contains("attack"));

        let base_deck = vec![
            Card::new(CardId::Defend_R, false), // Skill
            Card::new(CardId::Inflame, false),  // Power
            Card::new(CardId::Strike_R, false), // Attack
        ];

        let mut p = make_test_player(70, 80);
        let mut gold = 100;

        // Choice 0: Skill
        let mut deck = base_deck.clone();
        ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(deck.len(), 2);
        assert!(deck.iter().all(|c| c.id.card_type() != CardType::Skill));

        // Choice 1: Power
        let mut deck = base_deck.clone();
        ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(deck.len(), 2);
        assert!(deck.iter().all(|c| c.id.card_type() != CardType::Power));

        // Choice 2: Attack
        let mut deck = base_deck.clone();
        ev.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(deck.len(), 2);
        assert!(deck.iter().all(|c| c.id.card_type() != CardType::Attack));
    }

    #[test]
    fn test_semantic_fix_winding_halls() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let ev = GameEvent::from_id(EventId::WindingHalls);
        assert_eq!(ev.options.len(), 3);

        // Option 0: Embrace Madness
        let mut p = make_test_player(60, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(p.max_hp, 80, "Option 0 must NOT reduce max HP!");
        assert_eq!(p.current_hp, 50, "60 - 10 = 50 HP");
        assert_eq!(deck.iter().filter(|c| c.id == CardId::Madness).count(), 2);

        // Option 1: Focus
        let mut p = make_test_player(40, 80);
        let mut deck = make_starter_deck();
        ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(p.current_hp, 60);
        assert_eq!(deck.iter().filter(|c| c.id == CardId::Writhe).count(), 1);

        // Option 2: Retrace Steps
        let mut p = make_test_player(80, 80);
        let mut deck = make_starter_deck();
        ev.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(p.max_hp, 76);
        assert_eq!(p.current_hp, 76);
        assert_eq!(deck.iter().filter(|c| c.id.card_type() == CardType::Curse).count(), 0);
        assert_eq!(deck.len(), 10);
    }

    #[test]
    fn test_semantic_fix_mind_bloom() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

        // Option 0
        let ev = GameEvent::from_id(EventId::MindBloom);
        let mut p = make_test_player(50, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
        assert!(p.has_relic("Pear"));
        assert_eq!(gold, 150);

        // Option 1
        let mut p = make_test_player(50, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev.resolve_choice(1, &mut p, &mut deck, &mut gold, &mut rng);
        assert!(p.has_relic("MarkOfTheBloom"));
        assert!(deck.iter().all(|c| c.upgraded));
        assert_eq!(deck.iter().filter(|c| c.id == CardId::Normality).count(), 0);

        // Option 2 on floor <= 40
        let ev_rich = GameEvent::from_id(EventId::MindBloom).with_floor(38);
        let mut p = make_test_player(50, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev_rich.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(gold, 1099);
        assert_eq!(deck.iter().filter(|c| c.id == CardId::Normality).count(), 2);

        // Option 2 on floor > 40
        let ev_healthy = GameEvent::from_id(EventId::MindBloom).with_floor(45);
        let mut p = make_test_player(20, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        ev_healthy.resolve_choice(2, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(p.current_hp, 80);
        assert_eq!(gold, 100);
        assert_eq!(deck.iter().filter(|c| c.id == CardId::Doubt).count(), 1);
        assert_eq!(deck.iter().filter(|c| c.id == CardId::Normality).count(), 0);
    }

    #[test]
    fn test_semantic_fix_mysterious_sphere() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let ev = GameEvent::from_id(EventId::TheMysteriousSphere);
        assert_eq!(ev.options.len(), 2);

        let mut p = make_test_player(50, 80);
        let mut deck = make_starter_deck();
        let mut gold = 100;
        let initial_deck_len = deck.len();
        ev.resolve_choice(0, &mut p, &mut deck, &mut gold, &mut rng);
        assert_eq!(p.current_hp, 32);
        assert_eq!(gold, 150);
        assert!(!p.relics.is_empty() && crate::full_run::RARE_RELICS.contains(&p.relics.last().unwrap().as_str()));
        assert_eq!(deck.len(), initial_deck_len);

        let mut p2 = make_test_player(50, 80);
        let mut deck2 = make_starter_deck();
        let mut gold2 = 100;
        ev.resolve_choice(1, &mut p2, &mut deck2, &mut gold2, &mut rng);
        assert_eq!(p2.current_hp, 50);
        assert_eq!(gold2, 100);
    }

    #[test]
    fn test_all_48_events_exhaustive_execution_no_panic() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(999);

        for &event_id in &ALL_48_EVENTS {
            let ev = GameEvent::from_id(event_id);
            assert!(!ev.name.is_empty());
            assert!(!ev.options.is_empty());

            for choice in 0..ev.options.len() {
                let mut player = make_test_player(50, 80);
                player.relics.push("GoldenIdol".to_string());
                player.relics.push("RedMask".to_string());
                player.relics.push("Vajra".to_string());
                player.potions[0] = Some(PotionId::BlockPotion);
                let mut deck = make_starter_deck();
                deck.push(Card::new(CardId::Inflame, false));
                deck.push(Card::new(CardId::Doubt, false));
                let mut gold = 200;

                ev.resolve_choice(choice, &mut player, &mut deck, &mut gold, &mut rng);

                assert!(player.current_hp >= 1);
                assert!(player.max_hp >= 1);
                assert!(gold >= 0);
            }

            let mut player = make_test_player(50, 80);
            let mut deck = make_starter_deck();
            let mut gold = 100;
            ev.resolve_choice(99, &mut player, &mut deck, &mut gold, &mut rng);
        }
    }

    #[test]
    fn test_event_outcome_parity_harness_for_all_events() {
        let deck_names = vec![
            "Strike_R".to_string(),
            "Defend_R".to_string(),
            "Bash".to_string(),
        ];

        for &event_id in &ALL_48_EVENTS {
            let ev = GameEvent::from_id(event_id);
            for choice in 0..ev.options.len() {
                let res = event_outcome(&ev.name, choice, 50, 80, 100, &deck_names, 42);
                assert!(res.is_some());
                let (hp, max_hp, gold, deck_out, _) = res.unwrap();
                assert!(hp >= 1);
                assert!(max_hp >= 1);
                assert!(gold >= 0);
                assert!(!deck_out.is_empty());
            }
        }
    }
}

