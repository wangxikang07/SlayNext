use crate::card::{Card, CardId, CardType};
use crate::full_run::{COMMON_RELICS, UNCOMMON_RELICS, RARE_RELICS, SHOP_RELICS, TREASURE_RELICS};
use crate::player::{Player, PotionId};
use rand::RngCore;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Debug, Clone)]
pub struct ShopItem<T> {
    pub item: T,
    pub price: i32,
    pub sold: bool,
    pub on_sale: bool,
}

#[derive(Debug, Clone)]
pub struct Shop {
    pub red_cards: Vec<ShopItem<Card>>,
    pub colorless_cards: Vec<ShopItem<Card>>,
    pub relics: Vec<ShopItem<String>>,
    pub potions: Vec<ShopItem<PotionId>>,
    pub purge_cost: i32,
    pub purge_used: bool,
    pub item_discount: f32,
}

impl Shop {
    /// Shop pricing fidelity (audit Aug 2026, decompiled ShopScreen/AbstractCard):
    /// card price = rarity base (COMMON 50 / UNCOMMON 75 / RARE 150) x rand(0.9,1.1);
    /// colorless cards additionally x1.2 (COLORLESS_PRICE_BUMP).
    fn card_price(id: CardId, colorless: bool, rng: &mut Xoshiro256PlusPlus) -> i32 {
        let base = match id {
            CardId::Anger | CardId::Cleave | CardId::PommelStrike | CardId::TwinStrike
            | CardId::HeavyBlade | CardId::ShrugItOff | CardId::TrueGrit | CardId::Flex
            | CardId::Clothesline | CardId::IronWave | CardId::BodySlam | CardId::Headbutt
            | CardId::SwordBoomerang | CardId::Thunderclap | CardId::WildStrike
            | CardId::PerfectedStrike | CardId::Clash | CardId::Armaments
            | CardId::Warcry | CardId::Havoc => 50,
            CardId::Carnage | CardId::Uppercut | CardId::Whirlwind | CardId::FlameBarrier
            | CardId::Disarm | CardId::Entrench | CardId::Inflame | CardId::Metallicize
            | CardId::FeelNoPain | CardId::DarkEmbrace | CardId::Hemokinesis | CardId::Pummel
            | CardId::Dropkick | CardId::Rampage | CardId::SeverSoul | CardId::BloodForBlood
            | CardId::BattleTrance | CardId::BurningPact | CardId::SecondWind
            | CardId::PowerThrough | CardId::GhostlyArmor | CardId::Intimidate | CardId::Rage
            | CardId::SpotWeakness | CardId::Bloodletting | CardId::SeeingRed
            | CardId::Shockwave | CardId::InfernalBlade | CardId::DualWield
            | CardId::Evolve | CardId::FireBreathing | CardId::Rupture | CardId::Combust
            | CardId::Sentinel => 75,
            CardId::Bludgeon | CardId::Impervious | CardId::Offering | CardId::Barricade
            | CardId::DemonForm | CardId::Corruption | CardId::Juggernaut
            | CardId::FiendFire | CardId::Immolate | CardId::Feed | CardId::Reaper
            | CardId::LimitBreak | CardId::DoubleTap | CardId::Exhume | CardId::Brutality
            | CardId::Berserk | CardId::Apotheosis | CardId::HandOfGreed
            | CardId::MasterOfStrategy | CardId::ThinkingAhead | CardId::TheBomb
            | CardId::SecretTechnique | CardId::SecretWeapon | CardId::Panacea
            | CardId::Mayhem | CardId::Magnetism | CardId::Panache | CardId::SadisticNature
            | CardId::Transmutation | CardId::Violence | CardId::Chrysalis
            | CardId::Metamorphosis => 150,
            _ => 75, // default uncommon (colorless uncommon pool)
        };
        let jitter = 0.9 + (rng.next_u32() % 21) as f32 / 100.0; // 0.9..1.1
        let mut price = (base as f32 * jitter) as i32;
        if colorless {
            price = (price as f32 * 1.2) as i32;
        }
        price
    }

    /// Relic tier pricing (audit Aug 2026 / Epoch 14): COMMON 150 / UNCOMMON 250 / RARE 300 / SHOP 150,
    /// x rand(0.95,1.05) jitter.
    fn relic_price(name: &str, rng: &mut Xoshiro256PlusPlus) -> i32 {
        let base = match name {
            "Vajra" | "Anchor" | "BronzeScales" | "HappyFlower" | "BagOfMarbles"
            | "OddlySmoothStone" | "CentennialPuzzle" | "PrismaticShard" | "MedicalKit"
            | "ClockworkSouvenir" | "BloodVial" | "AncientTeaSet" | "PotionBelt"
            | "ToyOrnithopter" | "MealTicket" | "Omamori" | "WarPaint" | "Whetstone"
            | "CeramicFish" | "TheBoot" | "JuzuBracelet" | "BagOfPreparation"
            | "ArtOfWar" | "PreservedInsect" | "RegalPillow" | "SmilingMask"
            | "Strawberry" | "Orichalcum" | "Lantern" | "RedSkull" | "PenNib" | "Akabeko"
            | "Brimstone" | "MembershipCard" | "LeesWaffle" | "OrangePellets"
            | "ChemicalX" | "TheAbacus" | "SlingOfCourage" | "Orrery"
            | "DollysMirror" | "Toolbox" | "StrangeSpoon" | "HandDrill" | "Cauldron" => 150,
            "PaperPhrog" | "HornCleat" | "Sundial" | "MeatOnTheBone" | "MummifiedHand"
            | "Kunai" | "Shuriken" | "OrnamentalFan" | "MoltenEgg2" | "ToxicEgg2"
            | "FrozenEgg2" | "GremlinHorn" | "InkBottle" | "EternalFeather"
            | "QuestionCard" | "SingingBowl" | "TheCourier" | "BlueCandle"
            | "LetterOpener" | "StrikeDummy" | "WhiteBeastStatue" | "Pear"
            | "MercuryHourglass" | "SelfFormingClay" | "Pantograph" => 250,
            "ChampionBelt" | "TungstenRod" | "Torii" | "Calipers" | "UnceasingTop"
            | "DeadBranch" | "IceCream" | "Pocketwatch" | "Girya" | "PeacePipe"
            | "Shovel" | "CaptainsWheel" | "GamblingChip" | "LizardTail" | "Ginger"
            | "Turnip" | "PrayerWheel" | "OldCoin" | "BirdFacedUrn"
            | "ThreadAndNeedle" | "MagicFlower" | "CharonsAshes" | "Mango"
            | "FossilizedHelix" | "DuVuDoll" | "IncenseBurner" | "StoneCalendar" => 300,
            _ => 250,
        };
        let jitter = 0.95 + (rng.next_u32() % 11) as f32 / 100.0; // 0.95..1.05
        (base as f32 * jitter) as i32
    }

    /// Potion tier pricing (audit Aug 2026): COMMON 50 / UNCOMMON 75 / RARE 100,
    /// x rand(0.95,1.05) jitter.
    fn potion_price(id: PotionId, rng: &mut Xoshiro256PlusPlus) -> i32 {
        let base = match id {
            PotionId::RegenPotion | PotionId::DuplicationPotion | PotionId::DistilledChaos
            | PotionId::LiquidBronze | PotionId::GamblersBrew | PotionId::EssenceOfSteel
            | PotionId::AncientPotion | PotionId::ElixirPotion | PotionId::LiquidMemories => 75,
            PotionId::HeartOfIron | PotionId::CultistPotion | PotionId::FairyInABottle
            | PotionId::FruitJuice | PotionId::EntropicBrew | PotionId::SmokeBomb
            | PotionId::SneckoOil => 100,
            _ => 50,
        };
        let jitter = 0.95 + (rng.next_u32() % 11) as f32 / 100.0;
        (base as f32 * jitter) as i32
    }

    pub fn apply_egg_to_card(player: &Player, card: &mut Card) {
        if card.upgraded || !card.can_upgrade() {
            return;
        }
        let has_egg = match card.id.card_type() {
            CardType::Attack => player.has_relic("MoltenEgg2") || player.has_relic("Molten Egg 2"),
            CardType::Skill => player.has_relic("ToxicEgg2") || player.has_relic("Toxic Egg 2"),
            CardType::Power => player.has_relic("FrozenEgg2") || player.has_relic("Frozen Egg 2"),
            _ => false,
        };
        if has_egg {
            card.upgrade();
        }
    }

    fn roll_red_card_for_slot(slot_idx: usize, rng: &mut Xoshiro256PlusPlus) -> CardId {
        let atk_common = [
            CardId::Anger, CardId::Cleave, CardId::Clothesline, CardId::HeavyBlade,
            CardId::IronWave, CardId::PerfectedStrike, CardId::PommelStrike,
            CardId::SwordBoomerang, CardId::Thunderclap, CardId::TwinStrike, CardId::WildStrike,
            CardId::BodySlam, CardId::Clash, CardId::Headbutt,
        ];
        let atk_uncommon = [
            CardId::BloodForBlood, CardId::Carnage, CardId::Dropkick, CardId::Hemokinesis,
            CardId::Pummel, CardId::Rampage, CardId::RecklessCharge, CardId::SeverSoul,
            CardId::Uppercut, CardId::Whirlwind,
        ];
        let atk_rare = [CardId::Bludgeon, CardId::Feed, CardId::FiendFire, CardId::Immolate, CardId::Reaper];

        let skl_common = [
            CardId::Armaments, CardId::Flex, CardId::Havoc, CardId::ShrugItOff,
            CardId::TrueGrit, CardId::Warcry,
        ];
        let skl_uncommon = [
            CardId::BattleTrance, CardId::Bloodletting, CardId::BurningPact, CardId::Disarm,
            CardId::DualWield, CardId::Entrench, CardId::FlameBarrier, CardId::GhostlyArmor,
            CardId::InfernalBlade, CardId::Intimidate, CardId::PowerThrough, CardId::Rage,
            CardId::SecondWind, CardId::SeeingRed, CardId::Sentinel, CardId::Shockwave,
            CardId::SpotWeakness,
        ];
        let skl_rare = [CardId::DoubleTap, CardId::Exhume, CardId::Impervious, CardId::LimitBreak, CardId::Offering];

        let pow_uncommon = [
            CardId::Combust, CardId::DarkEmbrace, CardId::Evolve, CardId::FeelNoPain,
            CardId::FireBreathing, CardId::Inflame, CardId::Metallicize, CardId::Rupture,
        ];
        let pow_rare = [
            CardId::Barricade, CardId::Berserk, CardId::Brutality, CardId::Corruption,
            CardId::DemonForm, CardId::Juggernaut,
        ];

        let mut pick_weighted = |c: &[CardId], u: &[CardId], r: &[CardId]| -> CardId {
            let roll = rng.next_u32() % 100;
            if !c.is_empty() && roll < 60 {
                c[(rng.next_u32() as usize) % c.len()]
            } else if !u.is_empty() && (roll < 92 || r.is_empty()) {
                u[(rng.next_u32() as usize) % u.len()]
            } else if !r.is_empty() {
                r[(rng.next_u32() as usize) % r.len()]
            } else {
                u[(rng.next_u32() as usize) % u.len()]
            }
        };

        match slot_idx {
            0 | 1 => pick_weighted(&atk_common, &atk_uncommon, &atk_rare),
            2 | 3 => pick_weighted(&skl_common, &skl_uncommon, &skl_rare),
            _ => {
                if rng.next_u32() % 100 < 85 {
                    pow_uncommon[(rng.next_u32() as usize) % pow_uncommon.len()]
                } else {
                    pow_rare[(rng.next_u32() as usize) % pow_rare.len()]
                }
            }
        }
    }

    fn roll_colorless_for_slot(idx: usize, rng: &mut Xoshiro256PlusPlus) -> CardId {
        let colorless_uncommon = [
            CardId::Finesse, CardId::FlashOfSteel, CardId::BandageUp, CardId::MindBlast,
            CardId::PanicButton, CardId::GoodInstincts, CardId::Trip, CardId::Blind,
            CardId::Discovery, CardId::DarkShackles, CardId::Impatience, CardId::Purity,
            CardId::DeepBreath, CardId::DramaticEntrance, CardId::SwiftStrike, CardId::Madness,
            CardId::Forethought, CardId::Enlightenment, CardId::JackOfAllTrades,
        ];
        let colorless_rare = [
            CardId::Apotheosis, CardId::HandOfGreed, CardId::MasterOfStrategy, CardId::ThinkingAhead,
            CardId::TheBomb, CardId::SecretTechnique, CardId::SecretWeapon, CardId::Panacea,
            CardId::Mayhem, CardId::Chrysalis, CardId::Metamorphosis, CardId::Panache,
            CardId::SadisticNature, CardId::Magnetism, CardId::Transmutation, CardId::Violence,
        ];
        if idx == 0 {
            colorless_uncommon[(rng.next_u32() as usize) % colorless_uncommon.len()]
        } else {
            colorless_rare[(rng.next_u32() as usize) % colorless_rare.len()]
        }
    }

    fn roll_cur_relic(player: &Player, exclude: &[String], rng: &mut Xoshiro256PlusPlus) -> Option<&'static str> {
        let roll = rng.next_u32() % 100;
        let pool: &[&'static str] = if roll < 50 {
            COMMON_RELICS
        } else if roll < 83 {
            UNCOMMON_RELICS
        } else {
            RARE_RELICS
        };
        let is_avail = |r: &str| {
            !r.eq_ignore_ascii_case("TheCourier")
                && !r.eq_ignore_ascii_case("The Courier")
                && !player.has_relic(r)
                && !exclude.iter().any(|e| e.eq_ignore_ascii_case(r))
        };
        for _ in 0..96 {
            let cand = pool[(rng.next_u32() as usize) % pool.len()];
            if is_avail(cand) {
                return Some(cand);
            }
        }
        pool.iter()
            .copied()
            .find(|&r| is_avail(r))
            .or_else(|| TREASURE_RELICS.iter().copied().find(|&r| is_avail(r)))
    }

    fn roll_shop_relic(player: &Player, exclude: &[String], rng: &mut Xoshiro256PlusPlus) -> Option<&'static str> {
        let is_avail = |r: &str| {
            !r.eq_ignore_ascii_case("TheCourier")
                && !r.eq_ignore_ascii_case("The Courier")
                && !player.has_relic(r)
                && !exclude.iter().any(|e| e.eq_ignore_ascii_case(r))
        };
        for _ in 0..48 {
            let cand = SHOP_RELICS[(rng.next_u32() as usize) % SHOP_RELICS.len()];
            if is_avail(cand) {
                return Some(cand);
            }
        }
        SHOP_RELICS
            .iter()
            .copied()
            .find(|&r| is_avail(r))
            .or_else(|| Self::roll_cur_relic(player, exclude, rng))
    }

    pub fn new(player: &Player, removal_count: usize, rng: &mut Xoshiro256PlusPlus) -> Self {
        Self::new_with_ascension(player, removal_count, 0, rng)
    }

    pub fn new_with_ascension(
        player: &Player,
        removal_count: usize,
        ascension_level: u8,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Self {
        let mut relic_discount = 1.0f32;
        if player.has_relic("MembershipCard") || player.has_relic("Membership Card") {
            relic_discount *= 0.5;
        }
        if player.has_relic("TheCourier") || player.has_relic("The Courier") || player.has_relic("Courier") {
            relic_discount *= 0.8;
        }
        // ShopScreen.java: A16 applies 1.1x (MathUtils.round) to cards/relics/potions,
        // NEVER to card removal (`affectPurge = false`).
        let item_discount = if ascension_level >= 16 {
            relic_discount * 1.1
        } else {
            relic_discount
        };

        // Smiling Mask sets card removal cost to a flat 50g without Courier/Membership discounts.
        let purge_cost = if player.has_relic("SmilingMask") || player.has_relic("Smiling Mask") {
            50
        } else {
            ((75 + 25 * (removal_count as i32)) as f32 * relic_discount).round() as i32
        };

        let red_atk0 = Self::roll_red_card_for_slot(0, rng);
        let mut red_atk1 = Self::roll_red_card_for_slot(1, rng);
        for _ in 0..16 {
            if red_atk1 != red_atk0 {
                break;
            }
            red_atk1 = Self::roll_red_card_for_slot(1, rng);
        }
        let red_skl0 = Self::roll_red_card_for_slot(2, rng);
        let mut red_skl1 = Self::roll_red_card_for_slot(3, rng);
        for _ in 0..16 {
            if red_skl1 != red_skl0 {
                break;
            }
            red_skl1 = Self::roll_red_card_for_slot(3, rng);
        }
        let red_pow = Self::roll_red_card_for_slot(4, rng);

        let mut red_cards = vec![
            ShopItem {
                item: Card::new(red_atk0, false),
                price: (Shop::card_price(red_atk0, false, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
            ShopItem {
                item: Card::new(red_atk1, false),
                price: (Shop::card_price(red_atk1, false, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
            ShopItem {
                item: Card::new(red_skl0, false),
                price: (Shop::card_price(red_skl0, false, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
            ShopItem {
                item: Card::new(red_skl1, false),
                price: (Shop::card_price(red_skl1, false, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
            ShopItem {
                item: Card::new(red_pow, false),
                price: (Shop::card_price(red_pow, false, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
        ];
        for it in &mut red_cards {
            Self::apply_egg_to_card(player, &mut it.item);
        }
        let sale_idx = (rng.next_u32() as usize) % red_cards.len();
        red_cards[sale_idx].price = (red_cards[sale_idx].price / 2).max(1);
        red_cards[sale_idx].on_sale = true;

        // 2 Colorless cards: 1 Uncommon, 1 Rare (aligned with StS AbstractDungeon.colorlessCardPool)
        let c_unc = Self::roll_colorless_for_slot(0, rng);
        let c_rar = Self::roll_colorless_for_slot(1, rng);

        let mut colorless_cards = vec![
            ShopItem {
                item: Card::new(c_unc, false),
                price: (Shop::card_price(c_unc, true, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
            ShopItem {
                item: Card::new(c_rar, false),
                price: (Shop::card_price(c_rar, true, rng) as f32 * item_discount).round() as i32,
                sold: false,
                on_sale: false,
            },
        ];
        for it in &mut colorless_cards {
            Self::apply_egg_to_card(player, &mut it.item);
        }

        // Relics: slots 0..2 from Common/Uncommon/Rare, slot 2 from SHOP_RELICS (no duplicates/owned).
        let mut chosen_relics: Vec<String> = Vec::with_capacity(3);
        let mut relics = Vec::with_capacity(3);
        for slot in 0..3 {
            let picked = if slot < 2 {
                Self::roll_cur_relic(player, &chosen_relics, rng)
            } else {
                Self::roll_shop_relic(player, &chosen_relics, rng)
            };
            if let Some(r_name) = picked {
                chosen_relics.push(r_name.to_string());
                relics.push(ShopItem {
                    item: r_name.to_string(),
                    price: (Shop::relic_price(r_name, rng) as f32 * item_discount).round() as i32,
                    sold: false,
                    on_sale: false,
                });
            }
        }

        // Potions: 3 rarity-weighted potions (65% Common / 25% Uncommon / 10% Rare), disabled if Sozu.
        let potions = if player.has_relic("Sozu") {
            Vec::new()
        } else {
            let p1 = crate::events::get_random_ironclad_potion(rng);
            let p2 = crate::events::get_random_ironclad_potion(rng);
            let p3 = crate::events::get_random_ironclad_potion(rng);

            vec![
                ShopItem {
                    item: p1,
                    price: (Shop::potion_price(p1, rng) as f32 * item_discount).round() as i32,
                    sold: false,
                    on_sale: false,
                },
                ShopItem {
                    item: p2,
                    price: (Shop::potion_price(p2, rng) as f32 * item_discount).round() as i32,
                    sold: false,
                    on_sale: false,
                },
                ShopItem {
                    item: p3,
                    price: (Shop::potion_price(p3, rng) as f32 * item_discount).round() as i32,
                    sold: false,
                    on_sale: false,
                },
            ]
        };

        Self {
            red_cards,
            colorless_cards,
            relics,
            potions,
            purge_cost,
            purge_used: false,
            item_discount,
        }
    }

    pub fn apply_new_discount(&mut self, mult: f32, affect_purge: bool) {
        self.item_discount *= mult;
        for it in &mut self.red_cards {
            if !it.sold {
                it.price = ((it.price as f32 * mult).round() as i32).max(1);
            }
        }
        for it in &mut self.colorless_cards {
            if !it.sold {
                it.price = ((it.price as f32 * mult).round() as i32).max(1);
            }
        }
        for it in &mut self.relics {
            if !it.sold {
                it.price = ((it.price as f32 * mult).round() as i32).max(1);
            }
        }
        for it in &mut self.potions {
            if !it.sold {
                it.price = ((it.price as f32 * mult).round() as i32).max(1);
            }
        }
        if affect_purge && !self.purge_used {
            self.purge_cost = ((self.purge_cost as f32 * mult).round() as i32).max(1);
        }
    }

    pub fn restock_card(&mut self, is_colorless: bool, idx: usize, player: &Player, rng: &mut Xoshiro256PlusPlus) {
        if is_colorless {
            if idx < self.colorless_cards.len() {
                let cid = Self::roll_colorless_for_slot(idx, rng);
                let mut c = Card::new(cid, false);
                Self::apply_egg_to_card(player, &mut c);
                self.colorless_cards[idx] = ShopItem {
                    item: c,
                    price: (Self::card_price(cid, true, rng) as f32 * self.item_discount).round() as i32,
                    sold: false,
                    on_sale: false,
                };
            }
        } else if idx < self.red_cards.len() {
            let cid = Self::roll_red_card_for_slot(idx, rng);
            let mut c = Card::new(cid, false);
            Self::apply_egg_to_card(player, &mut c);
            self.red_cards[idx] = ShopItem {
                item: c,
                price: (Self::card_price(cid, false, rng) as f32 * self.item_discount).round() as i32,
                sold: false,
                on_sale: false,
            };
        }
    }

    pub fn restock_relic(&mut self, idx: usize, player: &Player, rng: &mut Xoshiro256PlusPlus) {
        if idx >= self.relics.len() {
            return;
        }
        let exclude: Vec<String> = self.relics.iter().map(|it| it.item.clone()).collect();
        if let Some(r_name) = Self::roll_cur_relic(player, &exclude, rng) {
            self.relics[idx] = ShopItem {
                item: r_name.to_string(),
                price: (Self::relic_price(r_name, rng) as f32 * self.item_discount).round() as i32,
                sold: false,
                on_sale: false,
            };
        }
    }

    pub fn restock_potion(&mut self, idx: usize, player: &Player, rng: &mut Xoshiro256PlusPlus) {
        if idx < self.potions.len() && !player.has_relic("Sozu") {
            let pot = crate::events::get_random_ironclad_potion(rng);
            self.potions[idx] = ShopItem {
                item: pot,
                price: (Self::potion_price(pot, rng) as f32 * self.item_discount).round() as i32,
                sold: false,
                on_sale: false,
            };
        }
    }

    pub fn buy_card(&mut self, is_colorless: bool, idx: usize, gold: &mut i32) -> Option<Card> {
        let items = if is_colorless {
            &mut self.colorless_cards
        } else {
            &mut self.red_cards
        };

        if idx < items.len() && !items[idx].sold && *gold >= items[idx].price {
            *gold -= items[idx].price;
            items[idx].sold = true;
            Some(items[idx].item)
        } else {
            None
        }
    }

    pub fn buy_relic(&mut self, idx: usize, gold: &mut i32) -> Option<String> {
        if idx < self.relics.len() && !self.relics[idx].sold && *gold >= self.relics[idx].price {
            *gold -= self.relics[idx].price;
            self.relics[idx].sold = true;
            Some(self.relics[idx].item.clone())
        } else {
            None
        }
    }

    pub fn buy_potion(&mut self, idx: usize, gold: &mut i32) -> Option<PotionId> {
        if idx < self.potions.len() && !self.potions[idx].sold && *gold >= self.potions[idx].price {
            *gold -= self.potions[idx].price;
            self.potions[idx].sold = true;
            Some(self.potions[idx].item)
        } else {
            None
        }
    }

    pub fn buy_purge(&mut self, gold: &mut i32, deck: &mut Vec<Card>, remove_idx: usize) -> bool {
        if !self.purge_used && *gold >= self.purge_cost && remove_idx < deck.len() {
            *gold -= self.purge_cost;
            self.purge_used = true;
            deck.remove(remove_idx);
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::CardType;
    use crate::full_run::{FullRunEngine, RunPhase};
    use crate::preview::encode_unified_macro;
    use rand::SeedableRng;

    #[test]
    fn shop_generates_5_plus_2_cards_3_relics_3_potions_and_encodes_all_15_actions() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(202611);
        let p = Player::new(80, vec![]);
        let shop = Shop::new(&p, 0, &mut rng);
        assert_eq!(shop.red_cards.len(), 5);
        assert_eq!(shop.colorless_cards.len(), 2);
        assert_eq!(shop.relics.len(), 3);
        assert_eq!(shop.potions.len(), 3);
        assert_eq!(shop.red_cards[0].item.id.card_type(), CardType::Attack);
        assert_eq!(shop.red_cards[1].item.id.card_type(), CardType::Attack);
        assert_ne!(shop.red_cards[0].item.id, shop.red_cards[1].item.id);
        assert_eq!(shop.red_cards[2].item.id.card_type(), CardType::Skill);
        assert_eq!(shop.red_cards[3].item.id.card_type(), CardType::Skill);
        assert_ne!(shop.red_cards[2].item.id, shop.red_cards[3].item.id);
        assert_eq!(shop.red_cards[4].item.id.card_type(), CardType::Power);

        let r0 = &shop.relics[0].item;
        let r1 = &shop.relics[1].item;
        let r2 = &shop.relics[2].item;
        assert_ne!(r0, r1);
        assert_ne!(r0, r2);
        assert_ne!(r1, r2);

        let mut p_sozu = Player::new(80, vec![]);
        p_sozu.relics.push("Sozu".to_string());
        let shop_sozu = Shop::new(&p_sozu, 0, &mut rng);
        assert!(shop_sozu.potions.is_empty());

        let mut eng = FullRunEngine::new_with_config(202611, 0, false);
        eng.gold = 9999;
        eng.phase = RunPhase::Shop;
        eng.current_shop = Some(shop);

        let valid = eng.get_valid_shop_choices();
        assert_eq!(valid.len(), 15);
        for expected_act in [0usize, 1, 2, 10, 11, 3, 4, 5, 6, 12, 7, 8, 9, 13, 99] {
            assert!(valid.contains(&expected_act), "missing valid shop action {expected_act}");
        }

        let (frame, action_map) = encode_unified_macro(&eng);
        assert_eq!(action_map.len(), 15);
        assert_eq!(action_map[14], 99);
        for i in 0..15 {
            assert_eq!(frame.cand_mask[i], 1.0);
        }
        assert_eq!(frame.cand_mask[15], 0.0);

        // Execute extended slots 10, 11, 12, 13 cleanly
        let deck_before = eng.master_deck.len();
        assert!(eng.execute_shop_action(10));
        assert!(eng.execute_shop_action(11));
        assert_eq!(eng.master_deck.len(), deck_before + 2);
        assert!(eng.execute_shop_action(12));
        assert!(eng.player.has_relic(&eng.current_shop.as_ref().unwrap().relics[2].item));
        let max_hp_before = eng.player.max_hp;
        assert!(eng.execute_shop_action(13));
        assert!(
            eng.player.potions.iter().any(|p| p.is_some()) || eng.player.max_hp > max_hp_before,
            "buying shop potion must either fill a belt slot or auto-drink FruitJuice (+max_hp)"
        );
        assert!(eng.execute_shop_action(99));
        assert_eq!(eng.phase, RunPhase::Map);
    }
}
