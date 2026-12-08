// Player state, powers, relics, stances, orbs, and deck management in pure Rust.

use crate::card::{Card, CardId};
use rand::seq::SliceRandom;
use rand::RngCore;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stance {
    None,
    Calm,
    Wrath,
    Divinity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PotionId {
    // === Ironclad Exclusive Potions (铁甲战士专属药水) ===
    BloodPotion,       // Heal 20% max HP
    ElixirPotion,      // Exhaust all curses/status/strikes in hand
    HeartOfIron,       // Gain 6 Metallicize

    // === Universal Common Potions (全角色通用普通药水) ===
    FirePotion,        // 20 damage to target
    BlockPotion,       // 12 block
    StrengthPotion,    // 2 strength
    SpeedPotion,       // Temporary +5 dexterity, loses 5 at end of turn
    EnergyPotion,      // Gain 2 energy
    ExplosivePotion,   // 10 AOE damage
    FearPotion,        // 3 vulnerable to target
    WeakPotion,        // 3 weak to target
    AttackPotion,      // Add random 0-cost attack to hand
    SkillPotion,       // Add random 0-cost skill to hand
    PowerPotion,       // Add random 0-cost power to hand
    ColorlessPotion,   // Add random 0-cost colorless card to hand

    // === Universal Uncommon Potions (全角色通用罕见药水) ===
    RegenPotion,       // Gain 5 Regen (heals over turns)
    DuplicationPotion, // Next card played twice (double_tap += 1)
    DistilledChaos,    // Play top 3 cards of draw pile
    LiquidBronze,      // Gain 3 Thorns
    GamblersBrew,      // Discard hand and redraw
    EssenceOfSteel,    // Gain 4 Plated Armor
    AncientPotion,     // Gain 1 Artifact

    // === Universal Rare Potions (全角色通用稀有药水) ===
    CultistPotion,     // Gain 1 Ritual (+1 strength each turn)
    FairyInABottle,    // Auto revive with 30% HP upon lethal damage
    FruitJuice,        // Gain +5 Max HP & heal 5 HP
    EntropicBrew,      // Fill empty potion slots with random potions
    SmokeBomb,         // Escape / instant victory in non-boss combat
    // fidelity12 parity: unknown real-game potions map to idx 27 (fallback 0.16).
    UnknownPotion,

    // === Epoch 14 Appended Potions (indices 28..=33, append-only) ===
    DexterityPotion,    // Permanent +2 dexterity
    SwiftPotion,        // Draw 3 cards
    FlexPotion,         // Temporary +5 strength, loses 5 at end of turn
    BlessingOfTheForge, // Upgrade all cards in hand for this combat
    LiquidMemories,     // Return 1 card from discard pile to hand, 0 cost this turn
    SneckoOil,          // Draw 5 cards, randomize hand costs 0..=3
}

impl PotionId {
    /// In STS vanilla, only FirePotion, FearPotion, and WeakPotion (plus PoisonPotion) require an enemy target.
    pub fn requires_target(&self) -> bool {
        matches!(self, PotionId::FirePotion | PotionId::WeakPotion | PotionId::FearPotion)
    }

    /// Fairy in a Bottle triggers on lethal damage (cannot be used manually in combat).
    /// In Slay the Spire native mechanics (`decompiled/potions/`):
    /// - Fairy in a Bottle cannot be manually used.
    /// - Fruit Juice CAN be used in combat (`FruitJuice.canUse()` only blocks after turn ended or during WeMeetAgain).
    /// - Smoke Bomb cannot be used in Boss combat or while Surrounded.
    /// - Blood Potion is gated on `current_hp < max_hp` in combat to avoid zero-heal no-op clicks.
    pub fn can_use_in_combat(&self, is_boss: bool, is_surrounded: bool, current_hp: i32, max_hp: i32) -> bool {
        match self {
            PotionId::FairyInABottle => false,
            PotionId::SmokeBomb => !is_boss && !is_surrounded,
            PotionId::BloodPotion => current_hp < max_hp,
            _ => true,
        }
    }
}

pub fn encode_potion_val(potion: Option<PotionId>) -> f32 {
    match potion {
        Some(PotionId::BloodPotion) => 0.04,
        Some(PotionId::ElixirPotion) => 0.08,
        Some(PotionId::HeartOfIron) => 0.12,
        Some(PotionId::FirePotion) => 0.16,
        Some(PotionId::BlockPotion) => 0.20,
        Some(PotionId::StrengthPotion) => 0.24,
        Some(PotionId::SpeedPotion) => 0.28,
        Some(PotionId::EnergyPotion) => 0.32,
        Some(PotionId::ExplosivePotion) => 0.36,
        Some(PotionId::FearPotion) => 0.40,
        Some(PotionId::WeakPotion) => 0.44,
        Some(PotionId::AttackPotion) => 0.48,
        Some(PotionId::SkillPotion) => 0.52,
        Some(PotionId::PowerPotion) => 0.56,
        Some(PotionId::ColorlessPotion) => 0.60,
        Some(PotionId::RegenPotion) => 0.64,
        Some(PotionId::DuplicationPotion) => 0.68,
        Some(PotionId::DistilledChaos) => 0.72,
        Some(PotionId::LiquidBronze) => 0.76,
        Some(PotionId::GamblersBrew) => 0.80,
        Some(PotionId::EssenceOfSteel) => 0.84,
        Some(PotionId::AncientPotion) => 0.88,
        Some(PotionId::CultistPotion) => 0.92,
        Some(PotionId::FairyInABottle) => 0.96,
        Some(PotionId::FruitJuice) => 0.98,
        Some(PotionId::EntropicBrew) => 0.99,
        Some(PotionId::SmokeBomb) => 1.00,
        Some(PotionId::UnknownPotion) => 0.16, // mirrors Java's fallback value
        Some(PotionId::DexterityPotion) => 0.29,
        Some(PotionId::SwiftPotion) => 0.46,
        Some(PotionId::FlexPotion) => 0.26,
        Some(PotionId::BlessingOfTheForge) => 0.58,
        Some(PotionId::LiquidMemories) => 0.74,
        Some(PotionId::SneckoOil) => 0.94,
        None => 0.0,
    }
}

pub fn encode_relics(relics: &[String], out: &mut [f32]) {
    for r in relics {
        let name = r.replace(" ", "").to_lowercase();
        if name.contains("burningblood") { out[0] = 1.0; }
        else if name.contains("blackblood") { out[1] = 1.0; }
        else if name.contains("championbelt") { out[2] = 1.0; }
        else if name.contains("charon") { out[3] = 1.0; }
        else if name.contains("magicflower") { out[4] = 1.0; }
        else if name.contains("paperphrog") || name.contains("paperfrog") { out[5] = 1.0; }
        else if name.contains("redskull") { out[6] = 1.0; }
        else if name.contains("selfformingclay") || name.contains("clay") { out[7] = 1.0; }
        else if name.contains("torii") { out[8] = 1.0; }
        else if name.contains("tungsten") { out[9] = 1.0; }
        else if name.contains("helix") { out[10] = 1.0; }
        else if name.contains("incense") { out[11] = 1.0; }
        else if name.contains("pocketwatch") { out[12] = 1.0; }
        else if name.contains("pyramid") { out[13] = 1.0; }
        else if name.contains("snecko") { out[14] = 1.0; }
        else if name.contains("deadbranch") || name.contains("branch") { out[15] = 1.0; }
        else if name.contains("icecream") { out[16] = 1.0; }
        else if name.contains("top") { out[17] = 1.0; }
        else if name.contains("pennib") { out[18] = 1.0; }
        else if name.contains("shuriken") { out[19] = 1.0; }
        else if name.contains("kunai") { out[20] = 1.0; }
        else if name.contains("fan") { out[21] = 1.0; }
        else if name.contains("sundial") { out[22] = 1.0; }
        else if name.contains("calipers") { out[23] = 1.0; }
        else if name.contains("mummified") { out[24] = 1.0; }
        else if name.contains("anchor") || name.contains("horncleat") || name.contains("captain") { out[25] = 1.0; }
        else if name.contains("meat") { out[26] = 1.0; }
        else if name.contains("whitebeast") { out[27] = 1.0; }
        else if name.contains("sozu") { out[28] = 1.0; }
        else if name.contains("choker") { out[29] = 1.0; }
        else if name.contains("necronomicon") { out[30] = 1.0; }
        else if name.contains("medkit") || name.contains("candle") { out[31] = 1.0; }
    }
}

pub fn encode_deck_stats(deck: &[Card], max_hp: i32, gold: i32, relic_count: usize, corruption: bool, out: &mut [f32]) {
    let n = deck.len();
    if n == 0 {
        return;
    }
    out[0] = (n as f32) / 40.0;
    let mut attacks = 0;
    let mut skills = 0;
    let mut powers = 0;
    let mut curses_status = 0;
    let mut upgraded = 0;
    let mut total_cost = 0;
    let mut zero_cost = 0;
    let mut high_cost = 0;

    let mut strength_scalers = 0;
    let mut strength_payoffs = 0;
    let mut exhaust_engines = 0;
    let mut exhaust_triggers = 0;
    let mut barricade_engines = 0;
    let mut body_slam = 0;
    let mut frontload_def = 0;
    let mut aoe_attacks = 0;
    let mut draw_cards = 0;
    let mut energy_gen = 0;
    let mut vuln_sources = 0;
    let mut weak_sources = 0;
    let mut disarm = 0;
    let mut reaper = 0;
    let mut feed = 0;
    let mut headbutt = 0;
    let mut rampage = 0;
    let mut perf_strike = 0;
    let mut strikes = 0;
    let mut defends = 0;

    for c in deck {
        if c.upgraded { upgraded += 1; }
        // fidelity12/13 cost parity (A/B verified on burning-pact dumps):
        // effective cost (injected costForTurn override, else table cost with
        // Corruption skill-zeroing) matches the real deck stats on 99.2% of
        // records; raw base cost matches only 84.2%. The 0.8% residue is an
        // open edge case (see parity log, floor-1/3 examples).
        let mut cost = c.eff_cost().max(0);
        if corruption && c.id.card_type() == crate::card::CardType::Skill {
            cost = 0;
        }
        total_cost += cost;
        if cost == 0 { zero_cost += 1; }
        if cost >= 2 { high_cost += 1; }

        match c.id.card_type() {
            crate::card::CardType::Attack => attacks += 1,
            crate::card::CardType::Skill => skills += 1,
            crate::card::CardType::Power => powers += 1,
            crate::card::CardType::Curse | crate::card::CardType::Status => curses_status += 1,
        }

        if matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P) { strikes += 1; }
        if matches!(c.id, CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P) { defends += 1; }
        if matches!(c.id, CardId::Inflame | CardId::SpotWeakness | CardId::DemonForm | CardId::Rupture | CardId::Flex) { strength_scalers += 1; }
        if matches!(c.id, CardId::HeavyBlade | CardId::TwinStrike | CardId::Pummel | CardId::Reaper | CardId::LimitBreak | CardId::SwordBoomerang) { strength_payoffs += 1; }
        if matches!(c.id, CardId::Corruption | CardId::FeelNoPain | CardId::DarkEmbrace) { exhaust_engines += 1; }
        if matches!(c.id, CardId::TrueGrit | CardId::SecondWind | CardId::FiendFire | CardId::SeverSoul | CardId::Exhume) { exhaust_triggers += 1; }
        if matches!(c.id, CardId::Barricade | CardId::Entrench | CardId::Impervious) { barricade_engines += 1; }
        if matches!(c.id, CardId::BodySlam) { body_slam += 1; }
        if matches!(c.id, CardId::ShrugItOff | CardId::FlameBarrier | CardId::PowerThrough | CardId::GhostlyArmor | CardId::IronWave) { frontload_def += 1; }
        if matches!(c.id, CardId::Cleave | CardId::Whirlwind | CardId::Immolate | CardId::Thunderclap) { aoe_attacks += 1; }
        if matches!(c.id, CardId::BattleTrance | CardId::PommelStrike | CardId::Offering | CardId::Warcry) { draw_cards += 1; }
        if matches!(c.id, CardId::Bloodletting | CardId::SeeingRed | CardId::Offering | CardId::Berserk) { energy_gen += 1; }
        if matches!(c.id, CardId::Bash | CardId::Uppercut | CardId::Shockwave | CardId::Thunderclap) { vuln_sources += 1; }
        if matches!(c.id, CardId::Clothesline | CardId::Shockwave | CardId::Disarm | CardId::Intimidate) { weak_sources += 1; }
        if matches!(c.id, CardId::Disarm) { disarm += 1; }
        if matches!(c.id, CardId::Reaper) { reaper += 1; }
        if matches!(c.id, CardId::Feed) { feed += 1; }
        if matches!(c.id, CardId::Headbutt) { headbutt += 1; }
        if matches!(c.id, CardId::Rampage) { rampage += 1; }
        if matches!(c.id, CardId::PerfectedStrike) { perf_strike += 1; }
    }

    out[1] = (attacks as f32) / 30.0;
    out[2] = (skills as f32) / 30.0;
    out[3] = (powers as f32) / 15.0;
    out[4] = (curses_status as f32) / 10.0;
    out[5] = (upgraded as f32) / (n as f32);
    out[6] = ((total_cost as f32) / (n as f32)) / 3.0;
    out[7] = (zero_cost as f32) / 10.0;
    out[8] = (high_cost as f32) / 10.0;
    out[9] = (strength_scalers as f32) / 10.0;
    out[10] = (strength_payoffs as f32) / 10.0;
    out[11] = (exhaust_engines as f32) / 5.0;
    out[12] = (exhaust_triggers as f32) / 10.0;
    out[13] = (barricade_engines as f32) / 5.0;
    out[14] = (body_slam as f32) / 5.0;
    out[15] = (frontload_def as f32) / 10.0;
    out[16] = (aoe_attacks as f32) / 5.0;
    out[17] = (draw_cards as f32) / 10.0;
    out[18] = (energy_gen as f32) / 5.0;
    out[19] = (vuln_sources as f32) / 5.0;
    out[20] = (weak_sources as f32) / 5.0;
    out[21] = (disarm as f32) / 3.0;
    out[22] = (reaper as f32) / 3.0;
    out[23] = (feed as f32) / 3.0;
    out[24] = (headbutt as f32) / 5.0;
    out[25] = (rampage as f32) / 3.0;
    out[26] = (perf_strike as f32) / 5.0;
    out[27] = (strikes as f32) / 10.0;
    out[28] = (defends as f32) / 10.0;
    out[29] = (max_hp as f32) / 100.0;
    out[30] = (gold as f32) / 500.0;
    out[31] = (relic_count as f32) / 20.0;
}

use smallvec::SmallVec;
use std::sync::Arc;

pub type HandVec = SmallVec<[Card; 10]>;
pub type CardVec = SmallVec<[Card; 32]>;
pub type ExhaustVec = SmallVec<[Card; 16]>;
pub type OrbVec = SmallVec<[i32; 4]>;

#[inline]
pub fn known_relic_bit(name: &str) -> Option<u32> {
    let mut buf = [0u8; 40];
    let mut len = 0usize;
    for b in name.bytes() {
        if b == b' ' || b == b'-' || b == b'\'' {
            continue;
        }
        if len >= buf.len() {
            return None;
        }
        buf[len] = b.to_ascii_lowercase();
        len += 1;
    }
    match &buf[..len] {
        b"abacus" | b"theabacus" => Some(0),
        b"akabeko" => Some(1),
        b"artofwar" => Some(2),
        b"bagofmarbles" => Some(3),
        b"bagofpreparation" => Some(4),
        b"barricade" => Some(5),
        b"blackblood" => Some(6),
        b"blackstar" => Some(7),
        b"bluecandle" => Some(8),
        b"brimstone" => Some(9),
        b"burningblood" => Some(10),
        b"bustedcrown" => Some(11),
        b"calipers" => Some(12),
        b"captainswheel" => Some(13),
        b"centennialpuzzle" => Some(14),
        b"championbelt" => Some(15),
        b"charonsashes" => Some(16),
        b"coffeedripper" => Some(17),
        b"courier" | b"thecourier" => Some(18),
        b"cursedkey" => Some(19),
        b"deadbranch" => Some(20),
        b"dreamcatcher" => Some(21),
        b"eternalfeather" => Some(22),
        b"frozeneye" => Some(23),
        b"fusionhammer" => Some(24),
        b"girya" => Some(25),
        b"goldenidol" => Some(26),
        b"gremlinhorn" => Some(27),
        b"happyflower" => Some(28),
        b"horncleat" => Some(29),
        b"icecream" => Some(30),
        b"incenseburner" => Some(31),
        b"inkbottle" => Some(32),
        b"juzubracelet" => Some(33),
        b"kunai" => Some(34),
        b"magicflower" => Some(35),
        b"markofthebloom" => Some(36),
        b"meatonthebone" => Some(37),
        b"medicalkit" => Some(38),
        b"membershipcard" => Some(39),
        b"mercuryhourglass" => Some(40),
        b"mummifiedhand" => Some(41),
        b"necronomicon" => Some(42),
        b"nunchaku" => Some(43),
        b"oddmushroom" => Some(44),
        b"omamori" => Some(45),
        b"orichalcum" => Some(46),
        b"ornamentalfan" => Some(47),
        b"pantograph" => Some(48),
        b"paperfrog" | b"paperphrog" => Some(49),
        b"peacepipe" => Some(50),
        b"pear" => Some(51),
        b"pennib" => Some(52),
        b"philosophersstone" => Some(53),
        b"pocketwatch" => Some(54),
        b"potionbelt" => Some(55),
        b"preservedinsect" => Some(56),
        b"redmask" => Some(57),
        b"redskull" => Some(58),
        b"regalpillow" => Some(59),
        b"runiccube" => Some(60),
        b"runicdome" => Some(61),
        b"selfformingclay" => Some(62),
        b"shovel" => Some(63),
        b"shuriken" => Some(64),
        b"smilingmask" => Some(65),
        b"sneckoeye" => Some(66),
        b"sozu" => Some(67),
        b"spiritpoop" => Some(68),
        b"stonecalendar" => Some(69),
        b"sundial" => Some(70),
        b"tinychest" => Some(71),
        b"tinyhouse" => Some(72),
        b"torii" => Some(73),
        b"toyornithopter" => Some(74),
        b"tungstenrod" => Some(75),
        b"unceasingtop" => Some(76),
        b"velvetchoker" => Some(77),
        b"whitebeaststatue" => Some(78),
        b"ectoplasm" => Some(79),
        b"runicpyramid" => Some(80),
        b"slaverscollar" => Some(81),
        b"markofpain" => Some(82),
        b"lantern" => Some(83),
        b"anchor" => Some(84),
        b"vajra" => Some(85),
        b"bronzescales" => Some(86),
        b"threadandneedle" => Some(87),
        b"clockworksouvenir" => Some(88),
        b"oddlysmoothstone" | b"smoothstone" => Some(89),
        b"fossilizedhelix" => Some(90),
        b"duvudoll" => Some(91),
        b"strawberry" => Some(92),
        b"mango" => Some(93),
        b"callingbell" => Some(94),
        b"neowslament" => Some(95),
        b"pandorasbox" => Some(96),
        b"astrolabe" => Some(97),
        b"prismaticshard" => Some(98),
        b"bloodyidol" => Some(99),
        b"chemicalx" => Some(100),
        b"bloodvial" => Some(101),
        b"ancientteaset" => Some(102),
        b"mealticket" => Some(103),
        b"ceramicfish" => Some(104),
        b"theboot" | b"boot" => Some(105),
        b"moltenegg2" | b"moltenegg" => Some(106),
        b"toxicegg2" | b"toxicegg" => Some(107),
        b"frozenegg2" | b"frozenegg" => Some(108),
        b"questioncard" => Some(109),
        b"singingbowl" => Some(110),
        b"letteropener" => Some(111),
        b"strikedummy" => Some(112),
        b"orangepellets" => Some(113),
        b"slingofcourage" | b"sling" => Some(114),
        b"toolbox" => Some(115),
        b"strangespoon" => Some(116),
        b"handdrill" => Some(117),
        b"gamblingchip" => Some(118),
        b"lizardtail" => Some(119),
        b"prayerwheel" => Some(120),
        b"birdfacedurn" => Some(121),
        b"ginger" => Some(122),
        b"turnip" => Some(123),
        b"leeswaffle" | b"waffle" => Some(124),
        _ => None,
    }
}

#[inline]
fn compute_relic_mask(list: &[String]) -> u128 {
    let mut mask = 0u128;
    for r in list {
        if let Some(bit) = known_relic_bit(r) {
            mask |= 1u128 << bit;
        }
    }
    mask
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct RelicList(pub Arc<[String]>, pub u128);

impl RelicList {
    #[inline]
    pub fn new() -> Self {
        RelicList(Arc::from([]), 0)
    }

    #[inline]
    pub fn push(&mut self, s: String) {
        let mut mask = self.1;
        if let Some(bit) = known_relic_bit(&s) {
            mask |= 1u128 << bit;
        }
        let mut v = self.0.to_vec();
        v.push(s);
        self.0 = Arc::from(v);
        self.1 = mask;
    }

    #[inline]
    pub fn remove(&mut self, idx: usize) -> String {
        let mut v = self.0.to_vec();
        let item = v.remove(idx);
        self.1 = compute_relic_mask(&v);
        self.0 = Arc::from(v);
        item
    }

    #[inline]
    pub fn retain<F>(&mut self, f: F)
    where
        F: FnMut(&String) -> bool,
    {
        let mut v = self.0.to_vec();
        v.retain(f);
        self.1 = compute_relic_mask(&v);
        self.0 = Arc::from(v);
    }

    #[inline]
    pub fn to_vec(&self) -> Vec<String> {
        self.0.to_vec()
    }
}

impl Default for RelicList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for RelicList {
    type Target = [String];
    #[inline]
    fn deref(&self) -> &[String] {
        &self.0
    }
}

impl From<Vec<String>> for RelicList {
    #[inline]
    fn from(v: Vec<String>) -> Self {
        let mask = compute_relic_mask(&v);
        RelicList(Arc::from(v), mask)
    }
}

impl From<&[String]> for RelicList {
    #[inline]
    fn from(v: &[String]) -> Self {
        let mask = compute_relic_mask(v);
        RelicList(Arc::from(v), mask)
    }
}

impl From<Arc<[String]>> for RelicList {
    #[inline]
    fn from(a: Arc<[String]>) -> Self {
        let mask = compute_relic_mask(&a);
        RelicList(a, mask)
    }
}

impl FromIterator<String> for RelicList {
    #[inline]
    fn from_iter<T: IntoIterator<Item = String>>(iter: T) -> Self {
        let v: Vec<String> = iter.into_iter().collect();
        let mask = compute_relic_mask(&v);
        RelicList(Arc::from(v), mask)
    }
}

impl<'a> IntoIterator for &'a RelicList {
    type Item = &'a String;
    type IntoIter = std::slice::Iter<'a, String>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

#[derive(Debug, Clone)]
pub struct Player {
    pub current_hp: i32,
    pub max_hp: i32,
    pub energy: i32,
    pub max_energy: i32,
    pub block: i32,

    // Buffs & Powers (Ironclad)
    pub strength: i32,
    pub dexterity: i32,
    pub metallicize: i32,
    pub plated_armor: i32,
    pub barricade: bool,
    pub demon_form: i32,
    pub feel_no_pain: i32,
    pub dark_embrace: i32,
    pub corruption: bool,
    pub flame_barrier: i32,
    pub juggernaut: i32,
    pub juggernaut_triggers: i32,
    pub hp_lost_count: i32,
    pub rupture: i32,
    pub combust: i32,
    pub rage: i32,
    pub double_tap: i32,
    // Fidelity Aug 2026: card-effect bookkeeping (Flex end-of-turn strength
    // loss, Evolve/FireBreathing/Brutality hooks, Rampage growth, BattleTrance
    // draw lock, deferred draws resolved by the battle loop with its RNG).
    pub flex_loss: i32,
    pub dex_loss: i32,
    pub vigor: i32,
    pub blur: i32,
    pub duplication: i32,
    pub energized: i32,
    pub draw_card_next_turn: i32,
    pub evolve: i32,
    pub fire_breathing: i32,
    pub fire_breathing_hits: i32,
    pub brutality: i32,
    pub berserk: i32,
    pub rampage_bonus: i32,
    pub no_draw_this_turn: bool,
    pub pending_draw: usize,
    pub thorns: i32,
    pub artifact: i32,
    pub buffer: i32,
    pub intangible: i32,
    pub no_block: i32,
    pub ritual: i32,
    pub regen: i32,

    // Cross-Class: Silent
    pub burst_count: i32,
    pub noxious_fumes: i32,
    pub retain_hand: bool,

    // Cross-Class: Defect (Orbs & Focus)
    pub lightning_orbs: i32,
    pub frost_orbs: i32,
    pub dark_orbs: OrbVec,
    pub plasma_orbs: i32,
    pub focus: i32,
    pub echo_form_charges: i32,
    pub echo_form_used_this_turn: i32,
    pub electrodynamics: bool,
    pub claw_bonus: i32,
    pub self_repair: i32,

    // Cross-Class: Watcher (Stances & Mantra)
    pub stance: Stance,
    pub mantra: i32,
    pub omega_damage: i32,

    // Colorless & General
    pub sadistic_nature: i32,
    pub panache_count: usize,
    pub panache_damage: i32,
    pub mayhem: i32,
    pub magnetism: i32,
    pub pending_bombs: SmallVec<[(u8, i32); 4]>,

    // Debuffs
    pub vulnerable: i32,
    pub weak: i32,
    pub frail: i32,
    pub draw_reduction: i32,
    pub vulnerable_just_applied: bool,
    pub weak_just_applied: bool,
    pub frail_just_applied: bool,
    pub draw_reduction_just_applied: bool,
    pub hex: bool,
    pub confused: bool,
    pub entangled: bool,
    pub constricted: i32,

    // Relic & Tracking
    pub centennial_triggered: bool,
    pub shuffle_count: usize,
    pub attacks_played_this_turn: usize,
    pub skills_played_this_turn: usize,
    pub cards_played_this_turn: usize,
    pub played_types_this_turn: u8,
    pub ritual_dagger_damage: i32,
    pub necronomicon_active: bool,
    pub red_skull_active: bool,
    pub pen_nib_count: i32,
    pub pen_nib_active: bool,
    pub pen_nib_power: bool,
    pub surrounded: bool,
    pub happy_flower_counter: i32,
    pub incense_burner_counter: i32,
    pub sundial_counter: i32,
    pub girya_counter: i32,
    pub akabeko_active: bool,
    pub self_forming_clay_block: i32,
    pub nunchaku_count: i32,
    pub ink_bottle_count: i32,
    pub omamori_charges: u8,
    pub lizard_tail_used: bool,
    pub ancient_tea_set_ready: bool,

    // Potions & Piles
    pub potion_slots: usize,
    pub potions: [Option<PotionId>; 5],
    pub draw_pile: CardVec,
    pub hand: HandVec,
    pub discard_pile: CardVec,
    pub exhaust_pile: ExhaustVec,
    pub relics: RelicList,

    // Act 4 Keys & Surrounded Mechanics
    pub has_emerald_key: bool,
    pub has_ruby_key: bool,
    pub has_sapphire_key: bool,
    pub player_facing: usize,

    // Break-on-Draw exact action step tracking
    pub cards_drawn_step: usize,
    pub cards_generated_step: usize,
    pub in_combat: bool,
    pub gold_gained_in_combat: i32,
}

impl Player {
    pub fn new(max_hp: i32, deck: Vec<Card>) -> Self {
        Self {
            current_hp: max_hp,
            max_hp,
            energy: 3,
            max_energy: 3,
            block: 0,
            strength: 0,
            dexterity: 0,
            metallicize: 0,
            plated_armor: 0,
            barricade: false,
            demon_form: 0,
            feel_no_pain: 0,
            dark_embrace: 0,
            corruption: false,
            flame_barrier: 0,
            juggernaut: 0,
            juggernaut_triggers: 0,
            hp_lost_count: 0,
            rupture: 0,
            combust: 0,
            rage: 0,
            double_tap: 0,
            flex_loss: 0,
            dex_loss: 0,
            vigor: 0,
            blur: 0,
            duplication: 0,
            energized: 0,
            draw_card_next_turn: 0,
            evolve: 0,
            fire_breathing: 0,
            fire_breathing_hits: 0,
            brutality: 0,
            berserk: 0,
            rampage_bonus: 0,
            no_draw_this_turn: false,
            pending_draw: 0,
            thorns: 0,
            artifact: 0,
            buffer: 0,
            intangible: 0,
            no_block: 0,
            burst_count: 0,
            noxious_fumes: 0,
            retain_hand: false,
            lightning_orbs: 0,
            frost_orbs: 0,
            dark_orbs: SmallVec::new(),
            plasma_orbs: 0,
            focus: 0,
            echo_form_charges: 0,
            echo_form_used_this_turn: 0,
            electrodynamics: false,
            claw_bonus: 0,
            self_repair: 0,
            stance: Stance::None,
            mantra: 0,
            omega_damage: 0,
            sadistic_nature: 0,
            panache_count: 0,
            panache_damage: 0,
            mayhem: 0,
            magnetism: 0,
            pending_bombs: SmallVec::new(),
            vulnerable: 0,
            weak: 0,
            frail: 0,
            draw_reduction: 0,
            vulnerable_just_applied: false,
            weak_just_applied: false,
            frail_just_applied: false,
            draw_reduction_just_applied: false,
            hex: false,
            confused: false,
            entangled: false,
            constricted: 0,
            centennial_triggered: false,
            ritual: 0,
            regen: 0,
            shuffle_count: 0,
            attacks_played_this_turn: 0,
            skills_played_this_turn: 0,
            cards_played_this_turn: 0,
            played_types_this_turn: 0,
            ritual_dagger_damage: 15,
            necronomicon_active: true,
            red_skull_active: false,
            pen_nib_count: 0,
            pen_nib_active: false,
            pen_nib_power: false,
            surrounded: false,
            happy_flower_counter: 0,
            incense_burner_counter: 0,
            sundial_counter: 0,
            girya_counter: 0,
            akabeko_active: false,
            self_forming_clay_block: 0,
            nunchaku_count: 0,
            ink_bottle_count: 0,
            omamori_charges: 0,
            lizard_tail_used: false,
            ancient_tea_set_ready: false,
            potions: [None; 5], // fidelity8: the real game starts with NO potions
            draw_pile: deck.into(),
            hand: SmallVec::new(),
            discard_pile: SmallVec::new(),
            exhaust_pile: SmallVec::new(),
            relics: RelicList::new(),
            has_emerald_key: false,
            has_ruby_key: false,
            has_sapphire_key: false,
            player_facing: 0,
            cards_drawn_step: 0,
            cards_generated_step: 0,
            potion_slots: 3,
            in_combat: true,
            gold_gained_in_combat: 0,
        }
    }

    #[inline]
    pub fn gain_gold(&mut self, gold: &mut i32, amt: i32) -> i32 {
        if amt <= 0 || self.has_relic("Ectoplasm") {
            return 0;
        }
        *gold += amt;
        if self.has_relic("BloodyIdol") || self.has_relic("Bloody Idol") {
            self.heal(5);
        }
        amt
    }

    /// Consume 1 Omamori charge when a curse would be added to the master deck.
    pub fn try_negate_curse(&mut self) -> bool {
        if self.has_relic("Omamori") && self.omamori_charges > 0 {
            self.omamori_charges -= 1;
            return true;
        }
        false
    }

    #[inline]
    pub fn potion_potency_mult(&self) -> i32 {
        if self.has_relic("SacredBark") || self.has_relic("Sacred Bark") {
            2
        } else {
            1
        }
    }

    pub fn max_potion_slots(&self) -> usize {
        let extra = if self.has_relic("PotionBelt") || self.has_relic("Potion Belt") {
            2
        } else {
            0
        };
        (self.potion_slots + extra).clamp(1, 5)
    }

    pub fn can_obtain_potions(&self) -> bool {
        if self.has_relic("Sozu") {
            return false;
        }
        let max_slots = self.max_potion_slots();
        self.potions[0..max_slots].iter().any(|s| s.is_none())
    }

    pub fn can_add_potion(&self) -> bool {
        self.can_obtain_potions()
    }

    pub fn add_potion(&mut self, potion: PotionId) -> bool {
        if !self.can_obtain_potions() {
            return false;
        }
        let max_slots = self.max_potion_slots();
        for slot in 0..max_slots {
            if self.potions[slot].is_none() {
                self.potions[slot] = Some(potion);
                return true;
            }
        }
        false
    }

    pub fn has_potion(&self, slot: usize) -> bool {
        slot < 5 && self.potions[slot].is_some()
    }

    /// Apply out-of-combat effect for FruitJuice or BloodPotion (respects SacredBark, MarkOfTheBloom, ToyOrnithopter).
    fn apply_out_of_combat_potion(&mut self, pot: PotionId) {
        let prev_in_combat = self.in_combat;
        self.in_combat = false;
        let mult = self.potion_potency_mult();
        match pot {
            PotionId::FruitJuice => {
                let gain = 5 * mult;
                self.max_hp += gain;
                self.heal(gain);
            }
            PotionId::BloodPotion => {
                let heal_amt = (self.max_hp as f32 * 0.2 * (mult as f32)) as i32;
                self.heal(heal_amt);
            }
            _ => {
                self.in_combat = prev_in_combat;
                return;
            }
        }
        if self.has_relic("ToyOrnithopter") || self.has_relic("Toy Ornithopter") {
            self.heal(5);
        }
        self.in_combat = prev_in_combat;
    }

    /// Returns true if `obtain_potion_out_of_combat` can free a belt slot automatically
    /// (by drinking an existing FruitJuice, or drinking an eligible BloodPotion at >=20% missing HP).
    pub fn can_auto_free_potion_slot(&self) -> bool {
        if self.has_relic("Sozu") {
            return false;
        }
        let max_slots = self.max_potion_slots().min(5);
        if self.potions[0..max_slots].iter().any(|p| *p == Some(PotionId::FruitJuice)) {
            return true;
        }
        if self.has_relic("MarkOfTheBloom") || self.has_relic("Mark of the Bloom") {
            return false;
        }
        let missing = (self.max_hp - self.current_hp).max(0);
        if missing * 5 < self.max_hp.max(1) {
            return false;
        }
        self.potions[0..max_slots].iter().any(|p| *p == Some(PotionId::BloodPotion))
    }

    /// Epoch 12 Wave 2C: Auto-drink all FruitJuice potions held out of combat so they never become dead slots.
    pub fn auto_drink_out_of_combat_fruit_juice(&mut self) -> usize {
        let mut drunk = 0usize;
        let max_slots = self.max_potion_slots().min(5);
        for slot in 0..max_slots {
            if self.potions[slot] == Some(PotionId::FruitJuice) {
                self.potions[slot] = None;
                self.apply_out_of_combat_potion(PotionId::FruitJuice);
                drunk += 1;
            }
        }
        drunk
    }

    /// Epoch 12 Wave 2C: If potion belt is full (no Sozu / no MarkOfTheBloom) and missing HP >= 20% Max HP,
    /// drink one BloodPotion to recover HP and free a belt slot for an incoming potion.
    pub fn try_make_room_with_blood_potion(&mut self) -> bool {
        if self.has_relic("Sozu") || self.can_obtain_potions() {
            return false;
        }
        if self.has_relic("MarkOfTheBloom") || self.has_relic("Mark of the Bloom") {
            return false;
        }
        let missing = (self.max_hp - self.current_hp).max(0);
        if missing * 5 < self.max_hp.max(1) {
            return false;
        }
        let max_slots = self.max_potion_slots().min(5);
        for slot in 0..max_slots {
            if self.potions[slot] == Some(PotionId::BloodPotion) {
                self.potions[slot] = None;
                self.apply_out_of_combat_potion(PotionId::BloodPotion);
                return true;
            }
        }
        false
    }

    /// Epoch 12 Wave 2C: Canonical out-of-combat potion acquisition with automatic FruitJuice drinking
    /// and full-belt BloodPotion slot freeing (aligned 1:1 with Java `MacroRouteDriver.autoManageOutOfCombatPotions`).
    pub fn obtain_potion_out_of_combat(&mut self, potion: PotionId) -> bool {
        if self.has_relic("Sozu") {
            return false;
        }
        self.auto_drink_out_of_combat_fruit_juice();
        if !self.can_obtain_potions() {
            self.try_make_room_with_blood_potion();
        }
        if !self.add_potion(potion) {
            return false;
        }
        self.auto_drink_out_of_combat_fruit_juice();
        true
    }

#[inline]
fn clean_relic_name_eq(a: &str, b: &str) -> bool {
    let mut a_chars = a.chars().filter(|c| *c != ' ' && *c != '-' && *c != '\'').map(|c| c.to_ascii_lowercase());
    let mut b_chars = b.chars().filter(|c| *c != ' ' && *c != '-' && *c != '\'').map(|c| c.to_ascii_lowercase());
    loop {
        match (a_chars.next(), b_chars.next()) {
            (Some(x), Some(y)) => {
                if x != y {
                    return false;
                }
            }
            (None, None) => return true,
            _ => return false,
        }
    }
}

    #[inline]
    pub fn has_relic(&self, name: &str) -> bool {
        if let Some(bit) = known_relic_bit(name) {
            return (self.relics.1 & (1u128 << bit)) != 0;
        }
        self.relics.iter().any(|r| {
            r.eq_ignore_ascii_case(name) || Self::clean_relic_name_eq(r, name)
        })
    }

    pub fn update_red_skull(&mut self) {
        if self.has_relic("RedSkull") || self.has_relic("Red Skull") {
            let bloodied = self.current_hp <= self.max_hp / 2;
            if bloodied && !self.red_skull_active {
                self.strength += 3;
                self.red_skull_active = true;
            } else if !bloodied && self.red_skull_active {
                self.strength -= 3;
                self.red_skull_active = false;
            }
        }
    }

    pub fn heal(&mut self, mut amount: i32) {
        if amount <= 0 || self.has_relic("MarkOfTheBloom") || self.has_relic("Mark of the Bloom") {
            return;
        }
        if self.in_combat && (self.has_relic("MagicFlower") || self.has_relic("Magic Flower")) {
            amount = (amount as f32 * 1.5).round() as i32;
        }
        self.current_hp = (self.current_hp + amount).min(self.max_hp);
        self.update_red_skull();
    }

    pub fn change_stance(&mut self, new_stance: Stance) {
        if self.stance == new_stance {
            return;
        }
        if self.stance == Stance::Calm {
            // Calm exit bonus
            self.energy += 2;
        }
        if new_stance == Stance::Divinity {
            // Divinity enter bonus
            self.energy += 3;
        }
        self.stance = new_stance;
    }

    pub fn add_mantra(&mut self, amount: i32) {
        self.mantra += amount;
        if self.mantra >= 10 {
            self.mantra -= 10;
            self.change_stance(Stance::Divinity);
        }
    }

    pub fn channel_lightning(&mut self) {
        self.lightning_orbs += 1;
    }

    pub fn channel_frost(&mut self) {
        self.frost_orbs += 1;
    }

    pub fn channel_dark(&mut self) {
        self.dark_orbs.push(6);
    }

    pub fn channel_plasma(&mut self) {
        self.plasma_orbs += 1;
    }

    /// Battle-start relic pass for call sites that cannot know the encounter
    /// composition (campfire/shop/event/chest bookkeeping). SlaversCollar is the
    /// only relic that depends on it, so defaulting to "not elite/boss" is exact
    /// for every non-battle caller.
    pub fn apply_relics_at_battle_start(&mut self) {
        self.apply_relics_at_battle_start_ext(false, false);
    }

    /// `in_elite_or_boss`: whether this battle contains an elite or a boss
    /// (SlaversCollar.java beforeEnergyPrep). Game::new computes it from the
    /// spawned monsters -- Monster carries is_elite / is_boss.
    pub fn apply_relics_at_battle_start_ctx(&mut self, in_elite_or_boss: bool) {
        self.apply_relics_at_battle_start_ext(false, in_elite_or_boss);
    }

    pub fn apply_relics_at_battle_start_ext(&mut self, in_elite: bool, in_boss: bool) {
        let in_elite_or_boss = in_elite || in_boss;
        self.max_energy = 3;
        self.necronomicon_active = true;
        self.red_skull_active = false;
        self.centennial_triggered = false;
        self.self_forming_clay_block = 0;
        self.akabeko_active = false;
        if self.has_relic("Akabeko") {
            self.vigor += 8;
        }
        for r in &self.relics {
            match r.replace(' ', "").to_lowercase().as_str() {
                "vajra" => self.strength += 1,
                "slingofcourage" | "sling" => {
                    if in_elite {
                        self.strength += 2;
                    }
                }
                "anchor" => self.block += 10,
                "bronzescales" => self.thorns += 3,
                "threadandneedle" => self.plated_armor += 4,
                "lantern" => self.energy += 1,
                "clockworksouvenir" => self.artifact += 1,
                "oddlysmoothstone" | "smoothstone" => self.dexterity += 1,
                "fossilizedhelix" => self.buffer += 1,
                "girya" => self.strength += self.girya_counter,
                "duvudoll" => {
                    let curse_count = self.draw_pile.iter().filter(|c| c.id.card_type() == crate::card::CardType::Curse).count();
                    self.strength += curse_count as i32;
                }
                "redskull" => {}
                "runicpyramid" => self.retain_hand = true,
                "philosophersstone" | "cursedkey" | "sozu" | "ectoplasm" | "velvetchoker"
                | "runicdome" | "coffeedripper" | "fusionhammer" => {
                    self.max_energy = (self.max_energy + 1).max(4);
                    self.energy = self.energy.max(self.max_energy);
                }
                // BustedCrown: +1 energy every fight, in exchange for one card
                // reward slot (see generate_card_rewards).
                "bustedcrown" => {
                    self.max_energy = (self.max_energy + 1).max(4);
                    self.energy = self.energy.max(self.max_energy);
                }
                // SlaversCollar only pays out in an ELITE or BOSS fight
                // (SlaversCollar.java beforeEnergyPrep: getCurrRoom().eliteTrigger ||
                // an enemy of type BOSS). It used to sit in the unconditional +1
                // arm above, i.e. the sim handed out a free energy in every normal
                // fight once it was picked.
                "slaverscollar" => {
                    if in_elite_or_boss {
                        self.max_energy = (self.max_energy + 1).max(4);
                        self.energy = self.energy.max(self.max_energy);
                    }
                }
                "markofpain" => {
                    self.max_energy = (self.max_energy + 1).max(4);
                    self.energy = self.energy.max(self.max_energy);
                    self.draw_pile.push(Card::new(crate::card::CardId::Wound, false));
                    self.draw_pile.push(Card::new(crate::card::CardId::Wound, false));
                }
                "sneckoeye" => self.confused = true,
                "happyflower" => {
                    self.happy_flower_counter += 1;
                    if self.happy_flower_counter == 3 {
                        self.happy_flower_counter = 0;
                        self.energy += 1;
                    }
                }
                "incenseburner" => {
                    self.incense_burner_counter += 1;
                    if self.incense_burner_counter == 6 {
                        self.incense_burner_counter = 0;
                        self.intangible += 1;
                    }
                }
                _ => {}
            }
        }
        self.update_red_skull();
    }

    pub fn shuffle_draw_pile(&mut self, rng: &mut Xoshiro256PlusPlus) {
        self.draw_pile.shuffle(rng);
        self.shuffle_count += 1;
        if self.has_relic("Sundial") || self.has_relic("Sun Dial") {
            self.sundial_counter += 1;
            if self.sundial_counter == 3 {
                self.sundial_counter = 0;
                self.energy += 2;
            }
        }
        if self.has_relic("TheAbacus") || self.has_relic("The Abacus") || self.has_relic("Abacus") {
            self.add_direct_block(6);
        }
    }

    #[inline]
    pub fn card_effective_cost(&self, card: &Card) -> i32 {
        if card.free_once {
            return 0;
        }
        if let Some(oc) = card.cost_override {
            return oc;
        }
        if let Some(cc) = card.combat_cost_override {
            return cc as i32;
        }
        let base = card.id.cost(card.upgraded);
        if card.id == CardId::BloodForBlood {
            return (base - self.hp_lost_count).max(0);
        }
        base
    }

    #[inline]
    pub fn record_hp_loss(&mut self) {
        self.hp_lost_count += 1;
        if !(self.confused || self.has_relic("SneckoEye") || self.has_relic("Snecko Eye")) {
            for c in self
                .hand
                .iter_mut()
                .chain(self.draw_pile.iter_mut())
                .chain(self.discard_pile.iter_mut())
                .chain(self.exhaust_pile.iter_mut())
            {
                if c.id == CardId::BloodForBlood {
                    if let Some(oc) = c.cost_override {
                        if oc > 0 {
                            c.cost_override = Some(oc - 1);
                        }
                    }
                }
            }
        }
    }

    pub fn draw_cards(&mut self, count: usize, rng: &mut Xoshiro256PlusPlus) {
        let mut rem = count;
        while rem > 0 {
            rem -= 1;
            if self.no_draw_this_turn {
                break; // Battle Trance: no further draws this turn
            }
            if self.hand.len() >= 10 {
                break; // Vanilla DrawCardAction stops without drawing/shuffling when hand is full
            }
            if self.draw_pile.is_empty() {
                if self.discard_pile.is_empty() {
                    break;
                }
                std::mem::swap(&mut self.draw_pile, &mut self.discard_pile);
                self.shuffle_draw_pile(rng);
            }
            if let Some(mut card) = self.draw_pile.pop() {
                self.cards_drawn_step += 1;

                // Void: when drawn, lose 1 Energy (Ethereal exhausts it at end of turn)
                if card.id == CardId::Void {
                    self.energy = (self.energy - 1).max(0);
                }
                // Fire Breathing: drawing a Status/Curse hits every enemy.
                if self.fire_breathing > 0 {
                    use crate::card::CardType;
                    let t = card.id.card_type();
                    if t == CardType::Status || t == CardType::Curse {
                        self.fire_breathing_hits += self.fire_breathing;
                    }
                }
                let is_status_for_evolve =
                    self.evolve > 0 && card.id.card_type() == crate::card::CardType::Status;
                // Confusion (Snecko / Snecko Eye): random cost 0..=3 on draw (base cost >= 0)
                if self.confused {
                    let base_cost = card.id.cost(card.upgraded);
                    if base_cost >= 0 {
                        card.cost_override = Some((rng.next_u32() % 4) as i32);
                    }
                }
                self.hand.push(card);
                // Evolve: drawing a Status card draws additional cards (EvolvePower.onCardDraw)
                if is_status_for_evolve && !self.no_draw_this_turn {
                    rem += self.evolve as usize;
                }
            }
        }
    }

    pub fn add_block(&mut self, base_block: i32) {
        if base_block <= 0 || self.no_block > 0 {
            return;
        }
        let mut blk = base_block + self.dexterity;
        if self.frail > 0 {
            blk = (blk as f32 * 0.75) as i32;
        }
        if blk > 0 {
            self.block = (self.block + blk).min(999);
            if self.juggernaut > 0 {
                self.juggernaut_triggers += 1;
            }
        }
    }

    /// Direct block gained from relics, powers, potions, and orbs (Metallicize, Plated Armor, Ornamental Fan, etc.)
    /// is NOT modified by Dexterity and NOT modified by Frail (in STS, Frail only affects cards).
    pub fn add_direct_block(&mut self, base_block: i32) {
        if base_block <= 0 {
            return;
        }
        self.block = (self.block + base_block).min(999);
        if self.juggernaut > 0 {
            self.juggernaut_triggers += 1;
        }
    }

    #[inline]
    pub fn consume_artifact_or_debuff(&mut self) -> bool {
        if self.artifact > 0 {
            self.artifact -= 1;
            true
        } else {
            false
        }
    }

    pub fn apply_vulnerable(&mut self, amount: i32, is_monster_turn: bool) {
        if amount <= 0 || self.consume_artifact_or_debuff() {
            return;
        }
        self.vulnerable += amount;
        if is_monster_turn {
            self.vulnerable_just_applied = true;
        }
    }

    pub fn apply_weak(&mut self, amount: i32, is_monster_turn: bool) {
        if amount <= 0 || self.has_relic("Ginger") || self.consume_artifact_or_debuff() {
            return;
        }
        self.weak += amount;
        if is_monster_turn {
            self.weak_just_applied = true;
        }
    }

    pub fn apply_frail(&mut self, amount: i32, is_monster_turn: bool) {
        if amount <= 0 || self.has_relic("Turnip") || self.consume_artifact_or_debuff() {
            return;
        }
        self.frail += amount;
        if is_monster_turn {
            self.frail_just_applied = true;
        }
    }

    pub fn apply_draw_reduction(&mut self, amount: i32, is_monster_turn: bool) {
        if amount <= 0 || self.consume_artifact_or_debuff() {
            return;
        }
        self.draw_reduction += amount;
        if is_monster_turn {
            self.draw_reduction_just_applied = true;
        }
    }

    pub fn take_damage(&mut self, mut dmg: i32, rng: &mut Xoshiro256PlusPlus) -> i32 {
        if dmg <= 0 {
            return 0;
        }
        if self.vulnerable > 0 {
            dmg = (dmg as f32 * 1.5) as i32;
        }
        if self.stance == Stance::Wrath {
            dmg *= 2;
        }
        self.take_damage_direct(dmg, rng)
    }

    /// Direct unblocked damage absorption without multiplying vulnerable/wrath again
    /// (used when the caller has already folded weak/vuln/wrath in floating-point math).
    pub fn take_damage_direct(&mut self, mut dmg: i32, rng: &mut Xoshiro256PlusPlus) -> i32 {
        if dmg <= 0 {
            return 0;
        }
        if self.intangible > 0 {
            dmg = 1.min(dmg);
        }

        // 1. Block absorbs damage first (AbstractCreature.decrementBlock)
        if self.block > 0 {
            if self.block >= dmg {
                self.block -= dmg;
                return 0;
            } else {
                dmg -= self.block;
                self.block = 0;
            }
        }

        // 2. Torii triggers on unblocked attack damage (AbstractRelic.onAttacked)
        if self.has_relic("Torii") && (dmg >= 2 && dmg <= 5) {
            dmg = 1;
        }

        // 3. Buffer consumes a stack AFTER block (onLoseHp) only if unblocked damage remains.
        if dmg > 0 && self.buffer > 0 {
            self.buffer -= 1;
            return 0;
        }

        // 4. Tungsten Rod reduces HP loss (AbstractRelic.onLoseHpLast)
        if self.has_relic("TungstenRod") || self.has_relic("Tungsten Rod") {
            dmg = (dmg - 1).max(0);
        }
        if dmg == 0 {
            return 0;
        }

        self.current_hp = (self.current_hp - dmg).max(0);
        self.try_revive_on_lethal();

        if self.plated_armor > 0 {
            self.plated_armor -= 1;
        }
        if (self.has_relic("SelfFormingClay") || self.has_relic("Self Forming Clay")) && dmg > 0 {
            self.self_forming_clay_block += 3;
        }
        if (self.has_relic("CentennialPuzzle") || self.has_relic("Centennial Puzzle")) && !self.centennial_triggered {
            self.centennial_triggered = true;
            self.draw_cards(3, rng);
        }
        if dmg > 0 && (self.has_relic("RunicCube") || self.has_relic("Runic Cube")) {
            self.draw_cards(1, rng);
        }
        self.update_red_skull();
        self.record_hp_loss();
        dmg
    }

    /// Triggers Fairy in a Bottle or Lizard Tail on lethal damage (blocked by Mark of the Bloom).
    pub fn try_revive_on_lethal(&mut self) {
        if self.current_hp > 0 || self.has_relic("MarkOfTheBloom") || self.has_relic("Mark of the Bloom") {
            return;
        }
        let fairy_frac = 0.3 * (self.potion_potency_mult() as f32);
        for slot in self.potions.iter_mut() {
            if *slot == Some(PotionId::FairyInABottle) {
                *slot = None;
                self.current_hp = ((self.max_hp as f32 * fairy_frac) as i32).max(1).min(self.max_hp);
                return;
            }
        }
        if !self.lizard_tail_used && (self.has_relic("LizardTail") || self.has_relic("Lizard Tail")) {
            self.lizard_tail_used = true;
            self.current_hp = (self.max_hp / 2).max(1).min(self.max_hp);
        }
    }

    pub fn take_thorns_damage(&mut self, mut dmg: i32, rng: &mut Xoshiro256PlusPlus) -> i32 {
        if dmg <= 0 {
            return 0;
        }
        // Thorns / Beat of Death: immune to Vulnerable and Wrath
        if self.intangible > 0 {
            dmg = 1.min(dmg);
        }

        // 1. Block absorbs damage first (AbstractCreature.decrementBlock)
        if self.block > 0 {
            if self.block >= dmg {
                self.block -= dmg;
                return 0;
            } else {
                dmg -= self.block;
                self.block = 0;
            }
        }

        // 2. Buffer triggers on unblocked HP loss (after Block).
        if dmg > 0 && self.buffer > 0 {
            self.buffer -= 1;
            return 0;
        }

        // 3. Tungsten Rod reduces HP loss (AbstractRelic.onLoseHpLast)
        if self.has_relic("TungstenRod") || self.has_relic("Tungsten Rod") {
            dmg = (dmg - 1).max(0);
        }
        if dmg == 0 {
            return 0;
        }

        self.current_hp = (self.current_hp - dmg).max(0);
        self.try_revive_on_lethal();

        if (self.has_relic("CentennialPuzzle") || self.has_relic("Centennial Puzzle")) && !self.centennial_triggered {
            self.centennial_triggered = true;
            self.draw_cards(3, rng);
        }
        if dmg > 0 && (self.has_relic("RunicCube") || self.has_relic("Runic Cube")) {
            self.draw_cards(1, rng);
        }
        self.update_red_skull();
        self.record_hp_loss();
        dmg
    }

    pub fn lose_hp_from_card(&mut self, amount: i32) {
        let mut actual = amount;
        if self.has_relic("TungstenRod") || self.has_relic("Tungsten Rod") {
            actual = (actual - 1).max(0);
        }
        self.current_hp = (self.current_hp - actual).max(0);
        self.try_revive_on_lethal();
        if actual > 0 && (self.has_relic("SelfFormingClay") || self.has_relic("Self Forming Clay")) {
            self.self_forming_clay_block += 3;
        }
        if actual > 0 && (self.has_relic("CentennialPuzzle") || self.has_relic("Centennial Puzzle")) && !self.centennial_triggered {
            self.centennial_triggered = true;
            self.pending_draw += 3;
        }
        if actual > 0 && (self.has_relic("RunicCube") || self.has_relic("Runic Cube")) {
            self.pending_draw += 1;
        }
        if actual > 0 && self.rupture > 0 {
            self.strength += self.rupture;
        }
        if actual > 0 {
            self.record_hp_loss();
        }
        self.update_red_skull();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn epoch16_akabeko_vigor_magic_flower_round_and_full_hand_draw() {
        // 1. Akabeko grants +8 Vigor and leaves akabeko_active false
        let mut p = Player::new(80, vec![]);
        p.relics.push("Akabeko".to_string());
        p.apply_relics_at_battle_start();
        assert!(!p.akabeko_active);
        assert_eq!(p.vigor, 8);

        // 2. Magic Flower rounds half-up in combat (MathUtils.round(x * 1.5f))
        let mut pm = Player::new(80, vec![]);
        pm.relics.push("MagicFlower".to_string());
        pm.in_combat = true;
        pm.current_hp = 10;
        pm.heal(1); // 1 * 1.5 = 1.5 -> 2
        assert_eq!(pm.current_hp, 12);
        pm.heal(3); // 3 * 1.5 = 4.5 -> 5
        assert_eq!(pm.current_hp, 17);
        pm.heal(5); // 5 * 1.5 = 7.5 -> 8
        assert_eq!(pm.current_hp, 25);

        // 3. Full hand stops draw BEFORE shuffling discard_pile into draw_pile
        let mut pd = Player::new(80, vec![]);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(77);
        for _ in 0..10 {
            pd.hand.push(Card::new(CardId::Strike_R, false));
        }
        pd.discard_pile.push(Card::new(CardId::Defend_R, false));
        pd.draw_cards(2, &mut rng);
        assert_eq!(pd.hand.len(), 10);
        assert!(pd.draw_pile.is_empty(), "Full hand must not shuffle discard into draw pile");
        assert_eq!(pd.discard_pile.len(), 1);
        assert_eq!(pd.cards_drawn_step, 0);

        // 4. Hand with 9 cards draws 1 and stops without touching remaining draw_pile cards
        pd.hand.pop();
        pd.draw_pile.push(Card::new(CardId::Bash, false));
        pd.draw_pile.push(Card::new(CardId::Strike_R, false));
        pd.draw_cards(3, &mut rng);
        assert_eq!(pd.hand.len(), 10);
        assert_eq!(pd.draw_pile.len(), 1);
        assert_eq!(pd.discard_pile.len(), 1);
    }
}
