// Slay the Spire Battle Game Engine strictly aligned with decompiled game logic.
// Complete support for 367 Cards across Ironclad, Silent, Defect, Watcher, Colorless, and TempCards.

use crate::card::{Card, CardId, CardType};
use crate::monster::{
    Intent, Monster, AUTO_BOOST_STR, CHAMP_ANGER, CHAMP_ANGER_STR_AMT,
    CHAMP_DEFENSIVE_STANCE, CHAMP_FORGE_AMT, CHAMP_GLOAT, CHAMP_STR_AMT,
};
use crate::player::{Player, PotionId, Stance};
use rand::seq::SliceRandom;
use rand::RngCore;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

pub const ACTION_SPACE_SIZE: usize = 76;
pub const ACTION_DIM: usize = 76;
pub const ACTION_END_TURN: usize = 75;
pub const POTION_ACTION_BASE: usize = 50;
pub const POTION_SLOTS: usize = 5;
pub const OBS_DIM: usize = 492;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakReason {
    CardDraw,
    CardGenerated,
    ShuffleOccurred,
    TurnEnded,
    BattleEnded,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepTransition {
    pub is_boundary: bool,
    pub break_reason: Option<BreakReason>,
}

const DEAD_BRANCH_POOL: &[CardId] = &[
    CardId::Anger, CardId::Bash, CardId::BodySlam, CardId::Clash, CardId::Cleave,
    CardId::Clothesline, CardId::Flex, CardId::Havoc, CardId::Headbutt, CardId::HeavyBlade,
    CardId::IronWave, CardId::PerfectedStrike, CardId::PommelStrike, CardId::ShrugItOff,
    CardId::SwordBoomerang, CardId::Thunderclap, CardId::TrueGrit, CardId::TwinStrike,
    CardId::Warcry, CardId::WildStrike, CardId::Armaments,
    CardId::BattleTrance, CardId::BloodForBlood, CardId::Bloodletting, CardId::BurningPact,
    CardId::Carnage, CardId::Combust, CardId::DarkEmbrace, CardId::Disarm,
    CardId::Dropkick, CardId::DualWield, CardId::Entrench, CardId::Evolve,
    CardId::FeelNoPain, CardId::FireBreathing, CardId::FlameBarrier, CardId::GhostlyArmor,
    CardId::Hemokinesis, CardId::InfernalBlade, CardId::Inflame, CardId::Intimidate,
    CardId::Metallicize, CardId::PowerThrough, CardId::Pummel, CardId::Rage,
    CardId::Rampage, CardId::RecklessCharge, CardId::Rupture, CardId::SecondWind,
    CardId::SeeingRed, CardId::Sentinel, CardId::SeverSoul, CardId::Shockwave,
    CardId::SpotWeakness, CardId::Uppercut, CardId::Whirlwind,
    CardId::Barricade, CardId::Berserk, CardId::Bludgeon, CardId::Brutality,
    CardId::Corruption, CardId::DemonForm, CardId::DoubleTap, CardId::Exhume,
    CardId::Feed, CardId::FiendFire, CardId::Immolate, CardId::Impervious,
    CardId::Juggernaut, CardId::LimitBreak, CardId::Offering, CardId::Reaper,
];

pub(crate) const COLORLESS_GEN_POOL: &[CardId] = &[
    CardId::Finesse, CardId::FlashOfSteel, CardId::BandageUp, CardId::MindBlast,
    CardId::PanicButton, CardId::GoodInstincts, CardId::Trip, CardId::Blind,
    CardId::Discovery, CardId::DarkShackles, CardId::Impatience, CardId::Purity,
    CardId::DeepBreath, CardId::DramaticEntrance, CardId::SwiftStrike, CardId::Madness,
    CardId::Forethought, CardId::Enlightenment, CardId::JackOfAllTrades, CardId::Panacea,
    CardId::Apotheosis, CardId::HandOfGreed, CardId::MasterOfStrategy, CardId::ThinkingAhead,
    CardId::TheBomb, CardId::SecretTechnique, CardId::SecretWeapon, CardId::Mayhem,
    CardId::Chrysalis, CardId::Metamorphosis, CardId::Panache, CardId::SadisticNature,
    CardId::Magnetism, CardId::Transmutation, CardId::Violence,
];

#[inline]
pub(crate) fn apply_debuff_with_sadistic(
    player: &mut Player,
    monsters: &mut [Monster],
    target_idx: usize,
    is_vulnerable: bool,
    turns: i32,
) {
    if target_idx >= monsters.len() || !monsters[target_idx].alive || turns <= 0 {
        return;
    }
    let art_before = monsters[target_idx].artifact;
    monsters[target_idx].apply_debuff(is_vulnerable, turns);
    if art_before == 0 && player.sadistic_nature > 0 && monsters[target_idx].alive {
        monsters[target_idx].take_non_attack_damage(player.sadistic_nature, true);
    }
}

#[inline]
pub(crate) fn apply_attack_hit(
    player: &mut Player,
    monsters: &mut [Monster],
    deferred_blk: &mut SmallVec<[(usize, i32); 8]>,
    target_idx: usize,
    dmg: i32,
) -> i32 {
    if target_idx >= monsters.len() {
        return 0;
    }
    let has_boot = player.has_relic("TheBoot") || player.has_relic("The Boot") || player.has_relic("Boot");
    let has_drill = player.has_relic("HandDrill") || player.has_relic("Hand Drill");
    let (dealt, broke_block, def_blk) =
        monsters[target_idx].take_damage_with_options_ext(dmg, has_boot, true);
    if def_blk > 0 {
        deferred_blk.push((target_idx, def_blk));
    }
    if has_drill && broke_block && monsters[target_idx].alive {
        apply_debuff_with_sadistic(player, monsters, target_idx, true, 2);
    }
    dealt
}

pub(crate) fn apply_card_exhaust(
    player: &mut Player,
    monsters: &mut [Monster],
    rng: &mut Xoshiro256PlusPlus,
    card: Card,
) {
    player.exhaust_pile.push(card);
    if card.id == CardId::Sentinel {
        player.energy += if card.upgraded { 3 } else { 2 };
    }
    if player.feel_no_pain > 0 {
        player.add_direct_block(player.feel_no_pain);
    }
    if player.dark_embrace > 0 {
        player.draw_cards(player.dark_embrace as usize, rng);
    }
    if player.has_relic("CharonsAshes") || player.has_relic("Charon's Ashes") {
        for m in monsters.iter_mut() {
            if m.alive {
                m.take_non_attack_damage(3, true);
            }
        }
    }
    if (player.has_relic("DeadBranch") || player.has_relic("Dead Branch")) && player.hand.len() < 10 {
        let cid = DEAD_BRANCH_POOL[(rng.next_u32() as usize) % DEAD_BRANCH_POOL.len()];
        player.hand.push(Card::new(cid, false));
        player.cards_generated_step += 1;
    }
}

use smallvec::SmallVec;

pub type MonsterVec = SmallVec<[Monster; 5]>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PendingCombatSelectKind {
    ExhaustFromHand,
    UpgradeInHand,
    PutHandOnDrawTop,
    PutDiscardOnDrawTop,
    ExhumeFromExhaust,
    DualWieldCopy,
    ReturnDiscardToHandZeroCost,
    PutHandOnDrawBottomFreeOnce,
    GamblingChipDiscard,
    DiscoveryPick,
}

impl PendingCombatSelectKind {
    #[inline]
    pub fn code(self) -> i32 {
        match self {
            PendingCombatSelectKind::ExhaustFromHand | PendingCombatSelectKind::GamblingChipDiscard => 1,
            PendingCombatSelectKind::UpgradeInHand => 2,
            PendingCombatSelectKind::PutHandOnDrawTop | PendingCombatSelectKind::PutHandOnDrawBottomFreeOnce => 3,
            PendingCombatSelectKind::PutDiscardOnDrawTop | PendingCombatSelectKind::ReturnDiscardToHandZeroCost => 4,
            PendingCombatSelectKind::ExhumeFromExhaust => 5,
            PendingCombatSelectKind::DualWieldCopy => 6,
            PendingCombatSelectKind::DiscoveryPick => 0,
        }
    }

    #[inline]
    pub fn is_positive(self) -> bool {
        matches!(
            self,
            PendingCombatSelectKind::UpgradeInHand
                | PendingCombatSelectKind::PutDiscardOnDrawTop
                | PendingCombatSelectKind::ExhumeFromExhaust
                | PendingCombatSelectKind::DualWieldCopy
                | PendingCombatSelectKind::ReturnDiscardToHandZeroCost
                | PendingCombatSelectKind::DiscoveryPick
        )
    }

    #[inline]
    pub fn is_from_hand(self) -> bool {
        matches!(
            self,
            PendingCombatSelectKind::ExhaustFromHand
                | PendingCombatSelectKind::UpgradeInHand
                | PendingCombatSelectKind::PutHandOnDrawTop
                | PendingCombatSelectKind::DualWieldCopy
                | PendingCombatSelectKind::PutHandOnDrawBottomFreeOnce
                | PendingCombatSelectKind::GamblingChipDiscard
        )
    }
}

#[derive(Debug, Clone)]
pub struct PendingCombatSelect {
    pub kind: PendingCombatSelectKind,
    pub candidates: Vec<usize>,
    pub draw_after: usize,
    pub copy_count: usize,
    pub defer_time_warp: bool,
    pub remaining_picks: usize,
    pub can_stop_early: bool,
    pub discarded_so_far: usize,
    pub offered_cards: Vec<Card>,
}

#[derive(Debug, Clone)]
pub struct Game {
    pub player: Player,
    pub monsters: MonsterVec,
    pub turn: i32,
    pub victory: bool,
    pub defeat: bool,
    pub rng: Xoshiro256PlusPlus,
    pub initial_player_hp: i32,
    pub rampage_bonus: i32,
    /// Havoc plays the draw-pile top card; deferred until the
    /// execute_card borrow scope ends (resolved in apply_action).
    pub pending_havoc: bool,
    pub time_warp_count: i32,
    pub is_hard_or_boss: bool,
    pub floors_to_boss: f32,
    pub smoked: bool,
    pub pending_select: Option<PendingCombatSelect>,
    pub enable_interactive_combat_select: bool,
    pub ascension_level: u8,
    pub parasite_added: bool,
    pub pending_gambling_chip: bool,
    pub pending_mayhem: usize,
}

impl Game {
    pub fn new(
        deck: Vec<Card>,
        monster_names: Vec<String>,
        hp_scale: f32,
        seed: u64,
        relics: Vec<String>,
    ) -> Self {
        Self::new_with_run_state_and_ascension(
            deck,
            monster_names,
            hp_scale,
            seed,
            relics,
            80,
            80,
            [None; 5],
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            15,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_run_state(
        deck: Vec<Card>,
        monster_names: Vec<String>,
        hp_scale: f32,
        seed: u64,
        relics: Vec<String>,
        current_hp: i32,
        max_hp: i32,
        potions: [Option<PotionId>; 5],
        pen_nib_count: i32,
        happy_flower_counter: i32,
        incense_burner_counter: i32,
        sundial_counter: i32,
        girya_counter: i32,
        nunchaku_count: i32,
        ink_bottle_count: i32,
        ritual_dagger_damage: i32,
    ) -> Self {
        Self::new_with_run_state_and_ascension(
            deck,
            monster_names,
            hp_scale,
            seed,
            relics,
            current_hp,
            max_hp,
            potions,
            pen_nib_count,
            happy_flower_counter,
            incense_burner_counter,
            sundial_counter,
            girya_counter,
            nunchaku_count,
            ink_bottle_count,
            ritual_dagger_damage,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_run_state_and_ascension(
        deck: Vec<Card>,
        monster_names: Vec<String>,
        hp_scale: f32,
        seed: u64,
        relics: Vec<String>,
        current_hp: i32,
        max_hp: i32,
        potions: [Option<PotionId>; 5],
        pen_nib_count: i32,
        happy_flower_counter: i32,
        incense_burner_counter: i32,
        sundial_counter: i32,
        girya_counter: i32,
        nunchaku_count: i32,
        ink_bottle_count: i32,
        ritual_dagger_damage: i32,
        ascension_level: u8,
    ) -> Self {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut player = Player::new(max_hp, deck);
        player.current_hp = current_hp.clamp(0, max_hp.max(1));
        player.potions = potions;
        let (clean_relics, parsed_counters) = crate::sync::parse_relic_list(&relics);
        player.relics = clean_relics.into();
        player.potion_slots = if ascension_level >= 11 { 2 } else { 3 };
        player.pen_nib_count = pen_nib_count;
        player.happy_flower_counter = happy_flower_counter;
        player.incense_burner_counter = incense_burner_counter;
        player.sundial_counter = sundial_counter;
        player.girya_counter = girya_counter;
        player.nunchaku_count = nunchaku_count;
        player.ink_bottle_count = ink_bottle_count;
        player.ritual_dagger_damage = ritual_dagger_damage;
        crate::sync::hydrate_relic_counters(&mut player, &parsed_counters);

        let mut monsters: MonsterVec = monster_names
            .iter()
            .map(|name| {
                let mut m = if name == "JawWormHard" {
                    let mut jw = Monster::new_jaw_worm_hard_mode(ascension_level, &mut rng);
                    if (hp_scale - 1.0).abs() > 1e-4 {
                        jw.max_hp = ((jw.max_hp as f32) * hp_scale).round().max(1.0) as i32;
                        jw.current_hp = jw.max_hp;
                    }
                    jw
                } else {
                    Monster::new_with_ascension(name, hp_scale, ascension_level, &mut rng)
                };
                if (player.has_relic("PreservedInsect") || player.has_relic("Preserved Insect")) && m.is_elite {
                    m.current_hp = (m.current_hp as f32 * 0.75) as i32;
                    m.max_hp = (m.max_hp as f32 * 0.75) as i32;
                }
                m
            })
            .collect();

        let has_gremlin_leader = monsters.iter().any(|m| m.name == "GremlinLeader");
        let total_alive = monsters.iter().filter(|m| m.alive).count();
        let alive_gremlins = monsters.iter().filter(|m| m.alive && m.name.starts_with("Gremlin") && m.name != "GremlinLeader").count();
        let alive_torchheads = monsters.iter().filter(|m| m.alive && m.name == "TorchHead").count();
        let alive_daggers = monsters.iter().filter(|m| m.alive && m.name == "Dagger").count();
        for (m_idx, m) in monsters.iter_mut().enumerate() {
            m.slot_idx = m_idx;
            m.player_constricted = player.constricted > 0;
            m.can_spawn_dagger = alive_daggers <= 3;
            if matches!(m.name.as_str(), "Dagger" | "BronzeOrb" | "TorchHead")
                || (has_gremlin_leader && m.name.starts_with("Gremlin") && m.name != "GremlinLeader")
            {
                m.is_minion = true;
            }
            if m.name == "GremlinLeader" {
                m.num_alive_minions = alive_gremlins;
            } else if m.name == "TheCollector" {
                m.num_alive_minions = alive_torchheads;
            } else {
                m.num_alive_minions = total_alive;
            }
        }

        if player.has_relic("BagOfMarbles") || player.has_relic("Bag of Marbles") {
            let has_belt = player.has_relic("ChampionBelt") || player.has_relic("Champion Belt");
            for idx in 0..monsters.len() {
                apply_debuff_with_sadistic(&mut player, &mut monsters, idx, true, 1);
                if has_belt {
                    apply_debuff_with_sadistic(&mut player, &mut monsters, idx, false, 1);
                }
            }
        }
        if player.has_relic("PhilosophersStone") || player.has_relic("Philosopher's Stone") {
            for m in monsters.iter_mut() {
                m.strength += 1;
            }
        }

        // Battle-start relic pass runs AFTER both real run counters/HP and
        // monsters exist so Girya, Red Skull, Happy Flower, Incense Burner,
        // SlaversCollar, and SlingOfCourage evaluate with faithful combat-entry state.
        let in_elite = monsters.iter().any(|m| m.is_elite);
        let in_boss = monsters.iter().any(|m| m.is_boss);
        player.apply_relics_at_battle_start_ext(in_elite, in_boss);
        if player.has_relic("BloodVial") || player.has_relic("Blood Vial") {
            player.heal(2);
        }

        let mut draw_count = 5;
        if player.has_relic("BagOfPreparation") || player.has_relic("Bag of Preparation") {
            draw_count += 2;
        }
        if player.has_relic("SneckoEye") || player.has_relic("Snecko Eye") {
            draw_count += 2;
        }
        player.draw_pile.shuffle(&mut rng);
        player.draw_cards(draw_count, &mut rng);

        let initial_player_hp = player.current_hp;
        let is_shield_spear = monsters.iter().any(|m| m.name == "SpireShield" || m.name == "SpireSpear");
        if is_shield_spear {
            // Native Slay the Spire: Ironclad starts facing right (flipHorizontal == false),
            // which faces Spire Spear (index 1) with Spire Shield (index 0) behind.
            player.player_facing = 1;
        }
        let mut game = Self {
            player,
            monsters,
            turn: 1,
            victory: false,
            defeat: false,
            rng,
            initial_player_hp,
            rampage_bonus: 0,
            pending_havoc: false,
            time_warp_count: 0,
            is_hard_or_boss: false,
            floors_to_boss: 0.0,
            smoked: false,
            pending_select: None,
            enable_interactive_combat_select: false,
            ascension_level,
            parasite_added: false,
            pending_gambling_chip: false,
            pending_mayhem: 0,
        };
        game.refresh_surrounded_powers();
        game.player.pen_nib_power = (game.player.has_relic("PenNib") || game.player.has_relic("Pen Nib"))
            && game.player.pen_nib_count == 9;
        game
    }

    pub fn trigger_exhaust_card(&mut self, card: Card) {
        apply_card_exhaust(&mut self.player, &mut self.monsters, &mut self.rng, card);
    }

    fn dispose_secondary_played_card(&mut self, mut card: Card, force_exhaust: bool) {
        card.cost_override = None;
        card.free_once = false;
        let has_bluecandle = self.player.has_relic("BlueCandle") || self.player.has_relic("Blue Candle");
        let has_medkit = self.player.has_relic("MedicalKit") || self.player.has_relic("Medical Kit");
        let exhausts = (force_exhaust && card.id.card_type() != CardType::Power)
            || card.id.exhausts(card.upgraded)
            || (self.player.corruption && card.id.card_type() == CardType::Skill)
            || (card.id.card_type() == CardType::Curse && has_bluecandle)
            || (card.id.card_type() == CardType::Status && has_medkit);
        if exhausts {
            if (self.player.has_relic("StrangeSpoon") || self.player.has_relic("Strange Spoon"))
                && (self.rng.next_u32() % 2 == 0)
            {
                self.player.discard_pile.push(card);
            } else {
                self.trigger_exhaust_card(card);
            }
        } else if card.id.card_type() != CardType::Power {
            self.player.discard_pile.push(card);
        }
    }

    fn queue_put_hand_on_draw_top(&mut self) {
        let p = &mut self.player;
        if self.enable_interactive_combat_select && p.hand.len() > 1 {
            let candidates: Vec<usize> = (0..p.hand.len()).collect();
            self.pending_select = Some(PendingCombatSelect {
                kind: PendingCombatSelectKind::PutHandOnDrawTop,
                candidates,
                draw_after: 0,
                copy_count: 0,
                defer_time_warp: false,
                remaining_picks: 1,
                can_stop_early: false,
                discarded_so_far: 0,
                offered_cards: Vec::new(),
            });
        } else if !p.hand.is_empty() {
            let put_idx = p
                .hand
                .iter()
                .enumerate()
                .max_by_key(|(idx, c)| {
                    let tier = match c.id.card_type() {
                        CardType::Curse => 3,
                        CardType::Status => 2,
                        _ => 0,
                    };
                    (tier, p.card_effective_cost(c), usize::MAX - idx)
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            let c = p.hand.remove(put_idx);
            p.draw_pile.push(c);
        }
    }

    pub(crate) fn flush_player_triggers(&mut self) {
        loop {
            let mut progressed = false;
            if self.player.fire_breathing_hits > 0 {
                let fb = self.player.fire_breathing_hits;
                self.player.fire_breathing_hits = 0;
                for m in self.monsters.iter_mut() {
                    if m.alive {
                        m.take_damage(fb);
                    }
                }
                progressed = true;
            }
            if self.player.pending_draw > 0 {
                let n = self.player.pending_draw;
                self.player.pending_draw = 0;
                self.player.draw_cards(n, &mut self.rng);
                progressed = true;
            }
            if self.player.juggernaut_triggers > 0 {
                let triggers = self.player.juggernaut_triggers;
                self.player.juggernaut_triggers = 0;
                let dmg = self.player.juggernaut;
                if dmg > 0 {
                    for _ in 0..triggers {
                        let living: SmallVec<[usize; 5]> = self
                            .monsters
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| m.alive)
                            .map(|(i, _)| i)
                            .collect();
                        if living.is_empty() {
                            break;
                        }
                        let pick = living[(self.rng.next_u32() as usize) % living.len()];
                        self.monsters[pick].take_damage(dmg);
                    }
                }
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
    }

    /// Turn-1 Gambling Chip discard-and-redraw hook (interactive or heuristic fallback).
    pub fn open_gambling_chip(&mut self) {
        if self.player.hand.is_empty() || self.is_terminal() {
            return;
        }
        if self.enable_interactive_combat_select {
            let candidates: Vec<usize> = (0..self.player.hand.len()).collect();
            let n = candidates.len();
            self.pending_select = Some(PendingCombatSelect {
                kind: PendingCombatSelectKind::GamblingChipDiscard,
                candidates,
                draw_after: 0,
                copy_count: 0,
                defer_time_warp: false,
                remaining_picks: n,
                can_stop_early: true,
                discarded_so_far: 0,
                offered_cards: Vec::new(),
            });
        } else {
            let mut keep = Vec::with_capacity(self.player.hand.len());
            let mut discarded = 0usize;
            for mut c in self.player.hand.drain(..) {
                if matches!(c.id.card_type(), CardType::Curse | CardType::Status)
                    || (matches!(c.id, CardId::Strike_R | CardId::Defend_R) && discarded < 3)
                {
                    c.cost_override = None;
                    c.free_once = false;
                    self.player.discard_pile.push(c);
                    discarded += 1;
                } else {
                    keep.push(c);
                }
            }
            self.player.hand = keep.into();
            if discarded > 0 {
                self.player.draw_cards(discarded, &mut self.rng);
            }
        }
    }

    /// Runs Turn-1 relic triggers (`Toolbox`, `GamblingChip`) after interactive flag is configured.
    pub fn trigger_turn1_relics(&mut self) {
        if self.is_terminal() {
            return;
        }
        if self.player.has_relic("Toolbox") && self.player.hand.len() < 10 {
            let mut offered: Vec<Card> = Vec::with_capacity(3);
            let mut guard = 0usize;
            while offered.len() < 3 && guard < 32 {
                guard += 1;
                let cid = COLORLESS_GEN_POOL[(self.rng.next_u32() as usize) % COLORLESS_GEN_POOL.len()];
                if !offered.iter().any(|c| c.id == cid) {
                    offered.push(Card::new(cid, false));
                }
            }
            if !offered.is_empty() {
                if self.enable_interactive_combat_select {
                    self.pending_select = Some(PendingCombatSelect {
                        kind: PendingCombatSelectKind::DiscoveryPick,
                        candidates: (0..offered.len()).collect(),
                        draw_after: 0,
                        copy_count: 0,
                        defer_time_warp: false,
                        remaining_picks: 1,
                        can_stop_early: false,
                        discarded_so_far: 0,
                        offered_cards: offered,
                    });
                } else {
                    let best = offered.iter().copied().max_by_key(|c| c.id.cost(false)).unwrap_or(offered[0]);
                    self.player.hand.push(best);
                    self.player.cards_generated_step += 1;
                }
            }
        }
        if self.player.has_relic("GamblingChip") || self.player.has_relic("Gambling Chip") {
            if self.pending_select.is_some() {
                self.pending_gambling_chip = true;
            } else {
                self.open_gambling_chip();
            }
        }
    }

    /// Executes deferred `Mayhem` auto-plays (stops if terminal, empty piles, or interactive select opens).
    pub fn flush_mayhem_triggers(&mut self) {
        while self.pending_mayhem > 0 && !self.is_terminal() && self.pending_select.is_none() {
            self.pending_mayhem -= 1;
            if self.player.draw_pile.is_empty() {
                if self.player.discard_pile.is_empty() {
                    self.pending_mayhem = 0;
                    break;
                }
                std::mem::swap(&mut self.player.draw_pile, &mut self.player.discard_pile);
                self.player.shuffle_draw_pile(&mut self.rng);
            }
            if let Some(top) = self.player.draw_pile.pop() {
                self.player.cards_drawn_step += 1;
                let actual_target = self.monsters.iter().position(|m| m.alive).unwrap_or(0);
                let base_cost = self.player.card_effective_cost(&top);
                let x_c = if base_cost < 0 {
                    let e = self.player.energy;
                    self.player.energy = 0;
                    if self.player.has_relic("ChemicalX") || self.player.has_relic("Chemical X") {
                        e + 2
                    } else {
                        e
                    }
                } else {
                    0
                };
                self.execute_card(top, actual_target, x_c);
                self.dispose_secondary_played_card(top, false);
                self.flush_player_triggers();
                self.check_game_over();
            }
        }
    }

    #[inline]
    pub fn hides_enemy_intents(&self) -> bool {
        self.player.has_relic("RunicDome") || self.player.has_relic("Runic Dome")
    }

    pub fn valid_actions(&self) -> Vec<usize> {
        let mut out: SmallVec<[usize; 32]> = SmallVec::new();
        self.valid_actions_into(&mut out);
        out.into_vec()
    }

    pub fn valid_actions_into(&self, valid: &mut SmallVec<[usize; 32]>) {
        valid.clear();
        if self.is_terminal() {
            return;
        }
        if let Some(ref ps) = self.pending_select {
            if ps.kind == PendingCombatSelectKind::DiscoveryPick {
                let n = ps.offered_cards.len().min(6);
                for i in 0..n {
                    valid.push(i);
                }
            } else {
                let max_n = if ps.can_stop_early { 75 } else { 76 };
                let n = ps.candidates.len().min(max_n);
                for i in 0..n {
                    valid.push(i);
                }
                if ps.can_stop_early && n < 76 {
                    valid.push(n); // Done / confirm early-stop option
                }
            }
            return;
        }

        let living_count = self.monsters.iter().filter(|m| m.alive).count();
        if living_count == 0 {
            // Non-terminal with 0 living monsters means a half_dead entity (e.g. AwakenedOne
            // awaiting Phase 2 rebirth in run_monster_turn); End Turn is required to advance.
            valid.push(ACTION_END_TURN);
            return;
        }

        let has_normality = self.player.hand.iter().any(|c| c.id == CardId::Normality);
        let cannot_play_cards = ((self.player.has_relic("VelvetChoker") || self.player.has_relic("Velvet Choker"))
            && self.player.cards_played_this_turn >= 6)
            || (has_normality && self.player.cards_played_this_turn >= 3);

        if !cannot_play_cards {
            let has_medkit = self.player.has_relic("MedicalKit") || self.player.has_relic("Medical Kit");
            let has_bluecandle = self.player.has_relic("BlueCandle") || self.player.has_relic("Blue Candle");

            for (hand_idx, card) in self.player.hand.iter().enumerate().take(10) {
                // Entangled debuff physically bars playing ANY Attack card (AbstractCard.canUse)
                if self.player.entangled && card.id.card_type() == CardType::Attack {
                    continue;
                }
                // Slimed is a playable status card (costs 1, exhausts itself).
                if card.id.card_type() == CardType::Curse && !has_bluecandle {
                    continue;
                }
                if card.id.card_type() == CardType::Status && card.id != CardId::Slimed && !has_medkit {
                    continue;
                }

                // fidelity13: an injected cost override (real costForTurn) wins;
                // otherwise the sim rules (Corruption zero-cost skills, table).
                let cost = if card.id.card_type() == CardType::Curse && has_bluecandle {
                    0
                } else if card.id.card_type() == CardType::Status && has_medkit && card.id != CardId::Slimed {
                    0
                } else if self.player.corruption && card.id.card_type() == CardType::Skill {
                    0
                } else {
                    self.player.card_effective_cost(&card)
                };

                if cost < 0 {
                    // X cost: playable if energy >= 0
                } else if cost > self.player.energy {
                    continue;
                }

                if matches!(card.id, CardId::Reflex | CardId::Tactician | CardId::DeusExMachina | CardId::Unknown) {
                    continue;
                }

                if card.id == CardId::Clash {
                    let has_non_attacks = self
                        .player
                        .hand
                        .iter()
                        .any(|c| c.id.card_type() != CardType::Attack);
                    if has_non_attacks {
                        continue;
                    }
                }

                if card.id == CardId::SignatureMove {
                    let attack_count = self
                        .player
                        .hand
                        .iter()
                        .filter(|c| c.id.card_type() == CardType::Attack)
                        .count();
                    if attack_count != 1 {
                        continue;
                    }
                }

                if card.id == CardId::SecretWeapon
                    && !self.player.draw_pile.iter().any(|c| c.id.card_type() == CardType::Attack)
                {
                    continue;
                }

                if card.id == CardId::SecretTechnique
                    && !self.player.draw_pile.iter().any(|c| c.id.card_type() == CardType::Skill)
                {
                    continue;
                }

                if card.id == CardId::GrandFinale && !self.player.draw_pile.is_empty() {
                    continue;
                }

                if card.id.is_target_required(card.upgraded) {
                    for tgt in 0..living_count.min(4) {
                        valid.push(hand_idx * 4 + tgt);
                    }
                } else {
                    valid.push(40 + hand_idx);
                }
            }
        }

        // Potions (50..74: 5 slots x 5 targets)
        let is_boss = self.monsters.iter().any(|m| m.is_boss);
        let is_surrounded = living_count > 1 && self.monsters.iter().any(|m| m.name == "SpireShield" || m.name == "SpireSpear");
        let max_slots = self.player.max_potion_slots().min(POTION_SLOTS);
        for slot in 0..max_slots {
            if let Some(potion) = self.player.potions[slot] {
                if !potion.can_use_in_combat(is_boss, is_surrounded, self.player.current_hp, self.player.max_hp) {
                    continue;
                }
                if potion.requires_target() {
                    for tgt in 0..living_count.min(4) {
                        valid.push(POTION_ACTION_BASE + slot * 5 + tgt);
                    }
                } else {
                    valid.push(POTION_ACTION_BASE + slot * 5 + 0); // Dual compatibility with 0-target
                    valid.push(POTION_ACTION_BASE + slot * 5 + 4); // Self/All target 4
                }
            }
        }

        // End Turn (75)
        valid.push(ACTION_END_TURN);
    }

    /// Advances the game by one action with Break-on-Draw (BoD) horizon truncation.
    /// Trajectory halts cleanly at the perfect-information boundary:
    /// - Turn ended (action 75)
    /// - Card drawn or generated (breaking closed-world hand determinism)
    /// - Battle terminated (victory or defeat)
    pub fn step_with_bod(&mut self, action: usize) -> StepTransition {
        if action == ACTION_END_TURN {
            self.apply_action(ACTION_END_TURN);
            return StepTransition {
                is_boundary: true,
                break_reason: Some(if self.is_terminal() {
                    BreakReason::BattleEnded
                } else {
                    BreakReason::TurnEnded
                }),
            };
        }

        let is_draw_or_gen = if action < 50 {
            let hand_idx = if action < 40 { action / 4 } else { action - 40 };
            if hand_idx < self.player.hand.len() {
                let card = self.player.hand[hand_idx];
                card.id.has_draw_effect() || card.id.generates_card()
            } else {
                false
            }
        } else if action < ACTION_END_TURN {
            let slot = (action - 50) / 5;
            let max_slots = self.player.max_potion_slots().min(POTION_SLOTS);
            if slot < max_slots {
                if let Some(pot) = self.player.potions[slot] {
                    matches!(
                        pot,
                        PotionId::GamblersBrew
                            | PotionId::AttackPotion
                            | PotionId::SkillPotion
                            | PotionId::PowerPotion
                            | PotionId::ColorlessPotion
                            | PotionId::DistilledChaos
                            | PotionId::EntropicBrew
                            | PotionId::SwiftPotion
                            | PotionId::SneckoOil
                    )
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        let hand_len_before = self.player.hand.len();
        let draw_len_before = self.player.draw_pile.len();
        let discard_len_before = self.player.discard_pile.len();
        self.player.cards_drawn_step = 0;
        self.player.cards_generated_step = 0;

        self.apply_action(action);

        if self.is_terminal() {
            return StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::BattleEnded),
            };
        }

        let drew_cards = self.player.cards_drawn_step > 0
            || self.player.draw_pile.len() < draw_len_before
            || self.player.discard_pile.len() < discard_len_before;
        let generated_cards = self.player.cards_generated_step > 0
            || (action >= 50 && action < ACTION_END_TURN && self.player.hand.len() > hand_len_before)
            || (action < 50 && self.player.hand.len() >= hand_len_before);

        if generated_cards {
            StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::CardGenerated),
            }
        } else if is_draw_or_gen || drew_cards {
            StepTransition {
                is_boundary: true,
                break_reason: Some(BreakReason::CardDraw),
            }
        } else {
            StepTransition {
                is_boundary: false,
                break_reason: None,
            }
        }
    }

    /// Previews a single action using Break-on-Draw (BoD) horizon truncation on a clone of self.
    /// Returns: (successor_game, immediate_reward, is_terminal, is_win)
    pub fn preview_action(&self, action: usize, shaping_coef: f32) -> (Game, f32, bool, bool) {
        let hide_intents = self.hides_enemy_intents();
        let (threat_before, unblocked_before) = if hide_intents {
            (0, 0)
        } else {
            let t = crate::mcts::compute_incoming_threat(self);
            (t, (t - self.player.block).max(0))
        };
        let total_monster_hp_before: i32 = self.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let player_hp_before: i32 = self.player.current_hp;

        let mut sim = self.clone();
        if hide_intents {
            let det_seed = (self.turn as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (self.player.current_hp.max(1) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (self.player.draw_pile.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ (action as u64).wrapping_add(1);
            crate::mcts::reseed_hidden_rng(&mut sim, det_seed);
        }
        sim.step_with_bod(action);

        let threat_prevented = if !hide_intents && action != ACTION_END_TURN {
            let threat_after = crate::mcts::compute_incoming_threat(&sim);
            let unblocked_after = (threat_after - sim.player.block).max(0);
            let _ = threat_before;
            (unblocked_before - unblocked_after).max(0)
        } else {
            0
        };

        let total_monster_hp_after: i32 = sim.monsters.iter().filter(|m| m.alive).map(|m| m.current_hp).sum();
        let dmg_dealt = (total_monster_hp_before - total_monster_hp_after).max(0);
        let dmg_taken = (player_hp_before - sim.player.current_hp).max(0);
        let hp_healed = (sim.player.current_hp - player_hp_before).max(0);

        let reward = (dmg_dealt as f32 + threat_prevented as f32 - 2.0 * dmg_taken as f32 + hp_healed as f32) * shaping_coef;
        let is_over = sim.is_terminal();
        let is_win = sim.victory;

        (sim, reward, is_over, is_win)
    }

    pub fn apply_action(&mut self, action: usize) {
        if self.is_terminal() {
            return;
        }

        if let Some(mut ps) = self.pending_select.take() {
            if ps.kind == PendingCombatSelectKind::DiscoveryPick {
                if !ps.offered_cards.is_empty() && self.player.hand.len() < 10 {
                    let pick = action.min(ps.offered_cards.len() - 1);
                    let mut c = ps.offered_cards[pick];
                    if ps.copy_count != 0 {
                        c.cost_override = Some(0);
                    }
                    self.player.hand.push(c);
                    self.player.cards_generated_step += 1;
                }
            } else {
                let done_early = ps.can_stop_early && action >= ps.candidates.len();
                if done_early {
                    if ps.kind == PendingCombatSelectKind::GamblingChipDiscard && ps.discarded_so_far > 0 {
                        self.player.draw_cards(ps.discarded_so_far, &mut self.rng);
                    }
                    if ps.draw_after > 0 {
                        self.player.draw_cards(ps.draw_after, &mut self.rng);
                    }
                } else if !ps.candidates.is_empty() {
                    let slot_pick = action.min(ps.candidates.len() - 1);
                    let target_pos = ps.candidates[slot_pick];
                    match ps.kind {
                        PendingCombatSelectKind::ExhaustFromHand => {
                            if target_pos < self.player.hand.len() {
                                let c = self.player.hand.remove(target_pos);
                                apply_card_exhaust(&mut self.player, &mut self.monsters, &mut self.rng, c);
                            }
                        }
                        PendingCombatSelectKind::UpgradeInHand => {
                            if target_pos < self.player.hand.len() && self.player.hand[target_pos].can_upgrade() {
                                self.player.hand[target_pos].upgrade();
                            }
                        }
                        PendingCombatSelectKind::PutHandOnDrawTop => {
                            if target_pos < self.player.hand.len() {
                                let c = self.player.hand.remove(target_pos);
                                self.player.draw_pile.push(c);
                            }
                        }
                        PendingCombatSelectKind::PutDiscardOnDrawTop => {
                            if target_pos < self.player.discard_pile.len() {
                                let c = self.player.discard_pile.remove(target_pos);
                                self.player.draw_pile.push(c);
                            }
                        }
                        PendingCombatSelectKind::ExhumeFromExhaust => {
                            if self.player.hand.len() < 10 && target_pos < self.player.exhaust_pile.len() {
                                let c = self.player.exhaust_pile.remove(target_pos);
                                self.player.hand.push(c);
                                self.player.cards_generated_step += 1;
                            }
                        }
                        PendingCombatSelectKind::DualWieldCopy => {
                            if target_pos < self.player.hand.len() {
                                let src = self.player.hand[target_pos];
                                for _ in 0..ps.copy_count {
                                    if self.player.hand.len() >= 10 {
                                        break;
                                    }
                                    self.player.hand.push(src);
                                    self.player.cards_generated_step += 1;
                                }
                            }
                        }
                        PendingCombatSelectKind::ReturnDiscardToHandZeroCost => {
                            if self.player.hand.len() < 10 && target_pos < self.player.discard_pile.len() {
                                let mut c = self.player.discard_pile.remove(target_pos);
                                c.cost_override = Some(0);
                                self.player.hand.push(c);
                                self.player.cards_generated_step += 1;
                            }
                        }
                        PendingCombatSelectKind::PutHandOnDrawBottomFreeOnce => {
                            if target_pos < self.player.hand.len() {
                                let mut c = self.player.hand.remove(target_pos);
                                let base_pos = c.combat_cost_override.map_or_else(|| c.id.cost(c.upgraded), |v| v as i32) > 0;
                                c.cost_override = None;
                                if base_pos {
                                    c.free_once = true;
                                }
                                self.player.draw_pile.insert(0, c);
                            }
                        }
                        PendingCombatSelectKind::GamblingChipDiscard => {
                            if target_pos < self.player.hand.len() {
                                let mut c = self.player.hand.remove(target_pos);
                                c.cost_override = None;
                                self.player.discard_pile.push(c);
                                ps.discarded_so_far += 1;
                            }
                        }
                        PendingCombatSelectKind::DiscoveryPick => {}
                    }

                    let rem = ps.remaining_picks.saturating_sub(1);
                    if rem > 0 {
                        let new_cands: Vec<usize> = match ps.kind {
                            PendingCombatSelectKind::ReturnDiscardToHandZeroCost => {
                                if self.player.hand.len() < 10 {
                                    (0..self.player.discard_pile.len()).collect()
                                } else {
                                    Vec::new()
                                }
                            }
                            PendingCombatSelectKind::ExhaustFromHand
                            | PendingCombatSelectKind::PutHandOnDrawBottomFreeOnce
                            | PendingCombatSelectKind::GamblingChipDiscard => {
                                (0..self.player.hand.len()).collect()
                            }
                            _ => Vec::new(),
                        };
                        if !new_cands.is_empty() {
                            ps.candidates = new_cands;
                            ps.remaining_picks = rem;
                            self.pending_select = Some(ps);
                            return;
                        }
                    }

                    if ps.kind == PendingCombatSelectKind::GamblingChipDiscard && ps.discarded_so_far > 0 {
                        self.player.draw_cards(ps.discarded_so_far, &mut self.rng);
                    }
                    if ps.draw_after > 0 {
                        self.player.draw_cards(ps.draw_after, &mut self.rng);
                    }
                } else if ps.draw_after > 0 {
                    self.player.draw_cards(ps.draw_after, &mut self.rng);
                }
            }

            if self.player.hand.is_empty()
                && !self.player.no_draw_this_turn
                && (self.player.has_relic("UnceasingTop") || self.player.has_relic("Unceasing Top"))
            {
                self.player.draw_cards(1, &mut self.rng);
            }
            self.flush_player_triggers();
            self.check_game_over();
            if ps.defer_time_warp && !self.is_terminal() {
                self.pending_gambling_chip = false;
                self.pending_mayhem = 0;
                self.time_warp_count = 0;
                for m in self.monsters.iter_mut() {
                    if m.alive && m.time_warp {
                        m.strength += 2;
                    }
                }
                self.player.energy = 0;
                self.end_player_turn();
                self.check_game_over();
            } else if !self.is_terminal() && self.pending_gambling_chip {
                self.pending_gambling_chip = false;
                self.open_gambling_chip();
            } else if !self.is_terminal() && self.pending_mayhem > 0 {
                self.flush_mayhem_triggers();
            }
            return;
        }

        if action == ACTION_END_TURN {
            self.end_player_turn();
            self.check_game_over();
            return;
        }

        // Potion Usage: Actions 50..74 (5 slots x 5 targets)
        if action >= 50 && action < ACTION_END_TURN {
            let slot = (action - 50) / 5;
            let target_idx = (action - 50) % 5;
            let max_slots = self.player.max_potion_slots().min(POTION_SLOTS);
            if slot < max_slots {
                let is_boss = self.monsters.iter().any(|m| m.is_boss);
                let is_surrounded = self.monsters.iter().filter(|m| m.alive).count() > 1
                    && self.monsters.iter().any(|m| m.name == "SpireShield" || m.name == "SpireSpear");
                let legal = self.player.potions[slot].map_or(false, |p| {
                    p.can_use_in_combat(is_boss, is_surrounded, self.player.current_hp, self.player.max_hp)
                });
                if legal {
                  if let Some(potion) = self.player.potions[slot].take() {
                    let monsters_alive_before = self.monsters.iter().filter(|m| m.alive).count();
                    let target_idx = self
                        .monsters
                        .iter()
                        .enumerate()
                        .filter(|(_, m)| m.alive)
                        .map(|(i, _)| i)
                        .nth(target_idx)
                        .unwrap_or_else(|| self.monsters.iter().position(|m| m.alive).unwrap_or(0));
                    let mult = self.player.potion_potency_mult();
                    match potion {
                    // === Ironclad Exclusive ===
                    PotionId::BloodPotion => {
                        let heal_amt = (self.player.max_hp as f32 * 0.2 * (mult as f32)) as i32;
                        self.player.heal(heal_amt);
                    }
                    PotionId::ElixirPotion => {
                        let mut to_exhaust = Vec::new();
                        self.player.hand.retain(|c| {
                            let exhausts = c.id.card_type() == CardType::Curse
                                || c.id.card_type() == CardType::Status
                                || matches!(c.id, CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P);
                            if exhausts {
                                to_exhaust.push(*c);
                                false
                            } else {
                                true
                            }
                        });
                        for c in to_exhaust {
                            self.trigger_exhaust_card(c);
                        }
                    }
                    PotionId::HeartOfIron => {
                        self.player.metallicize += 6 * mult;
                    }

                    // === Universal Common ===
                    PotionId::FirePotion => {
                        if target_idx < self.monsters.len() {
                            self.monsters[target_idx].take_damage(20 * mult);
                        }
                    }
                    PotionId::BlockPotion => {
                        self.player.add_direct_block(12 * mult);
                    }
                    PotionId::StrengthPotion => {
                        self.player.strength += 2 * mult;
                    }
                    PotionId::SpeedPotion => {
                        self.player.dexterity += 5 * mult;
                        self.player.dex_loss += 5 * mult;
                    }
                    PotionId::EnergyPotion => {
                        self.player.energy += 2 * mult;
                    }
                    PotionId::ExplosivePotion => {
                        for m in self.monsters.iter_mut() {
                            if m.alive {
                                m.take_damage(10 * mult);
                            }
                        }
                    }
                    PotionId::WeakPotion => {
                        apply_debuff_with_sadistic(&mut self.player, &mut self.monsters, target_idx, false, 3 * mult);
                    }
                    PotionId::FearPotion => {
                        apply_debuff_with_sadistic(&mut self.player, &mut self.monsters, target_idx, true, 3 * mult);
                    }
                    PotionId::AttackPotion => {
                        let atk_pool = [
                            CardId::Anger, CardId::BodySlam, CardId::Clash, CardId::Cleave,
                            CardId::Clothesline, CardId::Headbutt, CardId::HeavyBlade, CardId::IronWave,
                            CardId::PerfectedStrike, CardId::PommelStrike, CardId::SwordBoomerang, CardId::Thunderclap,
                            CardId::TwinStrike, CardId::WildStrike, CardId::BloodForBlood, CardId::Carnage,
                            CardId::Dropkick, CardId::Hemokinesis, CardId::Pummel, CardId::Rampage,
                            CardId::RecklessCharge, CardId::SearingBlow, CardId::SeverSoul, CardId::Uppercut,
                            CardId::Whirlwind, CardId::Bludgeon, CardId::FiendFire, CardId::Immolate,
                        ];
                        let c = atk_pool[(self.rng.next_u32() as usize) % atk_pool.len()];
                        for _ in 0..mult {
                            if self.player.hand.len() < 10 {
                                let mut card = Card::new(c, false);
                                card.cost_override = Some(0);
                                self.player.hand.push(card);
                                self.player.cards_generated_step += 1;
                            }
                        }
                    }
                    PotionId::SkillPotion => {
                        let skl_pool = [
                            CardId::Armaments, CardId::Flex, CardId::Havoc, CardId::ShrugItOff,
                            CardId::TrueGrit, CardId::Warcry, CardId::BattleTrance, CardId::Bloodletting,
                            CardId::BurningPact, CardId::Disarm, CardId::DualWield, CardId::Entrench,
                            CardId::FlameBarrier, CardId::GhostlyArmor, CardId::InfernalBlade, CardId::Intimidate,
                            CardId::PowerThrough, CardId::Rage, CardId::SecondWind, CardId::SeeingRed,
                            CardId::Sentinel, CardId::Shockwave, CardId::SpotWeakness, CardId::Impervious,
                            CardId::LimitBreak, CardId::Offering,
                        ];
                        let c = skl_pool[(self.rng.next_u32() as usize) % skl_pool.len()];
                        for _ in 0..mult {
                            if self.player.hand.len() < 10 {
                                let mut card = Card::new(c, false);
                                card.cost_override = Some(0);
                                self.player.hand.push(card);
                                self.player.cards_generated_step += 1;
                            }
                        }
                    }
                    PotionId::PowerPotion => {
                        let pow_pool = [
                            CardId::Inflame, CardId::Metallicize, CardId::Combust, CardId::DarkEmbrace,
                            CardId::Evolve, CardId::FeelNoPain, CardId::FireBreathing, CardId::Rupture,
                            CardId::Barricade, CardId::Berserk, CardId::Brutality, CardId::Corruption,
                            CardId::DemonForm, CardId::Juggernaut,
                        ];
                        let c = pow_pool[(self.rng.next_u32() as usize) % pow_pool.len()];
                        for _ in 0..mult {
                            if self.player.hand.len() < 10 {
                                let mut card = Card::new(c, false);
                                card.cost_override = Some(0);
                                self.player.hand.push(card);
                                self.player.cards_generated_step += 1;
                            }
                        }
                    }
                    PotionId::ColorlessPotion => {
                        let col_pool = [
                            CardId::DeepBreath, CardId::DramaticEntrance, CardId::SwiftStrike, CardId::Trip,
                            CardId::Blind, CardId::GoodInstincts, CardId::DarkShackles, CardId::Panacea,
                            CardId::MindBlast, CardId::Finesse, CardId::FlashOfSteel, CardId::Apotheosis,
                            CardId::HandOfGreed, CardId::MasterOfStrategy, CardId::PanicButton, CardId::ThinkingAhead,
                        ];
                        let c = col_pool[(self.rng.next_u32() as usize) % col_pool.len()];
                        for _ in 0..mult {
                            if self.player.hand.len() < 10 {
                                let mut card = Card::new(c, false);
                                card.cost_override = Some(0);
                                self.player.hand.push(card);
                                self.player.cards_generated_step += 1;
                            }
                        }
                    }

                    // === Universal Uncommon ===
                    PotionId::RegenPotion => {
                        self.player.regen += 5 * mult;
                    }
                    PotionId::DuplicationPotion => {
                        self.player.duplication += mult;
                    }
                    PotionId::DistilledChaos => {
                        for _ in 0..(3 * mult) {
                            if self.player.draw_pile.is_empty() {
                                if self.player.discard_pile.is_empty() {
                                    break;
                                }
                                std::mem::swap(&mut self.player.draw_pile, &mut self.player.discard_pile);
                                self.player.shuffle_draw_pile(&mut self.rng);
                            }
                            if let Some(card) = self.player.draw_pile.pop() {
                                self.player.cards_drawn_step += 1;
                                let living = self.monsters.iter().position(|m| m.alive).unwrap_or(0);
                                let x_c = if card.id.cost(card.upgraded) == -1 {
                                    let e = self.player.energy;
                                    self.player.energy = 0;
                                    if self.player.has_relic("ChemicalX") || self.player.has_relic("Chemical X") {
                                        e + 2
                                    } else {
                                        e
                                    }
                                } else {
                                    0
                                };
                                self.execute_card(card, living, x_c);
                                self.dispose_secondary_played_card(card, false);
                            }
                        }
                    }
                    PotionId::LiquidBronze => {
                        self.player.thorns += 3 * mult;
                    }
                    PotionId::GamblersBrew => {
                        let count = self.player.hand.len();
                        for mut card in self.player.hand.drain(..) {
                            card.cost_override = None;
                            self.player.discard_pile.push(card);
                        }
                        self.player.draw_cards(count, &mut self.rng);
                    }
                    PotionId::EssenceOfSteel => {
                        self.player.plated_armor += 4 * mult;
                    }
                    PotionId::AncientPotion => {
                        self.player.artifact += mult;
                    }

                    // === Universal Rare ===
                    PotionId::CultistPotion => {
                        self.player.ritual += mult;
                    }
                    PotionId::FairyInABottle => {}
                    PotionId::FruitJuice => {
                        self.player.max_hp += 5 * mult;
                        self.player.heal(5 * mult);
                    }
                    PotionId::EntropicBrew => {
                        // EntropicBrew.java:35 calls AbstractDungeon.returnRandomPotion(true) (limited=true),
                        // which explicitly excludes FruitJuice from combat generation.
                        let all_pots = [
                            PotionId::BloodPotion, PotionId::FirePotion, PotionId::BlockPotion,
                            PotionId::StrengthPotion, PotionId::SpeedPotion, PotionId::DexterityPotion,
                            PotionId::SwiftPotion, PotionId::FlexPotion, PotionId::BlessingOfTheForge,
                            PotionId::EnergyPotion, PotionId::ExplosivePotion, PotionId::FearPotion,
                            PotionId::WeakPotion, PotionId::AttackPotion, PotionId::SkillPotion,
                            PotionId::PowerPotion, PotionId::ColorlessPotion, PotionId::ElixirPotion,
                            PotionId::RegenPotion, PotionId::DuplicationPotion, PotionId::DistilledChaos,
                            PotionId::LiquidBronze, PotionId::GamblersBrew, PotionId::EssenceOfSteel,
                            PotionId::AncientPotion, PotionId::LiquidMemories, PotionId::HeartOfIron,
                            PotionId::CultistPotion, PotionId::SneckoOil,
                        ];
                        let max_slots = self.player.max_potion_slots();
                        for s in 0..max_slots {
                            if self.player.potions[s].is_none() {
                                let pot = all_pots[(self.rng.next_u32() as usize) % all_pots.len()];
                                self.player.potions[s] = Some(pot);
                            }
                        }
                    }
                    PotionId::SmokeBomb => {
                        self.smoked = true;
                        for m in self.monsters.iter_mut() {
                            m.alive = false;
                            m.current_hp = 0;
                        }
                        self.victory = true;
                    }
                    PotionId::DexterityPotion => {
                        self.player.dexterity += 2 * mult;
                    }
                    PotionId::SwiftPotion => {
                        self.player.draw_cards((3 * mult) as usize, &mut self.rng);
                    }
                    PotionId::FlexPotion => {
                        self.player.strength += 5 * mult;
                        self.player.flex_loss += 5 * mult;
                    }
                    PotionId::BlessingOfTheForge => {
                        for c in self.player.hand.iter_mut() {
                            if c.can_upgrade() {
                                c.upgrade();
                            }
                        }
                    }
                    PotionId::LiquidMemories => {
                        if !self.player.discard_pile.is_empty() && self.player.hand.len() < 10 {
                            if self.enable_interactive_combat_select && self.player.discard_pile.len() > 1 {
                                let candidates: Vec<usize> = (0..self.player.discard_pile.len()).collect();
                                self.pending_select = Some(PendingCombatSelect {
                                    kind: PendingCombatSelectKind::ReturnDiscardToHandZeroCost,
                                    candidates,
                                    draw_after: 0,
                                    copy_count: 0,
                                    defer_time_warp: false,
                                    remaining_picks: (mult as usize).min(self.player.discard_pile.len()),
                                    can_stop_early: false,
                                    discarded_so_far: 0,
                                    offered_cards: Vec::new(),
                                });
                            } else {
                                for _ in 0..mult {
                                    if self.player.discard_pile.is_empty() || self.player.hand.len() >= 10 {
                                        break;
                                    }
                                    let pick = self.player.discard_pile.iter().enumerate()
                                        .filter(|(_, c)| !matches!(c.id.card_type(), CardType::Curse | CardType::Status))
                                        .max_by_key(|(idx, c)| {
                                            let base_c = c.id.cost(c.upgraded).max(0);
                                            (base_c, c.upgraded as i32, *idx)
                                        })
                                        .map(|(idx, _)| idx)
                                        .unwrap_or(self.player.discard_pile.len() - 1);
                                    let mut c = self.player.discard_pile.remove(pick);
                                    c.cost_override = Some(0);
                                    self.player.hand.push(c);
                                    self.player.cards_generated_step += 1;
                                }
                            }
                        }
                    }
                    PotionId::SneckoOil => {
                        self.player.draw_cards((5 * mult) as usize, &mut self.rng);
                        for c in self.player.hand.iter_mut() {
                            if c.id.cost(c.upgraded) >= 0 {
                                let new_cost = (self.rng.next_u32() % 4) as i32;
                                c.combat_cost_override = Some(new_cost as i8);
                                c.cost_override = Some(new_cost);
                            }
                        }
                    }
                    // Unknown real-game potions: no gameplay effect in the engine.
                    PotionId::UnknownPotion => {}
                }

                // Toy Ornithopter relic: whenever a potion is used, heal 5 HP
                if self.player.has_relic("ToyOrnithopter") || self.player.has_relic("Toy Ornithopter") {
                    self.player.heal(5);
                }

                // Gremlin Horn relic: whenever an enemy dies, gain 1 Energy and draw 1 card
                self.flush_player_triggers();
                if self.player.has_relic("GremlinHorn") || self.player.has_relic("Gremlin Horn") {
                    let monsters_alive_after = self.monsters.iter().filter(|m| m.alive).count();
                    let killed = monsters_alive_before.saturating_sub(monsters_alive_after);
                    if killed > 0 {
                        self.player.energy += killed as i32;
                        self.player.draw_cards(killed, &mut self.rng);
                    }
                }
              }
            }
        }
        self.flush_player_triggers();
        self.check_game_over();
        return;
    }

        // Velvet Choker limit: max 6 cards per turn
        if (self.player.has_relic("VelvetChoker") || self.player.has_relic("Velvet Choker"))
            && self.player.cards_played_this_turn >= 6
        {
            return;
        }
        // Normality limit: max 3 cards per turn while in hand
        if self.player.hand.iter().any(|c| c.id == CardId::Normality)
            && self.player.cards_played_this_turn >= 3
        {
            return;
        }

        let (hand_idx, target_idx) = if action < 40 {
            (action / 4, action % 4)
        } else if action >= 40 && action < 50 {
            (action - 40, 0)
        } else {
            return;
        };

        if hand_idx >= self.player.hand.len() {
            return;
        }

        let target_idx = self
            .monsters
            .iter()
            .enumerate()
            .filter(|(_, m)| m.alive)
            .map(|(i, _)| i)
            .nth(target_idx)
            .unwrap_or_else(|| self.monsters.iter().position(|m| m.alive).unwrap_or(0));

        let has_medkit = self.player.has_relic("MedicalKit") || self.player.has_relic("Medical Kit");
        let has_bluecandle = self.player.has_relic("BlueCandle") || self.player.has_relic("Blue Candle");

        // Enforce card playability and energy legality BEFORE removing from hand.
        let card_check = &self.player.hand[hand_idx];
        if self.player.entangled && card_check.id.card_type() == CardType::Attack {
            return;
        }
        if card_check.id.card_type() == CardType::Curse && !has_bluecandle {
            return;
        }
        if card_check.id.card_type() == CardType::Status && card_check.id != CardId::Slimed && !has_medkit {
            return;
        }
        if matches!(card_check.id, CardId::Reflex | CardId::Tactician | CardId::DeusExMachina | CardId::Unknown) {
            return;
        }
        if card_check.id == CardId::Clash && self.player.hand.iter().any(|c| c.id.card_type() != CardType::Attack) {
            return;
        }
        if card_check.id == CardId::SignatureMove
            && self.player.hand.iter().filter(|c| c.id.card_type() == CardType::Attack).count() != 1
        {
            return;
        }
        if card_check.id == CardId::SecretWeapon && !self.player.draw_pile.iter().any(|c| c.id.card_type() == CardType::Attack) {
            return;
        }
        if card_check.id == CardId::SecretTechnique && !self.player.draw_pile.iter().any(|c| c.id.card_type() == CardType::Skill) {
            return;
        }
        if card_check.id == CardId::GrandFinale && !self.player.draw_pile.is_empty() {
            return;
        }

        // fidelity13: injected real costForTurn wins over sim cost rules.
        let cost = if card_check.id.card_type() == CardType::Curse && has_bluecandle {
            0
        } else if card_check.id.card_type() == CardType::Status && has_medkit && card_check.id != CardId::Slimed {
            0
        } else if self.player.corruption && card_check.id.card_type() == CardType::Skill {
            0
        } else {
            self.player.card_effective_cost(card_check)
        };
        if cost >= 0 && cost > self.player.energy {
            return;
        }

        if action < 40 {
            self.set_player_facing(target_idx);
        }

        let card = self.player.hand.remove(hand_idx);
        let monsters_alive_before = self.monsters.iter().filter(|m| m.alive).count();

        let mut x_cost = if cost < 0 {
            let e = self.player.energy;
            self.player.energy = 0;
            if self.player.has_relic("ChemicalX") || self.player.has_relic("Chemical X") {
                e + 2
            } else {
                e
            }
        } else {
            self.player.energy -= cost;
            cost
        };
        let _ = &mut x_cost;

        if card.id.card_type() == CardType::Curse && has_bluecandle {
            self.player.lose_hp_from_card(1);
        }

        // Pain: while in hand, lose 1 HP when another card is played
        let pain_count = self.player.hand.iter().filter(|c| c.id == CardId::Pain).count();
        if pain_count > 0 {
            self.player.lose_hp_from_card(pain_count as i32);
        }

        self.player.cards_played_this_turn += 1;
        // Ink Bottle: every 10 cards played, draw 1 card
        if self.player.has_relic("InkBottle") || self.player.has_relic("Ink Bottle") {
            self.player.ink_bottle_count += 1;
            if self.player.ink_bottle_count == 10 {
                self.player.ink_bottle_count = 0;
                self.player.draw_cards(1, &mut self.rng);
            }
        }
        if card.id.card_type() == CardType::Attack {
            self.player.attacks_played_this_turn += 1;
            // Nunchaku: every 10 attacks played, gain 1 Energy
            if self.player.has_relic("Nunchaku") || self.player.has_relic("nunchaku") {
                self.player.nunchaku_count += 1;
                if self.player.nunchaku_count == 10 {
                    self.player.nunchaku_count = 0;
                    self.player.energy += 1;
                }
            }
            // Rage (fidelity Aug 2026): gain block for every Attack played this turn
            if self.player.rage > 0 {
                self.player.add_direct_block(self.player.rage);
            }
        } else if card.id.card_type() == CardType::Skill {
            self.player.skills_played_this_turn += 1;
            if self.player.skills_played_this_turn % 3 == 0
                && (self.player.has_relic("LetterOpener") || self.player.has_relic("Letter Opener"))
            {
                for m in self.monsters.iter_mut() {
                    if m.alive {
                        m.take_non_attack_damage(5, true);
                    }
                }
            }
        } else if card.id.card_type() == CardType::Power {
            if self.player.has_relic("BirdFacedUrn") || self.player.has_relic("Bird-Faced Urn") {
                self.player.heal(2);
            }
        }

        let type_bit = match card.id.card_type() {
            CardType::Attack => 1u8,
            CardType::Skill => 2u8,
            CardType::Power => 4u8,
            _ => 0u8,
        };
        if type_bit != 0 {
            self.player.played_types_this_turn |= type_bit;
        }

        // Pen Nib check: 10th attack (or synced PenNibPower) deals double damage
        let has_pen_nib_relic = card.id.card_type() == CardType::Attack
            && (self.player.has_relic("PenNib") || self.player.has_relic("Pen Nib"));
        let fired_via_power_mismatch =
            has_pen_nib_relic && self.player.pen_nib_power && self.player.pen_nib_count != 9;
        let is_pen_nib = has_pen_nib_relic
            && (self.player.pen_nib_count == 9 || self.player.pen_nib_power);
        if has_pen_nib_relic {
            if fired_via_power_mismatch {
                self.player.pen_nib_count = 0;
                self.player.pen_nib_power = false;
            } else {
                self.player.pen_nib_count = (self.player.pen_nib_count + 1) % 10;
                self.player.pen_nib_power = self.player.pen_nib_count == 9;
            }
        }

        // Echo Form trigger
        let mut play_times = if self.player.echo_form_charges > self.player.echo_form_used_this_turn {
            self.player.echo_form_used_this_turn += 1;
            2
        } else {
            1
        };
        // Double Tap: the next Attack is played one extra time
        if card.id.card_type() == CardType::Attack && self.player.double_tap > 0 {
            self.player.double_tap -= 1;
            play_times += 1;
        }
        // Duplication (Duplication Potion / DuplicationPower): next card played twice
        if self.player.duplication > 0
            && card.id.card_type() != CardType::Curse
            && card.id.card_type() != CardType::Status
        {
            self.player.duplication -= 1;
            play_times += 1;
        }
        // Necronomicon: first 2+ cost Attack each turn played twice
        if card.id.card_type() == CardType::Attack
            && (self.player.has_relic("Necronomicon") || self.player.has_relic("necronomicon"))
            && self.player.necronomicon_active
            && (cost >= 2 || (cost < 0 && x_cost >= 2))
        {
            self.player.necronomicon_active = false;
            play_times += 1;
        }

        for i in 0..play_times {
            if i > 0 && self.pending_select.is_some() {
                break;
            }
            if i == 0 && is_pen_nib {
                self.player.pen_nib_active = true;
            } else {
                self.player.pen_nib_active = false;
            }
            self.execute_card(card, target_idx, x_cost);
        }
        self.player.pen_nib_active = false;
        if card.id.card_type() == CardType::Attack {
            self.player.akabeko_active = false;
            self.player.vigor = 0;
            // Shuriken / Kunai / Ornamental Fan resolve via addToBot after card execution,
            // so the 3rd attack itself does not benefit from the newly gained Str/Dex/Block.
            if self.player.attacks_played_this_turn % 3 == 0 {
                if self.player.has_relic("Shuriken") || self.player.has_relic("shuriken") {
                    self.player.strength += 1;
                }
                if self.player.has_relic("Kunai") || self.player.has_relic("kunai") {
                    self.player.dexterity += 1;
                }
                if self.player.has_relic("OrnamentalFan") || self.player.has_relic("Ornamental Fan") {
                    self.player.add_direct_block(4);
                }
            }
        }

        // Beat of Death (The Corrupt Heart): deals 1 damage per card played (DamageType.THORNS)
        let bod: i32 = self.monsters.iter().filter(|m| m.alive).map(|m| m.beat_of_death).sum();
        if bod > 0 {
            self.player.take_thorns_damage(bod, &mut self.rng);
        }

        // Curiosity (Awakened One): gains +1 Strength (A19+: +2) when player plays a Power card
        if card.id.card_type() == CardType::Power {
            for m in self.monsters.iter_mut() {
                if m.alive && m.curiosity {
                    m.strength += m.curiosity_amt.max(1);
                }
            }
        }

        // Havoc deferred effect: play the top card of draw pile (for free) and exhaust it.
        // If draw pile is empty, shuffle discard pile into draw pile (matching PlayTopCardAction).
        if self.pending_havoc && self.pending_select.is_none() {
            self.pending_havoc = false;
            if self.player.draw_pile.is_empty() && !self.player.discard_pile.is_empty() {
                std::mem::swap(&mut self.player.draw_pile, &mut self.player.discard_pile);
                self.player.shuffle_draw_pile(&mut self.rng);
            }
            if let Some(top) = self.player.draw_pile.pop() {
                let actual_target = if target_idx < self.monsters.len() && self.monsters[target_idx].alive {
                    target_idx
                } else {
                    self.monsters.iter().position(|m| m.alive).unwrap_or(0)
                };
                self.execute_card(top, actual_target, 0);
                self.dispose_secondary_played_card(top, true);
            }
        }

        // Orange Pellets: Attack + Skill + Power in the same turn cleanses player debuffs after card resolution.
        if self.player.played_types_this_turn == 7
            && (self.player.has_relic("OrangePellets") || self.player.has_relic("Orange Pellets"))
        {
            self.player.played_types_this_turn = 0;
            self.player.vulnerable = 0;
            self.player.weak = 0;
            self.player.frail = 0;
            self.player.draw_reduction = 0;
            self.player.no_block = 0;
            self.player.hex = false;
            self.player.confused = false;
            self.player.entangled = false;
            self.player.constricted = 0;
            self.player.flex_loss = 0;
            self.player.dex_loss = 0;
            self.player.no_draw_this_turn = false;
            self.player.vulnerable_just_applied = false;
            self.player.weak_just_applied = false;
            self.player.frail_just_applied = false;
            self.player.draw_reduction_just_applied = false;
            if self.player.strength < 0 {
                self.player.strength = 0;
            }
            if self.player.dexterity < 0 {
                self.player.dexterity = 0;
            }
        }

        // Mummified Hand: when a Power is played, reduce cost of a random card in hand to 0
        if card.id.card_type() == CardType::Power && (self.player.has_relic("MummifiedHand") || self.player.has_relic("Mummified Hand")) {
            let valid_cards: Vec<usize> = self.player.hand.iter().enumerate().filter_map(|(idx, c)| {
                let eff = self.player.card_effective_cost(c);
                if eff > 0 { Some(idx) } else { None }
            }).collect();
            if !valid_cards.is_empty() {
                let pick = valid_cards[(self.rng.next_u32() as usize) % valid_cards.len()];
                self.player.hand[pick].cost_override = Some(0);
            }
        }

        // After card played: discard/exhaust clears any temporary per-turn cost override / free_once.
        let mut played_card = card;
        played_card.cost_override = None;
        played_card.free_once = false;
        let exhausts = played_card.id.exhausts(played_card.upgraded)
            || (self.player.corruption && played_card.id.card_type() == CardType::Skill)
            || (played_card.id.card_type() == CardType::Curse && has_bluecandle)
            || (played_card.id.card_type() == CardType::Status && has_medkit);

        if exhausts {
            if (self.player.has_relic("StrangeSpoon") || self.player.has_relic("Strange Spoon"))
                && (self.rng.next_u32() % 2 == 0)
            {
                self.player.discard_pile.push(played_card);
            } else {
                self.trigger_exhaust_card(played_card);
            }
        } else if played_card.id.card_type() == CardType::Power {
            // Power remains active, does not go to discard
        } else {
            self.player.discard_pile.push(played_card);
        }

        // Unceasing Top: if hand is empty, draw 1 card (defer while pending_select awaits pick)
        if self.pending_select.is_none()
            && self.player.hand.is_empty()
            && !self.player.no_draw_this_turn
            && (self.player.has_relic("UnceasingTop") || self.player.has_relic("Unceasing Top"))
        {
            self.player.draw_cards(1, &mut self.rng);
        }

        self.flush_player_triggers();

        // Gremlin Horn relic: whenever an enemy dies, gain 1 Energy and draw 1 card
        if self.player.has_relic("GremlinHorn") || self.player.has_relic("Gremlin Horn") {
            let monsters_alive_after = self.monsters.iter().filter(|m| m.alive).count();
            let killed = monsters_alive_before.saturating_sub(monsters_alive_after);
            if killed > 0 {
                self.player.energy += killed as i32;
                self.player.draw_cards(killed, &mut self.rng);
            }
        }

        self.flush_player_triggers();
        self.check_game_over();

        // fidelity15: Time Warp (Time Eater) — 12 cards force ends the player's turn,
        // gives +2 Strength to Time Eater, and initiates the monster turn immediately.
        // If an interactive combat selection is open, resolve the selection before ending turn.
        if !self.is_terminal() && self.monsters.iter().any(|m| m.alive && m.time_warp) {
            self.time_warp_count += 1;
            if self.time_warp_count >= 12 {
                if let Some(ref mut ps) = self.pending_select {
                    ps.defer_time_warp = true;
                } else {
                    self.time_warp_count = 0;
                    for m in self.monsters.iter_mut() {
                        if m.alive && m.time_warp {
                            m.strength += 2;
                        }
                    }
                    self.player.energy = 0;
                    self.end_player_turn();
                    self.check_game_over();
                }
            }
        }
    }

    pub fn execute_card(&mut self, card: Card, target_idx: usize, x_cost: i32) {
        let upgraded = card.upgraded;
        let mut deferred_monster_blk: SmallVec<[(usize, i32); 8]> = SmallVec::new();
        let wm_hps: SmallVec<[(usize, i32); 4]> = if card.id.card_type() == CardType::Attack {
            self.monsters
                .iter()
                .enumerate()
                .filter(|(_, m)| m.alive && m.name == "WrithingMass")
                .map(|(i, m)| (i, m.current_hp))
                .collect()
        } else {
            SmallVec::new()
        };
        let p = &mut self.player;
        let strike_dummy_bonus = if card.id.is_strike_card()
            && (p.has_relic("StrikeDummy") || p.has_relic("Strike Dummy"))
        {
            3
        } else {
            0
        };
        let str_bonus = p.strength
            + strike_dummy_bonus
            + if p.vigor > 0 && card.id.card_type() == CardType::Attack { p.vigor } else { 0 };

        let calc_dmg = |base: i32, str_b: i32, tgt_idx: usize, monsters: &[Monster], player: &Player| -> i32 {
            if base <= 0 {
                return 0;
            }
            let mut d = (base + str_b).max(0) as f32;
            if player.weak > 0 {
                d *= 0.75f32;
            }
            if player.stance == Stance::Wrath {
                d *= 2.0f32;
            } else if player.stance == Stance::Divinity {
                d *= 3.0f32;
            }
            if tgt_idx < monsters.len() && monsters[tgt_idx].vulnerable > 0 {
                let mult = if player.has_relic("PaperPhrog") || player.has_relic("Paper Phrog") {
                    1.75f32
                } else {
                    1.5f32
                };
                d *= mult;
            }
            if player.pen_nib_active {
                d *= 2.0f32;
            }
            if tgt_idx < monsters.len() && (monsters[tgt_idx].name == "GiantHead" || monsters[tgt_idx].slow > 0) {
                let slow_cnt = (player.cards_played_this_turn.saturating_sub(1) as i32).max(monsters[tgt_idx].slow);
                let slow_mult = 1.0f32 + (slow_cnt as f32 * 0.10f32);
                d *= slow_mult;
            }
            d.floor() as i32
        };

        // Panache
        if p.panache_damage > 0 {
            p.panache_count += 1;
            if p.panache_count >= 5 {
                p.panache_count = 0;
                let pan_dmg = p.panache_damage;
                for m in self.monsters.iter_mut() {
                    if m.alive {
                        m.take_non_attack_damage(pan_dmg, true);
                    }
                }
            }
        }

        // Talk to the hand triggered on attack
        if card.id.card_type() == CardType::Attack && target_idx < self.monsters.len() {
            let t_blk = self.monsters[target_idx].talk_to_the_hand;
            if t_blk > 0 {
                p.add_block(t_blk);
            }
        }

        // Gremlin Nob Enrage triggered on Skill
        if card.id.card_type() == CardType::Skill {
            for m in self.monsters.iter_mut() {
                if m.alive && m.enrage > 0 {
                    m.strength += m.enrage;
                }
            }
        }

        // Chosen Hex triggered on Non-Attack
        if card.id.card_type() != CardType::Attack {
            let is_hexed = p.hex;
            if is_hexed {
                let insert_pos = if p.draw_pile.is_empty() {
                    0
                } else {
                    (self.rng.next_u32() as usize) % (p.draw_pile.len() + 1)
                };
                p.draw_pile.insert(insert_pos, Card::new(CardId::Dazed, false));
            }
        }

        match card.id {
            // ==================== STATUS CARDS ====================
            CardId::Slimed => {
                // Costs 1 energy, exhausts itself, no effect
            }

            // ==================== IRONCLAD ====================
            CardId::Strike_R | CardId::Strike_G | CardId::Strike_B | CardId::Strike_P => {
                let dmg = calc_dmg(if upgraded { 9 } else { 6 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Defend_R | CardId::Defend_G | CardId::Defend_B | CardId::Defend_P => {
                p.add_block(if upgraded { 8 } else { 5 });
            }
            CardId::Bash => {
                let dmg = calc_dmg(if upgraded { 10 } else { 8 }, str_bonus, target_idx, &self.monsters, p);
                let turns = if upgraded { 3 } else { 2 };
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, true, turns);
                    if p.has_relic("ChampionBelt") || p.has_relic("Champion Belt") {
                        apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, false, 1);
                    }
                }
            }
            CardId::BodySlam => {
                let dmg = calc_dmg(p.block + str_bonus, 0, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::IronWave => {
                let blk = if upgraded { 7 } else { 5 };
                let dmg = calc_dmg(blk, str_bonus, target_idx, &self.monsters, p);
                p.add_block(blk);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Cleave => {
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        let dmg = calc_dmg(if upgraded { 11 } else { 8 }, str_bonus, m_idx, &self.monsters, p);
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, m_idx, dmg);
                    }
                }
            }
            CardId::Clothesline => {
                let dmg = calc_dmg(if upgraded { 14 } else { 12 }, str_bonus, target_idx, &self.monsters, p);
                let turns = if upgraded { 3 } else { 2 };
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, false, turns);
                }
            }
            CardId::Headbutt => {
                let dmg = calc_dmg(if upgraded { 12 } else { 9 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                if !p.discard_pile.is_empty() && self.monsters.iter().any(|m| m.alive) {
                    if self.enable_interactive_combat_select && p.discard_pile.len() > 1 {
                        let candidates: Vec<usize> = (0..p.discard_pile.len()).collect();
                        self.pending_select = Some(PendingCombatSelect {
                            kind: PendingCombatSelectKind::PutDiscardOnDrawTop,
                            candidates,
                            draw_after: 0,
                            copy_count: 0,
                            defer_time_warp: false,
                            remaining_picks: 1,
                            can_stop_early: false,
                            discarded_so_far: 0,
                            offered_cards: Vec::new(),
                        });
                    } else {
                        let pick = p
                            .discard_pile
                            .iter()
                            .enumerate()
                            .filter(|(_, c)| !matches!(c.id.card_type(), CardType::Status | CardType::Curse))
                            .max_by_key(|(idx, c)| {
                                (
                                    match c.id.card_type() {
                                        CardType::Power => 3,
                                        CardType::Attack => 2,
                                        CardType::Skill => 1,
                                        _ => 0,
                                    },
                                    c.upgraded as i32,
                                    p.card_effective_cost(c),
                                    *idx,
                                )
                            })
                            .map(|(idx, _)| idx)
                            .unwrap_or(p.discard_pile.len() - 1);
                        let c = p.discard_pile.remove(pick);
                        p.draw_pile.push(c);
                    }
                }
            }
            CardId::HeavyBlade => {
                let mult = if upgraded { 5 } else { 3 };
                let dmg = calc_dmg(14, str_bonus + p.strength * (mult - 1), target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::PommelStrike => {
                let dmg = calc_dmg(if upgraded { 10 } else { 9 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.draw_cards(if upgraded { 2 } else { 1 }, &mut self.rng);
            }
            CardId::TwinStrike => {
                let dmg = calc_dmg(if upgraded { 7 } else { 5 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    let is_sharp_hide = self.monsters[target_idx].name == "TheGuardian" || self.monsters[target_idx].name == "The Guardian";
                    if is_sharp_hide && self.monsters[target_idx].alive && self.monsters[target_idx].thorns > 0 {
                        p.take_thorns_damage(self.monsters[target_idx].thorns, &mut self.rng);
                    }
                    for _ in 0..2 {
                        if !self.monsters[target_idx].alive {
                            break;
                        }
                        let thorns = self.monsters[target_idx].thorns;
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                        if !is_sharp_hide && thorns > 0 {
                            p.take_thorns_damage(thorns, &mut self.rng);
                        }
                    }
                }
            }
            CardId::Anger => {
                let dmg = calc_dmg(if upgraded { 8 } else { 6 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.discard_pile.push(Card::new(CardId::Anger, upgraded));
            }
            CardId::ShrugItOff => {
                p.add_block(if upgraded { 11 } else { 8 });
                p.draw_cards(1, &mut self.rng);
            }
            CardId::Uppercut => {
                let dmg = calc_dmg(13, str_bonus, target_idx, &self.monsters, p);
                let turns = if upgraded { 2 } else { 1 };
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, true, turns);
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, false, turns);
                }
            }
            CardId::Carnage => {
                let dmg = calc_dmg(if upgraded { 28 } else { 20 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Hemokinesis => {
                p.lose_hp_from_card(2);
                let dmg = calc_dmg(if upgraded { 20 } else { 15 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Whirlwind => {
                let hits = x_cost.max(0);
                for m in self.monsters.iter() {
                    if m.alive && m.thorns > 0 && (m.name == "TheGuardian" || m.name == "The Guardian") {
                        p.take_thorns_damage(m.thorns, &mut self.rng);
                    }
                }
                for _ in 0..hits {
                    for m_idx in 0..self.monsters.len() {
                        if self.monsters[m_idx].alive {
                            let dmg = calc_dmg(if upgraded { 8 } else { 5 }, str_bonus, m_idx, &self.monsters, &*p);
                            let thorns = self.monsters[m_idx].thorns;
                            let is_sharp_hide = self.monsters[m_idx].name == "TheGuardian" || self.monsters[m_idx].name == "The Guardian";
                            apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, m_idx, dmg);
                            if !is_sharp_hide && thorns > 0 {
                                p.take_thorns_damage(thorns, &mut self.rng);
                            }
                        }
                    }
                }
            }
            CardId::FlameBarrier => {
                p.add_block(if upgraded { 16 } else { 12 });
                p.flame_barrier += if upgraded { 6 } else { 4 };
            }
            CardId::SeeingRed => {
                p.energy += 2;
            }
            CardId::DoubleTap => {
                p.double_tap += if upgraded { 2 } else { 1 };
            }
            CardId::Barricade => {
                p.barricade = true;
            }
            CardId::DemonForm => {
                p.demon_form += if upgraded { 3 } else { 2 };
            }
            CardId::Corruption => {
                p.corruption = true;
            }
            CardId::FeelNoPain => {
                p.feel_no_pain += if upgraded { 4 } else { 3 };
            }
            CardId::DarkEmbrace => {
                p.dark_embrace += 1;
            }
            CardId::Juggernaut => {
                p.juggernaut += if upgraded { 7 } else { 5 };
            }
            CardId::Offering => {
                p.lose_hp_from_card(6);
                p.energy += 2;
                p.draw_cards(if upgraded { 5 } else { 3 }, &mut self.rng);
            }
            CardId::Impervious => {
                p.add_block(if upgraded { 40 } else { 30 });
            }
            CardId::LimitBreak => {
                if p.strength > 0 {
                    p.strength *= 2;
                }
            }

            // ==================== SILENT ====================
            CardId::Neutralize => {
                let dmg = calc_dmg(if upgraded { 4 } else { 3 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, false, if upgraded { 2 } else { 1 });
                }
            }
            CardId::BladeDance => {
                let count = if upgraded { 4 } else { 3 };
                for _ in 0..count {
                    let c = Card::new(CardId::Shiv, false);
                    if p.hand.len() < 10 {
                        p.hand.push(c);
                    } else {
                        p.discard_pile.push(c);
                    }
                }
            }
            CardId::CloakAndDagger => {
                p.add_block(6);
                let count = if upgraded { 2 } else { 1 };
                for _ in 0..count {
                    let c = Card::new(CardId::Shiv, false);
                    if p.hand.len() < 10 {
                        p.hand.push(c);
                    } else {
                        p.discard_pile.push(c);
                    }
                }
            }
            CardId::DeadlyPoison => {
                if target_idx < self.monsters.len() && self.monsters[target_idx].alive {
                    if self.monsters[target_idx].artifact > 0 {
                        self.monsters[target_idx].artifact -= 1;
                    } else {
                        self.monsters[target_idx].poison += if upgraded { 7 } else { 5 };
                        if p.sadistic_nature > 0 && self.monsters[target_idx].alive {
                            self.monsters[target_idx].take_non_attack_damage(p.sadistic_nature, true);
                        }
                    }
                }
            }
            CardId::Catalyst => {
                if target_idx < self.monsters.len() {
                    let mult = if upgraded { 3 } else { 2 };
                    self.monsters[target_idx].poison *= mult;
                }
            }
            CardId::CorpseExplosion => {
                let dmg = calc_dmg(if upgraded { 9 } else { 6 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, true, 2);
                    self.monsters[target_idx].corpse_explosion = true;
                }
            }
            CardId::Adrenaline => {
                p.energy += if upgraded { 2 } else { 1 };
                p.draw_cards(2, &mut self.rng);
            }
            CardId::Footwork => {
                p.dexterity += if upgraded { 3 } else { 2 };
            }
            CardId::NoxiousFumes => {
                p.noxious_fumes += if upgraded { 3 } else { 2 };
            }
            CardId::WraithForm => {
                p.intangible += if upgraded { 3 } else { 2 };
                p.dexterity -= 1;
            }

            // ==================== DEFECT ====================
            CardId::Zap => {
                p.channel_lightning();
            }
            CardId::Dualcast => {
                // Evoke lightning / frost
                if p.lightning_orbs > 0 {
                    p.lightning_orbs -= 1;
                    let dmg = 8 + p.focus;
                    if target_idx < self.monsters.len() {
                        self.monsters[target_idx].take_damage(dmg);
                        self.monsters[target_idx].take_damage(dmg);
                    }
                } else if p.frost_orbs > 0 {
                    p.frost_orbs -= 1;
                    p.add_block((5 + p.focus) * 2);
                }
            }
            CardId::BallLightning => {
                let dmg = calc_dmg(if upgraded { 10 } else { 7 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.channel_lightning();
            }
            CardId::ColdSnap => {
                let dmg = calc_dmg(if upgraded { 9 } else { 6 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.channel_frost();
            }
            CardId::Claw => {
                let dmg = calc_dmg((if upgraded { 5 } else { 3 }) + p.claw_bonus, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.claw_bonus += 2;
            }
            CardId::Defragment => {
                p.focus += if upgraded { 2 } else { 1 };
            }
            CardId::BiasedCognition => {
                p.focus += if upgraded { 5 } else { 4 };
            }
            CardId::EchoForm => {
                p.echo_form_charges += 1;
            }
            CardId::Electrodynamics => {
                p.electrodynamics = true;
                p.channel_lightning();
                p.channel_lightning();
            }
            CardId::Turbo => {
                p.energy += if upgraded { 3 } else { 2 };
                p.discard_pile.push(Card::new(CardId::Void, false));
            }
            CardId::Seek => {
                p.draw_cards(if upgraded { 2 } else { 1 }, &mut self.rng);
            }

            // ==================== WATCHER ====================
            CardId::Eruption => {
                let dmg = calc_dmg(9, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.change_stance(Stance::Wrath);
            }
            CardId::Vigilance => {
                p.add_block(if upgraded { 12 } else { 8 });
                p.change_stance(Stance::Calm);
            }
            CardId::Crescendo => {
                p.change_stance(Stance::Wrath);
            }
            CardId::Tranquility => {
                p.change_stance(Stance::Calm);
            }
            CardId::Tantrum => {
                let dmg = calc_dmg(3, str_bonus, target_idx, &self.monsters, p);
                let hits = if upgraded { 4 } else { 3 };
                for _ in 0..hits {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                }
                p.change_stance(Stance::Wrath);
            }
            CardId::TalkToTheHand => {
                let dmg = calc_dmg(if upgraded { 7 } else { 5 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    if self.monsters[target_idx].alive {
                        if self.monsters[target_idx].artifact > 0 {
                            self.monsters[target_idx].artifact -= 1;
                        } else {
                            self.monsters[target_idx].talk_to_the_hand += if upgraded { 3 } else { 2 };
                            if p.sadistic_nature > 0 {
                                self.monsters[target_idx].take_non_attack_damage(p.sadistic_nature, true);
                            }
                        }
                    }
                }
            }
            CardId::Prostrate => {
                p.add_block(4);
                p.add_mantra(if upgraded { 3 } else { 2 });
            }
            CardId::Worship => {
                p.add_mantra(5);
            }
            CardId::Judgement => {
                let threshold = if upgraded { 40 } else { 30 };
                if target_idx < self.monsters.len() && self.monsters[target_idx].current_hp <= threshold {
                    let hp = self.monsters[target_idx].current_hp;
                    self.monsters[target_idx].take_damage(hp + 99);
                }
            }
            CardId::Vault => {
                p.block = 0;
                p.energy = p.max_energy;
                p.draw_cards(5, &mut self.rng);
            }
            CardId::Scrawl => {
                let need = 10usize.saturating_sub(p.hand.len());
                p.draw_cards(need, &mut self.rng);
            }
            CardId::Blasphemy => {
                p.change_stance(Stance::Divinity);
            }

            // ==================== COLORLESS & TEMP ====================
            CardId::Apparition => {
                // Upgrading Apparition removes Ethereal (in card.rs) but still grants 1 Intangible.
                p.intangible += 1;
            }
            CardId::Bite => {
                let dmg = calc_dmg(if upgraded { 8 } else { 7 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    p.heal(if upgraded { 3 } else { 2 });
                }
            }
            CardId::Jax => {
                p.lose_hp_from_card(3);
                p.strength += if upgraded { 3 } else { 2 };
            }
            CardId::RitualDagger => {
                let dmg = calc_dmg(p.ritual_dagger_damage, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    let is_minion = self.monsters[target_idx].is_minion_name();
                    let was_alive = self.monsters[target_idx].alive;
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    if was_alive && !self.monsters[target_idx].alive && !self.monsters[target_idx].half_dead && !is_minion {
                        p.ritual_dagger_damage += if upgraded { 5 } else { 3 };
                    }
                }
            }
            CardId::Apotheosis => {
                for c in p
                    .hand
                    .iter_mut()
                    .chain(p.draw_pile.iter_mut())
                    .chain(p.discard_pile.iter_mut())
                    .chain(p.exhaust_pile.iter_mut())
                {
                    if c.can_upgrade() {
                        c.upgrade();
                    }
                }
            }
            CardId::HandOfGreed => {
                let dmg = calc_dmg(if upgraded { 25 } else { 20 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    let is_minion = self.monsters[target_idx].is_minion_name();
                    let was_alive = self.monsters[target_idx].alive;
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    if was_alive && !self.monsters[target_idx].alive && !self.monsters[target_idx].half_dead && !is_minion {
                        let amt = if upgraded { 25 } else { 20 };
                        let mut g = p.gold_gained_in_combat;
                        p.gain_gold(&mut g, amt);
                        p.gold_gained_in_combat = g;
                    }
                }
            }
            CardId::MasterOfStrategy => {
                p.draw_cards(if upgraded { 4 } else { 3 }, &mut self.rng);
            }
            CardId::Finesse => {
                p.add_block(if upgraded { 4 } else { 2 });
                p.draw_cards(1, &mut self.rng);
            }
            CardId::FlashOfSteel => {
                let dmg = calc_dmg(if upgraded { 6 } else { 3 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.draw_cards(1, &mut self.rng);
            }
            CardId::BandageUp => {
                p.heal(if upgraded { 6 } else { 4 });
            }
            CardId::PanicButton => {
                p.add_block(if upgraded { 40 } else { 30 });
                if !p.consume_artifact_or_debuff() {
                    p.no_block += 2;
                }
            }
            CardId::Reaper => {
                // Card-effect audit Aug 2026: Reaper was missing its arm entirely.
                // Real: 4 (5+) dmg to ALL enemies, heal for unblocked damage dealt, Exhaust.
                let base = if upgraded { 5 } else { 4 };
                let mut total_unblocked = 0;
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        let dmg = calc_dmg(base, str_bonus, m_idx, &self.monsters, p);
                        total_unblocked += apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, m_idx, dmg);
                    }
                }
                if total_unblocked > 0 {
                    p.heal(total_unblocked);
                }
            }
            CardId::ThinkingAhead => {
                // Vanilla Thinking Ahead: draw 2, then put 1 card from hand on top of draw pile (Exhausts unless upgraded).
                self.player.draw_cards(2, &mut self.rng);
                self.queue_put_hand_on_draw_top();
            }
            CardId::Shiv => {
                let dmg = calc_dmg(if upgraded { 6 } else { 4 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Smite => {
                let dmg = calc_dmg(if upgraded { 16 } else { 12 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Safety => {
                p.add_block(if upgraded { 16 } else { 12 });
            }
            CardId::Alpha => {
                p.draw_pile.push(Card::new(CardId::Beta, upgraded));
            }
            CardId::Beta => {
                p.draw_pile.push(Card::new(CardId::Omega, upgraded));
            }
            CardId::Omega => {
                p.omega_damage += if upgraded { 60 } else { 50 };
            }

            // ==================== Fidelity Aug 2026: previously fall-through cards ====================
            // These cards used to hit the generic fallback (8-dmg attack / 5-block
            // skill), silently warping training. Effects now mirror the real game.
            CardId::Thunderclap => {
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        let dmg = calc_dmg(if upgraded { 7 } else { 4 }, str_bonus, m_idx, &self.monsters, p);
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, m_idx, dmg);
                        apply_debuff_with_sadistic(p, &mut self.monsters, m_idx, true, 1);
                    }
                }
            }
            CardId::WildStrike => {
                let dmg = calc_dmg(if upgraded { 17 } else { 12 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                let pos = (self.rng.next_u32() as usize) % (p.draw_pile.len() + 1);
                p.draw_pile.insert(pos, Card::new(CardId::Wound, false));
            }
            CardId::SwordBoomerang => {
                let hits = if upgraded { 4 } else { 3 };
                let mut sharp_hide_triggered = false;
                for _ in 0..hits {
                    let living: Vec<usize> = self.monsters.iter().enumerate().filter(|(_, m)| m.alive).map(|(i, _)| i).collect();
                    if living.is_empty() {
                        break;
                    }
                    let t = living[(self.rng.next_u32() as usize) % living.len()];
                    let dmg = calc_dmg(3, str_bonus, t, &self.monsters, p);
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, t, dmg);
                    if self.monsters[t].thorns > 0 {
                        let is_sharp_hide = self.monsters[t].name == "TheGuardian" || self.monsters[t].name == "The Guardian";
                        if is_sharp_hide {
                            if !sharp_hide_triggered {
                                sharp_hide_triggered = true;
                                p.take_thorns_damage(self.monsters[t].thorns, &mut self.rng);
                            }
                        } else {
                            p.take_thorns_damage(self.monsters[t].thorns, &mut self.rng);
                        }
                    }
                }
            }
            CardId::TrueGrit => {
                p.add_block(if upgraded { 9 } else { 7 });
                if upgraded && self.enable_interactive_combat_select && p.hand.len() > 1 {
                    let candidates: Vec<usize> = (0..p.hand.len()).collect();
                    self.pending_select = Some(PendingCombatSelect {
                        kind: PendingCombatSelectKind::ExhaustFromHand,
                        candidates,
                        draw_after: 0,
                        copy_count: 0,
                        defer_time_warp: false,
                        remaining_picks: 1,
                        can_stop_early: false,
                        discarded_so_far: 0,
                        offered_cards: Vec::new(),
                    });
                } else if let Some(c) = p.hand.pop() {
                    apply_card_exhaust(p, &mut self.monsters, &mut self.rng, c);
                }
            }
            CardId::Warcry => {
                self.player.draw_cards(if upgraded { 2 } else { 1 }, &mut self.rng);
                self.queue_put_hand_on_draw_top();
            }
            CardId::BurningPact => {
                let draw_n = if upgraded { 3 } else { 2 };
                if self.enable_interactive_combat_select && p.hand.len() > 1 {
                    let candidates: Vec<usize> = (0..p.hand.len()).collect();
                    self.pending_select = Some(PendingCombatSelect {
                        kind: PendingCombatSelectKind::ExhaustFromHand,
                        candidates,
                        draw_after: draw_n,
                        copy_count: 0,
                        defer_time_warp: false,
                        remaining_picks: 1,
                        can_stop_early: false,
                        discarded_so_far: 0,
                        offered_cards: Vec::new(),
                    });
                } else {
                    if let Some(c) = p.hand.pop() {
                        apply_card_exhaust(p, &mut self.monsters, &mut self.rng, c);
                    }
                    p.draw_cards(draw_n, &mut self.rng);
                }
            }
            CardId::Flex => {
                let amt = if upgraded { 4 } else { 2 };
                p.strength += amt;
                p.flex_loss += amt; // lost at end of turn
            }
            CardId::Armaments => {
                p.add_block(5);
                if upgraded {
                    for c in p.hand.iter_mut() {
                        if c.can_upgrade() {
                            c.upgrade();
                        }
                    }
                } else {
                    let candidates: Vec<usize> = p
                        .hand
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.can_upgrade())
                        .map(|(i, _)| i)
                        .collect();
                    if self.enable_interactive_combat_select && candidates.len() > 1 {
                        self.pending_select = Some(PendingCombatSelect {
                            kind: PendingCombatSelectKind::UpgradeInHand,
                            candidates,
                            draw_after: 0,
                            copy_count: 0,
                            defer_time_warp: false,
                            remaining_picks: 1,
                            can_stop_early: false,
                            discarded_so_far: 0,
                            offered_cards: Vec::new(),
                        });
                    } else if let Some(&i) = candidates.first() {
                        p.hand[i].upgrade();
                    }
                }
            }
            CardId::GhostlyArmor => {
                p.add_block(if upgraded { 13 } else { 10 });
            }
            CardId::Bloodletting => {
                p.energy += if upgraded { 3 } else { 2 };
                p.lose_hp_from_card(3);
            }
            CardId::Metallicize => {
                p.metallicize += if upgraded { 4 } else { 3 };
            }
            CardId::Rampage => {
                let dmg = calc_dmg(if upgraded { 10 } else { 8 } + p.rampage_bonus, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                p.rampage_bonus += 5;
            }
            CardId::Pummel => {
                let hits = if upgraded { 5 } else { 4 };
                if target_idx < self.monsters.len() {
                    let is_sharp_hide = self.monsters[target_idx].name == "TheGuardian" || self.monsters[target_idx].name == "The Guardian";
                    if is_sharp_hide && self.monsters[target_idx].alive && self.monsters[target_idx].thorns > 0 {
                        p.take_thorns_damage(self.monsters[target_idx].thorns, &mut self.rng);
                    }
                    for _ in 0..hits {
                        if !self.monsters[target_idx].alive {
                            break;
                        }
                        let dmg = calc_dmg(2, str_bonus, target_idx, &self.monsters, &*p);
                        let thorns = self.monsters[target_idx].thorns;
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                        if !is_sharp_hide && thorns > 0 {
                            p.take_thorns_damage(thorns, &mut self.rng);
                        }
                    }
                }
            }
            CardId::Dropkick => {
                let was_vuln = target_idx < self.monsters.len() && self.monsters[target_idx].vulnerable > 0;
                let dmg = calc_dmg(if upgraded { 8 } else { 5 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                if was_vuln {
                    p.energy += 1;
                    p.draw_cards(1, &mut self.rng);
                }
            }
            CardId::SeverSoul => {
                let dmg = calc_dmg(if upgraded { 22 } else { 16 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                let mut cards_to_exhaust = Vec::new();
                p.hand.retain(|c| {
                    if c.id.card_type() != CardType::Attack {
                        cards_to_exhaust.push(*c);
                        false
                    } else {
                        true
                    }
                });
                for c in cards_to_exhaust {
                    apply_card_exhaust(p, &mut self.monsters, &mut self.rng, c);
                }
            }
            CardId::BloodForBlood => {
                // Real cost scales down with HP loss (handled in card_effective_cost).
                let dmg = calc_dmg(if upgraded { 22 } else { 18 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::PerfectedStrike => {
                // hand.remove() already popped the played card at play_card; add +1 to match vanilla countCards().
                let n_strike = p.hand.iter().chain(p.draw_pile.iter()).chain(p.discard_pile.iter())
                    .filter(|c| c.id.is_strike_card())
                    .count() as i32
                    + 1;
                let base = 6;
                let per = if upgraded { 3 } else { 2 };
                let dmg = calc_dmg(base + per * n_strike, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::SecondWind => {
                let mut cards_to_exhaust = Vec::new();
                p.hand.retain(|c| {
                    if c.id.card_type() != CardType::Attack {
                        cards_to_exhaust.push(*c);
                        false
                    } else {
                        true
                    }
                });
                let exhausted = cards_to_exhaust.len() as i32;
                for c in cards_to_exhaust {
                    apply_card_exhaust(p, &mut self.monsters, &mut self.rng, c);
                }
                let per_card = if upgraded { 7 } else { 5 };
                p.add_block(per_card * exhausted);
            }
            CardId::PowerThrough => {
                p.add_block(if upgraded { 20 } else { 15 });
                for _ in 0..2 {
                    let w = Card::new(CardId::Wound, false);
                    if p.hand.len() < 10 {
                        p.hand.push(w);
                    } else {
                        p.discard_pile.push(w);
                    }
                }
                p.cards_generated_step += 2;
            }
            CardId::Entrench => {
                if p.no_block == 0 && p.block > 0 {
                    p.add_direct_block(p.block);
                }
            }
            CardId::DualWield => {
                let copies = if upgraded { 2 } else { 1 };
                let candidates: Vec<usize> = p
                    .hand
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| matches!(c.id.card_type(), CardType::Attack | CardType::Power))
                    .map(|(i, _)| i)
                    .collect();
                if self.enable_interactive_combat_select && candidates.len() > 1 && p.hand.len() < 10 {
                    self.pending_select = Some(PendingCombatSelect {
                        kind: PendingCombatSelectKind::DualWieldCopy,
                        candidates,
                        draw_after: 0,
                        copy_count: copies,
                        defer_time_warp: false,
                        remaining_picks: 1,
                        can_stop_early: false,
                        discarded_so_far: 0,
                        offered_cards: Vec::new(),
                    });
                } else if let Some(&src) = p
                    .hand
                    .iter()
                    .find(|c| c.id.card_type() == CardType::Power)
                    .or_else(|| p.hand.iter().find(|c| c.id.card_type() == CardType::Attack))
                {
                    for _ in 0..copies {
                        if p.hand.len() >= 10 {
                            break;
                        }
                        p.hand.push(src);
                        p.cards_generated_step += 1;
                    }
                }
            }
            CardId::BattleTrance => {
                p.draw_cards(if upgraded { 4 } else { 3 }, &mut self.rng);
                p.no_draw_this_turn = true;
            }
            CardId::Intimidate => {
                let turns = if upgraded { 2 } else { 1 };
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        apply_debuff_with_sadistic(p, &mut self.monsters, m_idx, false, turns);
                    }
                }
            }
            CardId::Rage => {
                p.rage += if upgraded { 5 } else { 3 };
            }
            CardId::SpotWeakness => {
                if target_idx < self.monsters.len()
                    && self.monsters[target_idx].alive
                    && matches!(
                        self.monsters[target_idx].intent,
                        Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
                    )
                {
                    p.strength += if upgraded { 4 } else { 3 };
                }
            }
            CardId::Combust => {
                p.combust += if upgraded { 7 } else { 5 };
            }
            CardId::Evolve => {
                p.evolve += if upgraded { 2 } else { 1 };
            }
            CardId::FireBreathing => {
                p.fire_breathing += if upgraded { 10 } else { 6 };
            }
            CardId::Rupture => {
                p.rupture += if upgraded { 2 } else { 1 };
            }
            CardId::Berserk => {
                p.apply_vulnerable(if upgraded { 1 } else { 2 }, false);
                p.berserk += 1;
            }
            CardId::Brutality => {
                p.brutality += 1;
            }
            CardId::Feed => {
                let dmg = calc_dmg(if upgraded { 12 } else { 10 }, str_bonus, target_idx, &self.monsters, p);
                if target_idx < self.monsters.len() {
                    let is_minion = self.monsters[target_idx].is_minion_name();
                    let was_alive = self.monsters[target_idx].alive;
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                    if was_alive && !self.monsters[target_idx].alive && !self.monsters[target_idx].half_dead && !is_minion {
                        let gain = if upgraded { 4 } else { 3 };
                        p.max_hp += gain;
                        p.heal(gain);
                    }
                }
            }
            CardId::FiendFire => {
                let count = p.hand.len();
                let cards_to_exhaust: Vec<Card> = p.hand.drain(..).collect();
                for mut c in cards_to_exhaust {
                    c.cost_override = None;
                    apply_card_exhaust(p, &mut self.monsters, &mut self.rng, c);
                }
                if target_idx < self.monsters.len() && count > 0 {
                    let base_dmg = if upgraded { 10 } else { 7 };
                    let single_hit = calc_dmg(base_dmg, str_bonus, target_idx, &self.monsters, &*p);
                    let is_sharp_hide = self.monsters[target_idx].name == "TheGuardian" || self.monsters[target_idx].name == "The Guardian";
                    if is_sharp_hide && self.monsters[target_idx].alive && self.monsters[target_idx].thorns > 0 {
                        p.take_thorns_damage(self.monsters[target_idx].thorns, &mut self.rng);
                    }
                    for _ in 0..count {
                        if !self.monsters[target_idx].alive {
                            break;
                        }
                        let thorns = self.monsters[target_idx].thorns;
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, single_hit);
                        if !is_sharp_hide && thorns > 0 {
                            p.take_thorns_damage(thorns, &mut self.rng);
                        }
                    }
                }
            }
            CardId::Immolate => {
                let base = if upgraded { 28 } else { 21 };
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        let dmg = calc_dmg(base, str_bonus, m_idx, &self.monsters, p);
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, m_idx, dmg);
                    }
                }
                p.discard_pile.push(Card::new(CardId::Burn, false));
            }
            CardId::SearingBlow => {
                let dmg = calc_dmg(card.searing_blow_damage(), str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::RecklessCharge => {
                let dmg = calc_dmg(if upgraded { 10 } else { 7 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                let pos = if p.draw_pile.is_empty() {
                    0
                } else {
                    (self.rng.next_u32() as usize) % (p.draw_pile.len() + 1)
                };
                p.draw_pile.insert(pos, Card::new(CardId::Dazed, false));
            }
            CardId::Sentinel => {
                p.add_block(if upgraded { 8 } else { 5 });
                // Energy gain happens ONLY when exhausted (handled in apply_card_exhaust).
            }

            // ==================== fidelity10: real effects for cards that used to
            // hit the generic fallback (8-dmg/5-block), warping their value in
            // training. Values mirror the official A0/A1 cards. ====================
            CardId::Bludgeon => {
                let dmg = calc_dmg(if upgraded { 42 } else { 32 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Clash => {
                // Validity (all-attacks-in-hand) is enforced in valid_actions.
                let dmg = calc_dmg(if upgraded { 18 } else { 14 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Inflame => {
                p.strength += if upgraded { 3 } else { 2 };
            }
            CardId::Disarm => {
                if target_idx < self.monsters.len() && self.monsters[target_idx].alive {
                    let amt = if upgraded { 3 } else { 2 };
                    if self.monsters[target_idx].artifact > 0 {
                        self.monsters[target_idx].artifact -= 1;
                    } else {
                        self.monsters[target_idx].strength -= amt;
                        if p.sadistic_nature > 0 {
                            self.monsters[target_idx].take_non_attack_damage(p.sadistic_nature, true);
                        }
                    }
                }
            }
            CardId::Shockwave => {
                let turns = if upgraded { 5 } else { 3 };
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        apply_debuff_with_sadistic(p, &mut self.monsters, m_idx, false, turns);
                        apply_debuff_with_sadistic(p, &mut self.monsters, m_idx, true, turns);
                    }
                }
            }
            CardId::Havoc => {
                self.pending_havoc = true;
            }
            CardId::Exhume => {
                // Real: choose a non-Exhume exhausted card -> hand.
                if p.hand.len() < 10 {
                    let candidates: Vec<usize> = p
                        .exhaust_pile
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.id != CardId::Exhume)
                        .map(|(i, _)| i)
                        .collect();
                    if self.enable_interactive_combat_select && candidates.len() > 1 {
                        self.pending_select = Some(PendingCombatSelect {
                            kind: PendingCombatSelectKind::ExhumeFromExhaust,
                            candidates,
                            draw_after: 0,
                            copy_count: 0,
                            defer_time_warp: false,
                            remaining_picks: 1,
                            can_stop_early: false,
                            discarded_so_far: 0,
                            offered_cards: Vec::new(),
                        });
                    } else {
                        let pos = p
                            .exhaust_pile
                            .iter()
                            .position(|c| {
                                c.id != CardId::Exhume
                                    && !matches!(c.id.card_type(), CardType::Status | CardType::Curse)
                            })
                            .or_else(|| p.exhaust_pile.iter().position(|c| c.id != CardId::Exhume));
                        if let Some(i) = pos {
                            let c = p.exhaust_pile.remove(i);
                            p.hand.push(c);
                            p.cards_generated_step += 1;
                        }
                    }
                }
            }
            CardId::InfernalBlade => {
                if p.hand.len() < 10 {
                    let pool = [
                        CardId::Anger, CardId::BodySlam, CardId::Clash, CardId::Cleave,
                        CardId::Clothesline, CardId::Headbutt, CardId::HeavyBlade, CardId::IronWave,
                        CardId::PerfectedStrike, CardId::PommelStrike, CardId::SwordBoomerang, CardId::Thunderclap,
                        CardId::TwinStrike, CardId::WildStrike, CardId::BloodForBlood, CardId::Carnage,
                        CardId::Dropkick, CardId::Hemokinesis, CardId::Pummel, CardId::Rampage,
                        CardId::RecklessCharge, CardId::SearingBlow, CardId::SeverSoul, CardId::Uppercut,
                        CardId::Whirlwind, CardId::Bludgeon, CardId::FiendFire, CardId::Immolate,
                    ];
                    let idx = (self.rng.next_u32() as usize) % pool.len();
                    let mut c = Card::new(pool[idx], false);
                    c.cost_override = Some(0);
                    p.hand.push(c);
                    p.cards_generated_step += 1;
                }
            }
            // ---- Colorless cards obtainable via shop/events (real effects) ----
            CardId::DeepBreath => {
                if !p.discard_pile.is_empty() {
                    p.draw_pile.append(&mut p.discard_pile);
                    p.shuffle_draw_pile(&mut self.rng);
                }
                p.draw_cards(if upgraded { 2 } else { 1 }, &mut self.rng);
            }
            CardId::DramaticEntrance => {
                let base = if upgraded { 12 } else { 8 };
                for m_idx in 0..self.monsters.len() {
                    if self.monsters[m_idx].alive {
                        let dmg = calc_dmg(base, str_bonus, m_idx, &self.monsters, p);
                        apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, m_idx, dmg);
                    }
                }
            }
            CardId::SwiftStrike => {
                let dmg = calc_dmg(if upgraded { 10 } else { 7 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Slice => {
                let dmg = calc_dmg(if upgraded { 8 } else { 6 }, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Trip => {
                if upgraded {
                    for m_idx in 0..self.monsters.len() {
                        if self.monsters[m_idx].alive {
                            apply_debuff_with_sadistic(p, &mut self.monsters, m_idx, true, 2);
                        }
                    }
                } else {
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, true, 2);
                }
            }
            CardId::Blind => {
                if upgraded {
                    for m_idx in 0..self.monsters.len() {
                        if self.monsters[m_idx].alive {
                            apply_debuff_with_sadistic(p, &mut self.monsters, m_idx, false, 2);
                        }
                    }
                } else {
                    apply_debuff_with_sadistic(p, &mut self.monsters, target_idx, false, 2);
                }
            }
            CardId::GoodInstincts => {
                p.add_block(if upgraded { 9 } else { 6 });
            }
            CardId::DarkShackles => {
                if target_idx < self.monsters.len() {
                    let amt = if upgraded { 15 } else { 9 };
                    let m = &mut self.monsters[target_idx];
                    if m.artifact > 0 {
                        m.artifact -= 1;
                    } else {
                        m.strength -= amt;
                        m.shackled += amt;
                        if p.sadistic_nature > 0 && m.alive {
                            m.take_non_attack_damage(p.sadistic_nature, true);
                        }
                    }
                }
            }
            CardId::Panacea => {
                p.artifact += if upgraded { 2 } else { 1 };
            }
            CardId::MindBlast => {
                let dmg = calc_dmg(p.draw_pile.len() as i32, str_bonus, target_idx, &self.monsters, p);
                apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
            }
            CardId::Insight => {
                p.draw_cards(if upgraded { 3 } else { 2 }, &mut self.rng);
            }
            CardId::Impatience => {
                let has_attack = p.hand.iter().any(|c| c.id.card_type() == CardType::Attack);
                if !has_attack {
                    p.draw_cards(if upgraded { 3 } else { 2 }, &mut self.rng);
                }
            }
            CardId::Violence => {
                p.draw_cards(if upgraded { 4 } else { 3 }, &mut self.rng);
            }
            CardId::SecretWeapon => {
                if p.hand.len() < 10 {
                    if let Some(pos) = p.draw_pile.iter().position(|c| c.id.card_type() == CardType::Attack) {
                        let c = p.draw_pile.remove(pos);
                        p.hand.push(c);
                    }
                }
            }
            CardId::SecretTechnique => {
                if p.hand.len() < 10 {
                    if let Some(pos) = p.draw_pile.iter().position(|c| c.id.card_type() == CardType::Skill) {
                        let c = p.draw_pile.remove(pos);
                        p.hand.push(c);
                    }
                }
            }
            CardId::Purity => {
                let limit = if upgraded { 5 } else { 3 };
                if self.enable_interactive_combat_select && !p.hand.is_empty() {
                    let candidates: Vec<usize> = (0..p.hand.len()).collect();
                    let rem = limit.min(candidates.len());
                    self.pending_select = Some(PendingCombatSelect {
                        kind: PendingCombatSelectKind::ExhaustFromHand,
                        candidates,
                        draw_after: 0,
                        copy_count: 0,
                        defer_time_warp: false,
                        remaining_picks: rem,
                        can_stop_early: true,
                        discarded_so_far: 0,
                        offered_cards: Vec::new(),
                    });
                } else {
                    let mut ex_done = 0usize;
                    let mut to_ex = Vec::new();
                    p.hand.retain(|c| {
                        if ex_done < limit && matches!(c.id.card_type(), CardType::Curse | CardType::Status) {
                            to_ex.push(*c);
                            ex_done += 1;
                            false
                        } else {
                            true
                        }
                    });
                    for c in to_ex {
                        apply_card_exhaust(p, &mut self.monsters, &mut self.rng, c);
                    }
                }
            }
            CardId::Discovery => {
                if p.hand.len() < 10 {
                    let mut offered: Vec<Card> = Vec::with_capacity(3);
                    let mut guard = 0usize;
                    while offered.len() < 3 && guard < 32 {
                        guard += 1;
                        let cid = DEAD_BRANCH_POOL[(self.rng.next_u32() as usize) % DEAD_BRANCH_POOL.len()];
                        if !offered.iter().any(|c| c.id == cid) {
                            offered.push(Card::new(cid, false));
                        }
                    }
                    if !offered.is_empty() {
                        if self.enable_interactive_combat_select {
                            self.pending_select = Some(PendingCombatSelect {
                                kind: PendingCombatSelectKind::DiscoveryPick,
                                candidates: (0..offered.len()).collect(),
                                draw_after: 0,
                                copy_count: 1, // Discovery card makes the picked card cost 0 this turn
                                defer_time_warp: false,
                                remaining_picks: 1,
                                can_stop_early: false,
                                discarded_so_far: 0,
                                offered_cards: offered,
                            });
                        } else {
                            let mut pick = offered.iter().copied().max_by_key(|c| c.id.cost(false)).unwrap_or(offered[0]);
                            pick.cost_override = Some(0);
                            p.hand.push(pick);
                            p.cards_generated_step += 1;
                        }
                    }
                }
            }
            CardId::Enlightenment => {
                for i in 0..p.hand.len() {
                    let eff = p.card_effective_cost(&p.hand[i]);
                    if eff > 1 {
                        let c = &mut p.hand[i];
                        if upgraded {
                            if let Some(oc) = c.cost_override {
                                if oc > 1 {
                                    c.cost_override = Some(1);
                                }
                            }
                            c.combat_cost_override = Some(1);
                        } else {
                            c.cost_override = Some(1);
                        }
                    }
                }
            }
            CardId::Forethought => {
                if !p.hand.is_empty() {
                    if self.enable_interactive_combat_select && (upgraded || p.hand.len() > 1) {
                        let candidates: Vec<usize> = (0..p.hand.len()).collect();
                        let rem = if upgraded { candidates.len() } else { 1 };
                        self.pending_select = Some(PendingCombatSelect {
                            kind: PendingCombatSelectKind::PutHandOnDrawBottomFreeOnce,
                            candidates,
                            draw_after: 0,
                            copy_count: 0,
                            defer_time_warp: false,
                            remaining_picks: rem,
                            can_stop_early: upgraded,
                            discarded_so_far: 0,
                            offered_cards: Vec::new(),
                        });
                    } else if let Some(pick) = p.hand.iter().enumerate()
                        .filter(|(_, c)| !matches!(c.id.card_type(), CardType::Curse | CardType::Status))
                        .max_by_key(|(idx, c)| (p.card_effective_cost(c), *idx))
                        .map(|(idx, _)| idx)
                    {
                        let mut c = p.hand.remove(pick);
                        let base_pos = c.combat_cost_override.map_or_else(|| c.id.cost(c.upgraded), |v| v as i32) > 0;
                        c.cost_override = None;
                        if base_pos {
                            c.free_once = true;
                        }
                        p.draw_pile.insert(0, c);
                    }
                }
            }
            CardId::JackOfAllTrades => {
                let count = if upgraded { 2 } else { 1 };
                for _ in 0..count {
                    if p.hand.len() >= 10 {
                        break;
                    }
                    let cid = COLORLESS_GEN_POOL[(self.rng.next_u32() as usize) % COLORLESS_GEN_POOL.len()];
                    p.hand.push(Card::new(cid, false));
                    p.cards_generated_step += 1;
                }
            }
            CardId::Madness => {
                let candidates: Vec<usize> = p.hand.iter().enumerate()
                    .filter(|(_, c)| p.card_effective_cost(c) > 0)
                    .map(|(idx, _)| idx)
                    .collect();
                if !candidates.is_empty() {
                    let pick = candidates[(self.rng.next_u32() as usize) % candidates.len()];
                    p.hand[pick].cost_override = None;
                    p.hand[pick].combat_cost_override = Some(0);
                }
            }
            CardId::Metamorphosis => {
                let count = if upgraded { 5 } else { 3 };
                for _ in 0..count {
                    let mut atk = CardId::Strike_R;
                    for _ in 0..16 {
                        let cand = DEAD_BRANCH_POOL[(self.rng.next_u32() as usize) % DEAD_BRANCH_POOL.len()];
                        if cand.card_type() == CardType::Attack {
                            atk = cand;
                            break;
                        }
                    }
                    let mut c = Card::new(atk, false);
                    c.combat_cost_override = Some(0);
                    let pos = (self.rng.next_u32() as usize) % (p.draw_pile.len() + 1);
                    p.draw_pile.insert(pos, c);
                }
            }
            CardId::Chrysalis => {
                let count = if upgraded { 5 } else { 3 };
                for _ in 0..count {
                    let mut skl = CardId::ShrugItOff;
                    for _ in 0..16 {
                        let cand = DEAD_BRANCH_POOL[(self.rng.next_u32() as usize) % DEAD_BRANCH_POOL.len()];
                        if cand.card_type() == CardType::Skill {
                            skl = cand;
                            break;
                        }
                    }
                    let mut c = Card::new(skl, false);
                    c.combat_cost_override = Some(0);
                    let pos = (self.rng.next_u32() as usize) % (p.draw_pile.len() + 1);
                    p.draw_pile.insert(pos, c);
                }
            }
            CardId::Transmutation => {
                let n = x_cost.max(0);
                for _ in 0..n {
                    if p.hand.len() >= 10 {
                        break;
                    }
                    let cid = COLORLESS_GEN_POOL[(self.rng.next_u32() as usize) % COLORLESS_GEN_POOL.len()];
                    let mut c = Card::new(cid, upgraded);
                    c.cost_override = Some(0);
                    p.hand.push(c);
                    p.cards_generated_step += 1;
                }
            }
            CardId::TheBomb => {
                p.pending_bombs.push((3, if upgraded { 50 } else { 40 }));
            }
            CardId::Magnetism => {
                p.magnetism += 1;
            }
            CardId::Mayhem => {
                p.mayhem += 1;
            }
            CardId::Panache => {
                p.panache_damage += if upgraded { 14 } else { 10 };
            }
            CardId::SadisticNature => {
                p.sadistic_nature += if upgraded { 7 } else { 5 };
            }

            // General fallback for unmodeled cards
            _ => {
                if card.id.card_type() == CardType::Attack {
                    let dmg = calc_dmg(if upgraded { 12 } else { 8 }, str_bonus, target_idx, &self.monsters, p);
                    apply_attack_hit(p, &mut self.monsters, &mut deferred_monster_blk, target_idx, dmg);
                }
            }
        }

        if !wm_hps.is_empty() {
            let player_hp = self.player.current_hp;
            for &(idx, prev_hp) in &wm_hps {
                if idx < self.monsters.len()
                    && self.monsters[idx].alive
                    && self.monsters[idx].current_hp < prev_hp
                {
                    self.monsters[idx].roll_intent(player_hp, &mut self.rng);
                }
            }
        }

        // Deferred hooks resolved here where both the RNG and the monster list
        // are reachable (Fire Breathing hits; Evolve draws; Juggernaut block-dmg).
        self.flush_player_triggers();

        // Thorns / Sharp Hide: attacks played against monsters with thorns > 0
        // reflect thorns damage to the player. Damage type is THORNS (unaffected by player Vulnerable).
        // Note: Sharp Hide (The Guardian) triggers onUseCard (1 hit per attack card),
        // whereas true Thorns (Spiker) triggers onAttacked (per damage hit).
        if card.id.card_type() == CardType::Attack {
            match card.id {
                CardId::Cleave | CardId::Reaper | CardId::Immolate | CardId::Thunderclap => {
                    for m in self.monsters.iter() {
                        if m.alive && m.thorns > 0 {
                            let refl = m.thorns;
                            self.player.take_thorns_damage(refl, &mut self.rng);
                        }
                    }
                }
                CardId::Whirlwind
                | CardId::SwordBoomerang
                | CardId::TwinStrike
                | CardId::Pummel
                | CardId::FiendFire => {
                    // Thorns / Sharp Hide damage is handled inline per hit inside execute_card
                }
                _ => {
                    if target_idx < self.monsters.len() && self.monsters[target_idx].thorns > 0 {
                        let m = &self.monsters[target_idx];
                        let refl = m.thorns;
                        self.player.take_thorns_damage(refl, &mut self.rng);
                    }
                }
            }
        }

        // Flush deferred Curl Up / Malleable block after all hits of this card execution resolve.
        for (m_idx, blk) in deferred_monster_blk {
            if m_idx < self.monsters.len() && self.monsters[m_idx].alive {
                self.monsters[m_idx].block += blk;
            }
        }
    }

    pub fn end_player_turn(&mut self) {
        if self.player.no_block > 0 {
            self.player.no_block -= 1;
        }

        // Relics & Powers before end-turn cards (STS callEndOfTurnActions: applyEndOfTurnRelics, applyEndOfTurnPreCardPowers)
        // Orichalcum (fidelity Aug 2026): gain 6 Block at end of turn if unblocked.
        if (self.player.has_relic("Orichalcum") || self.player.has_relic("Orichalcum")) && self.player.block == 0 {
            self.player.add_direct_block(6);
        }
        if self.player.metallicize > 0 {
            self.player.add_direct_block(self.player.metallicize);
        }
        if self.player.plated_armor > 0 {
            self.player.add_direct_block(self.player.plated_armor);
        }
        if self.player.frost_orbs > 0 {
            let blk = (2 + self.player.focus).max(0) * self.player.frost_orbs;
            self.player.add_direct_block(blk);
        }
        self.flush_player_triggers();

        // Regret: while in hand, lose 1 HP per card in hand at end of turn
        let regret_count = self.player.hand.iter().filter(|c| c.id == CardId::Regret).count();
        if regret_count > 0 {
            let loss = (regret_count * self.player.hand.len()) as i32;
            self.player.lose_hp_from_card(loss);
        }

        // Decay: while in hand, take 2 damage at end of turn per Decay (Decay.java: DamageType.THORNS, blocked by block)
        let decay_count = self.player.hand.iter().filter(|c| c.id == CardId::Decay).count();
        if decay_count > 0 {
            self.player.take_thorns_damage((decay_count * 2) as i32, &mut self.rng);
        }

        // Count Doubt & Shame while cards are still in hand; debuffs will be applied after end-of-round decrement
        let doubt_count = self.player.hand.iter().filter(|c| c.id == CardId::Doubt).count();
        let shame_count = self.player.hand.iter().filter(|c| c.id == CardId::Shame).count();

        if !self.player.retain_hand {
            let hand_cards: Vec<Card> = self.player.hand.drain(..).collect();
            for mut c in hand_cards {
                c.cost_override = None;
                if c.id.is_ethereal(c.upgraded) {
                    self.trigger_exhaust_card(c);
                } else if c.id == CardId::Burn {
                    let burn_dmg = if c.upgraded { 4 } else { 2 };
                    // Burn.java: DamageType.THORNS (absorbed by block first)
                    self.player.take_thorns_damage(burn_dmg, &mut self.rng);
                    self.player.discard_pile.push(c);
                } else {
                    self.player.discard_pile.push(c);
                }
            }
        } else {
            // retain_hand (e.g. Runic Pyramid): Ethereal exhausts, Burn deals damage and stays
            let mut burn_damage = 0;
            let is_confused = self.player.confused || self.player.has_relic("SneckoEye") || self.player.has_relic("Snecko Eye");
            let mut ethereal_to_exhaust = Vec::new();
            self.player.hand.retain_mut(|c| {
                if !is_confused {
                    c.cost_override = None;
                }
                if c.id.is_ethereal(c.upgraded) {
                    ethereal_to_exhaust.push(*c);
                    false
                } else if c.id == CardId::Burn {
                    burn_damage += if c.upgraded { 4 } else { 2 };
                    true
                } else {
                    true
                }
            });
            for c in ethereal_to_exhaust {
                self.trigger_exhaust_card(c);
            }
            if burn_damage > 0 {
                // Burn.java: DamageType.THORNS (absorbed by block first)
                self.player.take_thorns_damage(burn_damage, &mut self.rng);
            }
        }

        // Powers and triggers at end of turn (STS: applyEndOfTurnTriggers)
        // Regeneration: heals at end of player turn (RegenPower.atEndOfTurn)
        if self.player.regen > 0 {
            self.player.heal(self.player.regen);
            self.player.regen -= 1;
        }

        // Entangled debuff clears at player end of turn (EntanglePower.atEndOfTurn)
        self.player.entangled = false;

        // Stone Calendar: deal 52 AOE damage at the end of Turn 7
        if self.turn == 7 && (self.player.has_relic("StoneCalendar") || self.player.has_relic("Stone Calendar")) {
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.take_damage(52);
                }
            }
        }

        // Flex / Speed Potion: temporary stat loss is a debuff gated by Artifact.
        if self.player.flex_loss > 0 {
            if !self.player.consume_artifact_or_debuff() {
                self.player.strength -= self.player.flex_loss;
            }
            self.player.flex_loss = 0;
        }
        if self.player.dex_loss > 0 {
            if !self.player.consume_artifact_or_debuff() {
                self.player.dexterity -= self.player.dex_loss;
            }
            self.player.dex_loss = 0;
        }

        // Constricted: deals X thorns damage at end of player turn (blocked by block first)
        if self.player.constricted > 0 {
            self.player.take_thorns_damage(self.player.constricted, &mut self.rng);
        }
        if self.player.combust > 0 {
            self.player.lose_hp_from_card(1);
            let dmg = self.player.combust;
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.take_non_attack_damage(dmg, true);
                }
            }
        }
        if self.player.omega_damage > 0 {
            let dmg = self.player.omega_damage;
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.take_non_attack_damage(dmg, true);
                }
            }
        }
        if !self.player.pending_bombs.is_empty() {
            let mut next_bombs = SmallVec::<[(u8, i32); 4]>::new();
            let bombs = std::mem::take(&mut self.player.pending_bombs);
            for (turns, dmg) in bombs {
                if turns <= 1 {
                    for m in self.monsters.iter_mut() {
                        if m.alive {
                            m.take_non_attack_damage(dmg, true);
                        }
                    }
                } else {
                    next_bombs.push((turns - 1, dmg));
                }
            }
            self.player.pending_bombs = next_bombs;
        }

        // Defect Orbs End of Turn Passives
        if self.player.lightning_orbs > 0 {
            let hits = self.player.lightning_orbs;
            let dmg = (3 + self.player.focus).max(1);
            for _ in 0..hits {
                if self.player.electrodynamics {
                    for m in self.monsters.iter_mut() {
                        if m.alive {
                            m.take_damage(dmg);
                        }
                    }
                } else {
                    let living: Vec<usize> = self.monsters.iter().enumerate().filter(|(_, m)| m.alive).map(|(i, _)| i).collect();
                    if !living.is_empty() {
                        let tgt = living[(self.rng.next_u32() as usize) % living.len()];
                        self.monsters[tgt].take_damage(dmg);
                    }
                }
            }
        }
        for dark in self.player.dark_orbs.iter_mut() {
            *dark += (6 + self.player.focus).max(1);
        }

        // Poison tick on monsters
        for m in self.monsters.iter_mut() {
            if m.alive && m.poison > 0 {
                m.take_non_attack_damage(m.poison, false);
                m.poison -= 1;
            }
        }

        // Corpse explosion AOE trigger on any newly dead monsters
        let corpse_exploders: Vec<i32> = self.monsters.iter_mut().filter_map(|m| {
            if !m.alive && m.corpse_explosion {
                m.corpse_explosion = false;
                Some(m.max_hp)
            } else {
                None
            }
        }).collect();

        for exp_dmg in corpse_exploders {
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.take_non_attack_damage(exp_dmg, true);
                }
            }
        }


        for m in self.monsters.iter_mut() {
            if m.invincible_max > 0 {
                m.invincible = m.invincible_max;
            }
        }

        let split_armed_before_turn: Vec<bool> = self.monsters.iter().map(|m| {
            m.alive
                && (m.move_idx == 3 || m.current_hp <= m.max_hp / 2)
                && (m.name == "SlimeBoss" || m.name == "AcidSlime_L" || m.name == "SpikeSlime_L")
        }).collect();

        self.run_monster_turn();

        // Check for SlimeBoss and Large Slime split mechanism (only if armed BEFORE monster attack / Flame Barrier)
        let mut split_boss_hp = 0;
        let mut spawn_m_slimes = Vec::new();
        for (idx, m) in self.monsters.iter_mut().enumerate() {
            let armed = split_armed_before_turn.get(idx).copied().unwrap_or(false);
            if m.alive && armed && m.name == "SlimeBoss" && (m.current_hp <= m.max_hp / 2 || m.move_idx == 3) {
                split_boss_hp = m.current_hp;
                m.alive = false;
            } else if m.alive && armed && (m.name == "AcidSlime_L" || m.name == "SpikeSlime_L") && (m.current_hp <= m.max_hp / 2 || m.move_idx == 3) {
                let split_hp = m.current_hp;
                m.alive = false;
                let m_name = if m.name == "AcidSlime_L" { "AcidSlime_M" } else { "SpikeSlime_M" };
                spawn_m_slimes.push((m_name, split_hp));
            }
        }
        if split_boss_hp > 0 {
            // Exact SlimeBoss Split: [SpikeSlime_L, AcidSlime_L], exact boss current HP (no max_hp clamp).
            for spawn_name in ["SpikeSlime_L", "AcidSlime_L"] {
                let mut s = Monster::new_with_ascension(spawn_name, 1.0, self.ascension_level, &mut self.rng);
                s.current_hp = split_boss_hp;
                s.max_hp = split_boss_hp;
                self.monsters.push(s);
            }
        }
        for (spawn_name, split_hp) in spawn_m_slimes {
            for _ in 0..2 {
                let active_count = self.monsters.iter().filter(|x| x.alive || x.half_dead).count();
                if active_count < 5 {
                    let mut s = Monster::new_with_ascension(spawn_name, 1.0, self.ascension_level, &mut self.rng);
                    s.current_hp = split_hp;
                    s.max_hp = split_hp;
                    self.monsters.push(s);
                }
            }
        }

        self.check_game_over();

        if !self.is_terminal() {
            // IntangiblePlayerPower.atEndOfRound() decrements at end of round,
            // before turn-start relics (like Incense Burner) trigger!
            if self.player.intangible > 0 {
                self.player.intangible -= 1;
            }
            // End of round: player debuffs (Vulnerable, Weak, Frail) decrement strictly AFTER
            // monsters have executed their turns (matching VulnerablePower.atEndOfRound,
            // WeakPower.atEndOfRound, FrailPower.atEndOfRound in Slay the Spire decompiled source).
            if self.player.vulnerable_just_applied {
                self.player.vulnerable_just_applied = false;
            } else if self.player.vulnerable > 0 {
                self.player.vulnerable -= 1;
            }
            if self.player.weak_just_applied {
                self.player.weak_just_applied = false;
            } else if self.player.weak > 0 {
                self.player.weak -= 1;
            }
            if self.player.frail_just_applied {
                self.player.frail_just_applied = false;
            } else if self.player.frail > 0 {
                self.player.frail -= 1;
            }
            if self.player.draw_reduction_just_applied {
                self.player.draw_reduction_just_applied = false;
            } else if self.player.draw_reduction > 0 {
                self.player.draw_reduction -= 1;
            }
            // Doubt & Shame debuffs applied for next round (respecting Ginger / Turnip / Artifact)
            for _ in 0..doubt_count {
                self.player.apply_weak(1, false);
            }
            for _ in 0..shame_count {
                self.player.apply_frail(1, false);
            }

            self.turn += 1;
            if !self.player.barricade && self.player.blur <= 0 {
                if self.player.has_relic("Calipers") || self.player.has_relic("calipers") {
                    self.player.block = (self.player.block - 15).max(0);
                } else {
                    self.player.block = 0;
                }
            }
            if self.player.blur > 0 {
                self.player.blur -= 1;
            }

            // Energy recharge: Ice Cream retains unspent energy
            if self.player.has_relic("IceCream") || self.player.has_relic("Ice Cream") {
                self.player.energy += self.player.max_energy;
            } else {
                self.player.energy = self.player.max_energy;
            }
            if self.player.energized > 0 {
                self.player.energy += self.player.energized;
                self.player.energized = 0;
            }

            // Self-Forming Clay: gain block accumulated from HP loss on previous turn
            if self.player.self_forming_clay_block > 0 {
                self.player.add_direct_block(self.player.self_forming_clay_block);
                self.player.self_forming_clay_block = 0;
            }

            // HornCleat: Turn 2 +14 Block
            if self.turn == 2 && (self.player.has_relic("HornCleat") || self.player.has_relic("Horn Cleat")) {
                self.player.add_direct_block(14);
            }

            // CaptainsWheel: Turn 3 +18 Block
            if self.turn == 3 && (self.player.has_relic("CaptainsWheel") || self.player.has_relic("Captain's Wheel")) {
                self.player.add_direct_block(18);
            }

            // IncenseBurner: every 6 turns gain 1 Intangible (persistent counter)
            if self.player.has_relic("IncenseBurner") || self.player.has_relic("Incense Burner") {
                self.player.incense_burner_counter += 1;
                if self.player.incense_burner_counter == 6 {
                    self.player.incense_burner_counter = 0;
                    self.player.intangible += 1;
                }
            }

            // Necronomicon resets each turn
            self.player.necronomicon_active = true;

            // Pocketwatch: if 3 or fewer cards played on previous turn, draw 3 extra cards
            let pocketwatch_draw = (self.player.has_relic("Pocketwatch") || self.player.has_relic("Pocket Watch"))
                && self.player.cards_played_this_turn <= 3
                && self.turn > 1;

            if self.player.plasma_orbs > 0 {
                self.player.energy += self.player.plasma_orbs;
            }
            self.player.flame_barrier = 0;
            self.player.echo_form_used_this_turn = 0;

            if self.player.stance == Stance::Divinity {
                self.player.stance = Stance::None;
            }

            if self.player.has_relic("Brimstone") {
                self.player.strength += 2;
                for m in self.monsters.iter_mut() {
                    if m.alive {
                        m.strength += 1;
                    }
                }
            }
            if self.player.has_relic("HappyFlower") || self.player.has_relic("Happy Flower") {
                self.player.happy_flower_counter += 1;
                if self.player.happy_flower_counter == 3 {
                    self.player.happy_flower_counter = 0;
                    self.player.energy += 1;
                }
            }
            if (self.player.has_relic("ArtOfWar") || self.player.has_relic("Art of War"))
                && self.turn > 1
                && self.player.attacks_played_this_turn == 0
            {
                self.player.energy += 1;
            }
            // Mercury Hourglass: at the start of your turn, deal 3 damage to ALL enemies.
            if self.player.has_relic("MercuryHourglass") || self.player.has_relic("Mercury Hourglass") {
                for m in self.monsters.iter_mut() {
                    if m.alive {
                        m.take_non_attack_damage(3, true);
                    }
                }
            }

            self.player.attacks_played_this_turn = 0;
            self.player.skills_played_this_turn = 0;
            self.player.cards_played_this_turn = 0;
            self.player.played_types_this_turn = 0;
            self.player.panache_count = 0;
            // Per-turn power resets/triggers (fidelity Aug 2026 / Epoch 6 fixes)
            self.player.rage = 0;
            self.player.no_draw_this_turn = false;
            if self.player.berserk > 0 {
                self.player.energy += self.player.berserk;
            }

            if self.player.demon_form > 0 {
                self.player.strength += self.player.demon_form;
            }
            if self.player.ritual > 0 {
                self.player.strength += self.player.ritual;
            }

            let mut draw_count: i32 = 5;
            if pocketwatch_draw {
                draw_count += 3;
            }
            if self.player.has_relic("SneckoEye") || self.player.has_relic("Snecko Eye") {
                draw_count += 2;
            }
            if self.player.draw_card_next_turn > 0 {
                draw_count += self.player.draw_card_next_turn;
                self.player.draw_card_next_turn = 0;
            }
            if self.player.draw_reduction > 0 {
                draw_count = (draw_count - self.player.draw_reduction).max(0);
            }
            self.player.draw_cards(draw_count as usize, &mut self.rng);
            if self.player.brutality > 0 {
                let b = self.player.brutality;
                self.player.draw_cards(b as usize, &mut self.rng);
                self.player.lose_hp_from_card(b);
            }
            if self.player.magnetism > 0 {
                for _ in 0..self.player.magnetism {
                    if self.player.hand.len() >= 10 {
                        break;
                    }
                    let cid = COLORLESS_GEN_POOL[(self.rng.next_u32() as usize) % COLORLESS_GEN_POOL.len()];
                    self.player.hand.push(Card::new(cid, false));
                    self.player.cards_generated_step += 1;
                }
            }
            self.flush_player_triggers();
            if self.player.mayhem > 0 && !self.is_terminal() {
                self.pending_mayhem += self.player.mayhem as usize;
                self.flush_mayhem_triggers();
            }
        }
    }

    pub fn run_monster_turn(&mut self) {
        // Monster block clears at the start of monster turn for all monsters without Barricade (MonsterGroup.applyPreTurnLogic)
        for m in self.monsters.iter_mut() {
            if m.alive && !m.barricade {
                m.block = 0;
            }
        }

        let mut dazed_to_add = 0;
        let mut dazed_draw_to_add = 0;
        let mut slimed_to_add = 0;
        let mut burn_to_add = 0;
        let mut burn_draw_to_add = 0;
        let mut burn_top_draw_to_add = 0;
        let mut burn_upgraded_to_add = 0;
        let mut wound_to_add = 0;
        let mut void_draw_to_add = 0;
        let mut hexaghost_upgrade_burns = false;
        // Pending ally-wide effects collected during the turn (applied after the loop)
        let mut ally_str_buff = 0i32;
        let mut ally_heal = 0i32;
        let mut ally_block_buff = 0i32;
        let mut ally_plated_armor = 0i32;
        let mut leader_minion_block = 0i32;
        let mut single_ally_block_buf: Vec<(usize, i32)> = Vec::new();
        let mut collector_spawn = false;
        let mut collector_revived = false;
        let mut automaton_spawn = false;
        let mut reptomancer_summoned = false;
        let mut gremlin_leader_summon = false;
        let mut bronze_automaton_block = 0i32;
        let mut explosive_dmg = 0i32;
        let mut current_living = self.monsters.iter().filter(|m| m.alive).count();
        let initial_alive_gremlins = self.monsters.iter()
            .filter(|o| o.alive && o.name.starts_with("Gremlin") && o.name != "GremlinLeader")
            .count();
        let alive_daggers = self.monsters.iter()
            .filter(|o| o.alive && o.name == "Dagger")
            .count();
        let current_missing_hp: i32 = self.monsters.iter().filter(|m| m.alive).map(|m| (m.max_hp - m.current_hp).max(0)).sum();

        for (m_idx, m) in self.monsters.iter_mut().enumerate() {
            m.slot_idx = m_idx;
            m.player_constricted = self.player.constricted > 0;
            m.can_spawn_dagger = alive_daggers <= 3;
            if !m.alive {
                continue;
            }
            let locked_before_attack = m.intent_locked_midturn;
            if locked_before_attack {
                m.intent_locked_midturn = false;
            }
            let this_healer_heal = (m.name == "Healer" || m.name == "Mystic")
                && m.intent == Intent::Buff
                && m.move_idx == 2;
            let this_leader_summon = m.name == "GremlinLeader"
                && (m.move_idx == 10 || m.move_idx == 2 || m.intent == Intent::Unknown);

            if m.name == "TheCollector" && m.move_idx == 1 {
                collector_spawn = true;
            }
            if m.name == "TheCollector" && (m.move_idx == 5 || m.move_idx == 55) {
                collector_revived = true;
                m.move_idx = 55;
            }
            if m.name == "BronzeAutomaton" && (m.move_idx == crate::monster::AUTO_SPAWN_ORBS || m.intent == Intent::Unknown) {
                automaton_spawn = true;
            }
            if m.name == "Reptomancer" && (m.intent == Intent::Unknown || m.move_idx == 2) {
                reptomancer_summoned = true;
            }
            if this_leader_summon {
                gremlin_leader_summon = true;
            }
            if m.name == "BronzeOrb" && (m.intent == Intent::Defend || m.move_idx == crate::monster::AUTO_ORB_SUPPORT) {
                bronze_automaton_block += crate::monster::AUTO_ORB_SUPPORT_BLOCK;
            }
            if m.name == "BronzeOrb" && (m.move_idx == crate::monster::AUTO_ORB_STASIS || m.intent == Intent::Debuff) && m.stasis_card.is_none() {
                let rarity_val = |id: CardId| -> i32 {
                    if crate::full_run::REWARD_RARE.contains(&id) {
                        2
                    } else if crate::full_run::REWARD_UNCOMMON.contains(&id) {
                        1
                    } else {
                        0
                    }
                };
                let mut best_target: Option<(u8, usize, (i32, i32))> = None;
                if !self.player.draw_pile.is_empty() {
                    for (idx, c) in self.player.draw_pile.iter().enumerate() {
                        let score = (rarity_val(c.id), c.eff_cost());
                        if best_target.as_ref().map_or(true, |(_, _, s)| score > *s) {
                            best_target = Some((0, idx, score));
                        }
                    }
                } else if !self.player.discard_pile.is_empty() {
                    for (idx, c) in self.player.discard_pile.iter().enumerate() {
                        let score = (rarity_val(c.id), c.eff_cost());
                        if best_target.as_ref().map_or(true, |(_, _, s)| score > *s) {
                            best_target = Some((1, idx, score));
                        }
                    }
                }
                if let Some((pile, idx, _)) = best_target {
                    let stolen = match pile {
                        0 => self.player.draw_pile.remove(idx),
                        _ => self.player.discard_pile.remove(idx),
                    };
                    m.stasis_card = Some(stolen);
                    m.has_stasis_power = true;
                    m.used_stasis = true; // BronzeOrb.java: Stasis is a one-shot steal
                }
            }

            let mut attack_damage_last_hit: i32 = 0;
            match m.intent {
                Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff => {
                    // Hexaghost Strengthen and GremlinLeader Encourage are non-damaging intents.
                    if !(m.name == "Hexaghost" && m.intent == Intent::AttackBuff && m.intent_damage == 0)
                        && !(m.name == "GremlinLeader" && (m.intent_damage == 0 || m.intent == Intent::AttackDefend))
                    {
                        let hits = m.intent_hits.max(1);
                        for _ in 0..hits {
                            let mut dmg_f = (m.intent_damage + m.strength).max(0) as f32;
                            if m.weak > 0 {
                                dmg_f *= 0.75;
                            }
                            if current_living > 1
                                && (m.name == "SpireShield" || m.name == "SpireSpear")
                                && m_idx != self.player.player_facing
                            {
                                dmg_f *= 1.5;
                            }
                            if self.player.vulnerable > 0 {
                                dmg_f *= 1.5;
                            }
                            if self.player.stance == crate::player::Stance::Wrath {
                                dmg_f *= 2.0;
                            }
                            let dmg = dmg_f.floor() as i32;
                            attack_damage_last_hit = dmg;
                            let player_hp_before = self.player.current_hp;
                            let unblocked = self.player.take_damage_direct(dmg, &mut self.rng);
                            // Shelled Parasite VampireDamageAction: heals strictly equal to unblocked damage dealt to player HP
                            if (m.name == "Shelled Parasite" || m.name == "ShelledParasite") && m.intent == Intent::AttackBuff && unblocked > 0 {
                                let heal_amt = unblocked.min(player_hp_before);
                                m.current_hp = (m.current_hp + heal_amt).min(m.max_hp);
                            }
                            let was_alive = m.alive;
                            if self.player.flame_barrier > 0 {
                                m.take_non_attack_damage(self.player.flame_barrier, true);
                            }
                            if self.player.thorns > 0 {
                                m.take_non_attack_damage(self.player.thorns, true);
                            }
                            if was_alive && !m.alive {
                                current_living = current_living.saturating_sub(1);
                            }
                            if m.painful_stabs && unblocked > 0 {
                                wound_to_add += 1;
                            }
                            if !m.alive {
                                break;
                            }
                        }
                        if m.intent_slimed > 0 {
                            slimed_to_add += m.intent_slimed;
                        }
                    }
                }
                _ => {}
            }

            // Dagger suicides after its 2nd turn (Explode 25). Exploder/Transient use m.explosive / m.fading below.
            if m.name == "Dagger" && m.turn >= 1 {
                m.alive = false;
                m.current_hp = 0;
                continue;
            }

            let m_name = m.name.clone();

            // =================================================================
            // Monster Buff/Debuff intent execution (desktop-1.0.jar ground truth).
            // =================================================================
            if m.intent == Intent::Buff || (m_name == "Champ" && m.move_idx == CHAMP_ANGER) {
                match m_name.as_str() {
                    "Cultist" => {
                        m.ritual = if m.ascension_level >= 17 {
                            5
                        } else if m.ascension_level >= 2 {
                            4
                        } else {
                            3
                        };
                        m.ritual_skip_first = true;
                    }
                    "GremlinNob" => {
                        m.enrage = if m.ascension_level >= 18 { 3 } else { 2 };
                    }
                    "JawWorm" | "FungiBeast" => {
                        m.strength += if m.ascension_level >= 17 {
                            5
                        } else if m.ascension_level >= 2 {
                            4
                        } else {
                            3
                        };
                    }
                    "LouseNormal" => {
                        m.strength += if m.ascension_level >= 17 { 4 } else { 3 };
                    }
                    "Darkling" => {
                        // A17+ Harden (move_idx == 2) adds +2 Strength; skip dead-wait (move_idx == 5).
                        if m.ascension_level >= 17 && m.move_idx == 2 {
                            m.strength += 2;
                        }
                    }
                    "Maw" => {
                        m.strength += if m.ascension_level >= 17 { 5 } else { 3 };
                    }
                    "Hexaghost" => {
                        if m.move_idx == 3 {
                            m.strength += if m.ascension_level >= 19 { 3 } else { 2 };
                        }
                    }
                    "BronzeAutomaton" => {
                        m.strength += if m.ascension_level >= 4 { 4 } else { AUTO_BOOST_STR };
                    }
                    "Byrd" => {
                        if m.last_move == 6 || m.move_idx == 6 {
                            m.strength += 1; // Caw
                        }
                    }
                    // Champ takeTurn: Defensive Stance (2) / Gloat (5) / Anger (7)
                    // Decompiled Champ.java: forgeAmt 5/6/7 (A0/A9/A19); strAmt 2/3/4 (A0/A4/A19).
                    "Champ" => {
                        if m.move_idx == CHAMP_DEFENSIVE_STANCE {
                            let forge_amt = if m.ascension_level >= 19 {
                                7
                            } else if m.ascension_level >= 9 {
                                6
                            } else {
                                CHAMP_FORGE_AMT
                            };
                            m.metallicize += forge_amt;
                        } else if m.move_idx == CHAMP_GLOAT {
                            let str_amt = if m.ascension_level >= 19 {
                                4
                            } else if m.ascension_level >= 4 {
                                3
                            } else {
                                CHAMP_STR_AMT
                            };
                            m.strength += str_amt;
                        } else if m.move_idx == CHAMP_ANGER {
                            m.vulnerable = 0;
                            m.weak = 0;
                            m.poison = 0;
                            m.shackled = 0;
                            if m.strength < 0 {
                                m.strength = 0;
                            }
                            let anger_str = if m.ascension_level >= 19 {
                                12
                            } else if m.ascension_level >= 4 {
                                9
                            } else {
                                CHAMP_ANGER_STR_AMT
                            };
                            m.strength += anger_str;
                        }
                    }
                    "Spiker" => {
                        m.charge_count += 1;
                        m.thorns += 2;
                    }
                    "TheCollector" => {
                        ally_str_buff += if m.ascension_level >= 19 {
                            5
                        } else if m.ascension_level >= 4 {
                            4
                        } else {
                            3
                        };
                    }
                    "Donu" => ally_str_buff += 3,
                    "SpireSpear" => ally_str_buff += 2,
                    "Healer" | "Mystic" => {
                        if this_healer_heal {
                            ally_heal += if m.ascension_level >= 17 { 20 } else { 16 };
                        } else {
                            ally_str_buff += if m.ascension_level >= 17 {
                                4
                            } else if m.ascension_level >= 2 {
                                3
                            } else {
                                2
                            };
                        }
                    }
                    "CorruptHeart" => {
                        m.strength = m.strength.max(0) + 2;
                        let buff_idx = (m.turn / 3).saturating_sub(1);
                        match buff_idx {
                            0 => m.artifact += 2,
                            1 => m.beat_of_death += 1,
                            2 => m.painful_stabs = true,
                            3 => m.strength += 10,
                            _ => m.strength += 50,
                        }
                    }
                    _ => {}
                }
            }
            if m_name == "GremlinLeader" && (m.intent == Intent::Buff || m.intent == Intent::AttackDefend) {
                ally_str_buff += if m.ascension_level >= 18 {
                    5
                } else if m.ascension_level >= 3 {
                    4
                } else {
                    3
                };
                leader_minion_block += if m.ascension_level >= 18 { 10 } else { 6 };
            }
            if m_name == "Deca" && (m.intent == Intent::Defend || m.intent == Intent::Buff) {
                ally_block_buff += 16;
                if m.ascension_level >= 19 {
                    ally_plated_armor += 3;
                }
            }
            if m_name == "Centurion" && m.intent == Intent::Defend && current_living > 1 {
                let blk = if m.ascension_level >= 17 { 20 } else { 15 };
                single_ally_block_buf.push((m_idx, blk));
            }
            if m_name == "GremlinTsundere" && m.intent == Intent::Defend && current_living > 1 {
                let blk = if m.ascension_level >= 17 {
                    11
                } else if m.ascension_level >= 7 {
                    8
                } else {
                    7
                };
                single_ally_block_buf.push((m_idx, blk));
            }
            if m_name == "SpireShield" && m.intent == Intent::Defend {
                ally_block_buff += 30;
            }
            // Legacy AttackBuff Hexaghost Strengthen safeguard
            if m_name == "Hexaghost" && m.intent == Intent::AttackBuff && m.intent_damage == 0 {
                m.strength += if m.ascension_level >= 19 { 3 } else { 2 };
            }

            // --- Player-side debuffs (Debuff intents) ---
            if m.intent == Intent::Debuff {
                match m_name.as_str() {
                    "LouseDefensive" => self.player.apply_weak(2, true),
                    "SlaverRed" => {
                        if self.player.artifact > 0 {
                            self.player.artifact -= 1;
                        } else {
                            self.player.entangled = true;
                        }
                    }
                    "SlaverBlue" => {}
                    "Champ" => {
                        self.player.apply_weak(2, true);
                        self.player.apply_vulnerable(2, true);
                    }
                    "Lagavulin" => {
                        let amt = if m.ascension_level >= 18 { 2 } else { 1 };
                        if !self.player.consume_artifact_or_debuff() {
                            self.player.dexterity -= amt;
                        }
                        if !self.player.consume_artifact_or_debuff() {
                            self.player.strength -= amt;
                        }
                    }
                    "SnakePlant" => {
                        self.player.apply_frail(2, true);
                        self.player.apply_weak(2, true);
                    }
                    "Maw" => {
                        let dur = if m.ascension_level >= 17 { 5 } else { 3 };
                        self.player.apply_weak(dur, true);
                        self.player.apply_frail(dur, true);
                    }
                    "TheCollector" => {
                        let dur = if m.ascension_level >= 19 { 5 } else { 3 };
                        self.player.apply_weak(dur, true);
                        self.player.apply_vulnerable(dur, true);
                        self.player.apply_frail(dur, true);
                    }
                    "GiantHead" => self.player.apply_weak(1, true),
                    "SpireGrowth" => {
                        if m.move_idx == 2 && !self.player.consume_artifact_or_debuff() {
                            self.player.constricted += if m.ascension_level >= 17 { 12 } else { 10 };
                        }
                    }
                    "WrithingMass" => {
                        if m.move_idx == 4 {
                            m.charge_count = 1;
                            self.parasite_added = true;
                        }
                    }
                    "CorruptHeart" => {
                        self.player.apply_vulnerable(2, true);
                        self.player.apply_weak(2, true);
                        self.player.apply_frail(2, true);
                        for id in [CardId::Dazed, CardId::Slimed, CardId::Wound, CardId::Burn, CardId::Void] {
                            let pos = if self.player.draw_pile.is_empty() {
                                0
                            } else {
                                (self.rng.next_u32() as usize) % (self.player.draw_pile.len() + 1)
                            };
                            self.player.draw_pile.insert(pos, Card::new(id, false));
                        }
                    }
                    "Snecko" => {
                        if self.player.artifact > 0 {
                            self.player.artifact -= 1;
                        } else {
                            self.player.confused = true;
                        }
                    }
                    "BanditBear" => {
                        let dur = if m.ascension_level >= 17 { 4 } else { 2 };
                        if self.player.artifact > 0 {
                            self.player.artifact -= 1;
                        } else {
                            self.player.dexterity -= dur;
                        }
                    }
                    _ => {}
                }
            }
            if m_name == "TheGuardian" && m.intent == Intent::Debuff && m.intent_damage == 0 {
                self.player.apply_weak(2, true);
                self.player.apply_vulnerable(2, true);
            }
            if m_name == "TheGuardian" && m.intent == Intent::Buff && m.move_idx == 2 {
                m.thorns = if m.ascension_level >= 19 { 4 } else { 3 };
            }
            if m_name == "TheGuardian" && m.intent == Intent::AttackBuff {
                m.block = 0;
                m.move_idx = 0;
                m.hex_orb_count = 3;
                m.thorns = 0;
                m.damage_since_act = 0;
            }
            if m_name == "TimeEater" && m.intent == Intent::Debuff {
                self.player.apply_vulnerable(1, true);
                self.player.apply_weak(1, true);
                if m.ascension_level >= 19 {
                    self.player.apply_frail(1, true);
                }
            }
            if m.intent == Intent::Debuff {
                match m_name.as_str() {
                    "AcidSlime_L" => self.player.apply_weak(2, true),
                    "AcidSlime_M" | "AcidSlime_S" => self.player.apply_weak(1, true),
                    "SpikeSlime_L" => self.player.apply_frail(if m.ascension_level >= 17 { 3 } else { 2 }, true),
                    "SpikeSlime_M" | "SpikeSlime_S" => self.player.apply_frail(1, true),
                    _ => {}
                }
            }

            // --- On-hit debuffs (AttackDebuff companions) ---
            if m.intent == Intent::AttackDebuff {
                match m_name.as_str() {
                    "GremlinNob" => self.player.apply_vulnerable(2, true),
                    "SlaverRed" => self.player.apply_vulnerable(if m.ascension_level >= 17 { 2 } else { 1 }, true),
                    "SlaverBlue" => self.player.apply_weak(if m.ascension_level >= 17 { 2 } else { 1 }, true),
                    "GremlinFat" => {
                        self.player.apply_weak(1, true);
                        if m.ascension_level >= 17 {
                            self.player.apply_frail(1, true);
                        }
                    }
                    "Snecko" => {
                        if m.ascension_level >= 17 {
                            self.player.apply_weak(2, true);
                        }
                        self.player.apply_vulnerable(2, true);
                    }
                    "Shelled Parasite" | "ShelledParasite" => self.player.apply_frail(2, true),
                    "Healer" | "Mystic" => self.player.apply_frail(2, true),
                    "Reptomancer" => self.player.apply_weak(1, true),
                    "Chosen" => self.player.apply_vulnerable(2, true),
                    "SphericGuardian" => self.player.apply_frail(5, true),
                    "SpireShield" => {
                        if !self.player.consume_artifact_or_debuff() {
                            self.player.strength -= 1;
                        }
                    }
                    "BanditLeader" => self.player.apply_weak(if m.ascension_level >= 17 { 3 } else { 2 }, true),
                    "TimeEater" => {
                        self.player.apply_draw_reduction(1, true);
                        if m.ascension_level >= 19 {
                            slimed_to_add += 2;
                        }
                    }
                    "WrithingMass" => {
                        self.player.apply_weak(2, true);
                        self.player.apply_vulnerable(2, true);
                    }
                    _ => {}
                }
            }
            if m_name == "Champ" && m.intent == Intent::AttackDebuff {
                self.player.apply_frail(2, true);
                self.player.apply_vulnerable(2, true);
            }
            if m_name == "Chosen" && m.intent == Intent::Debuff {
                if m.move_idx == 4 {
                    if !self.player.consume_artifact_or_debuff() {
                        self.player.hex = true;
                    }
                } else {
                    self.player.apply_weak(3, true);
                    m.strength += 3;
                }
            }

            // Monster status card generation across all acts
            if m.name.starts_with("Sentry") && m.intent == Intent::Debuff {
                dazed_to_add += if m.ascension_level >= 18 { 3 } else { 2 };
            } else if m.name == "Repulsor" && m.intent == Intent::Debuff {
                dazed_draw_to_add += 2;
            } else if m.name == "Deca" && m.intent == Intent::AttackDebuff {
                dazed_to_add += 2;
            } else if m.name == "SlimeBoss" && m.intent == Intent::Debuff {
                slimed_to_add += if m.ascension_level >= 19 { 5 } else { 3 };
            } else if m.name == "Taskmaster" {
                wound_to_add += if m.ascension_level >= 18 {
                    3
                } else if m.ascension_level >= 3 {
                    2
                } else {
                    1
                };
                if m.ascension_level >= 18 {
                    m.strength += 1;
                }
            } else if m.name == "Dagger" && m.turn == 0 {
                wound_to_add += 1;
            } else if m.name == "OrbWalker" && m.intent == Intent::AttackDebuff {
                burn_to_add += 1;
                burn_draw_to_add += 1;
            } else if m.name == "SpireSpear" && m.intent == Intent::AttackDebuff {
                if m.ascension_level >= 18 {
                    burn_top_draw_to_add += 2;
                } else {
                    burn_to_add += 2;
                }
            } else if m.name == "Nemesis" && m.intent == Intent::Debuff {
                burn_to_add += if m.ascension_level >= 18 { 5 } else { 3 };
            } else if m.name == "AwakenedOne" && m.intent == Intent::AttackDebuff {
                void_draw_to_add += 1;
            } else if m.name == "Hexaghost" {
                if m.move_idx == 6 || (m.intent == Intent::AttackDebuff && m.intent_damage <= 3 && m.intent_hits == 6) {
                    m.burn_upgraded = true;
                    hexaghost_upgrade_burns = true;
                    burn_upgraded_to_add += 3;
                } else if m.intent == Intent::AttackDebuff {
                    let n = if m.ascension_level >= 19 { 2 } else { 1 };
                    if m.burn_upgraded {
                        burn_upgraded_to_add += n;
                    } else {
                        burn_to_add += n;
                    }
                }
            }

            if m.name == "TimeEater" && (m.move_idx == 5 || m.move_idx == 1) {
                m.current_hp = m.max_hp / 2;
                m.vulnerable = 0;
                m.weak = 0;
                m.poison = 0;
                if m.strength < 0 {
                    m.strength = 0;
                }
                m.shackled = 0;
                m.move_idx = 2;
            }

            if m.metallicize > 0 {
                m.block += m.metallicize;
            }
            if m.plated_armor > 0 {
                m.block += m.plated_armor;
            }
            if m.regen > 0 {
                m.current_hp = (m.current_hp + m.regen).min(m.max_hp);
            }
            if (m.name == "SnakePlant" || m.name == "WrithingMass") && m.malleable > 0 {
                m.malleable = 3;
            }

            if m.name == "SpireShield" && m.move_idx == 3 && m.ascension_level < 18 {
                m.block += attack_damage_last_hit.max(0);
            } else if m.intent_block > 0 {
                if (m.name == "Centurion" || m.name == "GremlinTsundere") && current_living > 1 {
                    // Protect allies instead of self
                } else if m.name == "GremlinLeader" {
                    // Gives block to minions, not to itself
                } else {
                    m.block += m.intent_block;
                }
            }
            // Looter / Mugger Escape execution: leaves the fight
            if (m.name == "Looter" || m.name == "Mugger") && m.move_idx == 3 {
                m.alive = false;
                continue;
            }
            if m.shackled > 0 {
                m.strength += m.shackled;
                m.shackled = 0;
            }
            if m.fading > 0 {
                m.fading -= 1;
                if m.fading == 0 {
                    m.current_hp = 0;
                    m.alive = false;
                    continue;
                }
            }
            if m.explosive > 0 {
                m.explosive -= 1;
                if m.explosive == 0 {
                    explosive_dmg += 30;
                    m.current_hp = 0;
                    m.alive = false;
                    continue;
                }
            }
            if m.ritual > 0 {
                if m.ritual_skip_first {
                    m.ritual_skip_first = false;
                } else {
                    m.strength += m.ritual;
                }
            }
            if m.strength_up > 0 {
                m.strength += m.strength_up;
            }
            m.slow = 0;
            if m.vulnerable > 0 {
                m.vulnerable -= 1;
            }
            if m.weak > 0 {
                m.weak -= 1;
            }
            if m.name == "GremlinLeader" {
                m.num_alive_minions = initial_alive_gremlins;
            } else {
                m.num_alive_minions = current_living;
            }
            m.missing_ally_hp = current_missing_hp;
            let newly_locked = !locked_before_attack && m.intent_locked_midturn;
            m.turn += 1;
            if !newly_locked && !this_healer_heal && !this_leader_summon {
                m.roll_intent(self.player.current_hp, &mut self.rng);
            }
        }

        if explosive_dmg > 0 {
            self.player.take_thorns_damage(explosive_dmg, &mut self.rng);
        }

        // TheCollector Spawn execution: Turn 1 spawn 2 TorchHeads (TheCollector.java: initialSpawn)
        if collector_spawn {
            let torch_head_count = self.monsters.iter().filter(|m| m.name == "TorchHead").count();
            if torch_head_count == 0 {
                let mut th1 = Monster::new_with_ascension("TorchHead", 1.0, self.ascension_level, &mut self.rng);
                th1.block = 0;
                th1.is_minion = true;
                th1.intent = Intent::Attack;
                th1.intent_damage = 7;
                th1.intent_hits = 1;
                th1.turn = 0;

                let mut th2 = Monster::new_with_ascension("TorchHead", 1.0, self.ascension_level, &mut self.rng);
                th2.block = 0;
                th2.is_minion = true;
                th2.intent = Intent::Attack;
                th2.intent_damage = 7;
                th2.intent_hits = 1;
                th2.turn = 0;

                if let Some(col_idx) = self.monsters.iter().position(|m| m.name == "TheCollector") {
                    self.monsters.insert(col_idx, th2);
                    self.monsters.insert(col_idx, th1);
                } else {
                    self.monsters.push(th1);
                    self.monsters.push(th2);
                }
            }
        }

        // BronzeAutomaton Spawn execution: Turn 1 spawn 2 BronzeOrbs
        if automaton_spawn {
            let orb_count = self.monsters.iter().filter(|m| m.name == "BronzeOrb").count();
            if orb_count == 0 {
                let mut orb1 = Monster::new_unrolled_with_ascension("BronzeOrb", 1.0, self.ascension_level, &mut self.rng);
                orb1.block = 0;
                orb1.is_minion = true;
                orb1.used_stasis = false;
                orb1.last_move = 255;
                orb1.second_last_move = 255;
                orb1.move_idx = 0;
                orb1.turn = 1;
                orb1.roll_intent(self.player.current_hp, &mut self.rng);

                let mut orb2 = Monster::new_unrolled_with_ascension("BronzeOrb", 1.0, self.ascension_level, &mut self.rng);
                orb2.block = 0;
                orb2.is_minion = true;
                orb2.used_stasis = false;
                orb2.last_move = 255;
                orb2.second_last_move = 255;
                orb2.move_idx = 0;
                orb2.turn = 1;
                orb2.roll_intent(self.player.current_hp, &mut self.rng);

                if let Some(auto_idx) = self.monsters.iter().position(|m| m.name == "BronzeAutomaton") {
                    self.monsters.insert(auto_idx, orb1);
                    self.monsters.insert(auto_idx + 2, orb2);
                } else {
                    self.monsters.push(orb1);
                    self.monsters.push(orb2);
                }
            }
        }

        // TheCollector Revive execution: restore dead TorchHeads with exact rolled HP & dmg 7
        if collector_revived {
            for other in self.monsters.iter_mut() {
                if other.name == "TorchHead" && !other.alive {
                    other.alive = true;
                    other.is_minion = true;
                    let hp = if self.ascension_level >= 9 {
                        40 + (self.rng.next_u32() % 6) as i32
                    } else {
                        38 + (self.rng.next_u32() % 3) as i32
                    };
                    other.current_hp = hp;
                    other.max_hp = hp;
                    other.block = 0;
                    other.intent = Intent::Attack;
                    other.intent_damage = 7;
                    other.intent_hits = 1;
                    other.move_idx = 1;
                    other.turn = 0;
                    other.strength = 0;
                    other.vulnerable = 0;
                    other.weak = 0;
                    other.poison = 0;
                    other.metallicize = 0;
                    other.plated_armor = 0;
                    other.thorns = 0;
                    other.artifact = 0;
                    other.shackled = 0;
                    other.talk_to_the_hand = 0;
                    other.lock_on = 0;
                    other.corpse_explosion = false;
                }
            }
        }

        // Reptomancer Summon execution: 1 dagger (<A18) or 2 daggers (A18+) up to max 4 alive
        if reptomancer_summoned {
            let spawn_limit = if self.ascension_level >= 18 { 2 } else { 1 };
            for _ in 0..spawn_limit {
                let alive_daggers = self.monsters.iter().filter(|m| m.name == "Dagger" && m.alive).count();
                if alive_daggers >= 4 {
                    break;
                }
                let mut revived = false;
                for other in self.monsters.iter_mut() {
                    if other.name == "Dagger" && !other.alive {
                        other.alive = true;
                        other.is_minion = true;
                        let hp = 20 + (self.rng.next_u32() % 6) as i32;
                        other.current_hp = hp;
                        other.max_hp = hp;
                        other.block = 0;
                        other.strength = 0;
                        other.vulnerable = 0;
                        other.weak = 0;
                        other.poison = 0;
                        other.metallicize = 0;
                        other.plated_armor = 0;
                        other.thorns = 0;
                        other.artifact = 0;
                        other.shackled = 0;
                        other.talk_to_the_hand = 0;
                        other.lock_on = 0;
                        other.corpse_explosion = false;
                        other.angry = 0;
                        other.malleable = 0;
                        other.intent = Intent::AttackDebuff;
                        other.intent_damage = 9;
                        other.intent_hits = 1;
                        other.move_idx = 0;
                        other.turn = 0;
                        revived = true;
                        break;
                    }
                }
                if !revived && self.monsters.iter().filter(|m| m.name == "Dagger").count() < 4 {
                    let mut d = Monster::new_with_ascension("Dagger", 1.0, self.ascension_level, &mut self.rng);
                    d.is_minion = true;
                    d.intent = Intent::AttackDebuff;
                    d.intent_damage = 9;
                    d.intent_hits = 1;
                    d.move_idx = 0;
                    d.turn = 0;
                    self.monsters.push(d);
                }
            }
        }

        // Apply ally-wide buffs collected this turn
        if ally_str_buff != 0 {
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.strength += ally_str_buff;
                }
            }
        }
        if ally_heal > 0 {
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.current_hp = (m.current_hp + ally_heal).min(m.max_hp);
                }
            }
            let post_missing_hp: i32 = self.monsters.iter().filter(|m| m.alive).map(|m| (m.max_hp - m.current_hp).max(0)).sum();
            for m in self.monsters.iter_mut() {
                if m.alive && (m.name == "Healer" || m.name == "Mystic") {
                    m.missing_ally_hp = post_missing_hp;
                    if m.move_idx == 2 && !m.intent_locked_midturn {
                        m.roll_intent(self.player.current_hp, &mut self.rng);
                    }
                }
            }
        }
        if ally_plated_armor > 0 {
            for m in self.monsters.iter_mut() {
                if m.alive {
                    m.plated_armor += ally_plated_armor;
                }
            }
        }
        if ally_block_buff > 0 {
            for m in self.monsters.iter_mut() {
                if m.alive && m.name != "Deca" && m.name != "GremlinLeader" && m.name != "SpireShield" && m.name != "Centurion" && m.name != "GremlinTsundere" {
                    m.block += ally_block_buff;
                }
            }
        }
        if leader_minion_block > 0 {
            for m in self.monsters.iter_mut() {
                if m.alive && (m.is_minion || (m.name.starts_with("Gremlin") && m.name != "GremlinLeader")) {
                    m.block += leader_minion_block;
                }
            }
        }
        for (src_idx, blk) in single_ally_block_buf {
            let candidates: Vec<usize> = self.monsters.iter().enumerate()
                .filter(|&(i, ref o)| o.alive && i != src_idx)
                .map(|(i, _)| i)
                .collect();
            let tgt = if !candidates.is_empty() {
                candidates[(self.rng.next_u32() as usize) % candidates.len()]
            } else {
                src_idx
            };
            if tgt < self.monsters.len() && self.monsters[tgt].alive {
                self.monsters[tgt].block += blk;
            }
        }

        // Support Beam: apply collected block to Bronze Automaton
        if bronze_automaton_block > 0 {
            for m in self.monsters.iter_mut() {
                if m.alive && m.name == "BronzeAutomaton" {
                    m.block += bronze_automaton_block;
                }
            }
        }

        // Gremlin Leader Summon execution: spawn/revive gremlins into vacant slots
        if gremlin_leader_summon {
            let gremlin_pool = [
                "GremlinWarrior", "GremlinWarrior",
                "GremlinThief", "GremlinThief",
                "GremlinFat", "GremlinFat",
                "GremlinTsundere", "GremlinWizard",
            ];
            let alive_minions = self.monsters.iter()
                .filter(|o| o.alive && o.name.starts_with("Gremlin") && o.name != "GremlinLeader")
                .count();
            let needed = 3usize.saturating_sub(alive_minions).min(2);
            let mut summoned = 0;
            for other in self.monsters.iter_mut() {
                if summoned >= needed {
                    break;
                }
                if other.name.starts_with("Gremlin") && other.name != "GremlinLeader" && !other.alive {
                    let pick = gremlin_pool[(self.rng.next_u32() as usize) % gremlin_pool.len()];
                    let mut new_g = Monster::new_with_ascension(pick, 1.0, self.ascension_level, &mut self.rng);
                    new_g.is_minion = true;
                    new_g.turn = 0;
                    *other = new_g;
                    summoned += 1;
                }
            }
            while summoned < needed && self.monsters.len() < 4 {
                let pick = gremlin_pool[(self.rng.next_u32() as usize) % gremlin_pool.len()];
                let mut new_g = Monster::new_with_ascension(pick, 1.0, self.ascension_level, &mut self.rng);
                new_g.is_minion = true;
                new_g.turn = 0;
                self.monsters.push(new_g);
                summoned += 1;
            }
        }

        // Darklings round-end reincarnation check: wait turn Buff -> revive at 50% HP
        let any_darkling_alive = self.monsters.iter().any(|m| m.name == "Darkling" && m.alive);
        for m in self.monsters.iter_mut() {
            if m.name == "Darkling" && m.half_dead {
                if m.reincarnation_turns > 0 {
                    m.reincarnation_turns -= 1;
                }
                if m.reincarnation_turns == 0 && any_darkling_alive {
                    m.alive = true;
                    m.half_dead = false;
                    m.current_hp = m.max_hp / 2;
                    m.roll_intent(self.player.current_hp, &mut self.rng);
                } else if m.reincarnation_turns == 1 && any_darkling_alive {
                    m.intent = Intent::Buff;
                    m.move_idx = 5;
                    m.intent_damage = 0;
                    m.intent_hits = 0;
                    m.intent_block = 0;
                }
            }
        }

        // Awakened One round-end rebirth check: revive in Phase 2, clearing move history
        for m in self.monsters.iter_mut() {
            if m.name == "AwakenedOne" && m.half_dead {
                m.alive = true;
                m.half_dead = false;
                m.current_hp = m.max_hp;
                m.phase2 = true;
                m.unawakened = false;
                m.last_move = 255;
                m.second_last_move = 255;
                m.move_idx = 5;
                m.roll_intent(self.player.current_hp, &mut self.rng);
            }
        }

        // Update GremlinLeader / TheCollector / Reptomancer / slot metadata after spawns/revivals
        if gremlin_leader_summon {
            let alive_gremlins = self.monsters.iter()
                .filter(|o| o.alive && o.name.starts_with("Gremlin") && o.name != "GremlinLeader")
                .count();
            for m in self.monsters.iter_mut() {
                if m.alive && m.name == "GremlinLeader" {
                    m.num_alive_minions = alive_gremlins;
                    m.roll_intent(self.player.current_hp, &mut self.rng);
                }
            }
        }
        let alive_torchheads = self.monsters.iter().filter(|o| o.alive && o.name == "TorchHead").count();
        let post_alive_daggers = self.monsters.iter().filter(|o| o.alive && o.name == "Dagger").count();
        for (idx, m) in self.monsters.iter_mut().enumerate() {
            m.slot_idx = idx;
            m.can_spawn_dagger = post_alive_daggers <= 3;
            m.player_constricted = self.player.constricted > 0;
            if m.name == "TheCollector" {
                m.num_alive_minions = alive_torchheads;
                if collector_spawn || collector_revived {
                    // Refresh next turn's isMinionDead check cleanly
                }
            }
        }

        if hexaghost_upgrade_burns {
            for c in self.player.discard_pile.iter_mut() {
                if c.id == CardId::Burn {
                    c.upgraded = true;
                }
            }
            for c in self.player.draw_pile.iter_mut() {
                if c.id == CardId::Burn {
                    c.upgraded = true;
                }
            }
        }
        for _ in 0..dazed_to_add {
            self.player.discard_pile.push(Card::new(CardId::Dazed, false));
        }
        for _ in 0..dazed_draw_to_add {
            let pos = if self.player.draw_pile.is_empty() {
                0
            } else {
                (self.rng.next_u32() as usize) % (self.player.draw_pile.len() + 1)
            };
            self.player.draw_pile.insert(pos, Card::new(CardId::Dazed, false));
        }
        for _ in 0..slimed_to_add {
            self.player.discard_pile.push(Card::new(CardId::Slimed, false));
        }
        for _ in 0..burn_to_add {
            self.player.discard_pile.push(Card::new(CardId::Burn, false));
        }
        for _ in 0..burn_upgraded_to_add {
            self.player.discard_pile.push(Card::new(CardId::Burn, true));
        }
        for _ in 0..burn_draw_to_add {
            let pos = if self.player.draw_pile.is_empty() {
                0
            } else {
                (self.rng.next_u32() as usize) % (self.player.draw_pile.len() + 1)
            };
            self.player.draw_pile.insert(pos, Card::new(CardId::Burn, false));
        }
        for _ in 0..burn_top_draw_to_add {
            self.player.draw_pile.push(Card::new(CardId::Burn, false));
        }
        for _ in 0..wound_to_add {
            self.player.discard_pile.push(Card::new(CardId::Wound, false));
        }
        for _ in 0..void_draw_to_add {
            let pos = if self.player.draw_pile.is_empty() {
                0
            } else {
                (self.rng.next_u32() as usize) % (self.player.draw_pile.len() + 1)
            };
            self.player.draw_pile.insert(pos, Card::new(CardId::Void, false));
        }
    }

    pub fn player_facing(&self) -> usize {
        self.player.player_facing
    }

    pub fn set_player_facing(&mut self, facing: usize) {
        self.player.player_facing = facing;
        self.refresh_surrounded_powers();
    }

    pub fn refresh_surrounded_powers(&mut self) {
        let living_count = self.monsters.iter().filter(|m| m.alive).count();
        let has_ss = self.monsters.iter().any(|m| m.alive && (m.name == "SpireShield" || m.name == "SpireSpear"));
        let is_surr = living_count > 1 && has_ss;
        self.player.surrounded = is_surr;
        let facing = self.player.player_facing;
        for (idx, m) in self.monsters.iter_mut().enumerate() {
            m.back_attack = is_surr && m.alive && (m.name == "SpireShield" || m.name == "SpireSpear") && idx != facing;
        }
    }

    pub fn num_alive_minions(&self) -> usize {
        self.monsters.iter()
            .filter(|m| m.alive && (m.name.starts_with("Gremlin") && m.name != "GremlinLeader" || m.name == "TorchHead" || m.name == "Dagger" || m.name == "BronzeOrb"))
            .count()
    }

    pub fn check_game_over(&mut self) {
        if self.player.current_hp <= 0 {
            self.defeat = true;
        } else {
            // Fungi Beast on death applies 2 Vulnerable to player
            for m in self.monsters.iter_mut() {
                if !m.alive && m.spore_cloud > 0 {
                    let amount = m.spore_cloud;
                    m.spore_cloud = 0;
                    self.player.apply_vulnerable(amount, true);
                }
            }

            // Bronze Orb on death returns stasis card to player hand/discard
            for m in self.monsters.iter_mut() {
                if m.name == "BronzeOrb" && !m.alive {
                    m.has_stasis_power = false;
                    if let Some(card) = m.stasis_card.take() {
                        if self.player.hand.len() < 10 {
                            self.player.hand.push(card);
                        } else {
                            self.player.discard_pile.push(card);
                        }
                    }
                }
            }

            // GremlinLeader.die(): surviving gremlins immediately escape
            let has_gremlin_leader = self.monsters.iter().any(|m| m.name == "GremlinLeader");
            let gl_alive = self.monsters.iter().any(|m| m.name == "GremlinLeader" && m.alive);
            if has_gremlin_leader && !gl_alive {
                for m in self.monsters.iter_mut() {
                    if m.name != "GremlinLeader" && m.name.starts_with("Gremlin") && m.alive {
                        m.alive = false;
                        m.current_hp = 0;
                    }
                }
            }
            // AwakenedOne.die() Phase 2: surviving Cultists escape
            let has_ao = self.monsters.iter().any(|m| m.name == "AwakenedOne");
            let ao_present = self.monsters.iter().any(|m| m.name == "AwakenedOne" && (m.alive || m.half_dead));
            if has_ao && !ao_present {
                for m in self.monsters.iter_mut() {
                    if m.name == "Cultist" && m.alive {
                        m.alive = false;
                        m.current_hp = 0;
                    }
                }
            }
            // When Reptomancer dies, all remaining Daggers suicide (Reptomancer.java:151)
            let has_repto = self.monsters.iter().any(|m| m.name == "Reptomancer");
            let repto_alive = self.monsters.iter().any(|m| m.name == "Reptomancer" && m.alive);
            if has_repto && !repto_alive {
                for m in self.monsters.iter_mut() {
                    if m.name == "Dagger" && m.alive {
                        m.alive = false;
                        m.current_hp = 0;
                    }
                }
            }
            // When TheCollector dies, all remaining TorchHeads die (TheCollector.java:226)
            let has_collector = self.monsters.iter().any(|m| m.name == "TheCollector");
            let collector_alive = self.monsters.iter().any(|m| m.name == "TheCollector" && m.alive);
            if has_collector && !collector_alive {
                for m in self.monsters.iter_mut() {
                    if m.name == "TorchHead" && m.alive {
                        m.alive = false;
                        m.current_hp = 0;
                    }
                }
            }

            // When BronzeAutomaton dies, all remaining BronzeOrbs die (BronzeAutomaton.java:175)
            let has_auto = self.monsters.iter().any(|m| m.name == "BronzeAutomaton");
            let auto_alive = self.monsters.iter().any(|m| m.name == "BronzeAutomaton" && m.alive);
            if has_auto && !auto_alive {
                for m in self.monsters.iter_mut() {
                    if m.name == "BronzeOrb" && m.alive {
                        m.alive = false;
                        m.current_hp = 0;
                    }
                }
            }

            // Darklings resurrection cycle: combat victory occurs ONLY when all Darklings are dead simultaneously
            let darkling_count = self.monsters.iter().filter(|m| m.name == "Darkling").count();
            if darkling_count > 0 {
                let any_darkling_alive = self.monsters.iter().any(|m| m.name == "Darkling" && m.alive);
                if !any_darkling_alive {
                    for m in self.monsters.iter_mut() {
                        if m.name == "Darkling" {
                            m.half_dead = false;
                        }
                    }
                }
            }

            self.refresh_surrounded_powers();
            if self.monsters.iter().all(|m| !m.alive && !m.half_dead) {
                self.victory = true;
            }
        }
    }

    pub fn is_terminal(&self) -> bool {
        self.victory || self.defeat || self.player.current_hp <= 0 || self.monsters.iter().all(|m| !m.alive && !m.half_dead)
    }

    pub fn encode_state(&self, obs: &mut [f32; OBS_DIM]) {
        obs.fill(0.0);

        // 1. Global Context Features (0..96)
        obs[0] = self.player.current_hp as f32 / self.player.max_hp as f32;
        obs[1] = self.player.energy as f32 / 5.0;
        obs[2] = self.player.block as f32 / 100.0;
        obs[3] = self.player.strength as f32 / 20.0;
        obs[4] = self.player.dexterity as f32 / 20.0;
        obs[5] = self.player.vulnerable as f32 / 5.0;
        obs[6] = self.player.weak as f32 / 5.0;
        obs[7] = self.player.frail as f32 / 5.0;
        obs[8] = if self.player.barricade { 1.0 } else { 0.0 };
        obs[9] = self.player.demon_form as f32 / 5.0;
        obs[10] = self.player.feel_no_pain as f32 / 5.0;
        obs[11] = self.player.dark_embrace as f32 / 3.0;
        obs[12] = if self.player.corruption { 1.0 } else { 0.0 };
        obs[13] = self.player.intangible as f32 / 3.0;
        obs[14] = self.player.focus as f32 / 10.0;
        obs[15] = self.player.lightning_orbs as f32 / 5.0;
        obs[16] = self.player.frost_orbs as f32 / 5.0;
        obs[17] = self.player.mantra as f32 / 10.0;
        obs[18] = match self.player.stance {
            Stance::None => 0.0,
            Stance::Calm => 0.33,
            Stance::Wrath => 0.66,
            Stance::Divinity => 1.0,
        };

        // Potion features (19..24 reserved for 5 slots)
        for i in 0..self.player.potions.len().min(5) {
            obs[19 + i] = crate::player::encode_potion_val(self.player.potions[i]);
        }

        // Opportunity cost features (24..25)
        obs[24] = if self.is_hard_or_boss { 1.0 } else { 0.0 };
        obs[25] = self.floors_to_boss;

        // Core player defensive/status counters (26..32) — previously unused zero slots
        obs[26] = (self.player.artifact as f32 / 5.0).clamp(0.0, 2.0);
        obs[27] = (self.player.buffer as f32 / 3.0).clamp(0.0, 2.0);
        obs[28] = (self.player.thorns as f32 / 10.0).clamp(0.0, 2.0);
        obs[29] = (self.player.metallicize as f32 / 10.0).clamp(0.0, 2.0);
        obs[30] = (self.player.plated_armor as f32 / 10.0).clamp(0.0, 2.0);
        obs[31] = if self.player.entangled { 1.0 } else { 0.0 };

        // Relics multi-hot (32..64)
        crate::player::encode_relics(&self.player.relics, &mut obs[32..64]);

        // Active-cycle deck stats pooling (64..96) — excludes exhausted cards
        let mut active_deck: SmallVec<[Card; 64]> = SmallVec::new();
        active_deck.extend_from_slice(&self.player.draw_pile);
        active_deck.extend_from_slice(&self.player.hand);
        active_deck.extend_from_slice(&self.player.discard_pile);
        crate::player::encode_deck_stats(&active_deck, self.player.max_hp, 0, self.player.relics.len(), self.player.corruption, &mut obs[64..96]);

        // 2. Hand Card Tokens (96..176: 10 cards x 8 floats)
        let mut hand_offset = 96;
        for c in self.player.hand.iter().take(10) {
            obs[hand_offset] = (c.id as u16 as f32) / 367.0;
            // fidelity12 cost parity: effective costForTurn — Corruption turns
            // Skills into 0-cost (matches the Java battle encoder). fidelity13:
            // an injected per-card override (Snecko/discounts/Setup/Madness)
            // wins outright.
            let eff_cost = if self.player.corruption && c.id.card_type() == CardType::Skill {
                0
            } else {
                self.player.card_effective_cost(c).max(0)
            };
            obs[hand_offset + 1] = eff_cost as f32 / 5.0;
            obs[hand_offset + 2] = if c.upgraded { 1.0 } else { 0.0 };
            match c.id.card_type() {
                CardType::Attack => obs[hand_offset + 3] = 1.0,
                CardType::Skill => obs[hand_offset + 4] = 1.0,
                CardType::Power => obs[hand_offset + 5] = 1.0,
                _ => obs[hand_offset + 6] = 1.0,
            }
            obs[hand_offset + 7] = 1.0; // Valid card flag
            hand_offset += 8;
        }

        // 3. Monster Entity Tokens (256..456: 4 monsters x 50 floats)
        // Region 176..256 (card slots 10..19) is always zero in battle: the hand
        // never exceeds 10 cards; those slots carry the deck window in macro obs.
        // RunicDome (fidelity Aug 2026): real game hides enemy intents; the obs
        // intent features stay zero so training matches deployment.
        let hide_intent = self.hides_enemy_intents();
        let current_living = self.monsters.iter().filter(|m| m.alive).count();
        let mut monster_offset = 256;
        let mut monster_slot = 0usize;
        for (m_idx, m) in self.monsters.iter().enumerate().filter(|(_, m)| m.alive).take(4) {
            obs[488 + monster_slot] = ((m.current_hp.max(0) as f32).ln_1p() / 7.0).clamp(0.0, 1.5);
            monster_slot += 1;
            obs[monster_offset] = (m.get_monster_id() as f32) / 64.0;
            obs[monster_offset + 1] = 1.0; // Alive flag
            m.encode_monster_buffs(&mut obs[monster_offset + 2..monster_offset + 42]);
            if m.time_warp {
                obs[monster_offset + 2 + 3] = (self.time_warp_count as f32 / 12.0).clamp(0.0, 1.0);
            }
            obs[monster_offset + 42] = m.current_hp as f32 / m.max_hp.max(1) as f32;
            obs[monster_offset + 43] = m.block as f32 / 50.0;
            if !hide_intent {
                // intent_damage stores the raw base value; live Strength is folded in here
                // for attack intents only (non-attack intents encode zero damage), so the
                // feature matches what the monster will actually deal this turn.
                // (Mirrored by the Java StateEncoder obs[44] fix.)
                let is_atk_intent = matches!(
                    m.intent,
                    Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
                );
                let mut intent_dmg = if is_atk_intent {
                    (m.intent_damage + m.strength).max(0)
                } else {
                    0
                };
                if current_living > 1
                    && (m.name == "SpireShield" || m.name == "SpireSpear")
                    && m_idx != self.player.player_facing
                {
                    intent_dmg = intent_dmg + intent_dmg / 2;
                }
                obs[monster_offset + 44] = intent_dmg as f32 / 50.0;
                let hits = if intent_dmg > 0 { m.intent_hits } else { 0 };
                obs[monster_offset + 45] = hits as f32 / 5.0;
                obs[monster_offset + 46] = if hits > 1 { 1.0 } else { 0.0 };
                obs[monster_offset + 47] = if intent_dmg > 0 { 1.0 } else { 0.0 };
                obs[monster_offset + 48] = if matches!(m.intent, Intent::Buff | Intent::AttackBuff) { 1.0 } else { 0.0 };
                obs[monster_offset + 49] = if matches!(m.intent, Intent::Debuff | Intent::AttackDebuff) { 1.0 } else { 0.0 };
            }
            monster_offset += 50;
        }

        // 4. fidelity11 explicit defensive features (456..460). Audit finding:
        // the student's BlockHigh rate was ~9% while teachers priced threats
        // explicitly; the raw ingredients (block at obs[2], per-monster intent
        // damage) require the network to SUM across monster tokens to infer
        // danger — a hard learning problem. These four features hand it the
        // already-summed defensive arithmetic:
        //   obs[456] incoming damage this turn / max HP
        //   obs[457] NET unblocked damage / max HP (the lethal excess)
        //   obs[458] lethal-this-turn flag (unblocked >= current HP)
        //   obs[459] block coverage (block / incoming, capped at 1.5)
        // RunicDome parity: intents hidden -> all four stay 0, exactly like
        // the per-monster intent slots above.
        if !hide_intent {
            let mut incoming = 0.0f32;
            // Deployment parity (audit B1): StateEncoder.java fills these
            // features from the SAME 4 monster tokens it emits above, so a
            // 5-monster fight (Act 1 slime/louse swarms) must NOT add the 5th
            // monster's damage here. The per-monster entity loop already takes
            // 4; this aggregation deliberately does the same. Verified against
            // 5,953 real obs dumps (503 affected records, e.g. real 0.1389 vs
            // uncapped sim 0.2083).
            for (m_idx, m) in self.monsters.iter().enumerate().filter(|(_, m)| m.alive).take(4) {
                let attacking = matches!(
                    m.intent,
                    Intent::Attack | Intent::AttackDefend | Intent::AttackBuff | Intent::AttackDebuff
                );
                if !attacking {
                    continue;
                }
                if m.name == "Hexaghost" && m.intent == Intent::AttackBuff {
                    continue; // Strengthen is a pure buff turn
                }
                let mut hit = (m.intent_damage + m.strength).max(0);
                if current_living > 1
                    && (m.name == "SpireShield" || m.name == "SpireSpear")
                    && m_idx != self.player.player_facing
                {
                    hit = hit + hit / 2;
                }
                let mut hit_f = hit as f32;
                if m.weak > 0 {
                    hit_f *= 0.75;
                }
                if self.player.vulnerable > 0 {
                    hit_f *= 1.5;
                }
                incoming += hit_f * m.intent_hits.max(1) as f32;
            }
            let unblocked = (incoming - self.player.block as f32).max(0.0);
            let max_hp = self.player.max_hp.max(1) as f32;
            obs[456] = (incoming / max_hp).min(2.0);
            obs[457] = (unblocked / max_hp).min(2.0);
            obs[458] = if incoming > 0.0 && unblocked >= self.player.current_hp as f32 { 1.0 } else { 0.0 };
            obs[459] = if incoming > 0.0 {
                (self.player.block as f32 / incoming).min(1.5)
            } else {
                0.0
            };
        }

        // 5. Epoch 6 Separated Pile Features (460..476)
        let count_pile = |pile: &[Card]| -> (f32, f32, f32, f32, f32) {
            let mut atk = 0.0f32;
            let mut sk = 0.0f32;
            let mut pw = 0.0f32;
            let mut cs = 0.0f32;
            for c in pile {
                match c.id.card_type() {
                    CardType::Attack => atk += 1.0,
                    CardType::Skill => sk += 1.0,
                    CardType::Power => pw += 1.0,
                    CardType::Curse | CardType::Status => cs += 1.0,
                }
            }
            (pile.len() as f32, atk, sk, pw, cs)
        };
        let (d_n, d_atk, d_sk, d_pw, d_cs) = count_pile(&self.player.draw_pile);
        let (h_n, _h_atk, _h_sk, _h_pw, h_cs) = count_pile(&self.player.hand);
        let (dis_n, dis_atk, dis_sk, _dis_pw, dis_cs) = count_pile(&self.player.discard_pile);
        let (ex_n, _ex_atk, ex_sk, ex_pw, ex_cs) = count_pile(&self.player.exhaust_pile);
        obs[460] = d_n / 40.0;
        obs[461] = d_atk / 20.0;
        obs[462] = d_sk / 20.0;
        obs[463] = d_pw / 10.0;
        obs[464] = d_cs / 10.0;
        obs[465] = dis_n / 40.0;
        obs[466] = dis_atk / 20.0;
        obs[467] = dis_sk / 20.0;
        obs[468] = dis_cs / 10.0;
        obs[469] = ex_n / 20.0;
        obs[470] = (ex_sk + ex_pw) / 15.0;
        obs[471] = ex_cs / 10.0;
        obs[472] = h_n / 10.0;
        obs[473] = h_cs / 10.0;
        obs[474] = if self.player.draw_pile.len() <= 5 { 1.0 } else { 0.0 };
        obs[475] = (d_n + h_n + dis_n) / 40.0;

        // 6. Epoch 6 Extended Player Combat Counters (476..488)
        obs[476] = (self.player.cards_played_this_turn as f32 / 12.0).clamp(0.0, 2.0);
        obs[477] = if self.player.has_relic("PenNib") || self.player.has_relic("Pen Nib") {
            if self.player.pen_nib_active {
                1.0
            } else {
                (self.player.pen_nib_count.max(0) as f32 / 9.0).clamp(0.0, 1.0)
            }
        } else {
            0.0
        };
        obs[478] = if self.player.has_relic("IncenseBurner") || self.player.has_relic("Incense Burner") {
            ((self.player.incense_burner_counter.max(0) % 6) as f32 / 5.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        obs[479] = (self.player.flame_barrier as f32 / 10.0).clamp(0.0, 2.0);
        obs[480] = (self.player.juggernaut as f32 / 10.0).clamp(0.0, 2.0);
        obs[481] = (self.player.combust as f32 / 5.0).clamp(0.0, 2.0);
        obs[482] = (self.player.brutality as f32 / 3.0).clamp(0.0, 2.0);
        obs[483] = (self.player.evolve as f32 / 3.0).clamp(0.0, 2.0);
        obs[484] = (self.player.fire_breathing as f32 / 10.0).clamp(0.0, 2.0);
        obs[485] = (self.player.double_tap as f32 / 3.0).clamp(0.0, 2.0);
        obs[486] = (self.player.rage as f32 / 10.0).clamp(0.0, 2.0);
        obs[487] = if self.player.no_draw_this_turn { 1.0 } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::CardId;
    use rand_xoshiro::rand_core::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    /// obs[456..459] (defensive features) must aggregate over the first 4 living
    /// monsters only, exactly like StateEncoder.java — deployment parity (audit
    /// finding B1: 503 real records in 5-monster swarms).
    #[test]
    fn defensive_features_cap_at_four_monsters() {
        use crate::monster::Intent;
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(
            deck,
            vec![
                "LouseNormal".to_string(),
                "LouseNormal".to_string(),
                "LouseNormal".to_string(),
                "LouseNormal".to_string(),
                "LouseNormal".to_string(),
            ],
            1.0,
            42,
            vec![],
        );
        assert_eq!(game.monsters.len(), 5);
        for m in game.monsters.iter_mut() {
            m.intent = Intent::Attack;
            m.intent_damage = 6;
            m.intent_hits = 1;
        }
        let mut obs = [0.0f32; OBS_DIM];
        game.encode_state(&mut obs);
        // 4 monsters x 6 damage / 80 max HP = 0.3 (the 5th louse must NOT count).
        let expected = 4.0 * 6.0 / 80.0;
        assert!((obs[456] - expected).abs() < 1e-6,
            "incoming damage must aggregate only the first 4 monsters: got {} want {}", obs[456], expected);
        // Block coverage is derived from the same capped sum.
        assert!((obs[459] - 0.0).abs() < 1e-6, "no block -> coverage 0");

        // With 4 monsters alive the two aggregations agree.
        game.monsters[4].alive = false;
        let mut obs4 = [0.0f32; OBS_DIM];
        game.encode_state(&mut obs4);
        assert!((obs4[456] - expected).abs() < 1e-6,
            "4-monster fights are unaffected by the cap: got {}", obs4[456]);
    }

    #[test]
    fn test_torii_and_tungsten_rod_ordering() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut player = Player::new(80, vec![]);
        player.relics = vec!["Torii".to_string(), "TungstenRod".to_string()].into();

        // Case A: 10 block, 14 incoming attack
        // Block takes 10 -> 4 unblocked -> Torii: 4 -> 1 -> Tungsten: 1 -> 0. HP loss = 0!
        player.block = 10;
        let hp_before = player.current_hp;
        let unblocked = player.take_damage(14, &mut rng);
        assert_eq!(unblocked, 0);
        assert_eq!(player.current_hp, hp_before);
        assert_eq!(player.block, 0);

        // Case B: 0 block, 4 incoming attack -> Torii: 4 -> 1 -> Tungsten: 1 -> 0
        let unblocked = player.take_damage(4, &mut rng);
        assert_eq!(unblocked, 0);
        assert_eq!(player.current_hp, hp_before);

        // Case C: 0 block, 6 incoming attack -> Torii does not trigger (6 > 5) -> Tungsten: 6 -> 5
        let unblocked = player.take_damage(6, &mut rng);
        assert_eq!(unblocked, 5);
        assert_eq!(player.current_hp, hp_before - 5);

        // Case D: 10 block, 8 incoming attack -> fully blocked, Torii does not trigger
        player.block = 10;
        let unblocked = player.take_damage(8, &mut rng);
        assert_eq!(unblocked, 0);
        assert_eq!(player.block, 2);
    }

    #[test]
    fn test_red_skull_dynamic_activation_and_deactivation() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut player = Player::new(80, vec![]);
        player.relics = vec!["RedSkull".to_string()].into();
        player.apply_relics_at_battle_start();

        assert_eq!(player.strength, 0);
        assert!(!player.red_skull_active);

        // Take damage down to 40 (<= 50% HP) -> Red Skull triggers (+3 strength)
        player.take_damage(40, &mut rng);
        assert_eq!(player.current_hp, 40);
        assert_eq!(player.strength, 3);
        assert!(player.red_skull_active);

        // Take more damage to 30 -> remains active, strength remains 3
        player.take_damage(10, &mut rng);
        assert_eq!(player.current_hp, 30);
        assert_eq!(player.strength, 3);
        assert!(player.red_skull_active);

        // Heal up to 50 (> 50% HP) -> Red Skull deactivates (-3 strength)
        player.heal(20);
        assert_eq!(player.current_hp, 50);
        assert_eq!(player.strength, 0);
        assert!(!player.red_skull_active);

        // Lose HP from card down to 35 (<= 50% HP) -> Red Skull reactivates!
        player.lose_hp_from_card(15);
        assert_eq!(player.current_hp, 35);
        assert_eq!(player.strength, 3);
        assert!(player.red_skull_active);
    }

    #[test]
    fn test_sundial_shuffle_counter() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::PommelStrike, false),
        ];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["Sundial".to_string()]);
        
        // Initial shuffle at battle start must not consume a Sundial counter
        assert_eq!(game.player.shuffle_count, 0);
        let init_energy = game.player.energy;

        // Force reshuffle 1
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        game.player.shuffle_draw_pile(&mut rng);
        assert_eq!(game.player.shuffle_count, 1);
        assert_eq!(game.player.energy, init_energy);

        // Force reshuffle 2
        game.player.shuffle_draw_pile(&mut rng);
        assert_eq!(game.player.shuffle_count, 2);
        assert_eq!(game.player.energy, init_energy);

        // Force reshuffle 3 -> +2 energy!
        game.player.shuffle_draw_pile(&mut rng);
        assert_eq!(game.player.shuffle_count, 3);
        assert_eq!(game.player.energy, init_energy + 2);
    }

    #[test]
    fn test_necronomicon_double_attack() {
        let deck = vec![
            Card::new(CardId::Uppercut, false), // 2-cost attack, deals 13
            Card::new(CardId::Carnage, false),  // 2-cost attack
        ];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["Necronomicon".to_string()]);
        game.monsters[0].current_hp = 100;
        game.monsters[0].max_hp = 100;
        game.player.energy = 5;

        // Put Uppercut in hand
        game.player.hand = vec![Card::new(CardId::Uppercut, false), Card::new(CardId::Carnage, false)].into();
        assert!(game.player.necronomicon_active);

        // Play Uppercut (action 0: hand 0, target 0) -> should play TWICE!
        // Uppercut applies 2 weak and 2 vuln on hit 1.
        // Hit 1 deals 13. Hit 2 deals 13 * 1.5 = 19. Total = 32 damage.
        game.apply_action(0);
        assert_eq!(game.monsters[0].current_hp, 100 - 32);
        assert!(!game.player.necronomicon_active);

        // Second 2-cost attack in same turn should NOT double
        let hp_before = game.monsters[0].current_hp;
        game.apply_action(0); // Carnage (now at hand index 0)
        // Carnage deals 20 (base 20, with existing vuln 30). Played once = 30 dmg.
        assert_eq!(game.monsters[0].current_hp, hp_before - 30);

        // Next turn resets Necronomicon
        game.end_player_turn();
        assert!(game.player.necronomicon_active);
    }

    #[test]
    fn test_shuriken_kunai_ornamental_fan_three_attack_combo() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![
            "Shuriken".to_string(),
            "Kunai".to_string(),
            "OrnamentalFan".to_string(),
        ]);
        game.monsters[0].current_hp = 100;
        game.player.energy = 10;
        game.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
        ].into();

        // 1st attack
        game.apply_action(0);
        assert_eq!(game.player.strength, 0);
        assert_eq!(game.player.dexterity, 0);
        assert_eq!(game.player.block, 0);

        // 2nd attack
        game.apply_action(0);
        assert_eq!(game.player.strength, 0);
        assert_eq!(game.player.dexterity, 0);
        assert_eq!(game.player.block, 0);

        // 3rd attack -> Combo triggered! +1 Str, +1 Dex, +4 Block!
        game.apply_action(0);
        assert_eq!(game.player.strength, 1);
        assert_eq!(game.player.dexterity, 1);
        assert_eq!(game.player.block, 4);
    }

    #[test]
    fn test_pen_nib_tenth_attack_double_damage() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["PenNib".to_string()]);
        game.monsters[0].current_hp = 200;
        game.player.energy = 20;

        // Set pen_nib_count to 9 (meaning the next attack is the 10th!)
        game.player.pen_nib_count = 9;
        game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();

        let hp_before = game.monsters[0].current_hp;
        // Strike base is 6. With Pen Nib, it should deal 12!
        game.apply_action(0);
        assert_eq!(game.monsters[0].current_hp, hp_before - 12);
        assert_eq!(game.player.pen_nib_count, 0);
        assert!(!game.player.pen_nib_active);

        // Next attack is normal (count becomes 1)
        game.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        let hp_before_2 = game.monsters[0].current_hp;
        game.apply_action(0);
        assert_eq!(game.monsters[0].current_hp, hp_before_2 - 6);
        assert_eq!(game.player.pen_nib_count, 1);
    }

    #[test]
    fn test_mummified_hand_power_discount() {
        let deck = vec![Card::new(CardId::Inflame, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["MummifiedHand".to_string()]);
        game.player.energy = 5;
        let mut bludgeon = Card::new(CardId::Bludgeon, false); // costs 3
        bludgeon.cost_override = None;
        game.player.hand = vec![Card::new(CardId::Inflame, false), bludgeon].into();

        // Play Inflame (Power) -> Bludgeon's cost should become 0
        game.apply_action(40); // 40 is non-targeted hand[0]
        assert_eq!(game.player.hand.len(), 1);
        assert_eq!(game.player.hand[0].cost_override, Some(0));
    }

    #[test]
    fn test_velvet_choker_play_limit() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["VelvetChoker".to_string()]);
        game.monsters[0].current_hp = 200;
        game.player.energy = 10;
        game.player.cards_played_this_turn = 5;
        game.player.hand = vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Strike_R, false)].into();

        // Card 6 is allowed
        let valid = game.valid_actions();
        assert!(valid.contains(&0)); // hand 0 target 0
        game.apply_action(0);
        assert_eq!(game.player.cards_played_this_turn, 6);

        // Card 7 is blocked by Velvet Choker
        let valid_after = game.valid_actions();
        assert!(!valid_after.iter().any(|&a| a < 50));
        assert!(valid_after.contains(&ACTION_END_TURN)); // End turn is valid

        // Attempting to play anyway does nothing
        game.apply_action(0);
        assert_eq!(game.player.cards_played_this_turn, 6);
        assert_eq!(game.player.hand.len(), 1);
    }

    #[test]
    fn test_ice_cream_energy_retention() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["IceCream".to_string()]);
        game.player.energy = 2;
        game.player.max_energy = 3;

        game.end_player_turn();
        // Energy accumulates: 2 + 3 = 5!
        assert_eq!(game.player.energy, 5);
    }

    #[test]
    fn test_horn_cleat_and_captains_wheel_block() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![
            "HornCleat".to_string(),
            "CaptainsWheel".to_string(),
        ]);
        assert_eq!(game.turn, 1);
        assert_eq!(game.player.block, 0);

        // End turn 1 -> Turn 2 starts -> HornCleat gives 14 block!
        game.end_player_turn();
        assert_eq!(game.turn, 2);
        assert_eq!(game.player.block, 14);

        // End turn 2 -> Turn 3 starts -> CaptainsWheel gives 18 block!
        game.end_player_turn();
        assert_eq!(game.turn, 3);
        assert_eq!(game.player.block, 18);
    }

    #[test]
    fn test_self_forming_clay_block_next_turn() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["SelfFormingClay".to_string()]);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

        // Take unblocked attack damage (5 dmg) -> +3 block next turn
        game.player.take_damage(5, &mut rng);
        assert_eq!(game.player.self_forming_clay_block, 3);

        // Take card HP loss -> +3 block next turn
        game.player.lose_hp_from_card(2);
        assert_eq!(game.player.self_forming_clay_block, 6);

        // End turn -> Turn 2 starts -> gains 6 block!
        game.end_player_turn();
        assert_eq!(game.player.block, 6);
        assert_eq!(game.player.self_forming_clay_block, 0);
    }

    #[test]
    fn test_incense_burner_intangible() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["IncenseBurner".to_string()]);
        game.player.incense_burner_counter = 5;
        game.turn = 5;
        assert_eq!(game.player.intangible, 0);

        // Advance to turn 6 -> gains 1 intangible
        game.end_player_turn();
        assert_eq!(game.turn, 6);
        assert_eq!(game.player.intangible, 1);
        assert_eq!(game.player.incense_burner_counter, 0);
    }

    #[test]
    fn test_unceasing_top_empty_hand_draw() {
        let deck = vec![Card::new(CardId::Defend_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["UnceasingTop".to_string()]);
        game.player.energy = 5;
        game.player.draw_pile = vec![Card::new(CardId::Strike_R, false)].into();
        game.player.hand = vec![Card::new(CardId::Defend_R, false)].into();

        // Play Defend (only card in hand)
        game.apply_action(40);
        // Hand should have drawn 1 card via Unceasing Top!
        assert_eq!(game.player.hand.len(), 1);
        assert_eq!(game.player.hand[0].id, CardId::Strike_R);
    }

    #[test]
    fn test_runic_pyramid_retains_hand() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["RunicPyramid".to_string()]);
        assert!(game.player.retain_hand);

        game.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Dazed, false),
            Card::new(CardId::Burn, false),
        ].into();

        let hp_before = game.player.current_hp;
        game.end_player_turn();

        // Strike remains in hand
        assert!(game.player.hand.iter().any(|c| c.id == CardId::Strike_R));
        // Dazed exhausted and removed
        assert!(!game.player.hand.iter().any(|c| c.id == CardId::Dazed));
        // Burn dealt 2 damage
        assert_eq!(game.player.current_hp, hp_before - 2);
    }

    #[test]
    fn test_medical_kit_and_blue_candle() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![
            "MedicalKit".to_string(),
            "BlueCandle".to_string(),
        ]);
        game.player.energy = 3;
        game.player.hand = vec![
            Card::new(CardId::Dazed, false),
            Card::new(CardId::Regret, false),
        ].into();

        let valid = game.valid_actions();
        // Both Dazed and Regret are valid to play!
        assert!(valid.contains(&40)); // Dazed at hand 0
        assert!(valid.contains(&41)); // Regret at hand 1

        let hp_before = game.player.current_hp;
        // Play Regret (Curse) -> costs 0 energy, costs 1 HP, exhausts
        game.apply_action(41);
        assert_eq!(game.player.current_hp, hp_before - 1);
        assert_eq!(game.player.energy, 3);
        assert!(game.player.exhaust_pile.iter().any(|c| c.id == CardId::Regret));

        // Play Dazed (Status) -> costs 0 energy, exhausts
        game.apply_action(40);
        assert_eq!(game.player.energy, 3);
        assert!(game.player.exhaust_pile.iter().any(|c| c.id == CardId::Dazed));
    }

    #[test]
    fn test_flame_barrier_retaliates_on_blocked_attack() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.player.block = 20;
        game.player.flame_barrier = 4;
        game.monsters[0].current_hp = 50;
        game.monsters[0].intent = Intent::Attack;
        game.monsters[0].intent_damage = 8;
        game.monsters[0].intent_hits = 1;

        game.run_monster_turn();
        // Attack of 8 is fully blocked (20 - 8 = 12 block remaining)
        assert_eq!(game.player.block, 12);
        // But Cultist takes 4 thorns damage from Flame Barrier!
        assert_eq!(game.monsters[0].current_hp, 46);
    }

    #[test]
    fn test_multi_monster_living_index_parity() {
        let deck = vec![Card::new(CardId::Strike_R, false); 5];
        let mut game = Game::new(deck, vec!["Cultist".to_string(), "Cultist".to_string()], 1.0, 42, vec![]);
        game.player.energy = 5;
        // Cultist 0 has 6 HP, Cultist 1 has 50 HP
        game.monsters[0].current_hp = 6;
        game.monsters[1].current_hp = 50;

        // Turn 1: 2 living monsters. Valid targets are 0 and 1.
        let valids = game.valid_actions();
        assert!(valids.contains(&0)); // Strike on living target 0
        assert!(valids.contains(&1)); // Strike on living target 1

        // Play Strike on living target 0 -> Cultist 0 dies!
        game.apply_action(0);
        assert!(!game.monsters[0].alive);
        assert_eq!(game.monsters[0].current_hp, 0);

        // After Cultist 0 dies, only 1 living monster exists.
        // The surviving monster (Cultist 1) MUST be living target 0! Target 1 MUST be invalid!
        let valids_after = game.valid_actions();
        assert!(valids_after.contains(&0)); // Strike on living target 0
        assert!(!valids_after.contains(&1)); // Target 1 is no longer valid

        // In encode_state, surviving Cultist MUST be compacted into slot 0 (obs[256..305])!
        // Slot 1 (obs[306..355]) MUST be completely empty (0.0).
        let mut obs = [0.0f32; OBS_DIM];
        game.encode_state(&mut obs);
        assert_eq!(obs[256 + 1], 1.0); // Slot 0: alive flag == 1.0
        assert_eq!(obs[306 + 1], 0.0); // Slot 1: alive flag == 0.0

        // Playing Strike on living target 0 hits the surviving Cultist (formerly physical index 1)!
        let hp_before = game.monsters[1].current_hp;
        game.apply_action(0);
        assert_eq!(game.monsters[1].current_hp, hp_before - 6);
    }

    #[test]
    fn test_direct_block_frail_immunity() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec!["TheAbacus".to_string()]);
        game.player.frail = 3;
        game.player.block = 0;

        // 1. Direct block from The Abacus: flat 6 block, NOT reduced by Frail
        game.player.add_direct_block(6);
        assert_eq!(game.player.block, 6);

        // 2. Direct block from Block Potion: flat 12 block, NOT reduced by Frail
        game.player.potions[0] = Some(PotionId::BlockPotion);
        game.apply_action(50 + 0 * 5 + 4);
        assert_eq!(game.player.block, 18);

        // 3. Card block from Defend IS reduced by Frail (5 * 0.75 = 3)
        game.player.add_block(5);
        assert_eq!(game.player.block, 21);
    }

    #[test]
    fn test_card_hp_loss_can_trigger_fairy() {
        let deck = vec![Card::new(CardId::Offering, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.player.current_hp = 2;
        game.player.max_hp = 80;
        game.player.potions[0] = Some(PotionId::FairyInABottle);

        // Lose 4 HP from card (greater than current HP of 2)
        game.player.lose_hp_from_card(4);

        // Fairy in a Bottle triggers: consumed, HP restored to 30% of 80 = 24!
        assert_eq!(game.player.potions[0], None);
        assert_eq!(game.player.current_hp, 24);
    }

    #[test]
    fn test_bod_closed_hand_and_draw_boundaries() {
        // 1. Normal closed-hand Strike has no draw -> is_boundary == false
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Bash, false),
        ];
        let mut game = Game::new(deck.clone(), vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.player.hand = deck.into();
        let step1 = game.step_with_bod(0); // Strike
        assert!(!step1.is_boundary, "Normal Strike in closed hand must NOT trigger boundary");

        // 2. Pommel Strike draws a card -> is_boundary == true, CardDraw
        let deck2 = vec![
            Card::new(CardId::PommelStrike, false),
            Card::new(CardId::Strike_R, false),
        ];
        let mut game2 = Game::new(deck2.clone(), vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game2.player.hand = deck2.into();
        let step2 = game2.step_with_bod(0); // PommelStrike
        assert!(step2.is_boundary, "Pommel Strike must trigger Break-on-Draw boundary");
        assert_eq!(step2.break_reason, Some(BreakReason::CardDraw));

        // 3. Dark Embrace draws on exhaust -> is_boundary == true, CardDraw
        let deck3 = vec![
            Card::new(CardId::TrueGrit, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game3 = Game::new(deck3.clone(), vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game3.player.hand = deck3.into();
        game3.player.dark_embrace = 1;
        game3.player.draw_pile.push(Card::new(CardId::Strike_R, false));
        let step3 = game3.step_with_bod(40); // True Grit (untargeted skill, hand idx 0)
        assert!(step3.is_boundary, "True Grit with Dark Embrace must trigger CardDraw boundary");
        assert_eq!(step3.break_reason, Some(BreakReason::CardDraw));

        // 4. Dead Branch generates card on exhaust -> is_boundary == true, CardGenerated
        let deck4 = vec![
            Card::new(CardId::Disarm, false),
            Card::new(CardId::Strike_R, false),
        ];
        let mut game4 = Game::new(deck4.clone(), vec!["Cultist".to_string()], 1.0, 42, vec!["DeadBranch".to_string()]);
        game4.player.hand = deck4.into();
        let step4 = game4.step_with_bod(0); // Disarm (targeted skill, exhausts)
        assert!(step4.is_boundary, "Exhaust with Dead Branch must trigger CardGenerated boundary");
        assert_eq!(step4.break_reason, Some(BreakReason::CardGenerated));

        // 5. Action 75 (End Turn) -> is_boundary == true, TurnEnded
        let deck5 = vec![Card::new(CardId::Strike_R, false)];
        let mut game5 = Game::new(deck5, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        let step5 = game5.step_with_bod(ACTION_END_TURN);
        assert!(step5.is_boundary, "Action 75 must trigger TurnEnded boundary");
        assert_eq!(step5.break_reason, Some(BreakReason::TurnEnded));
    }

    #[test]
    fn test_champ_limit_break_take_turn_cleanse() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Champ".to_string()], 1.0, 42, vec![]);
        let champ = &mut game.monsters[0];
        champ.phase2 = true;
        champ.intent = Intent::Buff;
        champ.move_idx = CHAMP_ANGER;
        champ.vulnerable = 3;
        champ.weak = 2;
        champ.poison = 10;
        champ.strength = -4;

        game.run_monster_turn();

        let champ_after = &game.monsters[0];
        assert_eq!(champ_after.vulnerable, 0, "Move 7 must cleanse vulnerable on monster turn");
        assert_eq!(champ_after.weak, 0, "Move 7 must cleanse weak on monster turn");
        assert_eq!(champ_after.poison, 0, "Move 7 must cleanse poison on monster turn");
        assert_eq!(champ_after.strength, 6, "Move 7 must reset negative strength to 0 and add +6 Str");
    }

    #[test]
    fn test_panacea_grants_artifact() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        assert_eq!(game.player.artifact, 0);

        game.player.energy = 2;
        game.player.hand = vec![Card::new(CardId::Panacea, false), Card::new(CardId::Panacea, true)].into();

        // Play regular Panacea at hand[0]
        game.apply_action(40);
        assert_eq!(game.player.artifact, 1, "Unupgraded Panacea must grant 1 Artifact");

        // Play upgraded Panacea (now at hand[0])
        game.apply_action(40);
        assert_eq!(game.player.artifact, 3, "Upgraded Panacea must grant 2 Artifact");
    }

    #[test]
    fn test_havoc_plays_and_exhausts_top_draw_pile() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        game.player.energy = 2;
        game.player.hand = vec![Card::new(CardId::Havoc, false)].into();
        game.player.draw_pile = vec![Card::new(CardId::Defend_R, false), Card::new(CardId::Impervious, false)].into();
        game.player.discard_pile = vec![].into();
        game.player.exhaust_pile = vec![].into();

        // Play Havoc at hand[0] -> should pop Impervious (top of draw_pile) and exhaust it
        game.apply_action(40);
        assert_eq!(game.player.block, 30, "Havoc must play Impervious from top of draw_pile");
        assert_eq!(game.player.draw_pile.len(), 1, "Draw pile should have 1 card left");
        assert_eq!(game.player.draw_pile[0].id, CardId::Defend_R);
        assert_eq!(game.player.exhaust_pile.len(), 2, "Havoc and Impervious must both be in exhaust pile");
    }

    #[test]
    fn test_immolate_damage_unupgraded_vs_upgraded() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string(), "Cultist".to_string()], 1.0, 42, vec![]);
        game.player.energy = 4;
        let c0_hp = game.monsters[0].current_hp;

        // Test unupgraded Immolate: 21 base damage
        game.player.hand = vec![Card::new(CardId::Immolate, false)].into();
        game.apply_action(40);
        assert_eq!(game.monsters[0].current_hp, c0_hp - 21, "Unupgraded Immolate must deal 21 damage");

        // Test upgraded Immolate: 28 base damage
        game.player.hand = vec![Card::new(CardId::Immolate, true)].into();
        game.apply_action(40);
        assert_eq!(game.monsters[0].current_hp, c0_hp - 21 - 28, "Upgraded Immolate must deal 28 damage");
    }

    #[test]
    fn test_burn_and_decay_thorns_damage_blocked_by_block() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.player.current_hp = 50;
        game.player.block = 5;
        // Hand contains 1 Burn (2 damage)
        game.player.hand = vec![Card::new(CardId::Burn, false)].into();

        game.end_player_turn();
        // 5 block absorbs 2 Burn damage -> player should keep 50 HP!
        assert_eq!(game.player.current_hp, 50, "Burn damage must be absorbed by block");
    }

    #[test]
    fn test_monster_attack_damage_float_precision() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["FungiBeast".to_string()], 1.0, 42, vec![]);
        game.player.current_hp = 82;
        game.player.block = 5;
        game.player.vulnerable = 2; // player takes 1.5x damage

        let m = &mut game.monsters[0];
        m.intent = Intent::Attack;
        m.intent_damage = 6;
        m.strength = 3;
        m.weak = 1; // monster deals 0.75x damage
        // Float math: (6 + 3) * 0.75 * 1.5 = 6.75 * 1.5 = 10.125 -> floor(10.125) = 10.
        // Unblocked: 10 - 5 = 5. HP after: 82 - 5 = 77.

        game.run_monster_turn();
        assert_eq!(game.player.current_hp, 77, "Monster attack with weak+vuln must floor after float multiplication");
    }

    #[test]
    fn test_phase1_juggernaut_triggers_on_all_block_sources() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 100;
        game.monsters[0].max_hp = 100;
        game.player.energy = 5;
        game.player.juggernaut = 5;
        game.player.feel_no_pain = 3;
        game.player.metallicize = 4;
        game.player.hand = vec![
            Card::new(CardId::Defend_R, false), // 5 block -> +1 juggernaut (5 dmg)
            Card::new(CardId::TrueGrit, true),  // 9 block + exhausts Strike -> +2 juggernaut (10 dmg)
            Card::new(CardId::Strike_R, false),
        ]
        .into();

        game.apply_action(40); // Defend_R
        assert_eq!(game.monsters[0].current_hp, 95, "Juggernaut must deal 5 on Defend");

        game.apply_action(40); // TrueGrit+ (now at index 0) exhausts Strike -> FNP 3 block
        assert_eq!(game.monsters[0].current_hp, 85, "Juggernaut must fire on True Grit AND Feel No Pain exhaust block");

        game.end_player_turn(); // Metallicize triggers 4 block before monster turn
        assert_eq!(game.monsters[0].current_hp, 80, "Juggernaut must fire on Metallicize end-of-turn block");
    }

    #[test]
    fn test_phase1_evolve_draws_on_status_not_hp_loss() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.player.energy = 3;
        game.player.evolve = 1;
        // Draw pile pops from the back: Wound is drawn first, then Strike, then Defend.
        game.player.draw_pile = vec![
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Wound, false),
        ]
        .into();
        game.player.hand = vec![Card::new(CardId::Offering, false)].into();

        // Losing HP via lose_hp_from_card alone must NOT draw cards via Evolve
        game.player.lose_hp_from_card(2);
        assert_eq!(game.player.pending_draw, 0, "Evolve must NOT queue draws on HP loss");

        // Drawing Wound must trigger Evolve(+1) in addition to Offering's 3 draws -> 4 cards drawn
        game.player.draw_cards(1, &mut game.rng);
        assert_eq!(game.player.hand.len(), 3, "Drawing 1 Wound with Evolve 1 must draw Wound + 1 extra card");
        assert_eq!(game.player.hand[1].id, CardId::Wound);
        assert_eq!(game.player.hand[2].id, CardId::Strike_R);
    }

    #[test]
    fn test_phase1_wild_strike_fire_breathing_and_clash() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        game.monsters[0].current_hp = 100;
        game.monsters[0].max_hp = 100;
        game.player.energy = 5;
        game.player.draw_pile.clear();

        // FireBreathing unupgraded (+6) + upgraded (+10) stack to 16
        game.player.hand = vec![
            Card::new(CardId::FireBreathing, false),
            Card::new(CardId::FireBreathing, true),
            Card::new(CardId::WildStrike, true), // 17 dmg + Wound in draw_pile
            Card::new(CardId::Clash, true),      // 18 dmg
        ]
        .into();

        game.apply_action(40); // FireBreathing
        assert_eq!(game.player.fire_breathing, 6);
        game.apply_action(40); // FireBreathing+
        assert_eq!(game.player.fire_breathing, 16);

        let hp_before_ws = game.monsters[0].current_hp;
        game.apply_action(0); // WildStrike+ targeting monster 0
        assert_eq!(game.monsters[0].current_hp, hp_before_ws - 17, "WildStrike+ must deal 17 dmg");
        assert_eq!(game.player.draw_pile.len(), 1);
        assert_eq!(game.player.draw_pile[0].id, CardId::Wound, "WildStrike must add Wound, not Void");

        // Drawing that Wound must deal 16 Fire Breathing damage
        let hp_before_fb = game.monsters[0].current_hp;
        game.player.draw_cards(1, &mut game.rng);
        game.flush_player_triggers();
        assert_eq!(game.monsters[0].current_hp, hp_before_fb - 16, "FireBreathing must deal stacked damage on Status draw");

        // Only WildStrike's Wound wouldn't be in hand normally; replace hand with Clash+ only
        game.player.hand = vec![Card::new(CardId::Clash, true)].into();
        let hp_before_clash = game.monsters[0].current_hp;
        game.apply_action(0);
        assert_eq!(game.monsters[0].current_hp, hp_before_clash - 18, "Clash+ must deal 18 damage");
    }

    #[test]
    fn test_phase1_berserk_and_brutality_mechanics() {
        let deck = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
        ];
        let mut game = Game::new(deck, vec!["Cultist".to_string()], 1.0, 42, vec![]);
        game.monsters[0].intent = Intent::Buff;
        game.player.current_hp = 70;
        game.player.energy = 3;
        game.player.hand = vec![
            Card::new(CardId::Berserk, true),   // 1 Vulnerable once, +1 energy next turns
            Card::new(CardId::Brutality, false), // +1 draw and 1 HP loss at turn start
        ]
        .into();

        game.apply_action(40); // Berserk+
        assert_eq!(game.player.vulnerable, 1, "Berserk+ must apply 1 Vulnerable once");
        assert_eq!(game.player.berserk, 1);

        game.apply_action(40); // Brutality
        assert_eq!(game.player.brutality, 1);

        // Refill draw_pile with 7 cards so Brutality's +1 draw (5 + 1 = 6) is clearly observable
        game.player.draw_pile = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Defend_R, false),
            Card::new(CardId::Defend_R, false),
        ]
        .into();

        // Next turn: Vulnerable decrements to 0 at end of round (no recurring +1!),
        // energy becomes 3 + 1 = 4, hand draws 5 + 1 = 6 cards, and HP drops by 1.
        game.end_player_turn();
        assert_eq!(game.player.vulnerable, 0, "Berserk must NOT apply recurring Vulnerable every turn");
        assert_eq!(game.player.energy, 4, "Berserk must grant +1 energy at start of turn");
        assert_eq!(game.player.hand.len(), 6, "Brutality must draw +1 card into hand at turn start");
        assert_eq!(game.player.pending_draw, 0, "Brutality draw must happen immediately, not stay dangling");
        assert_eq!(game.player.current_hp, 69, "Brutality must lose 1 HP at turn start");
    }

    #[test]
    fn test_phase1_sentinel_exhume_headbutt_and_blood_for_blood() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["JawWorm".to_string()], 1.0, 42, vec![]);
        game.player.energy = 4;
        game.player.draw_pile = vec![Card::new(CardId::Strike_R, false)].into();
        game.player.discard_pile = vec![Card::new(CardId::Burn, false), Card::new(CardId::DemonForm, true)].into();
        game.player.exhaust_pile = vec![Card::new(CardId::Exhume, false), Card::new(CardId::Offering, false)].into();

        // 1. Sentinel gives 5 block and costs 1 energy, NO free +2 energy on normal play
        game.player.hand = vec![
            Card::new(CardId::Sentinel, false),
            Card::new(CardId::Headbutt, false),
            Card::new(CardId::Exhume, false),
            Card::new(CardId::BloodForBlood, false),
        ]
        .into();

        game.apply_action(40); // Sentinel (skill, idx 0)
        assert_eq!(game.player.energy, 3, "Sentinel must cost 1 and NOT grant energy on normal play");
        assert_eq!(game.player.block, 5);
        assert!(game.player.discard_pile.iter().any(|c| c.id == CardId::Sentinel), "Sentinel does not self-exhaust");

        // 2. Exhausting Sentinel+ via apply_card_exhaust DOES grant +3 energy
        apply_card_exhaust(&mut game.player, &mut game.monsters, &mut game.rng, Card::new(CardId::Sentinel, true));
        assert_eq!(game.player.energy, 6, "Exhausting Sentinel+ must grant +3 energy");

        // 3. Headbutt places DemonForm+ (not Burn) on top of draw_pile
        game.apply_action(0); // Headbutt (idx 0 now)
        assert_eq!(
            game.player.draw_pile.last().map(|c| c.id),
            Some(CardId::DemonForm),
            "Headbutt must return DemonForm+ from discard_pile to top of draw_pile"
        );

        // 4. Exhume must return Offering and NEVER Exhume
        game.apply_action(40); // Exhume (cost 1 -> energy 4)
        assert!(game.player.hand.iter().any(|c| c.id == CardId::Offering));
        assert!(!game.player.hand.iter().any(|c| c.id == CardId::Exhume), "Exhume cannot return Exhume");

        // 5. Blood for Blood cost drops 4 -> 2 after two HP losses
        assert_eq!(game.player.card_effective_cost(&Card::new(CardId::BloodForBlood, false)), 4);
        game.player.lose_hp_from_card(1);
        game.player.lose_hp_from_card(1);
        assert_eq!(game.player.card_effective_cost(&Card::new(CardId::BloodForBlood, false)), 2);
        assert_eq!(game.player.card_effective_cost(&Card::new(CardId::BloodForBlood, true)), 1);
    }

    #[test]
    fn test_phase1_writhing_mass_reactive_rerolls_intent() {
        let deck = vec![Card::new(CardId::Strike_R, false)];
        let mut game = Game::new(deck, vec!["WrithingMass".to_string()], 1.0, 7, vec![]);
        game.monsters[0].current_hp = 160;
        game.monsters[0].block = 0;
        game.player.energy = 3;
        game.player.hand = vec![
            Card::new(CardId::Bludgeon, false),
            Card::new(CardId::Bludgeon, false),
            Card::new(CardId::Bludgeon, false),
        ]
        .into();
        let before = (game.monsters[0].move_idx, game.monsters[0].intent, game.monsters[0].intent_damage);
        let mut changed = false;
        for _ in 0..3 {
            game.player.energy = 3;
            game.apply_action(0);
            let now = (game.monsters[0].move_idx, game.monsters[0].intent, game.monsters[0].intent_damage);
            if now != before {
                changed = true;
                break;
            }
        }
        assert!(changed, "WrithingMass Reactive must re-roll intent when taking unblocked attack damage");
    }

    #[test]
    fn test_awakened_one_half_dead_valid_actions_rebirth() {
        let deck = vec![Card::new(CardId::Strike_R, false); 10];
        let mut game = Game::new(deck, vec!["AwakenedOne".to_string()], 1.0, 42, vec![]);
        game.monsters[0].take_damage(350);
        assert!(!game.monsters[0].alive);
        assert!(game.monsters[0].half_dead);
        assert!(!game.is_terminal());
        assert_eq!(game.valid_actions(), vec![ACTION_END_TURN]);

        game.apply_action(ACTION_END_TURN);
        assert!(game.monsters[0].alive);
        assert!(!game.monsters[0].half_dead);
        assert!(game.monsters[0].phase2);
        assert_eq!(game.monsters[0].current_hp, 300);
        assert!(!game.is_terminal());

        game.monsters[0].take_damage(350);
        game.check_game_over();
        assert!(game.is_terminal());
        assert!(game.victory);
        assert!(game.valid_actions().is_empty());
    }

    #[test]
    fn epoch16_fidelity_fixes_perfected_floor_pennib_shuriken_curlup_reaper() {
        // 1. Perfected Strike & Perfected Strike+: base 6 for BOTH, +1 for played card popped from hand
        for (upg, expected_dmg) in [(false, 6 + 3 * 2), (true, 6 + 3 * 3)] {
            let mut g = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 1, vec![]);
            g.monsters[0].current_hp = 100;
            g.player.energy = 3;
            g.player.hand = vec![
                Card::new(CardId::PerfectedStrike, upg),
                Card::new(CardId::Strike_R, false),
            ].into();
            g.player.draw_pile = vec![Card::new(CardId::PommelStrike, false)].into();
            g.apply_action(0);
            assert_eq!(g.monsters[0].current_hp, 100 - expected_dmg);
        }

        // 2. Single final floor in calc_dmg: 6 base * 0.75 (Weak) * 2.0 (PenNib) = 9.0 -> 9 (was 8)
        let mut g_fl = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 2, vec!["PenNib".to_string()]);
        g_fl.monsters[0].current_hp = 100;
        g_fl.player.energy = 3;
        g_fl.player.weak = 1;
        g_fl.player.pen_nib_count = 9;
        g_fl.player.pen_nib_power = true;
        g_fl.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        g_fl.apply_action(0);
        assert_eq!(g_fl.monsters[0].current_hp, 91);

        // 5. PenNib synced with pen_nib_power=true while pen_nib_count=8 doubles and resets cleanly to 0
        let mut g_pn = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 3, vec!["PenNib".to_string()]);
        g_pn.monsters[0].current_hp = 100;
        g_pn.player.energy = 3;
        g_pn.player.pen_nib_count = 8;
        g_pn.player.pen_nib_power = true;
        g_pn.player.hand = vec![Card::new(CardId::Strike_R, false), Card::new(CardId::Strike_R, false)].into();
        g_pn.apply_action(0);
        assert_eq!(g_pn.monsters[0].current_hp, 88);
        assert_eq!(g_pn.player.pen_nib_count, 0);
        assert!(!g_pn.player.pen_nib_power);
        g_pn.apply_action(0);
        assert_eq!(g_pn.monsters[0].current_hp, 82);
        assert_eq!(g_pn.player.pen_nib_count, 1);

        // 6. Shuriken/Kunai/OrnamentalFan trigger AFTER 3rd attack (3rd attack deals 6, NOT 7; 4th deals 7)
        let mut g_sh = Game::new(
            vec![],
            vec!["Cultist".to_string()],
            1.0,
            4,
            vec!["Shuriken".to_string(), "Kunai".to_string(), "OrnamentalFan".to_string()],
        );
        g_sh.monsters[0].current_hp = 100;
        g_sh.player.energy = 10;
        g_sh.player.hand = vec![
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
            Card::new(CardId::Strike_R, false),
        ].into();
        g_sh.apply_action(0);
        g_sh.apply_action(0);
        assert_eq!(g_sh.monsters[0].current_hp, 88);
        g_sh.apply_action(0);
        assert_eq!(g_sh.monsters[0].current_hp, 82, "3rd attack must not benefit from Shuriken +1 Str");
        assert_eq!(g_sh.player.strength, 1);
        assert_eq!(g_sh.player.dexterity, 1);
        assert_eq!(g_sh.player.block, 4);
        g_sh.apply_action(0);
        assert_eq!(g_sh.monsters[0].current_hp, 75, "4th attack gets +1 Str");

        // 8. Curl Up & Malleable deferred until end of execute_card; non-lethal check; DoubleTap flushes between plays
        let mut g_cu = Game::new(vec![], vec!["LouseNormal".to_string()], 1.0, 5, vec![]);
        g_cu.monsters[0].current_hp = 30;
        g_cu.monsters[0].curl_up = 5;
        g_cu.monsters[0].block = 0;
        g_cu.player.energy = 3;
        g_cu.player.hand = vec![Card::new(CardId::TwinStrike, false)].into();
        g_cu.apply_action(0);
        assert_eq!(g_cu.monsters[0].current_hp, 20, "Both TwinStrike hits deal full 5 dmg before Curl Up block");
        assert_eq!(g_cu.monsters[0].block, 5);
        assert_eq!(g_cu.monsters[0].curl_up, 0);

        let mut g_mal = Game::new(vec![], vec!["SnakePlant".to_string()], 1.0, 6, vec![]);
        g_mal.monsters[0].current_hp = 75;
        g_mal.monsters[0].malleable = 3;
        g_mal.monsters[0].block = 0;
        g_mal.player.energy = 5;
        g_mal.player.strength = 1; // 3 damage per hit
        g_mal.player.hand = vec![Card::new(CardId::SwordBoomerang, false)].into();
        g_mal.apply_action(40);
        assert_eq!(g_mal.monsters[0].current_hp, 75 - 12); // 3 hits x 4 dmg = 12
        assert_eq!(g_mal.monsters[0].block, 3 + 4 + 5);
        assert_eq!(g_mal.monsters[0].malleable, 6);

        // DoubleTap flushes 1st play's CurlUp block before 2nd play executes
        let mut g_dt = Game::new(vec![], vec!["LouseNormal".to_string()], 1.0, 7, vec![]);
        g_dt.monsters[0].current_hp = 40;
        g_dt.monsters[0].curl_up = 5;
        g_dt.monsters[0].block = 0;
        g_dt.player.energy = 3;
        g_dt.player.double_tap = 1;
        g_dt.player.hand = vec![Card::new(CardId::Strike_R, false)].into();
        g_dt.apply_action(0);
        assert_eq!(g_dt.monsters[0].current_hp, 40 - 6 - 1, "2nd play hits into flushed 5 CurlUp block");
        assert_eq!(g_dt.monsters[0].block, 0);

        // 9. Reaper no-overkill + MagicFlower rounding
        let mut g_rp = Game::new(vec![], vec!["Cultist".to_string()], 1.0, 8, vec!["MagicFlower".to_string()]);
        g_rp.player.in_combat = true;
        g_rp.player.current_hp = 20;
        g_rp.player.max_hp = 80;
        g_rp.player.energy = 3;
        g_rp.monsters[0].current_hp = 3;
        g_rp.player.hand = vec![Card::new(CardId::Reaper, true)].into(); // 5 dmg vs 3 HP -> heals round(3*1.5)=5
        g_rp.apply_action(40);
        assert_eq!(g_rp.player.current_hp, 25);
    }
}

